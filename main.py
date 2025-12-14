from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from datasets import load_dataset
from torch import nn
from functools import partial
from tqdm import tqdm
from loguru import logger


def quantize_(x: torch.Tensor, n_bits: int, dim: int):
    assert x.ndim == 2
    assert dim in [-1, 0, 1]

    q_max = 2 ** (n_bits - 1) - 1
    # TODO 为什么要clamp_
    if dim == -1:
        scale = x.abs().max().clamp_(min=1e-5).div_(q_max)
    else:
        scale = x.abs().max(dim=dim, keepdim=True)[0].clamp_(min=1e-5).div_(q_max)
    x.div_(scale).round_().mul_(scale)
    # 除0值是nan
    x.nan_to_num_(0)

def model_quantize_(model: torch.nn.Module):
    # 为什么embed和lm head不量化
    # 为什么有时候embed和lm head可以共用一个weight
    # 好像embed可以不用matmul实现，用index_select实现，但是lm head必须用matmul实现
    permit_modules = ["q_proj", "k_prej", "v_proj", "o_proj", "fc1", "fc2"]
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if not any(perm in name for perm in permit_modules):
                continue
            logger.info(f"Quantize {name}")
            quantize_(module.weight, n_bits=4, dim=-1)

@torch.no_grad()
def quantize_weight_per_channel_absmax(w, n_bits=8):
    # w: (out_features, in_features)
    scales = w.abs().max(dim=-1, keepdim=True)[0]
    q_max = 2 ** (n_bits - 1) - 1
    scales.clamp_(min=1e-5).div_(q_max)
    w.div_(scales).round_().mul_(scales)
    return w

@torch.no_grad()
def quantize_weight_per_tensor_absmax(w, n_bits=8):
    # w: (out_features, in_features)
    scales = w.abs().max()
    q_max = 2 ** (n_bits - 1) - 1
    scales.clamp_(min=1e-5).div_(q_max)
    w.div_(scales).round_().mul_(scales)
    return w

@torch.no_grad()
def quantize_activation_per_token_absmax(t, n_bits=8):
    t_shape = t.shape
    t.view(-1, t_shape[-1])
    scales = t.abs().max(dim=-1, keepdim=True)[0]
    q_max = 2 ** (n_bits - 1) - 1
    scales.clamp_(min=1e-5).div_(q_max)
    t.div_(scales).round_().mul_(scales)
    return t

@torch.no_grad()
def quantize_activation_per_tensor_absmax(t, n_bits=8):
    t_shape = t.shape
    t.view(-1, t_shape[-1])
    scales = t.abs().max()
    q_max = 2 ** (n_bits - 1) - 1
    scales.clamp_(min=1e-5).div_(q_max)
    # 如果是int8，结果肯定在[-127, 127]的范围内，不需要最后再clamp一下
    t.div_(scales).round_().mul_(scales)
    return t

class W8A8Linear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        act_quant="per_token",
        quantize_output=False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.register_buffer(
            "weight",
            torch.randn(
                self.out_features,
                self.in_features,
                dtype=torch.float16,
                requires_grad=False,
            ),
        )
        if bias:
            self.register_buffer(
                "bias",
                torch.zeros(
                    (1, self.out_features), dtype=torch.float16, requires_grad=False
                ),
            )
        else:
            self.register_buffer("bias", None)

        if act_quant == "per_token":
            self.act_quant_name = "per_token"
            self.act_quant = partial(quantize_activation_per_token_absmax, n_bits=8)
        elif act_quant == "per_tensor":
            self.act_quant_name = "per_tensor"
            self.act_quant = partial(quantize_activation_per_tensor_absmax, n_bits=8)
        else:
            raise ValueError(f"Invalid act_quant: {act_quant}")

        if quantize_output:
            self.output_quant_name = self.act_quant_name
            self.output_quant = self.act_quant
        else:
            self.output_quant_name = "None"
            self.output_quant = lambda x: x

    def to(self, *args, **kwargs):
        super(W8A8Linear, self).to(*args, **kwargs)
        self.weight = self.weight.to(*args, **kwargs)
        if self.bias is not None:
            self.bias = self.bias.to(*args, **kwargs)
        return self

    @torch.no_grad()
    def forward(self, x):
        q_x = self.act_quant(x)
        y = torch.functional.F.linear(q_x, self.weight, self.bias)
        q_y = self.output_quant(y)
        return q_y

class Evaluator:
    def __init__(self, dataset, tokenizer, device):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.device = device

        # tokenize the dataset
        def tokenize_function(examples):
            example = self.tokenizer(examples["text"])
            return example

        self.dataset = self.dataset.map(tokenize_function, batched=True)
        self.dataset.set_format(type="torch", columns=["input_ids"])

    @torch.no_grad()
    def evaluate(self, model):
        # The task is to predict the last word of the input.
        total, hit = 0, 0
        for batch in tqdm(self.dataset):
            input_ids = batch["input_ids"].to(self.device).unsqueeze(0)
            label = input_ids[:, -1]
            outputs = model(input_ids)
            last_token_logits = outputs.logits[:, -2, :] # 注意一下，这里是-2
            pred = last_token_logits.argmax(dim=-1)
            total += label.size(0)
            hit += (pred == label).sum().item()
        acc = hit / total
        return acc

if __name__ == '__main__':
    path = "/mnt/c/Users/uh/code/ckpt/opt-350m"
    #path = "/mnt/c/Users/uh/code/ckpt/Qwen2.5-0.5B-Instruct"
    # path = "/mnt/c/Users/uh/code/ckpt/Llama-2-7b-hf"
    path_dataset = "/mnt/c/Users/uh/code/ckpt/lambada"
    torch.set_grad_enabled(False)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path)
    model = model.eval()
    model = model.to("cuda")
    print(model)

    dataset = load_dataset(path_dataset, split="validation[:1000]")
    evaluator = Evaluator(dataset, tokenizer, "cuda")
    acc = evaluator.evaluate(model)
    print(acc)

    model_quantize_(model)
    acc = evaluator.evaluate(model)
    print(acc)

