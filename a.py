import functools
from typing import List

from fontTools.varLib import load_masters
from transformers import AutoTokenizer, AutoModelForCausalLM, \
    DataCollatorWithPadding
from datasets import load_dataset
from tqdm import tqdm
import torch
from dataclasses import dataclass
from transformers.models.opt.modeling_opt import OPTDecoderLayer, OPTForCausalLM
from loguru import logger
from torch.utils.data import DataLoader



class SmoothQuant:
    @dataclass
    class MappingLayer:
        smooth_layer: str
        balance_layers: List[str]

    def __init__(self, model):
        self.mapping_layers: List[SmoothQuant.MappingLayer] = []
        self.model = model

        assert isinstance(self.model, OPTForCausalLM)
        for name, module in model.named_modules():
            if isinstance(module, OPTDecoderLayer):
                attn_ln = f"{name}.self_attn_layer_norm"
                qkv = [
                    f"{name}.self_attn.q_proj",
                    f"{name}.self_attn.k_proj",
                    f"{name}.self_attn.v_proj",
                ]
                self.mapping_layers.append(self.MappingLayer(attn_ln, qkv))

                ffn_ln = f"{name}.final_layer_norm"
                fc1 = f"{name}.fc1"
                self.mapping_layers.append(self.MappingLayer(ffn_ln, [fc1]))
        logger.info("Mapping layers {}", self.mapping_layers)

        self.hidden_dim = None
        self.act_scale = {}
        self.registered_hook = []

    def on_start(self):
        def record_act_max_per_channel(name, module, input, output):
            # smooth quant原本用的balance layer的输入，llm compressor用的smooth layer的输出，后者更方便些，这里与后者一致
            output = output.view(-1, output.shape[-1])
            act_max = output.max(dim=0)[0]
            self.act_scale[name] = act_max

            if self.hidden_dim is None:
                self.hidden_dim = act_max.numel()
            else:
                assert self.hidden_dim == act_max.numel()

        for mappping_layer in self.mapping_layers:
            layer = mappping_layer.smooth_layer
            module = self.model.get_submodule(layer) # 在hook函数中没有办法直接获取module的完整路径，这里通过partial提前绑定完整路径
            hook = functools.partial(record_act_max_per_channel, layer)
            self.registered_hook.append(module.register_forward_hook(hook))

    def on_end(self):
        for hook in self.registered_hook:
            hook.remove()

        def cal_scale(act_max_per_channel, balance_layers, alpha=0.5):
            weight_max_per_token = torch.cat(balance_layers, dim=0).max(dim=0)[0]
            assert weight_max_per_token.dim() == 1 and weight_max_per_token.numel() == self.hidden_dim

            scale = weight_max_per_token.pow(alpha) / act_max_per_channel.pow(1 - alpha)
            return scale

        for mapping_layer in self.mapping_layers:
            scale = cal_scale(
                self.act_scale[mapping_layer.smooth_layer],
                # 在attn中一个layer norm输出同时传递到多个中，这里对多个一起求
                [self.model.get_submodule(layer).weight for layer in mapping_layer.balance_layers]
            )

            layer = self.model.get_submodule(mapping_layer.smooth_layer)
            layer.weight.div_(scale)
            for balance_layer in mapping_layer.balance_layers:
                layer = self.model.get_submodule(balance_layer)
                layer.weight.mul_(scale)

class Pipeline:
    def __init__(self, model_path, dataset_path):
        self.model_path = model_path
        self.dataset_path = dataset_path

        self.model = AutoModelForCausalLM.from_pretrained(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        dataset_split = "train"
        dataset_key = "instruction"
        sample_num = 512
        batch_size = 64
        # map中的batched=True会自动将dataset中的每个样本打包成一个batch然后经过encode fun函数处理，不是说后面迭代时样本会打包成batch
        dataset = load_dataset(self.dataset_path, split=f"{dataset_split}[:{sample_num}]")
        dataset = dataset.remove_columns([c for c in dataset.column_names if c != dataset_key])
        dataset = dataset.map(lambda x: self.tokenizer(x[dataset_key]), batched=True, batch_size=sample_num)
        dataset = dataset.remove_columns([dataset_key])
        self.dataset_loader = DataLoader(dataset, batch_size=batch_size, collate_fn=DataCollatorWithPadding(self.tokenizer))
        self.quantizer = SmoothQuant(self.model)
        self.device = "cuda"

    @torch.inference_mode()
    def __call__(self):
        self.model = self.model.to(self.device)
        self.quantizer.on_start()

        for batch in tqdm(self.dataset_loader):
            input_ids = batch["input_ids"].to(self.device)
            self.model(input_ids)

        self.quantizer.on_end()

if __name__ == "__main__":
    pipeline = Pipeline("/root/code/ckpt/opt-350m/", "/root/code/ckpt/Open-Platypus/")
    pipeline()
