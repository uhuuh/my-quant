import enum
import functools
from typing import List, Dict, Union, Optional, Tuple

from transformers import AutoTokenizer, AutoModelForCausalLM, \
    DataCollatorWithPadding
from datasets import load_dataset
from tqdm import tqdm
import torch
from dataclasses import dataclass, field
from transformers.models.opt.modeling_opt import OPTDecoderLayer, OPTForCausalLM
from loguru import logger
from torch.utils.data import DataLoader
import torch.nn as nn


# TODO
class QuantLinear(nn.Module):
    pass

class QuantFormat(enum.Enum):
    per_tensor = enum.auto()
    per_token = enum.auto()
    per_channel = enum.auto()

@dataclass
class QuantConfig:
    format: QuantFormat = QuantFormat.per_tensor
    n_bit: int = 8
    use_sym: bool = True
    use_act_dynamic_quant: bool = True
    quant_layer_pattern: List[str] = field(default_factory=lambda: ["fc", "proj"])

@dataclass
class QuantParam:
    scale: Union[float, torch.Tensor]
    zero_point: Union[float, torch.Tensor]

class Quant:
    def __init__(self, model, config: QuantConfig=QuantConfig()):
        self.model = model
        assert isinstance(self.model, OPTForCausalLM)
        self.config = config
        self.weight_param: Dict[str, QuantParam] = {}
        self.act_param: Dict[str, QuantParam] = {}
        self.act_info = {}
        self.registered_hooks = []
        self.quant_layers = {}
        for name, module in self.model.named_modules():
            if self.need_quant(name):
                self.quant_layers[name] = module
        logger.info(f"quant layers: {self.quant_layers.keys()}")

    def need_quant(self, name):
        return any(pattern in name for pattern in self.config.quant_layer_pattern)

    def on_start(self):
        if self.config.use_act_dynamic_quant:
            return

        def record_input_max_min(name, module, inputs, output):
            input = inputs[0] # 输入是arg，是一个tuple
            if name not in self.act_info:
                self.act_info[name] = self.calc_tensor_minmax(input)
            else:
                old_amaxv, old_maxv, old_minv = self.act_info[name]
                amaxv, maxv, minv = self.calc_tensor_minmax(input)
                self.act_info[name] = (
                    torch.max(amaxv, old_amaxv),
                    torch.min(maxv, old_maxv),
                    torch.min(minv, old_minv),
                )

        for name, module in self.quant_layers.items():
            hook = functools.partial(record_input_max_min, name)
            self.registered_hooks.append(module.register_forward_hook(hook))

    def on_end(self):
        for hook in self.registered_hooks:
            hook.remove()

        for name, module in self.quant_layers.items():
            self.weight_param[name] = self.calc_tensor_qparam(module.weight)
            if not self.config.use_act_dynamic_quant:
                self.act_param[name] = self.calc_tensor_qparam(self.act_info[name])

    def calc_tensor_minmax(self, x: torch.Tensor):
        if x.ndim != 2:
            x = x.view(-1, x.shape[-1])
        if self.config.format == QuantFormat.per_tensor:
            return x.abs().max(), x.max(), x.min()
        elif self.config.format == QuantFormat.per_token:
            return x.abs().max(dim=1)[0], x.max(dim=1)[0], x.min(dim=1)[0]
        elif self.config.format == QuantFormat.per_channel:
            return x.abs().max(dim=0)[0], x.max(dim=0)[0], x.min(dim=0)[0]
        else:
            raise

    def calc_tensor_qparam(self, x: Union[torch.Tensor, tuple]) -> QuantParam:
        if isinstance(x, torch.Tensor):
            max_abs_val, max_val, min_val = self.calc_tensor_minmax(x)
        else:
            max_abs_val, max_val, min_val = x
        qmax = 2**(self.config.n_bit - 1) - 1
        zero_point = 0 if self.config.use_sym else (max_val + min_val) / 2
        scale = max_abs_val / qmax if self.config.use_sym else (max_val - min_val) / qmax
        return QuantParam(scale=scale, zero_point=zero_point)

    def fake_quant_tensor(self, x, param: Optional[QuantParam]=None, col_idx: int=-1):
        if param is None:
            param = self.calc_tensor_qparam(x)
        zero_point, scale = param.zero_point, param.scale
        x = (x / scale - zero_point).round()
        # TODO scale和zero point应该是什么类型的呢？
        # 应该还有一步，在表示范围内裁剪，影响不大，应该可以省略
        x = (x + zero_point) * scale
        return x

    def fake_quant_tensor_per_channel(self, x, param: QuantParam, col_idx: int):
        zero_point, scale = param.zero_point, param.scale
        if self.config.format == QuantFormat.per_channel:
            zero_point = zero_point[col_idx]
            scale = scale[col_idx]
        elif self.config.format == QuantFormat.per_tensor or self.config.format == QuantFormat.per_token:
            pass
        else:
            raise

        assert x.ndim == 1
        return self.fake_quant_tensor(x, param=QuantParam(scale=scale, zero_point=zero_point), col_idx=col_idx)

    def set_fake_quant_forward(self):
        logger.info("fake quant, weight param: {}, act param: {}", self.weight_param.keys(), self.act_param.keys())
        for name, param in self.weight_param.items():
            module = self.model.get_submodule(name)
            module.weight.data = self.fake_quant_tensor(module.weight, param)

            if self.config.use_act_dynamic_quant:
                module.register_forward_pre_hook(lambda module, inputs: self.fake_quant_tensor(inputs[0]))
            else:
                act_param = self.act_param[name]
                module.register_forward_pre_hook(lambda module, inputs: self.fake_quant_tensor(inputs[0], act_param))

class GPTQ:
    def __init__(self, model, quant_config: QuantConfig=QuantConfig(), group_size: int = 128):
        self.model = model
        self.quant = Quant(model, quant_config)
        self.group_size = group_size
        self.hessian: Dict[str, Tuple[int, torch.Tensor]] = {}
        self.registered_hooks = [] # 似乎很多方法都要在start注册hook，在stop注销hook，似乎可以抽象为一个公共类，可以重构一下

    def on_layer_calibrate_start(self, layer_name, layer):
        def acc_hessian(name, module, inputs, output):
            input = inputs[0]
            input = input.view(-1, input.shape[-1])
            if name not in self.hessian:
                self.hessian[name] = (0, 2 * input.t() @ input)
            else:
                old_count, old_hessian = self.hessian[name]
                now_hessian = (old_hessian * old_count + 2 * input.t() @ input) / (old_count + 1)
                self.hessian[name] = (old_count + 1, now_hessian)

        for name, module in layer.named_modules():
            name = f"{layer_name}.{name}"
            if not self.quant.need_quant(name):
                continue

            hook = functools.partial(acc_hessian, name)
            self.registered_hooks.append(module.register_forward_hook(hook))

    def on_layer_calibrate_end(self, layer_name, layer):
        def calc_hessian_inv(H: torch.Tensor, percdamp: float = 0.01):
            damp = percdamp * torch.mean(torch.diag(H))
            diag = torch.arange(H.shape[0], device=H.device)
            H[diag, diag] += damp

            # TODO 有些时候这里会失败，权重被处理了，或者输入太多数据。llm compressor中说如果这里计算失败，退化到round-to-nearest，这个是什么
            H = torch.linalg.cholesky(H)
            H = torch.cholesky_inverse(H)
            H = torch.linalg.cholesky(H, upper=True)
            return H

        def gptq_quant(weight, hessian: torch.Tensor):
            assert weight.ndim == 2
            weight = weight.clone()
            row_num, col_num = weight.shape
            # linear weight默认是转置的
            assert col_num == hessian.shape[0]

            self.quant.weight_param[name] = self.quant.calc_tensor_qparam(weight)

            # 好像这些位置上的输入为0，要设为1，要不然后面cholesky会报错
            dead = torch.diag(hessian) == 0
            hessian[dead, dead] = 1
            hessian_inv = calc_hessian_inv(hessian)

            fake_quant_weight = torch.empty_like(weight)
            quant_error = torch.empty(row_num, self.group_size, dtype=weight.dtype, device=weight.device)
            for i in range(0, col_num, self.group_size):
                for j in range(i, i + self.group_size):
                    fake_quant_weight[:, j] = self.quant.fake_quant_tensor_per_channel(weight[:, j], self.quant.weight_param[name], col_idx=j)
                    quant_error[:, j - i] = (weight[:, j] - fake_quant_weight[:, j]) / hessian_inv[j, j]
                    weight[:, j: i + self.group_size] -= quant_error[:, j - i: ] * hessian_inv[j, j: i + self.group_size]
                weight[:, i + self.group_size:] -= quant_error @ hessian_inv[i: i + self.group_size, i + self.group_size:]

        for hook in self.registered_hooks:
            hook.remove()

        # for list中可以删除其中元素，但是for dict这样做会报错
        for name in list(self.hessian.keys()):
            module = self.model.get_submodule(name)
            # hessian与输入占用相同大小，如果输入太大，一致保存可能导致太多现存没有被释放
            _, hessian = self.hessian.pop(name)
            gptq_quant(module.weight, hessian)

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
        def record_act_max_per_channel(name, module, inputs, output):
            # smooth quant原本用的balance layer的输入，llm compressor用的smooth layer的输出，后者更方便些，这里与后者一致
            # 有些时候输入是bs，seq len，对应的hidden states是三维的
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

        self.model = AutoModelForCausalLM.from_pretrained(model_path, use_cache=False) # 减少现存占用
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        dataset_split = "train"
        dataset_key = "instruction"
        sample_num = 64
        batch_size = 64
        # map中的batched=True会自动将dataset中的每个样本打包成一个batch然后经过encode fun函数处理，不是说后面迭代时样本会打包成batch
        # TODO 优化
        dataset = load_dataset(self.dataset_path, split=f"{dataset_split}[:{sample_num}]")
        dataset = dataset.remove_columns([c for c in dataset.column_names if c != dataset_key])
        dataset = dataset.map(lambda x: self.tokenizer(x[dataset_key]), batched=True, batch_size=sample_num)
        dataset = dataset.remove_columns([dataset_key])
        self.dataset_loader = DataLoader(dataset, batch_size=batch_size, collate_fn=DataCollatorWithPadding(self.tokenizer))
        # 一般量化会进行修改权重和生成量化参数这两类操作，比如smooth quant会修改权重，gptq修改权重同时生成量化参数，而直接的quant只生成量化参数
        self.quantizer = SmoothQuant(self.model)
        self.quantizer2 = Quant(self.model)
        self.quantizer3 = GPTQ(self.model)
        self.device = "cuda"

    @torch.inference_mode()
    def __call__(self):
        # --现存占用过高，分析原因-- 似乎是因为opt config默认启用了kv cache，还不知道transformers里面的cache机制如何实现，关掉后正常了
        self.model = self.model.to(self.device)

        # TODO llm compressor中是逐层，smooth quant中是模型层次，这里也是模型层次，两者有什么区别呢？
        # self.quantizer.on_start()
        # for batch in tqdm(self.dataset_loader):
        #     input_ids = batch["input_ids"].to(self.device)
        #     self.model(input_ids)
        # self.quantizer.on_end()
        #
        # self.quantizer2.on_start()
        # for batch in tqdm(self.dataset_loader):
        #     input_ids = batch["input_ids"].to(self.device)
        #     self.model(input_ids)
        # self.quantizer2.on_end()
        #
        # self.quantizer2.set_fake_quant_forward()
        # for batch in tqdm(self.dataset_loader):
        #     input_ids = batch["input_ids"].to(self.device)
        #     self.model(input_ids)

        # TODO 这种方式还是有问题，data可能输入多次，同一层每次输出都进行一下校准。可以看一下llm compressor是如何实现逐层校准的
        def layer_start_hook(name, module, inputs):
            registered_hooks[name].remove()
            self.quantizer3.on_layer_calibrate_start(name, module)
            module(*inputs)
            self.quantizer3.on_layer_calibrate_end(name, module)

        registered_hooks = dict()
        for name, module in self.model.named_modules():
            if not isinstance(module, OPTDecoderLayer):
                continue

            hook = functools.partial(layer_start_hook, name)
            registered_hooks[name] = module.register_forward_pre_hook(hook)

        for batch in tqdm(self.dataset_loader):
            input_ids = batch["input_ids"].to(self.device)
            self.model(input_ids)

if __name__ == "__main__":
    pipeline = Pipeline("/root/code/ckpt/opt-350m/", "/root/code/ckpt/Open-Platypus/")
    pipeline()
