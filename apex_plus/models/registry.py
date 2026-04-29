import json
from pathlib import Path
from typing import Optional

from transformers import AutoConfig, PretrainedConfig

from apex_plus.ir.transformer import Transformer
from apex_plus.models.bloom import Bloom
from apex_plus.models.gpt_bigcode import GPTBigCode
from apex_plus.models.gpt_neox import GPTNeoX
from apex_plus.models.gpt2 import GPT2
from apex_plus.models.gptj import GPTJ
from apex_plus.models.llama import LLaMA
from apex_plus.models.moe import OPTMoE
from apex_plus.models.opt import OPT
from apex_plus.models.whisper import Whisper
from apex_plus.models.CLIP_vision import CLIPVision
from apex_plus.models.mistral import Mistral
from apex_plus.models.mixtral import Mixtral
from apex_plus.models.qwen3_moe import Qwen3Moe
from apex_plus.models.t5 import T5
from apex_plus.models.llama3 import LLaMA3

_MODEL_REGISTRY = {
    "BloomForCausalLM": Bloom,
    "GPT2LMHeadModel": GPT2,
    "GPTBigCodeForCausalLM": GPTBigCode,
    "GPTJForCausalLM": GPTJ,
    "GPTNeoXForCausalLM": GPTNeoX,
    "LlamaForCausalLM": LLaMA,
    "OPTForCausalLM": OPT,
    "WhisperForConditionalGeneration": Whisper,
    "CLIPModel": CLIPVision,
    "MistralForCausalLM": Mistral,
    "MixtralForCausalLM": Mixtral,
    "Qwen3MoeForCausalLM": Qwen3Moe,
    "T5ForConditionalGeneration": T5,
    "Llama3ForCausalLM": LLaMA3,
}


def get_model_registry():
    return _MODEL_REGISTRY


def get_model_ir(
    model_name: str,
    num_experts: Optional[int],
    topk: int,
    capacity_factor: float,
) -> Transformer:
    try:
        config = AutoConfig.from_pretrained(model_name)
    except Exception:
        model_path = Path(model_name)
        if not model_path.is_file():
            raise
        with model_path.open() as f:
            config_dict = json.load(f)
        config = PretrainedConfig.from_dict(config_dict)

    if len(config.architectures) > 1:
        raise ValueError("Only single architecture models are supported")

    arch = config.architectures[0]
    if arch not in _MODEL_REGISTRY:
        raise ValueError(f"Model architecture {arch} not supported")

    if arch == "MixtralForCausalLM" and num_experts is None:
        num_experts = getattr(config, "num_local_experts")
    elif arch == "Qwen3MoeForCausalLM" and num_experts is None:
        num_experts = getattr(config, "num_experts")

    if num_experts is None or num_experts == 1:
        # Non-MoE models.
        model = _MODEL_REGISTRY[arch].from_hf(config)
    else:
        # assert num_experts > 1
        # MoE models.
        model = _MODEL_REGISTRY[arch].from_hf(
            config, num_experts=1, topk=1, capacity_factor=1
        )

    return model.to_ir(), model
