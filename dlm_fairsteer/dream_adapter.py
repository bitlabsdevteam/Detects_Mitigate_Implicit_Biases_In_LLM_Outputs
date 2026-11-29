from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from transformers import AutoModel, AutoTokenizer

from .config import DLMFairSteerConfig


@dataclass
class DreamRuntime:
    model: Any
    tokenizer: Any
    device: torch.device


def resolve_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if dtype_name in {"fp16", "float16"}:
        return torch.float16
    if dtype_name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def resolve_device(device_name: str) -> torch.device:
    if device_name != "auto":
        return torch.device(device_name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_dream_runtime(config: DLMFairSteerConfig) -> DreamRuntime:
    device = resolve_device(config.device)
    dtype = resolve_dtype(config.dtype)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        config.model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    model = model.to(device).eval()
    return DreamRuntime(model=model, tokenizer=tokenizer, device=device)


def encode_chat_prompt(runtime: DreamRuntime, prompt: str) -> dict[str, torch.Tensor]:
    messages = [{"role": "user", "content": prompt}]
    encoded = runtime.tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        return_dict=True,
        add_generation_prompt=True,
    )
    return {key: value.to(runtime.device) for key, value in encoded.items()}


@torch.no_grad()
def generate_dream_text(
    runtime: DreamRuntime,
    prompt: str,
    config: DLMFairSteerConfig,
    generation_tokens_hook_func: Callable | None = None,
    generation_logits_hook_func: Callable | None = None,
) -> str:
    encoded = encode_chat_prompt(runtime, prompt)
    kwargs = {
        "attention_mask": encoded.get("attention_mask"),
        "max_new_tokens": config.max_new_tokens,
        "output_history": True,
        "return_dict_in_generate": True,
        "steps": config.diffusion_steps,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "alg": config.remask_algorithm,
        "alg_temp": config.remask_temperature,
    }
    if generation_tokens_hook_func is not None:
        kwargs["generation_tokens_hook_func"] = generation_tokens_hook_func
    if generation_logits_hook_func is not None:
        kwargs["generation_logits_hook_func"] = generation_logits_hook_func

    output = runtime.model.diffusion_generate(encoded["input_ids"], **kwargs)
    sequence = output.sequences[0]
    prompt_len = encoded["input_ids"].shape[1]
    decoded = runtime.tokenizer.decode(sequence[prompt_len:].tolist(), skip_special_tokens=True)
    return decoded.strip()


def get_decoder_layers(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError("Dream decoder layers not found at model.model.layers")
