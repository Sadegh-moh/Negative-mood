from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .runtime import ModelRuntime


def _torch_dtype(name: str) -> Any:
    import torch

    aliases = {
        "auto": "auto",
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    try:
        return aliases[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype {name!r}; choose {sorted(aliases)}") from exc


def _input_device(model: Any) -> Any:
    try:
        embedding = model.get_input_embeddings()
        return next(embedding.parameters()).device
    except (AttributeError, StopIteration):
        return next(model.parameters()).device


def _login_to_huggingface(options: dict[str, Any]) -> None:
    """Authenticate without placing a Hugging Face token in source or YAML."""

    if not bool(options.get("huggingface_login", False)):
        return
    token_env = str(options.get("huggingface_token_env", "HF_TOKEN")).strip()
    token = os.getenv(token_env)
    if not token:
        raise RuntimeError(
            f"Hugging Face login is enabled, but {token_env} is not set. "
            f"Export the token in {token_env} before starting the experiment."
        )
    from huggingface_hub import login

    login(token=token, add_to_git_credential=bool(options.get("huggingface_add_to_git_credential", False)))


def load_runtime(model_path: str | Path, options: dict[str, Any]) -> ModelRuntime:
    """Load Qwen2-VL once with a FIXED image resolution.

    ``min_pixels == max_pixels == image_side**2`` makes every stimulus produce
    the same number of image tokens ((side/14)^2 / 4; 448 -> 256), so pooled
    image-token activations are comparable across stimuli.
    """

    from transformers import AutoConfig, AutoProcessor

    options = dict(options)
    _login_to_huggingface(options)
    resolved = str(Path(model_path).expanduser())
    trust = bool(options.get("trust_remote_code", False))
    local = bool(options.get("local_files_only", True))
    family = str(options.pop("family", "auto")).lower()
    if family == "auto":
        family = str(AutoConfig.from_pretrained(resolved, trust_remote_code=trust, local_files_only=local).model_type)
    if family in {"qwen2_5_vl", "qwen2.5-vl", "qwen25vl"}:
        from transformers import Qwen2_5_VLForConditionalGeneration as ModelClass
    elif family in {"qwen2_vl", "qwen2-vl", "qwen2vl"}:
        from transformers import Qwen2VLForConditionalGeneration as ModelClass
    else:
        from transformers import AutoModelForImageTextToText as ModelClass
    side = int(options.get("image_side", 448))
    pixels = side * side
    processor = AutoProcessor.from_pretrained(
        resolved, trust_remote_code=trust, local_files_only=local, min_pixels=pixels, max_pixels=pixels
    )
    kwargs: dict[str, Any] = {
        "device_map": options.get("device_map", "auto"),
        "trust_remote_code": trust,
        "low_cpu_mem_usage": bool(options.get("low_cpu_mem_usage", True)),
        "local_files_only": local,
    }
    if options.get("attn_implementation"):
        kwargs["attn_implementation"] = options["attn_implementation"]
    if options.get("max_memory"):
        kwargs["max_memory"] = options["max_memory"]
    if options.get("offload_folder"):
        kwargs["offload_folder"] = options["offload_folder"]
    dtype = _torch_dtype(str(options.get("dtype", "bfloat16")))
    try:  # transformers >= 5 uses `dtype`
        model = ModelClass.from_pretrained(resolved, dtype=dtype, **kwargs)
    except TypeError:  # older versions use `torch_dtype`
        model = ModelClass.from_pretrained(resolved, torch_dtype=dtype, **kwargs)
    model.eval()
    return ModelRuntime(
        model=model,
        processor=processor,
        model_path=resolved,
        input_device=_input_device(model),
        prompt_format=str(options.get("prompt_format", "chat")),
        image_side=side,
    )
