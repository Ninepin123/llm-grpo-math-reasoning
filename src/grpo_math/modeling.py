"""Model and tokenizer loading shared by training, evaluation and the app.

Dtype is chosen for the target hardware: bf16 where CUDA supports it (our
Ampere laptop GPU), fp16 on older/other CUDA GPUs (Kaggle T4), float32 on CPU.

This module is only imported by the heavy training/eval entry points, so it may
import torch/transformers/peft at module level.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo_math.config import ModelConfig

logger = logging.getLogger(__name__)

_DTYPE_NAMES = {"bf16", "fp16", "float32"}


def resolve_dtype(device: torch.device | str | None = None) -> str:
    """Pick the best dtype name for ``device``: bf16 > fp16 > float32."""
    device = torch.device(device) if device is not None else _default_device()
    if device.type == "cuda":
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return "float32"


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def torch_dtype(name: str = "auto") -> torch.dtype:
    """Map a config dtype name ("auto"|"bf16"|"fp16"|"float32") to a torch dtype."""
    if name == "auto":
        name = resolve_dtype()
    mapping = {"bf16": torch.bfloat16, "fp16": torch.float16, "float32": torch.float32}
    if name not in mapping:
        raise ValueError(
            f"Unknown dtype {name!r}; expected one of auto|{'|'.join(sorted(_DTYPE_NAMES))}"
        )
    return mapping[name]


def load_tokenizer(
    model_name: str,
    padding_side: str | None = "left",
    trust_remote_code: bool = False,
):
    """Load a tokenizer, guaranteeing a pad token and the requested padding side."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Tokenizer had no pad token; set pad_token = eos_token")
    if padding_side is not None:
        tokenizer.padding_side = padding_side
    return tokenizer


def load_base_model(model_cfg: ModelConfig, device_map: str | None = None):
    """Load the base model in full precision (or 4-bit when configured)."""
    dtype = torch_dtype(model_cfg.dtype)
    kwargs: dict = {"trust_remote_code": model_cfg.trust_remote_code}
    if device_map is not None:
        kwargs["device_map"] = device_map
    if model_cfg.attn_implementation:
        kwargs["attn_implementation"] = model_cfg.attn_implementation
    if model_cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
        )
        logger.info("Loading %s in 4-bit NF4 (compute dtype %s)", model_cfg.name, dtype)
    else:
        kwargs["dtype"] = dtype
        logger.info("Loading %s in %s", model_cfg.name, dtype)
    return AutoModelForCausalLM.from_pretrained(model_cfg.name, **kwargs)


def load_model_with_adapter(
    model_cfg: ModelConfig,
    adapter_path: str | Path,
    padding_side: str | None = "left",
):
    """Load the base model with a trained LoRA adapter attached (for inference).

    Returns ``(PeftModel, tokenizer)``.
    """
    model = load_base_model(model_cfg)
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    tokenizer = load_tokenizer(
        model_cfg.name, padding_side=padding_side, trust_remote_code=model_cfg.trust_remote_code
    )
    logger.info("Loaded adapter %s on top of %s", adapter_path, model_cfg.name)
    return model, tokenizer


def merge_adapter(
    model_cfg: ModelConfig,
    adapter_path: str | Path,
    output_dir: str | Path,
) -> Path:
    """Merge a LoRA adapter into the base weights and save a standalone model.

    GRPO starting from the SFT model needs plain merged weights: TRL refuses a
    ``PeftModel`` together with a fresh ``peft_config``. The tokenizer is saved
    alongside so the merged directory is self-contained. Not supported for
    4-bit bases (bitsandbytes cannot de-quantize+merge).
    """
    if model_cfg.load_in_4bit:
        raise ValueError(
            "Merging a LoRA adapter into a 4-bit base is not supported; disable model.load_in_4bit"
        )
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        logger.info("Merged model already exists at %s; reusing it", output_dir)
        return output_dir
    model = load_base_model(model_cfg)
    model = PeftModel.from_pretrained(model, str(adapter_path))
    model = model.merge_and_unload()
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer = load_tokenizer(
        model_cfg.name, padding_side=None, trust_remote_code=model_cfg.trust_remote_code
    )
    tokenizer.save_pretrained(output_dir)
    logger.info("Merged SFT adapter %s into %s", adapter_path, output_dir)
    return output_dir
