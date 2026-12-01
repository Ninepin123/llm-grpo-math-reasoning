"""Supervised fine-tuning baseline: TRL SFTTrainer + LoRA on GSM8K solutions.

The dataset is conversational prompt-completion (see :func:`grpo_math.data.sft_row`),
so TRL computes the loss on the assistant completion only
(``completion_only_loss=True``). Only the LoRA adapter is saved, together with
a log-history JSON, a loss-curve PNG and a training summary in ``reports/``.

CLI::

    python -m grpo_math.train_sft --config configs/local.yaml [--push-to-hub REPO_ID]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

from grpo_math import setup_logging
from grpo_math.config import PipelineConfig, config_paths
from grpo_math.data import build_sft_rows, load_rows

logger = logging.getLogger(__name__)


def checkpointing_kwargs(enabled: bool = True) -> dict:
    """Checkpointing trainer args, using the installed transformers' field name.

    transformers 5 renamed ``gradient_checkpointing`` to ``activation_checkpointing``
    (the old name still works but warns); support both.
    """
    import dataclasses

    from transformers import TrainingArguments

    if not enabled:
        return {}
    fields = {f.name for f in dataclasses.fields(TrainingArguments)}
    if "activation_checkpointing" in fields:
        return {
            "activation_checkpointing": True,
            "activation_checkpointing_kwargs": {"use_reentrant": False},
        }
    return {
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
    }


def build_sft_trainer_config(cfg: PipelineConfig, trainer_dir: Path):
    """Translate our YAML section into a TRL ``SFTConfig``."""
    from trl import SFTConfig

    dtype = _resolve_training_dtype(cfg)
    common = dict(
        output_dir=str(trainer_dir),
        seed=cfg.seed,
        logging_steps=cfg.sft.logging_steps,
        save_strategy="no",
        report_to=cfg.report_to,
        per_device_train_batch_size=cfg.sft.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.sft.gradient_accumulation_steps,
        learning_rate=cfg.sft.learning_rate,
        weight_decay=cfg.sft.weight_decay,
        warmup_steps=cfg.sft.warmup_steps,
        dataloader_num_workers=cfg.dataloader_num_workers,
        use_cpu=not _cuda_available(),
        bf16=dtype == "bf16",
        fp16=dtype == "fp16",
        # TRL specifics (field names verified against the installed trl 1.19).
        max_length=cfg.sft.max_length,
        packing=False,
        completion_only_loss=True,
        **checkpointing_kwargs(True),
    )
    if cfg.sft.max_steps is not None:
        common["max_steps"] = cfg.sft.max_steps
    else:
        common["num_train_epochs"] = cfg.sft.num_train_epochs
    return SFTConfig(**common)


def _cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


def _resolve_training_dtype(cfg: PipelineConfig) -> str:
    from grpo_math.modeling import resolve_dtype

    if cfg.model.dtype == "auto":
        return resolve_dtype()
    return cfg.model.dtype


def build_lora_config(cfg: PipelineConfig):
    """Build the peft ``LoraConfig`` shared by both training stages."""
    from peft import LoraConfig as PeftLoraConfig

    return PeftLoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
        bias=cfg.lora.bias,
        task_type="CAUSAL_LM",
    )


def run_sft(cfg: PipelineConfig, push_to_hub: str | None = None) -> Path:
    """Train the SFT baseline; returns the adapter directory."""
    import datasets
    import torch
    from transformers import set_seed
    from trl import SFTTrainer

    from grpo_math.modeling import load_base_model, load_tokenizer

    paths = config_paths(cfg)
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)

    rows = (
        load_rows(paths.sft_rows)
        if paths.sft_rows.exists()
        else build_sft_rows(cfg.sft.n_train, cfg.seed)
    )
    train_dataset = datasets.Dataset.from_list(rows)
    logger.info("SFT dataset: %d prompt-completion rows", len(train_dataset))

    dtype = _resolve_training_dtype(cfg)
    model = load_base_model(cfg.model)
    model.config.use_cache = False
    tokenizer = load_tokenizer(
        cfg.model.name, padding_side="right", trust_remote_code=cfg.model.trust_remote_code
    )

    trainer = SFTTrainer(
        model=model,
        args=build_sft_trainer_config(cfg, paths.sft_trainer_dir),
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=build_lora_config(cfg),
    )

    start = time.perf_counter()
    trainer.train()
    runtime_seconds = time.perf_counter() - start

    adapter_dir = paths.sft_adapter
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    logger.info("Saved SFT adapter to %s", adapter_dir)

    trainable, total = _parameter_counts(trainer)
    summary = {
        "stage": "sft",
        "model": cfg.model.name,
        "dtype": dtype,
        "n_train": len(train_dataset),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_percent": 100.0 * trainable / max(total, 1),
        "runtime_seconds": round(runtime_seconds, 1),
        "peak_gpu_memory_gb": _peak_gpu_memory_gb(),
        "hyperparameters": {
            "max_steps": cfg.sft.max_steps,
            "num_train_epochs": cfg.sft.num_train_epochs if cfg.sft.max_steps is None else None,
            "per_device_train_batch_size": cfg.sft.per_device_train_batch_size,
            "gradient_accumulation_steps": cfg.sft.gradient_accumulation_steps,
            "learning_rate": cfg.sft.learning_rate,
            "max_length": cfg.sft.max_length,
            "lora_r": cfg.lora.r,
            "lora_alpha": cfg.lora.alpha,
            "lora_dropout": cfg.lora.dropout,
            "lora_target_modules": cfg.lora.target_modules,
        },
    }
    _write_reports(cfg, trainer.state.log_history, summary)
    if push_to_hub:
        _push(trainer, push_to_hub)

    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return adapter_dir


def _parameter_counts(trainer) -> tuple[int, int]:
    """Trainable / total parameter counts of the (PEFT-wrapped) model."""
    model = trainer.model
    if hasattr(model, "get_nb_trainable_parameters"):
        trainable, total = model.get_nb_trainable_parameters()
        return int(trainable), int(total)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def _peak_gpu_memory_gb() -> float | None:
    import torch

    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 1e9, 3)


def _write_reports(cfg: PipelineConfig, log_history: list[dict], summary: dict) -> None:
    """Save log history JSON, loss curve PNG and summary JSON to reports/."""
    from grpo_math import plotting as plotting

    paths = config_paths(cfg)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    history_path = paths.reports_dir / "sft_log_history.json"
    with open(history_path, "w", encoding="utf-8") as fh:
        json.dump(log_history, fh, indent=2)

    curve_path = paths.reports_dir / "sft_loss_curve.png"
    steps = [entry["step"] for entry in log_history if "loss" in entry]
    losses = [entry["loss"] for entry in log_history if "loss" in entry]
    if steps:
        ax = plotting.new_axes()
        ax.plot(steps, losses, color=plotting.SERIES_COLORS[0])
        plotting.save_axes(ax, curve_path, "SFT training loss", "Optimizer step", "Loss")
    else:
        logger.warning("No loss entries logged; skipping %s", curve_path)

    summary_path = paths.reports_dir / "sft_train_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info(
        "Wrote SFT reports: %s, %s, %s", history_path.name, curve_path.name, summary_path.name
    )


def _push(trainer, repo_id: str) -> None:
    """Optionally push the trained adapter to the Hugging Face Hub."""
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN is not set; export it before using --push-to-hub")
    trainer.push_to_hub(repo_id=repo_id)
    logger.info("Pushed SFT adapter to the Hub as %s", repo_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, help="Path to a YAML config, e.g. configs/local.yaml"
    )
    parser.add_argument(
        "--push-to-hub",
        metavar="REPO_ID",
        default=None,
        help="Optionally push the trained adapter to this HF Hub repo (reads HF_TOKEN)",
    )
    args = parser.parse_args()
    setup_logging()

    from grpo_math.config import load_config

    cfg = load_config(args.config)
    run_sft(cfg, push_to_hub=args.push_to_hub)


if __name__ == "__main__":
    main()
