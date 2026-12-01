"""GRPO training with verifiable rewards (TRL GRPOTrainer + LoRA).

Group Relative Policy Optimization samples ``num_generations`` completions per
prompt, scores each with rule-based rewards (answer correctness, format,
numeric parseability) and optimizes the group-relative advantage — the recipe
popularized by DeepSeek-R1. Because the rewards are computed from rules instead
of a learned reward model, this is RL with *verifiable rewards*.

``grpo.init_from`` selects the starting policy:

* ``base`` — the raw base model from ``model.name``;
* ``sft`` — the SFT adapter is first merged into the base weights
  (:func:`grpo_math.modeling.merge_adapter`) and a fresh LoRA adapter is
  attached (TRL refuses a ``PeftModel`` together with a ``peft_config``).

Optional TRL fields (``max_prompt_length``, ``generation_batch_size``,
``loss_type``) are only forwarded when the installed TRL supports them; the
supported set is discovered from the installed ``GRPOConfig`` dataclass fields
and logged. Key names in ``log_history`` (``rewards/<fn>/mean``,
``completions/mean_length``, ``kl``, ...) were likewise read from the installed
``grpo_trainer.py``.

CLI::

    python -m grpo_math.train_grpo --config configs/local.yaml [--push-to-hub REPO_ID]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import time
from pathlib import Path

from grpo_math import setup_logging
from grpo_math.config import PipelineConfig, config_paths
from grpo_math.data import build_grpo_rows, load_rows
from grpo_math.rewards import REWARD_FUNCS

logger = logging.getLogger(__name__)

#: Extra plot keys that are not reward curves but worth charting.
_AUX_PLOT_KEYS = ("completions/mean_length", "kl", "entropy")


def supported_grpo_fields() -> set[str]:
    """Field names of the installed TRL ``GRPOConfig`` (incl. inherited ones)."""
    from trl import GRPOConfig

    return {f.name for f in dataclasses.fields(GRPOConfig)}


def build_grpo_trainer_config(cfg: PipelineConfig, trainer_dir: Path):
    """Translate our YAML section into a TRL ``GRPOConfig``.

    Fields unknown to the installed TRL (checked against the dataclass fields)
    are dropped with a log line instead of crashing.
    """
    from trl import GRPOConfig

    dtype = _resolve_training_dtype(cfg)
    from grpo_math.train_sft import checkpointing_kwargs

    desired: dict = dict(
        output_dir=str(trainer_dir),
        seed=cfg.seed,
        logging_steps=cfg.grpo.logging_steps,
        save_strategy="no",
        report_to=cfg.report_to,
        max_steps=cfg.grpo.max_steps,
        per_device_train_batch_size=cfg.grpo.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.grpo.gradient_accumulation_steps,
        learning_rate=cfg.grpo.learning_rate,
        dataloader_num_workers=cfg.dataloader_num_workers,
        use_cpu=not _cuda_available(),
        bf16=dtype == "bf16",
        fp16=dtype == "fp16",
        num_generations=cfg.grpo.num_generations,
        max_completion_length=cfg.grpo.max_completion_length,
        beta=cfg.grpo.beta,
        temperature=cfg.grpo.temperature,
        reward_weights=list(cfg.grpo.reward_weights),
        use_vllm=cfg.grpo.use_vllm,
        # Optional / version-dependent fields.
        max_prompt_length=cfg.grpo.max_prompt_length,
        generation_batch_size=cfg.grpo.generation_batch_size,
        loss_type=cfg.grpo.loss_type,
        **checkpointing_kwargs(cfg.grpo.gradient_checkpointing),
    )
    supported = supported_grpo_fields()
    kwargs: dict = {}
    for key, value in desired.items():
        if value is None:
            continue
        if key not in supported:
            logger.warning(
                "Installed TRL does not support GRPOConfig.%s; dropping it (value %r)", key, value
            )
            continue
        kwargs[key] = value
    return GRPOConfig(**kwargs)


def _cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


def _resolve_training_dtype(cfg: PipelineConfig) -> str:
    from grpo_math.modeling import resolve_dtype

    if cfg.model.dtype == "auto":
        return resolve_dtype()
    return cfg.model.dtype


def resolve_base_for_grpo(cfg: PipelineConfig, paths) -> tuple[str, str]:
    """Return ``(model_source, description)`` for the GRPO starting policy.

    For ``init_from='sft'`` the SFT adapter is merged into the base weights
    (cached under ``outputs/<run>/sft_merged``) so GRPO can attach a fresh
    LoRA adapter on top.
    """
    if cfg.grpo.init_from == "base":
        return cfg.model.name, "base model"
    from grpo_math.modeling import merge_adapter

    if not paths.sft_adapter.exists():
        raise FileNotFoundError(
            f"grpo.init_from='sft' requires the SFT adapter at {paths.sft_adapter}; "
            "run the sft step first (python -m grpo_math.pipeline --steps sft)"
        )
    merged_dir = merge_adapter(cfg.model, paths.sft_adapter, paths.sft_merged)
    return str(merged_dir), "merged SFT model"


def run_grpo(cfg: PipelineConfig, push_to_hub: str | None = None) -> Path:
    """Train with GRPO; returns the adapter directory."""
    import datasets
    import torch
    from transformers import set_seed
    from trl import GRPOTrainer

    from grpo_math.modeling import load_base_model, load_tokenizer
    from grpo_math.train_sft import build_lora_config

    paths = config_paths(cfg)
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)

    rows = (
        load_rows(paths.grpo_rows)
        if paths.grpo_rows.exists()
        else build_grpo_rows(cfg.grpo.n_train, cfg.seed)
    )
    train_dataset = datasets.Dataset.from_list(rows)
    logger.info(
        "GRPO dataset: %d prompts x %d generations", len(train_dataset), cfg.grpo.num_generations
    )

    model_source, source_desc = resolve_base_for_grpo(cfg, paths)
    logger.info("GRPO policy starts from the %s (%s)", source_desc, model_source)

    dtype = _resolve_training_dtype(cfg)
    model_cfg = dataclasses.replace(cfg.model, name=model_source)
    model = load_base_model(model_cfg)
    model.config.use_cache = False
    tokenizer = load_tokenizer(
        cfg.model.name, padding_side="left", trust_remote_code=cfg.model.trust_remote_code
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=list(REWARD_FUNCS),
        args=build_grpo_trainer_config(cfg, paths.grpo_trainer_dir),
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=build_lora_config(cfg),
    )

    start = time.perf_counter()
    trainer.train()
    runtime_seconds = time.perf_counter() - start

    adapter_dir = paths.grpo_adapter
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    logger.info("Saved GRPO adapter to %s", adapter_dir)

    trainable, total = _parameter_counts(trainer)
    summary = {
        "stage": "grpo",
        "model": cfg.model.name,
        "init_from": cfg.grpo.init_from,
        "dtype": dtype,
        "n_train": len(train_dataset),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_percent": 100.0 * trainable / max(total, 1),
        "runtime_seconds": round(runtime_seconds, 1),
        "peak_gpu_memory_gb": _peak_gpu_memory_gb(),
        "hyperparameters": {
            "max_steps": cfg.grpo.max_steps,
            "num_generations": cfg.grpo.num_generations,
            "per_device_train_batch_size": cfg.grpo.per_device_train_batch_size,
            "gradient_accumulation_steps": cfg.grpo.gradient_accumulation_steps,
            "generation_batch_size": cfg.grpo.generation_batch_size,
            "max_completion_length": cfg.grpo.max_completion_length,
            "learning_rate": cfg.grpo.learning_rate,
            "beta": cfg.grpo.beta,
            "temperature": cfg.grpo.temperature,
            "reward_weights": cfg.grpo.reward_weights,
            "loss_type": cfg.grpo.loss_type,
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
    """Save log-history JSON, reward-curves PNG and summary JSON to reports/."""
    from grpo_math import plotting as plotting

    paths = config_paths(cfg)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    history_path = paths.reports_dir / "grpo_log_history.json"
    with open(history_path, "w", encoding="utf-8") as fh:
        json.dump(log_history, fh, indent=2)

    _plot_grpo_curves(log_history, paths.reports_dir / "grpo_curves.png")

    summary_path = paths.reports_dir / "grpo_train_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info(
        "Wrote GRPO reports: %s, %s, %s", history_path.name, "grpo_curves.png", summary_path.name
    )


def _plot_grpo_curves(log_history: list[dict], path: Path) -> None:
    """One subplot per logged reward key (plus completion length / KL / entropy).

    Logged key names (e.g. ``rewards/correctness_reward/mean``,
    ``completions/mean_length``, ``kl``) come straight from TRL's log history.
    """
    from grpo_math import plotting as plotting

    reward_keys: list[str] = []
    aux_keys: list[str] = []
    for entry in log_history:
        for key in entry:
            if not isinstance(entry[key], int | float):
                continue
            if "reward" in key and key not in reward_keys:
                reward_keys.append(key)
            elif key in _AUX_PLOT_KEYS and key not in aux_keys:
                aux_keys.append(key)
    # Drop the /std twins to keep the grid readable; means carry the signal.
    reward_keys = [k for k in reward_keys if not k.endswith("/std")]
    plot_keys = reward_keys + aux_keys
    if not plot_keys:
        logger.warning("No reward/metric entries found in log history; skipping %s", path)
        return

    plotting.apply_style()
    ncols = 2
    nrows = (len(plot_keys) + ncols - 1) // ncols
    fig, axes_rows = plotting.plt.subplots(nrows, ncols, figsize=(8.0, 2.8 * nrows), squeeze=False)
    for slot, key in enumerate(plot_keys):
        ax = axes_rows[slot // ncols][slot % ncols]
        steps = [e["step"] for e in log_history if isinstance(e.get(key), int | float)]
        values = [e[key] for e in log_history if isinstance(e.get(key), int | float)]
        color = plotting.SERIES_COLORS[slot % len(plotting.SERIES_COLORS)]
        ax.plot(steps, values, color=color)
        ax.set_title(key.removeprefix("rewards/"), fontsize=10)
        ax.set_xlabel("step", fontsize=9)
        ax.tick_params(labelsize=9)
    # Hide any unused subplot slots.
    for slot in range(len(plot_keys), nrows * ncols):
        axes_rows[slot // ncols][slot % ncols].set_visible(False)
    fig.suptitle("GRPO training curves")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plotting.plt.close(fig)


def _push(trainer, repo_id: str) -> None:
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("HF_TOKEN is not set; export it before using --push-to-hub")
    trainer.push_to_hub(repo_id=repo_id)
    logger.info("Pushed GRPO adapter to the Hub as %s", repo_id)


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
    run_grpo(cfg, push_to_hub=args.push_to_hub)


if __name__ == "__main__":
    main()
