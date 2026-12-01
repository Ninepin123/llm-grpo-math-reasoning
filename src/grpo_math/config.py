"""Typed YAML configuration for every step of the pipeline.

A config file has five sections (``model``, ``sft``, ``grpo``, ``eval``,
``lora``) plus a few top-level keys (``run_name``, ``seed``, ...). Each section
is validated against a frozen dataclass; unknown keys raise a
:class:`ValueError` so typos never silently change an experiment.

This module deliberately imports nothing heavier than PyYAML: unit tests import
it offline on CPU, and the training modules translate these settings into TRL
trainer arguments (see :mod:`grpo_math.train_sft` / :mod:`grpo_math.train_grpo`).
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

DEFAULT_SEED = 42

#: Variants compared in the final report, in presentation order.
VARIANTS = ("base", "sft", "grpo")


@dataclass
class ModelConfig:
    """Which base model to load and how to load it."""

    name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    #: ``auto`` picks bf16 on GPUs that support it, fp16 on other CUDA GPUs and
    #: float32 on CPU (T4 has no bf16).
    dtype: str = "auto"
    load_in_4bit: bool = False
    trust_remote_code: bool = False
    attn_implementation: str | None = None


@dataclass
class LoraConfig:
    """LoRA settings shared by the SFT and GRPO stages."""

    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: str = "all-linear"
    bias: str = "none"


@dataclass
class SftConfig:
    """Supervised fine-tuning on GSM8K worked solutions."""

    n_train: int = 2000
    #: If set, overrides ``num_train_epochs`` (used by the smoke config).
    max_steps: int | None = None
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    warmup_steps: int = 0
    max_length: int = 768
    logging_steps: int = 10


@dataclass
class GrpoConfig:
    """GRPO training with verifiable rewards.

    The batch-size fields must satisfy TRL's divisibility rule: the generation
    batch (``per_device_train_batch_size * gradient_accumulation_steps`` when
    ``generation_batch_size`` is unset, else ``generation_batch_size`` itself)
    must be divisible by ``num_generations``. :func:`validate` enforces it with
    a clear error, mirroring ``GRPOConfig.__post_init__`` of the installed TRL.
    """

    #: ``base`` starts GRPO from the raw base model; ``sft`` merges the SFT
    #: adapter into the base weights first, then attaches a fresh LoRA adapter.
    init_from: str = "base"
    n_train: int = 2000
    num_generations: int = 4
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    #: Optional; only forwarded to TRL when the installed version supports it.
    generation_batch_size: int | None = None
    #: Optional prompt truncation; only forwarded to TRL when supported
    #: (removed in newer TRL releases, which do not truncate prompts).
    max_prompt_length: int | None = None
    max_completion_length: int = 320
    learning_rate: float = 2e-5
    beta: float = 0.04
    temperature: float = 0.9
    max_steps: int = 250
    logging_steps: int = 5
    #: Weights for [correctness_reward, format_reward, numeric_answer_reward].
    reward_weights: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    use_vllm: bool = False
    gradient_checkpointing: bool = True
    #: TRL loss formulation (``dapo``, ``grpo``, ``bnpo``, ...); only forwarded
    #: when the installed TRL supports the field.
    loss_type: str | None = "dapo"


@dataclass
class EvalConfig:
    """Batched greedy evaluation on the GSM8K test split."""

    #: Number of test questions; the FIRST ``n_test`` rows are used (no shuffle).
    n_test: int = 500
    max_new_tokens: int = 512
    batch_size: int = 32


@dataclass
class PipelineConfig:
    """Top-level config: run identity plus one dataclass per section."""

    run_name: str = "run"
    seed: int = DEFAULT_SEED
    output_dir: str = "outputs"
    reports_dir: str = "reports"
    #: ``none`` by default; ``tensorboard`` or ``wandb`` also allowed. Never
    #: requires a login or token.
    report_to: str = "none"
    #: Windows default; DataLoader workers are safe to raise on demand.
    dataloader_num_workers: int = 0

    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    sft: SftConfig = field(default_factory=SftConfig)
    grpo: GrpoConfig = field(default_factory=GrpoConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self) -> None:
        validate(self)

    # -- construction -----------------------------------------------------

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PipelineConfig:
        """Build a config from a parsed mapping, rejecting unknown keys."""
        section_types = {
            "model": ModelConfig,
            "lora": LoraConfig,
            "sft": SftConfig,
            "grpo": GrpoConfig,
            "eval": EvalConfig,
        }
        top_fields = {f.name for f in dataclasses.fields(cls)} - set(section_types)
        unknown = sorted(set(raw) - top_fields - set(section_types))
        if unknown:
            raise ValueError(
                f"Unknown top-level config key(s) {unknown}; allowed keys are "
                f"{sorted(top_fields | set(section_types))}"
            )
        kwargs: dict[str, Any] = {k: v for k, v in raw.items() if k in top_fields}
        for name, section_cls in section_types.items():
            section = raw.get(name, {})
            if not isinstance(section, dict):
                raise ValueError(
                    f"Config section '{name}' must be a mapping, got {type(section).__name__}"
                )
            kwargs[name] = _build_section(section_cls, section, name)
        return cls(**kwargs)


@dataclass
class RunPaths:
    """Canonical locations for one run's artifacts (derived from the config)."""

    run_name: str
    output_dir: Path
    reports_dir: Path

    @property
    def sft_adapter(self) -> Path:
        return self.output_dir / "sft_adapter"

    @property
    def sft_merged(self) -> Path:
        return self.output_dir / "sft_merged"

    @property
    def grpo_adapter(self) -> Path:
        return self.output_dir / "grpo_adapter"

    @property
    def sft_rows(self) -> Path:
        return self.output_dir / "sft_rows.jsonl"

    @property
    def grpo_rows(self) -> Path:
        return self.output_dir / "grpo_rows.jsonl"

    @property
    def eval_rows(self) -> Path:
        return self.output_dir / "eval_rows.jsonl"

    @property
    def sft_trainer_dir(self) -> Path:
        return self.output_dir / "sft_trainer"

    @property
    def grpo_trainer_dir(self) -> Path:
        return self.output_dir / "grpo_trainer"

    def full_predictions(self, variant: str) -> Path:
        return self.output_dir / f"predictions_{variant}_full.jsonl"

    def metrics(self, variant: str) -> Path:
        return self.reports_dir / f"metrics_{variant}.json"

    def predictions_sample(self, variant: str) -> Path:
        return self.reports_dir / f"predictions_{variant}.jsonl"


def _build_section(cls: type, section: dict[str, Any], name: str) -> Any:
    """Instantiate a section dataclass, rejecting unknown keys."""
    valid = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(section) - valid)
    if unknown:
        raise ValueError(
            f"Unknown key(s) {unknown} in config section '{name}'; allowed keys are {sorted(valid)}"
        )
    return cls(**section)


def validate(cfg: PipelineConfig) -> None:
    """Cross-field validation with actionable error messages.

    In particular this reproduces TRL's GRPO batch-size divisibility rule
    ahead of training: the generation batch must contain whole groups of
    ``num_generations`` completions, i.e. ``generation_batch_size`` (defaulting
    to ``per_device_train_batch_size * gradient_accumulation_steps``) must be
    divisible by ``num_generations``. Single-process training is assumed
    (``world_size == 1``), which matches every supported environment here.
    """
    if cfg.grpo.init_from not in ("base", "sft"):
        raise ValueError(f"grpo.init_from must be 'base' or 'sft', got {cfg.grpo.init_from!r}")
    if cfg.grpo.num_generations < 2:
        raise ValueError(
            f"grpo.num_generations must be >= 2 (GRPO needs a group to compute advantages), "
            f"got {cfg.grpo.num_generations}"
        )
    if len(cfg.grpo.reward_weights) != 3:
        raise ValueError(
            "grpo.reward_weights must have exactly 3 entries "
            "(correctness, format, numeric), got "
            f"{len(cfg.grpo.reward_weights)}"
        )
    if cfg.model.dtype not in ("auto", "bf16", "fp16", "float32"):
        raise ValueError(f"model.dtype must be auto|bf16|fp16|float32, got {cfg.model.dtype!r}")

    grpo = cfg.grpo
    global_batch = grpo.per_device_train_batch_size  # world_size == 1
    if grpo.generation_batch_size is None:
        generation_batch = global_batch * grpo.gradient_accumulation_steps
    else:
        generation_batch = grpo.generation_batch_size
        if generation_batch % global_batch != 0:
            raise ValueError(
                f"grpo.generation_batch_size ({generation_batch}) must be divisible by the "
                f"global training batch size (per_device_train_batch_size="
                f"{grpo.per_device_train_batch_size} x world_size=1)"
            )
    if generation_batch % grpo.num_generations != 0:
        detail = (
            f" = per_device_train_batch_size {grpo.per_device_train_batch_size} x "
            f"gradient_accumulation_steps {grpo.gradient_accumulation_steps})"
            if grpo.generation_batch_size is None
            else ")"
        )
        raise ValueError(
            "GRPO batch sizes violate TRL's divisibility rule: the generation batch "
            f"({generation_batch} completions{detail} must be divisible by "
            f"num_generations ({grpo.num_generations}). Adjust per_device_train_batch_size / "
            "gradient_accumulation_steps / generation_batch_size."
        )
    if grpo.n_train * grpo.num_generations < generation_batch:
        logger.warning(
            "grpo.n_train (%d) x num_generations (%d) is smaller than the generation batch (%d); "
            "GRPO will cycle through the dataset.",
            grpo.n_train,
            grpo.num_generations,
            generation_batch,
        )


def load_config(path: str | Path) -> PipelineConfig:
    """Load and validate a YAML config file."""
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping at the top level")
    cfg = PipelineConfig.from_dict(raw)
    logger.info("Loaded config %s (run_name=%s)", path, cfg.run_name)
    return cfg


def config_paths(cfg: PipelineConfig, base_dir: str | Path | None = None) -> RunPaths:
    """Resolve a config's artifact locations.

    ``base_dir`` anchors relative ``output_dir``/``reports_dir``; it defaults to
    the current working directory.
    """
    root = Path(base_dir) if base_dir is not None else Path.cwd()
    output_dir = Path(cfg.output_dir)
    reports_dir = Path(cfg.reports_dir)
    output_dir = output_dir if output_dir.is_absolute() else root / output_dir
    reports_dir = reports_dir if reports_dir.is_absolute() else root / reports_dir
    return RunPaths(
        run_name=cfg.run_name,
        output_dir=output_dir / cfg.run_name,
        reports_dir=reports_dir / cfg.run_name,
    )
