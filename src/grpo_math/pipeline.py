"""End-to-end orchestrator: data -> eval base -> sft -> eval sft -> grpo -> eval grpo -> report.

Steps whose outputs already exist are skipped unless ``--force`` is given, so
the pipeline is resumable and cheap to re-run. ``--steps`` runs a subset.

CLI::

    python -m grpo_math.pipeline --config configs/smoke.yaml [--steps data,eval_base] [--force]
"""

from __future__ import annotations

import argparse
import logging

from grpo_math import setup_logging
from grpo_math.config import PipelineConfig, config_paths

logger = logging.getLogger(__name__)

STEPS = ("data", "eval_base", "sft", "eval_sft", "grpo", "eval_grpo", "report")


def step_data(cfg: PipelineConfig, force: bool = False) -> None:
    """Download GSM8K once and materialize the SFT/GRPO/eval row files."""
    from grpo_math.data import build_eval_rows, build_grpo_rows, build_sft_rows, save_rows

    paths = config_paths(cfg)
    if (
        paths.sft_rows.exists()
        and paths.grpo_rows.exists()
        and paths.eval_rows.exists()
        and not force
    ):
        logger.info("[data] row files already exist in %s; skipping", paths.output_dir)
        return
    save_rows(build_sft_rows(cfg.sft.n_train, cfg.seed), paths.sft_rows)
    save_rows(build_grpo_rows(cfg.grpo.n_train, cfg.seed), paths.grpo_rows)
    save_rows(build_eval_rows(cfg.eval.n_test), paths.eval_rows)
    logger.info("[data] outputs written under %s", paths.output_dir)


def _run_eval_step(
    cfg: PipelineConfig, variant: str, force: bool = False, limit: int | None = None
) -> None:
    """Evaluate one variant unless its metrics file already exists."""
    from grpo_math.evaluate import run_eval

    paths = config_paths(cfg)
    if paths.metrics(variant).exists() and not force:
        logger.info(
            "[eval_%s] metrics already exist (%s); skipping", variant, paths.metrics(variant)
        )
        return
    run_eval(cfg, variant, limit=limit)


def step_sft(cfg: PipelineConfig, force: bool = False, push_to_hub: str | None = None) -> None:
    """Train the SFT baseline unless its adapter already exists."""
    from grpo_math.train_sft import run_sft

    paths = config_paths(cfg)
    if paths.sft_adapter.exists() and any(paths.sft_adapter.iterdir()) and not force:
        logger.info("[sft] adapter already exists (%s); skipping", paths.sft_adapter)
        return
    run_sft(cfg, push_to_hub=push_to_hub)


def step_grpo(cfg: PipelineConfig, force: bool = False, push_to_hub: str | None = None) -> None:
    """Train with GRPO unless its adapter already exists."""
    from grpo_math.train_grpo import run_grpo

    paths = config_paths(cfg)
    if paths.grpo_adapter.exists() and any(paths.grpo_adapter.iterdir()) and not force:
        logger.info("[grpo] adapter already exists (%s); skipping", paths.grpo_adapter)
        return
    run_grpo(cfg, push_to_hub=push_to_hub)


def step_report(cfg: PipelineConfig, force: bool = False) -> None:
    """Render results.md from whatever metrics exist."""
    from grpo_math.report import write_report

    paths = config_paths(cfg)
    if (paths.reports_dir / "results.md").exists() and not force:
        logger.info("[report] results.md already exists; skipping (use --force to rebuild)")
        return
    write_report(cfg)


def run_pipeline(
    cfg: PipelineConfig,
    steps: list[str] | None = None,
    force: bool = False,
    push_to_hub: str | None = None,
    limit: int | None = None,
) -> None:
    """Run the requested steps in canonical order.

    ``limit`` caps evaluation to the first N questions; because that would
    produce non-final metrics, it force-runs the eval steps it covers.
    """
    selected = list(steps) if steps else list(STEPS)
    unknown = [s for s in selected if s not in STEPS]
    if unknown:
        raise ValueError(f"Unknown steps {unknown}; available steps are {list(STEPS)}")

    paths = config_paths(cfg)
    logger.info(
        "Pipeline run '%s' | steps: %s | outputs: %s | reports: %s",
        cfg.run_name,
        selected,
        paths.output_dir,
        paths.reports_dir,
    )
    eval_force = force or limit is not None
    for step in selected:
        logger.info("=== step: %s ===", step)
        if step == "data":
            step_data(cfg, force=force)
        elif step == "eval_base":
            _run_eval_step(cfg, "base", force=eval_force, limit=limit)
        elif step == "sft":
            step_sft(cfg, force=force, push_to_hub=push_to_hub)
        elif step == "eval_sft":
            _run_eval_step(cfg, "sft", force=eval_force, limit=limit)
        elif step == "grpo":
            step_grpo(cfg, force=force, push_to_hub=push_to_hub)
        elif step == "eval_grpo":
            _run_eval_step(cfg, "grpo", force=eval_force, limit=limit)
        elif step == "report":
            step_report(cfg, force=force)
    logger.info("Pipeline finished. Reports: %s", paths.reports_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, help="Path to a YAML config, e.g. configs/smoke.yaml"
    )
    parser.add_argument("--steps", default=None, help="Comma-separated subset of steps to run")
    parser.add_argument(
        "--force", action="store_true", help="Re-run steps even if their outputs exist"
    )
    parser.add_argument(
        "--push-to-hub",
        metavar="REPO_ID",
        default=None,
        help="Optionally push trained adapters to this HF Hub repo (reads HF_TOKEN)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap the number of eval questions (smoke checks; forces the eval steps)",
    )
    args = parser.parse_args()
    setup_logging()

    from grpo_math.config import load_config

    cfg = load_config(args.config)
    steps = [s.strip() for s in args.steps.split(",")] if args.steps else None
    run_pipeline(cfg, steps=steps, force=args.force, push_to_hub=args.push_to_hub, limit=args.limit)


if __name__ == "__main__":
    main()
