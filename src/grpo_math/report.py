"""Assemble ``reports/<run>/results.md`` from the metrics and predictions.

Renders a comparison table (variant | lenient accuracy | strict accuracy |
format compliance | avg tokens), an accuracy bar chart, links to the
training-curve images, training summaries (runtime, peak VRAM, trainable
parameters) and up to three qualitative examples where the base model was
wrong (lenient scoring) and GRPO was right.

CLI::

    python -m grpo_math.report --config configs/local.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from grpo_math import setup_logging
from grpo_math.config import VARIANTS, PipelineConfig, config_paths
from grpo_math.data import load_rows

logger = logging.getLogger(__name__)

#: Qualitative examples shown in the report (base wrong, GRPO right).
MAX_EXAMPLES = 3


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _fmt_pct(value: float | None) -> str:
    return "-" if value is None else f"{100.0 * value:.1f}%"


def _fmt_tokens(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}"


def _prediction_rows(paths, variant: str) -> list[dict]:
    """Full predictions from outputs/, falling back to the 50-row report sample."""
    for path in (paths.full_predictions(variant), paths.predictions_sample(variant)):
        if path.exists():
            return load_rows(path)
    return []


def _write_accuracy_chart(
    cfg: PipelineConfig, paths, metrics_by_variant: dict[str, dict]
) -> Path | None:
    """Bar chart of lenient accuracy per variant (categorical slots 1-3, direct labels)."""
    from grpo_math import plotting as plotting

    present = [v for v in VARIANTS if v in metrics_by_variant]
    if not present:
        return None
    values = [metrics_by_variant[v]["accuracy"] * 100.0 for v in present]
    ax = plotting.new_axes(width=6.4, height=4.0)
    bars = ax.bar(
        present,
        values,
        color=plotting.SERIES_COLORS[: len(present)],
        width=0.55,
        edgecolor=plotting.SURFACE,
        linewidth=2.0,
    )
    # Direct value labels: slot 3 (aqua) is below 3:1 contrast, so labels are
    # required; they also read better than gridline counting for everyone.
    for bar, value in zip(bars, values, strict=True):
        ax.annotate(
            f"{value:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            color=plotting.PRIMARY_INK,
        )
    ax.set_ylim(0, max(max(values) * 1.15, 5.0))
    ax.set_ylabel("Accuracy (%)")
    chart_path = paths.reports_dir / "accuracy_comparison.png"
    plotting.save_axes(
        ax, chart_path, "GSM8K accuracy by variant (lenient extraction)", "Variant", "Accuracy (%)"
    )
    return chart_path


def _training_summary_section(paths, stage: str) -> list[str]:
    summary = _read_json(paths.reports_dir / f"{stage}_train_summary.json")
    if not summary:
        return []
    hyper = summary.get("hyperparameters", {})
    lines = [
        f"**{stage.upper()}** — model `{summary.get('model')}`, dtype `{summary.get('dtype')}`",
        f"- runtime: {summary.get('runtime_seconds', '-')} s"
        f" | peak GPU memory: {summary.get('peak_gpu_memory_gb', '-')} GB",
        "- trainable parameters: "
        f"{summary.get('trainable_parameters', '-'):,} "
        f"({summary.get('trainable_percent', 0):.2f}% of {summary.get('total_parameters', 0):,})"
        if isinstance(summary.get("trainable_parameters"), int)
        else "- trainable parameters: -",
        f"- key hyperparameters: `{json.dumps(hyper, ensure_ascii=False)}`",
    ]
    return lines


def _example_section(paths) -> list[str]:
    base_rows = _prediction_rows(paths, "base")
    grpo_rows = _prediction_rows(paths, "grpo")
    if not base_rows or not grpo_rows:
        return []
    lines: list[str] = []
    shown = 0
    for base, grpo in zip(base_rows, grpo_rows, strict=False):
        if shown >= MAX_EXAMPLES:
            break
        # Lenient scoring on both sides (rows written before the lenient fields
        # existed fall back to the strict flag).
        base_ok = base.get("correct_lenient", base.get("correct", False))
        grpo_ok = grpo.get("correct_lenient", grpo.get("correct", False))
        if base_ok or not grpo_ok:
            continue
        shown += 1
        lines.append(
            f"### Example {shown}\n\n"
            f"**Question**\n\n{base['question']}\n\n"
            f"**Base output (wrong, gold `{base['gold']}`)**\n\n"
            f"```\n{base['completion'].strip()[:1200]}\n```\n\n"
            f"**GRPO output (correct)**\n\n"
            f"```\n{grpo['completion'].strip()[:1200]}\n```\n"
        )
    if not lines:
        return []
    return ["## Examples: base wrong, GRPO right (lenient scoring)", *lines]


def write_report(cfg: PipelineConfig) -> Path:
    """Render ``results.md``; returns its path."""
    paths = config_paths(cfg)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)

    metrics_by_variant = {}
    for variant in VARIANTS:
        metrics = _read_json(paths.metrics(variant))
        if metrics is not None:
            metrics_by_variant[variant] = metrics
    if not metrics_by_variant:
        raise FileNotFoundError(
            f"No metrics found under {paths.reports_dir}; run the eval steps first"
        )

    chart_path = _write_accuracy_chart(cfg, paths, metrics_by_variant)

    lines: list[str] = [
        f"# Results — {cfg.run_name}",
        "",
        f"Model: `{cfg.model.name}` | eval on the first {cfg.eval.n_test} GSM8K test questions "
        f"(greedy, max {cfg.eval.max_new_tokens} new tokens).",
        "",
        "| Variant | Accuracy (lenient) | Strict accuracy (<answer> tag) | Format compliance |"
        " Avg completion tokens |",
        "|---|---|---|---|---|",
    ]
    for variant, metrics in metrics_by_variant.items():
        row = [
            variant,
            _fmt_pct(metrics["accuracy"]),
            _fmt_pct(metrics.get("strict_accuracy")),
            _fmt_pct(metrics["format_compliance"]),
            _fmt_tokens(metrics["mean_completion_tokens"]),
        ]
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "*Accuracy (lenient)* counts an answer as correct when it can be extracted from the"
        " `<answer>` tag, the last `\\boxed{...}` or the last number in the completion — math"
        " ability regardless of format. *Strict accuracy* additionally requires the `<answer>`"
        " tag, the format the prompt asks for and the GRPO rewards enforce.",
    ]

    lines += ["", "## Accuracy comparison", ""]
    if chart_path is not None:
        lines.append(f"![Accuracy comparison]({chart_path.name})")

    lines += ["", "## Training curves", ""]
    for image, label in (
        ("sft_loss_curve.png", "SFT loss curve"),
        ("grpo_curves.png", "GRPO reward curves"),
    ):
        if (paths.reports_dir / image).exists():
            lines.append(f"![{label}]({image})")
    for log in ("sft_log_history.json", "grpo_log_history.json"):
        if (paths.reports_dir / log).exists():
            lines.append(f"- Full log history: [`{log}`]({log})")

    lines += ["", "## Training summaries", ""]
    for stage in ("sft", "grpo"):
        section = _training_summary_section(paths, stage)
        if section:
            lines += section + [""]

    lines += _example_section(paths)

    report_path = paths.reports_dir / "results.md"
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines).rstrip() + "\n")
    logger.info("Wrote report to %s", report_path)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, help="Path to a YAML config, e.g. configs/local.yaml"
    )
    args = parser.parse_args()
    setup_logging()

    from grpo_math.config import load_config

    cfg = load_config(args.config)
    write_report(cfg)


if __name__ == "__main__":
    main()
