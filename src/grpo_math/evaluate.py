"""Batched greedy evaluation of a variant on the GSM8K test questions.

For each of the first ``eval.n_test`` test questions we generate greedily (left
padding, ``eval.max_new_tokens``, batch size ``eval.batch_size``) and score the
completion twice:

* ``accuracy`` (headline) — *lenient* extraction: the ``<answer>`` tag, the
  last ``\\boxed{...}`` or the last number in the text all count, so math
  ability is measured regardless of format (the base model writes
  ``\\boxed{N}`` instead of using the tag);
* ``strict_accuracy`` — requires the ``<answer>`` tag, i.e. exactly the rule
  the GRPO reward functions enforce.

Also reported: format compliance, strict answer parse rate and mean completion
tokens. Reports go to ``reports/<run>/`` (metrics JSON + 50-row prediction
sample); the full prediction dump goes to ``outputs/<run>/``.

Variant adapter resolution:

* ``base`` — the raw base model;
* ``sft``  — ``outputs/<run>/sft_adapter`` on top of the base model;
* ``grpo`` — ``outputs/<run>/grpo_adapter`` on top of the *base* or the
  *merged SFT* model, depending on ``grpo.init_from`` (the GRPO adapter was
  trained on top of that model, so it must be attached to the same one).

CLI::

    python -m grpo_math.evaluate --config configs/local.yaml --variant grpo [--limit 32]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from tqdm import tqdm

from grpo_math import setup_logging
from grpo_math.config import VARIANTS, PipelineConfig, config_paths
from grpo_math.data import build_eval_rows, load_rows
from grpo_math.rewards import (
    extract_answer_lenient,
    is_correct,
    is_correct_lenient,
    is_well_formatted,
    parse_answer,
)

logger = logging.getLogger(__name__)

#: Rows kept in the committable prediction sample under reports/.
SAMPLE_SIZE = 50


def _display_path(path: str | Path) -> str:
    """Path relative to the working directory when possible (keeps reports machine-independent)."""
    path = Path(path)
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def adapter_for_variant(cfg: PipelineConfig, variant: str, paths) -> tuple[str, Path | None]:
    """Return ``(base_model_name_or_path, adapter_path_or_None)`` for a variant."""
    if variant == "base":
        return cfg.model.name, None
    if variant == "sft":
        if not paths.sft_adapter.exists():
            raise FileNotFoundError(
                f"SFT adapter not found at {paths.sft_adapter}; run the sft step first"
            )
        return cfg.model.name, paths.sft_adapter
    if variant == "grpo":
        if not paths.grpo_adapter.exists():
            raise FileNotFoundError(
                f"GRPO adapter not found at {paths.grpo_adapter}; run the grpo step first"
            )
        # A GRPO run that started from the merged SFT model must load its
        # adapter on top of that same merged model, not the raw base.
        if cfg.grpo.init_from == "sft":
            if not paths.sft_merged.exists():
                raise FileNotFoundError(
                    "GRPO was trained from the merged SFT model, which is missing at "
                    f"{paths.sft_merged}"
                )
            return str(paths.sft_merged), paths.grpo_adapter
        return cfg.model.name, paths.grpo_adapter
    raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")


def generate_batch(
    model, tokenizer, questions: list[str], max_new_tokens: int
) -> tuple[list[str], list[int]]:
    """Greedily generate one left-padded batch; returns (texts, new_token_counts).

    ``apply_chat_template`` is called in its batched form (one conversation per
    row, ``padding=True``) with ``return_dict=True`` so the attention mask
    survives; the tokenizer's ``padding_side`` must be ``"left"`` for generation.
    """
    import torch

    from grpo_math.data import build_messages

    conversations = [build_messages(q) for q in questions]
    encoded = tokenizer.apply_chat_template(
        conversations,
        tokenize=True,
        padding=True,
        return_dict=True,  # keep the attention mask alongside input_ids
        return_tensors="pt",
        add_generation_prompt=True,
    )
    device = next(model.parameters()).device
    encoded = {k: v.to(device) for k, v in encoded.items()}
    prompt_len = encoded["input_ids"].shape[1]
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,  # suppress any sampling params baked into the model config
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output[:, prompt_len:]
    texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    pad_id = tokenizer.pad_token_id
    counts = [int((ids != pad_id).sum()) for ids in new_tokens]
    return texts, counts


def run_eval(cfg: PipelineConfig, variant: str, limit: int | None = None) -> Path:
    """Evaluate one variant; returns the metrics JSON path."""
    import dataclasses

    import torch
    from transformers import set_seed

    from grpo_math.modeling import load_base_model, load_model_with_adapter, load_tokenizer

    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
    paths = config_paths(cfg)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)

    rows = (
        load_rows(paths.eval_rows) if paths.eval_rows.exists() else build_eval_rows(cfg.eval.n_test)
    )
    if limit is not None:
        rows = rows[:limit]

    model_name, adapter_path = adapter_for_variant(cfg, variant, paths)
    if adapter_path is not None:
        # load_model_with_adapter loads the tokenizer from the same source the
        # adapter was trained on (base model or merged SFT dir) — identical to
        # the base tokenizer for these runs.
        model, tokenizer = load_model_with_adapter(
            dataclasses.replace(cfg.model, name=model_name), adapter_path, padding_side="left"
        )
    else:
        model = load_base_model(cfg.model)
        tokenizer = load_tokenizer(
            cfg.model.name, padding_side="left", trust_remote_code=cfg.model.trust_remote_code
        )
    model.eval()
    if torch.cuda.is_available():
        model.cuda()

    predictions: list[dict] = []
    start = time.perf_counter()
    for offset in tqdm(
        range(0, len(rows), cfg.eval.batch_size),
        desc=f"eval:{variant}",
        unit="batch",
    ):
        batch = rows[offset : offset + cfg.eval.batch_size]
        texts, counts = generate_batch(
            model, tokenizer, [r["question"] for r in batch], cfg.eval.max_new_tokens
        )
        for row, text, n_tokens in zip(batch, texts, counts, strict=True):
            parsed = parse_answer(text)
            parsed_lenient = extract_answer_lenient(text)
            predictions.append(
                {
                    "question": row["question"],
                    "gold": row["gold"],
                    "completion": text,
                    "parsed_answer": parsed,
                    "correct": is_correct(text, row["gold"]),
                    "parsed_answer_lenient": parsed_lenient,
                    "correct_lenient": is_correct_lenient(text, row["gold"]),
                    "well_formatted": is_well_formatted(text),
                    "completion_tokens": n_tokens,
                }
            )
    runtime = time.perf_counter() - start

    n = max(len(predictions), 1)
    metrics = {
        "variant": variant,
        "model": cfg.model.name,
        "adapter": _display_path(adapter_path) if adapter_path else None,
        "n_examples": len(predictions),
        "max_new_tokens": cfg.eval.max_new_tokens,
        # Headline metric: math ability regardless of format (tag / boxed / last number).
        "accuracy": sum(p["correct_lenient"] for p in predictions) / n,
        # Old metric: requires the <answer> tag, the format the rewards enforce.
        "strict_accuracy": sum(p["correct"] for p in predictions) / n,
        "format_compliance": sum(p["well_formatted"] for p in predictions) / n,
        "answer_parse_rate": sum(p["parsed_answer"] is not None for p in predictions) / n,
        "mean_completion_tokens": sum(p["completion_tokens"] for p in predictions) / n,
        "runtime_seconds": round(runtime, 1),
    }

    metrics_path = paths.metrics(variant)
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    with open(paths.predictions_sample(variant), "w", encoding="utf-8") as fh:
        for pred in predictions[:SAMPLE_SIZE]:
            fh.write(json.dumps(pred, ensure_ascii=False) + "\n")
    with open(paths.full_predictions(variant), "w", encoding="utf-8") as fh:
        for pred in predictions:
            fh.write(json.dumps(pred, ensure_ascii=False) + "\n")
    logger.info(
        "Eval %s: accuracy(lenient)=%.3f strict=%.3f format=%.3f parse=%.3f tokens=%.1f -> %s",
        variant,
        metrics["accuracy"],
        metrics["strict_accuracy"],
        metrics["format_compliance"],
        metrics["answer_parse_rate"],
        metrics["mean_completion_tokens"],
        metrics_path,
    )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, help="Path to a YAML config, e.g. configs/local.yaml"
    )
    parser.add_argument(
        "--variant", required=True, choices=list(VARIANTS), help="Which model variant to evaluate"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Evaluate only the first N questions"
    )
    args = parser.parse_args()
    setup_logging()

    from grpo_math.config import load_config

    cfg = load_config(args.config)
    run_eval(cfg, args.variant, limit=args.limit)


if __name__ == "__main__":
    main()
