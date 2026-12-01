"""GSM8K data loading and prompt/target construction (single source of truth).

The pure helpers (annotation stripping, gold-answer extraction, message
building, SFT target formatting) are dependency-free and unit-tested offline.
The dataset loaders import :mod:`datasets` lazily so this module stays cheap to
import.

Dataset: ``openai/gsm8k`` (config ``main``), splits ``train`` (7,473 rows) and
``test`` (1,319 rows), columns ``question`` and ``answer`` where ``answer`` is
a worked solution with calculator annotations ``<<...>>`` ending in
``#### <number>``.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

GSM8K_DATASET = "openai/gsm8k"
GSM8K_CONFIG = "main"

SYSTEM_PROMPT = (
    "You are a careful math tutor. First reason step by step inside <think> </think> tags, "
    "then give only the final numeric answer inside <answer> </answer> tags."
)

_ANNOTATION_RE = re.compile(r"<<[^>]*>>")


def strip_calculator_annotations(text: str) -> str:
    """Remove GSM8K calculator annotations, e.g. ``48/2 = <<48/2=24>>24`` -> ``48/2 = 24``."""
    return _ANNOTATION_RE.sub("", text)


def extract_gsm8k_answer(solution: str) -> str:
    """Return the final number after ``####`` with commas and whitespace removed.

    Example: ``"...#### 1,200\n"`` -> ``"1200"``.
    """
    tail = solution.rsplit("####", 1)[-1]
    return re.sub(r"[,\s]", "", tail)


def build_messages(question: str) -> list[dict[str, str]]:
    """Chat messages for one question — the single prompt source used everywhere."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def sft_target(solution: str) -> str:
    """Format one GSM8K solution as the assistant completion to imitate.

    The reasoning (solution body before ``####``, annotations stripped) goes in
    ``<think>...</think>`` and the gold number in ``<answer>...</answer>``.
    """
    reasoning = strip_calculator_annotations(solution.split("####")[0]).strip()
    number = extract_gsm8k_answer(solution)
    return f"<think>\n{reasoning}\n</think>\n<answer>{number}</answer>"


def sft_row(question: str, solution: str) -> dict[str, Any]:
    """One row in TRL's conversational prompt-completion format."""
    return {
        "prompt": build_messages(question),
        "completion": [{"role": "assistant", "content": sft_target(solution)}],
    }


def grpo_row(question: str, solution: str) -> dict[str, Any]:
    """One GRPO row: conversational prompt plus the gold answer for the rewards.

    GRPOTrainer forwards every non-prompt column to the reward functions, so
    ``answer`` arrives as ``kwargs["answer"]`` inside
    :func:`grpo_math.rewards.correctness_reward`.
    """
    return {"prompt": build_messages(question), "answer": extract_gsm8k_answer(solution)}


# ---------------------------------------------------------------------------
# Dataset access (heavy imports kept lazy)
# ---------------------------------------------------------------------------


def load_gsm8k():
    """Load the GSM8K ``main`` config (downloads on first use)."""
    from datasets import load_dataset

    return load_dataset(GSM8K_DATASET, GSM8K_CONFIG)


def _shuffled_train(n: int, seed: int):
    """Deterministic subset of the train split (seeded shuffle, first n rows)."""
    ds = load_gsm8k()["train"]
    if n > len(ds):
        raise ValueError(f"Requested {n} train rows but GSM8K train only has {len(ds)}")
    return ds.shuffle(seed=seed).select(range(n))


def build_sft_rows(n_train: int, seed: int) -> list[dict[str, Any]]:
    """Build SFT prompt-completion rows from a seeded train subset."""
    return [sft_row(q, a) for q, a in _iter_qa(_shuffled_train(n_train, seed))]


def build_grpo_rows(n_train: int, seed: int) -> list[dict[str, Any]]:
    """Build GRPO prompt+gold-answer rows from a seeded train subset."""
    return [grpo_row(q, a) for q, a in _iter_qa(_shuffled_train(n_train, seed))]


def build_eval_rows(n_test: int) -> list[dict[str, str]]:
    """First ``n_test`` GSM8K test questions with their gold answers."""
    ds = load_gsm8k()["test"]
    if n_test > len(ds):
        raise ValueError(f"Requested {n_test} test rows but GSM8K test only has {len(ds)}")
    return [
        {"question": row["question"], "gold": extract_gsm8k_answer(row["answer"])}
        for row in ds.select(range(n_test))
    ]


def _iter_qa(ds):
    for row in ds:
        yield row["question"], row["answer"]


# ---------------------------------------------------------------------------
# JSONL caching for the pipeline's `data` step
# ---------------------------------------------------------------------------


def save_rows(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write rows to a UTF-8 JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info("Wrote %d rows to %s", len(rows), path)
    return path


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read rows from a UTF-8 JSONL file."""
    path = Path(path)
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
