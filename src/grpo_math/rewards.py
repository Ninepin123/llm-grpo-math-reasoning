"""Verifiable reward functions for TRL's GRPO trainer (pure Python).

Every function has the TRL reward signature ``fn(completions, **kwargs) ->
list[float]``. ``completions`` may be plain strings (standard format) or
conversational lists such as ``[{"role": "assistant", "content": "..."}]``
(what TRL passes when the dataset prompts are conversational), so both are
handled. Gold answers arrive in ``kwargs["answer"]`` — one entry per
completion — because GRPO forwards every non-prompt dataset column to the
reward functions.

These functions are intentionally dependency-free so they can be unit-tested
offline on CPU.

The reward functions stay STRICT (they require the ``<answer>`` tag) — learning
the requested format is precisely what RL should be rewarded for. For
*evaluation* only, :func:`extract_answer_lenient` / :func:`is_correct_lenient`
additionally accept ``\\boxed{...}`` or a trailing number, so the base model's
math ability can be measured even though it ignores the format.
"""

from __future__ import annotations

import re

#: Matches ``<answer> ... </answer>``; the LAST match wins (re.findall order).
ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)

#: Strict full-completion format: optional whitespace, then exactly one think
#: block followed by one answer block, nothing else.
STRICT_FORMAT_RE = re.compile(r"^\s*<think>.+?</think>\s*<answer>.+?</answer>\s*$", re.DOTALL)

#: Reward magnitudes (also used as default TRL reward weights).
CORRECTNESS_REWARD = 1.0
FORMAT_REWARD = 0.2
NUMERIC_REWARD = 0.1

#: Last number in a text: signed int/decimal with optional thousands commas.
#: The comma-grouping alternative comes first so ``1,200`` matches as one number.
LAST_NUMBER_RE = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?")

#: ``\text{...}`` wrapper sometimes placed inside ``\boxed{...}``.
TEXT_WRAPPER_RE = re.compile(r"\\text\{([^{}]*)\}")

#: ``\frac{a}{b}`` / ``\dfrac{a}{b}`` with plain numeric parts (evaluated to a decimal).
FRACTION_RE = re.compile(r"\\d?frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}")

#: Tokens stripped from ``\boxed{...}`` content before number normalization.
_BOXED_STRIP_TOKENS = ("\\$", "$", "%", "\\,", "\\;", "\\!")

_NUM_TOLERANCE = 1e-6


def completion_text(completion: str | list[dict] | dict) -> str:
    """Extract the raw text of one completion, string or conversational.

    Conversational completions look like ``[{"role": "assistant", "content":
    "..."}]`` (TRL's format for chat datasets); a bare message dict is accepted
    too for convenience.
    """
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    if isinstance(completion, list):
        return "\n".join(str(m.get("content", "")) for m in completion if isinstance(m, dict))
    return str(completion)


def parse_answer(text: str) -> str | None:
    """Return the normalized content of the LAST ``<answer>...</answer>``.

    Normalization removes commas, ``$``, ``%`` and spaces, and strips trailing
    periods, so ``"1,000.00"``, ``"$1,000"``, ``"72.0"`` and ``"72"`` all
    compare equal. Integer-valued numbers are canonicalized to their integer
    form (``"1000.00" -> "1000"``). Returns ``None`` when no answer tag or only
    an empty one is present.
    """
    matches = ANSWER_TAG_RE.findall(text)
    if not matches:
        return None
    normalized = _normalize_number(matches[-1])
    return normalized or None


def _normalize_number(text: str) -> str:
    """Normalize a numeric-ish string for comparison (see :func:`parse_answer`)."""
    out = text.strip()
    for ch in (",", "$", "%", " "):
        out = out.replace(ch, "")
    out = out.rstrip(".")
    if out in ("", "-", "+", "."):
        return ""
    # Canonicalize integer-valued floats: "1000.00" -> "1000", "72.0" -> "72".
    try:
        value = float(out)
    except ValueError:
        return out
    if value.is_integer():
        return str(int(value))
    return out


def answers_equal(predicted: str | None, gold: str | None) -> bool:
    """Compare two answers numerically (tolerance 1e-6), falling back to string.

    Both sides are normalized first (:func:`parse_answer` rules), so ``"1,000"``
    compares equal to ``"1000"`` even when called with raw strings.
    """
    if predicted is None or gold is None:
        return False
    predicted = _normalize_number(predicted)
    gold = _normalize_number(gold)
    if predicted == gold:
        return True
    try:
        return abs(float(predicted) - float(gold)) <= _NUM_TOLERANCE
    except (TypeError, ValueError):
        return False


def is_correct(text: str, gold: str) -> bool:
    """True when the last ``<answer>`` in ``text`` matches ``gold``."""
    return answers_equal(parse_answer(text), gold)


# ---------------------------------------------------------------------------
# Lenient extraction — for EVALUATION only, never used by the reward functions
# ---------------------------------------------------------------------------


def _last_boxed_content(text: str) -> str | None:
    """Content of the last complete ``\\boxed{...}`` (balanced braces), or None.

    Occurrences are scanned from the end; a malformed one (no brace right after
    ``\\boxed`` or unbalanced braces) falls back to the previous occurrence.
    Balanced-brace scanning is what makes nested latex such as
    ``\\boxed{\\frac{1}{2}}`` yield the full inner expression.
    """
    marker = "\\boxed"
    start = text.rfind(marker)
    while start != -1:
        brace = text.find("{", start)
        if brace == start + len(marker):
            depth = 0
            for i in range(brace, len(text)):
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                    if depth == 0:
                        return text[brace + 1 : i]
        start = text.rfind(marker, 0, start)
    return None


def _clean_boxed_content(content: str) -> str | None:
    """Best-effort conversion of ``\\boxed{...}`` content to a number string.

    Strips ``\\text{...}`` wrappers plus ``\\$``/``$``/``%`` and latex spacing,
    evaluates numeric ``\\frac{a}{b}``, then normalizes via
    :func:`_normalize_number`. Returns the cleaned string when it stays
    non-numeric (string-fallback comparison in :func:`answers_equal` handles it)
    and ``None`` when nothing is left.
    """
    out = content.strip()
    wrapped = TEXT_WRAPPER_RE.fullmatch(out)
    if wrapped:
        out = wrapped.group(1).strip()
    for token in _BOXED_STRIP_TOKENS:
        out = out.replace(token, "")
    fraction = FRACTION_RE.fullmatch(out)
    if fraction:
        numerator, denominator = float(fraction.group(1)), float(fraction.group(2))
        if denominator != 0:
            out = str(numerator / denominator)
    normalized = _normalize_number(out)
    return normalized or None


def extract_answer_lenient(text: str) -> str | None:
    """Lenient answer extraction: ``<answer>`` tag, then ``\\boxed{...}``, then last number.

    The base Qwen model tends to ignore the requested ``<answer>`` format and
    write ``\\boxed{N}`` or end with a plain sentence instead; this covers those
    cases so *math ability* can be scored independently of format compliance.
    Priority:

    1. the last ``<answer>...</answer>`` tag (:func:`parse_answer`);
    2. the last complete ``\\boxed{...}`` (balanced braces; ``\\text{...}``,
       ``\\$``/``$``/``%`` stripped; numeric ``\\frac{a}{b}`` evaluated);
    3. the last number in the text (signed int/decimal, optional thousands
       commas), normalized with the same rules.
    """
    tagged = parse_answer(text)
    if tagged is not None:
        return tagged
    boxed = _last_boxed_content(text)
    if boxed is not None:
        cleaned = _clean_boxed_content(boxed)
        if cleaned is not None:
            return cleaned
    numbers = LAST_NUMBER_RE.findall(text)
    if numbers:
        normalized = _normalize_number(numbers[-1])
        if normalized:
            return normalized
    return None


def is_correct_lenient(text: str, gold: str) -> bool:
    """True when the leniently extracted answer (tag / boxed / last number) matches ``gold``."""
    return answers_equal(extract_answer_lenient(text), gold)


def is_well_formatted(text: str) -> bool:
    """True when the whole completion is exactly think-then-answer."""
    return STRICT_FORMAT_RE.fullmatch(text) is not None


def is_numeric_answer(text: str) -> bool:
    """True when the parsed answer exists and is a valid number."""
    parsed = parse_answer(text)
    if parsed is None:
        return False
    try:
        float(parsed)
    except ValueError:
        return False
    return True


# ---------------------------------------------------------------------------
# TRL GRPO reward functions
# ---------------------------------------------------------------------------


def correctness_reward(completions: list, answer: list[str], **kwargs) -> list[float]:
    """1.0 when the extracted answer equals the gold GSM8K number, else 0.0.

    ``answer`` is the gold column forwarded by GRPOTrainer from the dataset.
    """
    return [
        CORRECTNESS_REWARD if is_correct(completion_text(c), gold) else 0.0
        for c, gold in zip(completions, answer, strict=True)
    ]


def format_reward(completions: list, **kwargs) -> list[float]:
    """0.2 when the completion is exactly ``<think>...</think>`` + ``<answer>...``."""
    return [FORMAT_REWARD if is_well_formatted(completion_text(c)) else 0.0 for c in completions]


def numeric_answer_reward(completions: list, **kwargs) -> list[float]:
    """0.1 when the extracted answer parses as a number (partial credit)."""
    return [NUMERIC_REWARD if is_numeric_answer(completion_text(c)) else 0.0 for c in completions]


#: Order matters: it must match the order of ``grpo.reward_weights`` in the config.
REWARD_FUNCS = (correctness_reward, format_reward, numeric_answer_reward)
