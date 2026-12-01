"""Unit tests for GSM8K parsing / formatting helpers (offline, CPU)."""

from grpo_math.data import (
    SYSTEM_PROMPT,
    build_messages,
    extract_gsm8k_answer,
    grpo_row,
    sft_row,
    sft_target,
    strip_calculator_annotations,
)

SAMPLE_SOLUTION = (
    "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
    "Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n"
    "#### 72"
)


class TestExtractGsm8kAnswer:
    def test_plain(self):
        assert extract_gsm8k_answer(SAMPLE_SOLUTION) == "72"

    def test_commas_removed(self):
        assert extract_gsm8k_answer("reasoning\n#### 1,200") == "1200"

    def test_whitespace_removed(self):
        assert extract_gsm8k_answer("#### 42 \n") == "42"

    def test_no_marker_returns_tail(self):
        # Without '####' the whole string is the tail; documented behaviour.
        assert extract_gsm8k_answer("42") == "42"


class TestStripCalculatorAnnotations:
    def test_removes_annotations(self):
        assert strip_calculator_annotations("48/2 = <<48/2=24>>24") == "48/2 = 24"

    def test_multiple_lines(self):
        text = "a <<1+1=2>>2\nb <<2*2=4>>4"
        assert strip_calculator_annotations(text) == "a 2\nb 4"

    def test_noop_without_annotations(self):
        assert strip_calculator_annotations("plain") == "plain"


class TestBuildMessages:
    def test_roles_and_content(self):
        messages = build_messages("What is 2+2?")
        assert [m["role"] for m in messages] == ["system", "user"]
        assert messages[0]["content"] == SYSTEM_PROMPT
        assert messages[1]["content"] == "What is 2+2?"

    def test_prompt_mentions_tags(self):
        assert "<think>" in SYSTEM_PROMPT and "<answer>" in SYSTEM_PROMPT


class TestSftTarget:
    def test_exact_format(self):
        target = sft_target(SAMPLE_SOLUTION)
        assert target.startswith("<think>\n")
        assert target.endswith("</think>\n<answer>72</answer>")
        assert "<<48/2=24>>" not in target
        assert "Natalia sold 48/2 = 24 clips in May." in target
        assert "####" not in target

    def test_single_think_and_answer_blocks(self):
        target = sft_target(SAMPLE_SOLUTION)
        assert target.count("<think>") == 1
        assert target.count("<answer>") == 1


class TestRows:
    def test_sft_row_conversational_format(self):
        row = sft_row("Q?", SAMPLE_SOLUTION)
        assert set(row) == {"prompt", "completion"}
        assert row["prompt"] == build_messages("Q?")
        assert row["completion"][0]["role"] == "assistant"
        assert "<answer>72</answer>" in row["completion"][0]["content"]

    def test_grpo_row_carries_gold_answer(self):
        row = grpo_row("Q?", SAMPLE_SOLUTION)
        assert set(row) == {"prompt", "answer"}
        assert row["prompt"] == build_messages("Q?")
        assert row["answer"] == "72"
