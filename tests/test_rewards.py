"""Unit tests for the pure reward functions (offline, CPU, no downloads)."""

from grpo_math.rewards import (
    answers_equal,
    completion_text,
    correctness_reward,
    extract_answer_lenient,
    format_reward,
    is_correct,
    is_correct_lenient,
    is_well_formatted,
    numeric_answer_reward,
    parse_answer,
)


class TestParseAnswer:
    def test_plain_number(self):
        assert parse_answer("blah <answer>72</answer>") == "72"

    def test_commas_removed(self):
        assert parse_answer("<answer>1,000</answer>") == "1000"

    def test_dollar_and_percent_removed(self):
        assert parse_answer("<answer>$1,250</answer>") == "1250"
        assert parse_answer("<answer>50%</answer>") == "50"

    def test_spaces_removed(self):
        assert parse_answer("<answer> 1 2 3 </answer>") == "123"

    def test_trailing_period(self):
        assert parse_answer("<answer>42.</answer>") == "42"

    def test_integer_valued_float_canonicalized(self):
        assert parse_answer("<answer>1,000.00</answer>") == "1000"

    def test_decimal_kept(self):
        assert parse_answer("<answer>3.5</answer>") == "3.5"

    def test_last_tag_wins(self):
        text = "<answer>5</answer> intermediate <answer>7</answer>"
        assert parse_answer(text) == "7"

    def test_missing_tags_returns_none(self):
        assert parse_answer("the answer is 42") is None

    def test_empty_tag_returns_none(self):
        assert parse_answer("<answer></answer>") is None

    def test_negative_number(self):
        assert parse_answer("<answer>-3</answer>") == "-3"


class TestAnswersEqual:
    def test_comma_vs_plain(self):
        assert answers_equal("1,000", "1000")

    def test_numeric_tolerance(self):
        assert answers_equal("72.0000001", "72")

    def test_string_fallback(self):
        assert answers_equal("abc", "abc")
        assert not answers_equal("abc", "def")

    def test_none_never_equal(self):
        assert not answers_equal(None, "5")
        assert not answers_equal("5", None)


class TestCorrectnessReward:
    def test_correct_string_completions(self):
        out = correctness_reward(
            ["<think>x</think><answer>1,000</answer>", "<think>y</think><answer>9</answer>"],
            answer=["1000", "42"],
        )
        assert out == [1.0, 0.0]

    def test_conversational_completions(self):
        completions = [[{"role": "assistant", "content": "<answer>1000</answer>"}]]
        assert correctness_reward(completions, answer=["1000"]) == [1.0]

    def test_no_answer_tag(self):
        assert correctness_reward(["I think it is 5."], answer=["5"]) == [0.0]


class TestFormatReward:
    def test_strict_match(self):
        assert format_reward(["<think>a</think>\n<answer>42</answer>"]) == [0.2]

    def test_leading_text_fails(self):
        assert format_reward(["Sure! <think>a</think><answer>42</answer>"]) == [0.0]

    def test_trailing_text_fails(self):
        assert format_reward(["<think>a</think><answer>42</answer> done"]) == [0.0]

    def test_missing_think_fails(self):
        assert format_reward(["<answer>42</answer>"]) == [0.0]

    def test_multiline_think_matches(self):
        assert format_reward(["<think>line1\nline2</think><answer>7</answer>"]) == [0.2]

    def test_conversational(self):
        completions = [[{"role": "assistant", "content": "<think>a</think><answer>1</answer>"}]]
        assert format_reward(completions) == [0.2]

    def test_mixed_batch(self):
        out = format_reward(["<think>a</think><answer>1</answer>", "nope"])
        assert out == [0.2, 0.0]


class TestNumericAnswerReward:
    def test_numeric(self):
        assert numeric_answer_reward(["<answer>12.5</answer>"]) == [0.1]

    def test_non_numeric(self):
        assert numeric_answer_reward(["<answer>banana</answer>"]) == [0.0]

    def test_missing(self):
        assert numeric_answer_reward(["42 without tags"]) == [0.0]


class TestHelpers:
    def test_completion_text_passthrough(self):
        assert completion_text("hi") == "hi"

    def test_completion_text_conversational(self):
        msgs = [{"role": "assistant", "content": "hello"}]
        assert completion_text(msgs) == "hello"

    def test_completion_text_bare_dict(self):
        assert completion_text({"role": "assistant", "content": "yo"}) == "yo"

    def test_is_correct(self):
        assert is_correct("<answer>1,000</answer>", "1000")
        assert not is_correct("<answer>7</answer>", "1000")

    def test_is_well_formatted(self):
        assert is_well_formatted("<think>x</think><answer>1</answer>")
        assert not is_well_formatted("<answer>1</answer>")


class TestExtractAnswerLenient:
    def test_answer_tag_wins_over_boxed(self):
        text = "<think>x</think><answer>7</answer> then \\boxed{3}"
        assert extract_answer_lenient(text) == "7"

    def test_boxed_plain_number(self):
        # The failure mode observed in the base model: \\(\\boxed{3}\\) ending.
        text = "Thus, the total number of bolts needed for the robe is \\(\\boxed{3}\\)."
        assert extract_answer_lenient(text) == "3"

    def test_boxed_thousands_commas(self):
        assert extract_answer_lenient("\\boxed{1,000}") == "1000"

    def test_boxed_escaped_dollar(self):
        assert extract_answer_lenient("\\boxed{\\$18}") == "18"

    def test_boxed_bare_dollar_and_percent(self):
        assert extract_answer_lenient("\\boxed{$18}") == "18"
        assert extract_answer_lenient("\\boxed{50%}") == "50"

    def test_boxed_nested_frac(self):
        assert extract_answer_lenient("\\boxed{\\frac{1}{2}}") == "0.5"

    def test_boxed_dfrac(self):
        assert extract_answer_lenient("\\boxed{\\dfrac{3}{4}}") == "0.75"

    def test_boxed_text_wrapper(self):
        assert extract_answer_lenient("\\boxed{\\text{42}}") == "42"

    def test_last_boxed_wins(self):
        assert extract_answer_lenient("first \\boxed{5} then \\boxed{7}") == "7"

    def test_last_number_fallback(self):
        assert extract_answer_lenient("... so she earns 18 dollars.") == "18"

    def test_last_number_thousands_fallback(self):
        assert extract_answer_lenient("The total is 1,200 items in all.") == "1200"

    def test_last_number_decimal_fallback(self):
        assert extract_answer_lenient("Each piece is 2.5 meters") == "2.5"

    def test_no_number_returns_none(self):
        assert extract_answer_lenient("I could not solve this problem.") is None

    def test_empty_boxed_falls_through_to_last_number(self):
        assert extract_answer_lenient("\\boxed{} the answer is 12") == "12"

    def test_unbalanced_boxed_falls_back_to_earlier_one(self):
        assert extract_answer_lenient("\\boxed{3} oops \\boxed{9") == "3"


class TestIsCorrectLenient:
    def test_boxed_correct(self):
        assert is_correct_lenient("The answer is \\(\\boxed{3}\\).", "3")

    def test_boxed_dollar_correct(self):
        assert is_correct_lenient("\\boxed{\\$18}", "18")

    def test_last_number_correct(self):
        assert is_correct_lenient("... so she earns 18 dollars.", "18")

    def test_tag_still_wins(self):
        assert is_correct_lenient("<answer>3</answer> \\boxed{4}", "3")

    def test_wrong_number(self):
        assert not is_correct_lenient("\\boxed{4}", "3")

    def test_no_answer_at_all(self):
        assert not is_correct_lenient("no numbers here", "3")


class TestStrictRewardsIgnoreBoxed:
    """The TRL reward functions must keep requiring <answer> tags."""

    def test_correctness_zero_for_boxed_only(self):
        assert correctness_reward(["The answer is \\(\\boxed{3}\\)."], answer=["3"]) == [0.0]

    def test_format_zero_for_boxed_only(self):
        assert format_reward(["\\boxed{3}"]) == [0.0]

    def test_numeric_zero_for_boxed_only(self):
        assert numeric_answer_reward(["\\boxed{3}"]) == [0.0]
