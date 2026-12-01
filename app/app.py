"""Gradio demo: ask a grade-school math question, compare base / SFT / GRPO answers.

Models are loaded lazily on first use per variant and cached for the session.

Run::

    python app/app.py --config configs/local.yaml
"""

from __future__ import annotations

import argparse
import logging

from grpo_math import setup_logging
from grpo_math.config import VARIANTS, PipelineConfig, config_paths, load_config
from grpo_math.rewards import parse_answer

logger = logging.getLogger(__name__)

MODEL_CACHE: dict[str, tuple] = {}


def _load_variant(cfg: PipelineConfig, variant: str):
    """Load (and cache) the model + tokenizer for one variant."""
    if variant in MODEL_CACHE:
        return MODEL_CACHE[variant]
    import dataclasses

    import torch

    from grpo_math.evaluate import adapter_for_variant
    from grpo_math.modeling import load_base_model, load_model_with_adapter, load_tokenizer

    paths = config_paths(cfg)
    model_name, adapter_path = adapter_for_variant(cfg, variant, paths)
    if adapter_path is not None:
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
    MODEL_CACHE[variant] = (model, tokenizer)
    return model, tokenizer


def answer_question(
    cfg: PipelineConfig, question: str, variant: str, max_new_tokens: int
) -> tuple[str, str]:
    """Generate one completion; returns (reasoning_text, extracted_answer)."""

    from grpo_math.evaluate import generate_batch

    question = question.strip()
    if not question:
        return "（請輸入一個數學問題）", ""
    model, tokenizer = _load_variant(cfg, variant)
    texts, _ = generate_batch(model, tokenizer, [question], max_new_tokens=max_new_tokens)
    text = texts[0].strip()
    parsed = parse_answer(text)
    return text, parsed if parsed is not None else "（無法解析出 <answer>）"


def build_app(cfg: PipelineConfig, max_new_tokens: int):
    import gradio as gr

    def respond(question: str, variant: str):
        reasoning, answer = answer_question(cfg, question, variant, max_new_tokens)
        return reasoning, answer

    with gr.Blocks(title="GRPO Math Reasoning") as demo:
        gr.Markdown(
            f"# GRPO Math Reasoning — {cfg.model.name}\n\n"
            "輸入一個國中小的數學應用問題，選擇模型變體（base / SFT / GRPO），"
            "模型會先在 `<think>` 中推理，再於 `<answer>` 給出最終數字。"
        )
        with gr.Row():
            question_box = gr.Textbox(
                label="Question",
                placeholder=(
                    "Natalia sold clips to 48 of her friends in April, and then she sold half "
                    "as many clips in May. How many clips did Natalia sell altogether?"
                ),
                lines=4,
            )
        with gr.Row():
            variant_selector = gr.Radio(choices=list(VARIANTS), value="base", label="Variant")
            ask_button = gr.Button("Generate", variant="primary")
        with gr.Row():
            reasoning_box = gr.Textbox(label="Model output (reasoning + answer)", lines=12)
            answer_box = gr.Textbox(label="Extracted answer", lines=1)
        ask_button.click(
            respond, inputs=[question_box, variant_selector], outputs=[reasoning_box, answer_box]
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local.yaml", help="Path to a YAML config")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Override eval.max_new_tokens for generation",
    )
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    parser.add_argument("--port", type=int, default=7860, help="Port to serve the app on")
    args = parser.parse_args()
    setup_logging()

    cfg = load_config(args.config)
    max_new_tokens = args.max_new_tokens or cfg.eval.max_new_tokens
    demo = build_app(cfg, max_new_tokens)
    demo.queue().launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
