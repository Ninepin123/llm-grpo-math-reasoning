"""Regenerate notebooks/kaggle_runner.ipynb with the nbformat library.

Run from the repo root::

    python scripts/generate_kaggle_notebook.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

REPO = "llm-grpo-math-reasoning"
PKG = "grpo_math"
KAGGLE_RUN_NAME = "kaggle-qwen2.5-1.5b"

INTRO = f"""\
# GRPO Math Reasoning — Kaggle runner

This notebook runs the full pipeline (**{PKG}**) on a Kaggle GPU.

1. Enable a **GPU T4 x2** (or P100) accelerator in *Settings → Accelerator* before running.
2. The notebook clones the repo, installs the package, and runs
   `python -m {PKG}.pipeline --config configs/kaggle.yaml`, i.e.
   GSM8K data prep → base eval → SFT baseline → SFT eval → GRPO training → GRPO eval → report.
3. Expected wall-clock on a single T4: a few hours (SFT ~15 min + GRPO ~2-3 h + evals).
   Reduce `grpo.max_steps` in `configs/kaggle.yaml` for a quicker pass.

Results land in `reports/{KAGGLE_RUN_NAME}/` (`results.md`, metrics JSON, prediction
samples, loss/reward curves).
"""

CLOSING_NOTE = f"""\
Everything is saved under `outputs/{KAGGLE_RUN_NAME}/` (adapters, full predictions) and
`reports/{KAGGLE_RUN_NAME}/` (committable artifacts). The cell below renders
`reports/{KAGGLE_RUN_NAME}/results.md` inline.
"""


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.cells = [
        nbf.v4.new_markdown_cell(INTRO),
        nbf.v4.new_code_cell(f"!git clone https://github.com/Ninepin123/{REPO}.git"),
        nbf.v4.new_code_cell(f"%cd {REPO}"),
        nbf.v4.new_code_cell("!pip install -q -e ."),
        nbf.v4.new_code_cell(f"!python -m {PKG}.pipeline --config configs/kaggle.yaml"),
        nbf.v4.new_markdown_cell(CLOSING_NOTE),
        nbf.v4.new_code_cell(
            "from IPython.display import Markdown, display\n"
            "\n"
            f"display(Markdown(filename='reports/{KAGGLE_RUN_NAME}/results.md'))"
        ),
    ]
    return nb


def main() -> None:
    out_path = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_runner.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    nbf.validate(nb)
    with open(out_path, "w", encoding="utf-8") as fh:
        nbf.write(nb, fh)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
