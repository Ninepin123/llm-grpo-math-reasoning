"""grpo_math: GRPO reinforcement learning with verifiable rewards on GSM8K.

The package fine-tunes a small instruction-tuned LLM for grade-school math
reasoning with TRL's GRPO trainer, and benchmarks the result against the base
model and a supervised fine-tuning (SFT) baseline.

Heavy dependencies (torch / transformers / trl / peft / datasets) are imported
lazily inside the functions that need them, so that lightweight modules such as
:mod:`grpo_math.rewards` and :mod:`grpo_math.config` can be used (and tested)
without pulling in the training stack.
"""

from __future__ import annotations

import logging

__version__ = "0.1.0"

__all__ = ["__version__", "setup_logging"]


def setup_logging(level: int = logging.INFO) -> None:
    """Configure concise root logging used by every CLI entry point."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
