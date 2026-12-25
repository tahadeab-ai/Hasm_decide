"""Training utilities for Hasm_decide (executed on Kaggle GPU, never locally)."""

from __future__ import annotations


def assert_token_ids_in_vocab(input_ids, vocab_size: int, context: str = "") -> None:
    """CPU pre-flight safety assertion preventing CUDA device-side asserts."""
    min_id = int(input_ids.min())
    max_id = int(input_ids.max())
    if min_id < 0 or max_id >= int(vocab_size):
        raise ValueError(
            f"Tokenizer/encoder vocab mismatch{f' ({context})' if context else ''}: "
            f"token id range [{min_id}, {max_id}] outside [0, {vocab_size - 1}]"
        )
