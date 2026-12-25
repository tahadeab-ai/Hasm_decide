"""Unit tests for CPU tokenizer/encoder vocab_size pre-flight assertion."""

from __future__ import annotations

import numpy as np
import pytest

from hasm_decide.training import assert_token_ids_in_vocab


def test_assert_token_ids_in_vocab_passes_valid() -> None:
    arr = np.array([[0, 42, 63999]])
    assert_token_ids_in_vocab(arr, vocab_size=64000, context="unit")


def test_assert_token_ids_in_vocab_catches_oob_high() -> None:
    arr = np.array([[0, 128, 250123]])
    with pytest.raises(ValueError, match="vocab mismatch"):
        assert_token_ids_in_vocab(arr, vocab_size=64000, context="mmbert_into_silma")


def test_assert_token_ids_in_vocab_catches_negative() -> None:
    arr = np.array([[-1, 5, 10]])
    with pytest.raises(ValueError, match="vocab mismatch"):
        assert_token_ids_in_vocab(arr, vocab_size=64000, context="neg")
