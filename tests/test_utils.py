import numpy as np
import pytest

from llm_viz.state import TensorStats
from llm_viz.utils import (
    clean_token,
    most_changed_indices,
    per_token_delta_norms,
)


def test_clean_token_replaces_gpt2_space_marker():
    assert clean_token("Ġhello") == " hello"


def test_clean_token_empty_becomes_placeholder():
    assert clean_token("") == "<empty>"


def test_tensor_stats_from_array():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    stats = TensorStats.from_array(arr)
    assert stats.shape == (2, 2)
    assert stats.mean == pytest.approx(2.5)
    assert stats.min == pytest.approx(1.0)
    assert stats.max == pytest.approx(4.0)


def test_per_token_delta_norms_zero_when_unchanged():
    arr = np.random.randn(4, 8).astype(np.float32)
    deltas = per_token_delta_norms(arr, arr)
    assert np.allclose(deltas, 0.0)


def test_per_token_delta_norms_shape_mismatch_raises():
    a = np.zeros((3, 4))
    b = np.zeros((3, 5))
    with pytest.raises(ValueError):
        per_token_delta_norms(a, b)


def test_most_changed_indices_orders_descending():
    deltas = np.array([0.1, 5.0, 2.0, 0.0])
    assert most_changed_indices(deltas, top_n=2) == [1, 2]
