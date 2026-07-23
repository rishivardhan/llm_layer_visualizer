"""Unit tests for llm_viz.comparison, using the same tiny real checkpoints
as test_model_runner.py (skipped cleanly if no network)."""
import pytest

from llm_viz.comparison import architecture_metadata_rows, compare_models, final_topk_agreement
from llm_viz.model_runner import ModelRunner

GPT2_TINY = "sshleifer/tiny-gpt2"
QWEN2_TINY = "yujiepan/qwen2-tiny-random"


@pytest.fixture(scope="module")
def gpt2_runner():
    try:
        return ModelRunner(GPT2_TINY)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"could not load {GPT2_TINY} (likely no network): {e}")


@pytest.fixture(scope="module")
def qwen2_runner():
    try:
        return ModelRunner(QWEN2_TINY)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"could not load {QWEN2_TINY} (likely no network): {e}")


def test_compare_models_runs_both_and_measures_timing(gpt2_runner, qwen2_runner):
    result = compare_models("hello world", gpt2_runner, qwen2_runner)
    assert result.run_a.model_name == GPT2_TINY
    assert result.run_b.model_name == QWEN2_TINY
    assert result.latency_a >= 0.0
    assert result.latency_b >= 0.0
    assert result.peak_memory_a >= 0.0
    assert result.peak_memory_b >= 0.0


def test_compare_models_rejects_empty_prompt(gpt2_runner, qwen2_runner):
    with pytest.raises(ValueError):
        compare_models("   ", gpt2_runner, qwen2_runner)


def test_architecture_metadata_rows_handles_gpt2_no_kv_heads(gpt2_runner, qwen2_runner):
    rows = architecture_metadata_rows(gpt2_runner, qwen2_runner)
    kv_row = next(r for r in rows if r[0] == "KV heads")
    assert kv_row[1] == "n/a (MHA)"
    assert kv_row[2] != "n/a (MHA)"
    assert int(kv_row[2]) > 0


def test_final_topk_agreement_is_between_zero_and_one(gpt2_runner, qwen2_runner):
    result = compare_models("hello world", gpt2_runner, qwen2_runner)
    agreement = final_topk_agreement(result)
    assert 0.0 <= agreement <= 1.0
