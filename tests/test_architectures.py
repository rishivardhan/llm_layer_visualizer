"""Unit tests for the architecture registry, using lightweight fake model
objects instead of real checkpoints - these just check the accessor wiring
(where each adapter looks for blocks/attn/mlp/norm/head/config fields), not
model correctness, so they run instantly with no network or torch model
loading involved."""
from types import SimpleNamespace

import pytest

from llm_viz.architectures import GPT2, QWEN2, UnsupportedModelError, get_architecture, supported_architecture_names


def test_supported_architecture_names():
    assert supported_architecture_names() == ["gpt2", "qwen2"]


def test_get_architecture_dispatches_gpt2():
    model = SimpleNamespace(config=SimpleNamespace(model_type="gpt2"))
    assert get_architecture(model) is GPT2


def test_get_architecture_dispatches_qwen2():
    model = SimpleNamespace(config=SimpleNamespace(model_type="qwen2"))
    assert get_architecture(model) is QWEN2


def test_get_architecture_unknown_type_raises_with_supported_list():
    model = SimpleNamespace(config=SimpleNamespace(model_type="bert"))
    with pytest.raises(UnsupportedModelError, match="gpt2.*qwen2|qwen2.*gpt2"):
        get_architecture(model)


def test_get_architecture_missing_config_raises():
    model = SimpleNamespace()
    with pytest.raises(UnsupportedModelError):
        get_architecture(model)


def _fake_gpt2_model():
    block = SimpleNamespace(attn="ATTN", mlp="MLP")
    model = SimpleNamespace(
        transformer=SimpleNamespace(h=[block, block], ln_f="LN_F"),
        lm_head="LM_HEAD",
    )
    config = SimpleNamespace(n_head=12, n_embd=768, n_inner=3072)
    return model, config


def test_gpt2_adapter_accessors():
    model, config = _fake_gpt2_model()
    assert GPT2.get_blocks(model) == list(model.transformer.h)
    block = GPT2.get_blocks(model)[0]
    assert GPT2.get_attn(block) == "ATTN"
    assert GPT2.get_mlp(block) == "MLP"
    assert GPT2.get_final_norm(model) == "LN_F"
    assert GPT2.get_lm_head(model) == "LM_HEAD"
    assert GPT2.get_num_heads(config) == 12
    assert GPT2.get_hidden_size(config) == 768
    assert GPT2.get_intermediate_size(config) == 3072


def test_gpt2_adapter_intermediate_size_falls_back_when_n_inner_is_none():
    config = SimpleNamespace(n_head=12, n_embd=768, n_inner=None)
    assert GPT2.get_intermediate_size(config) == 768 * 4


def _fake_qwen2_model():
    block = SimpleNamespace(self_attn="SELF_ATTN", mlp="MLP")
    model = SimpleNamespace(
        model=SimpleNamespace(layers=[block, block], norm="NORM"),
        lm_head="LM_HEAD",
    )
    config = SimpleNamespace(num_attention_heads=14, hidden_size=896, intermediate_size=4864)
    return model, config


def test_qwen2_adapter_accessors():
    model, config = _fake_qwen2_model()
    assert QWEN2.get_blocks(model) == list(model.model.layers)
    block = QWEN2.get_blocks(model)[0]
    assert QWEN2.get_attn(block) == "SELF_ATTN"
    assert QWEN2.get_mlp(block) == "MLP"
    assert QWEN2.get_final_norm(model) == "NORM"
    assert QWEN2.get_lm_head(model) == "LM_HEAD"
    assert QWEN2.get_num_heads(config) == 14
    assert QWEN2.get_hidden_size(config) == 896
    assert QWEN2.get_intermediate_size(config) == 4864
