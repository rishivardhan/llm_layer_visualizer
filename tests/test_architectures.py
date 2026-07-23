"""Unit tests for the architecture adapter registry, using lightweight
fake model objects instead of real checkpoints - these just check the
accessor wiring (where each adapter looks for blocks/attn/mlp/norm/head/
config fields), not model correctness, so they run instantly with no
network or torch model loading involved."""
from types import SimpleNamespace

import pytest

from llm_viz.architectures import (
    ArchitectureAdapter,
    GPT2Adapter,
    Qwen2Adapter,
    UnsupportedModelError,
    get_architecture,
    supported_architecture_names,
)


def test_supported_architecture_names():
    assert supported_architecture_names() == ["gpt2", "qwen2"]


def test_get_architecture_dispatches_gpt2():
    model = SimpleNamespace(config=SimpleNamespace(model_type="gpt2"))
    arch = get_architecture(model)
    assert isinstance(arch, GPT2Adapter)
    assert arch.name == "gpt2"


def test_get_architecture_dispatches_qwen2():
    model = SimpleNamespace(config=SimpleNamespace(model_type="qwen2"))
    arch = get_architecture(model)
    assert isinstance(arch, Qwen2Adapter)
    assert arch.name == "qwen2"


def test_get_architecture_unknown_type_raises_with_supported_list():
    model = SimpleNamespace(config=SimpleNamespace(model_type="bert"))
    with pytest.raises(UnsupportedModelError, match="gpt2.*qwen2|qwen2.*gpt2"):
        get_architecture(model)


def test_get_architecture_missing_config_raises():
    model = SimpleNamespace()
    with pytest.raises(UnsupportedModelError):
        get_architecture(model)


def test_architecture_adapter_is_abstract():
    with pytest.raises(TypeError):
        ArchitectureAdapter()


def _fake_gpt2_model():
    block = SimpleNamespace(attn="ATTN", mlp="MLP")
    model = SimpleNamespace(
        transformer=SimpleNamespace(h=[block, block], ln_f="LN_F"),
        lm_head="LM_HEAD",
    )
    config = SimpleNamespace(n_head=12, n_embd=768, n_inner=3072)
    return model, config


def test_gpt2_adapter_accessors():
    gpt2 = GPT2Adapter()
    model, config = _fake_gpt2_model()
    assert gpt2.get_blocks(model) == list(model.transformer.h)
    block = gpt2.get_blocks(model)[0]
    assert gpt2.get_attn(block) == "ATTN"
    assert gpt2.get_mlp(block) == "MLP"
    assert gpt2.get_final_norm(model) == "LN_F"
    assert gpt2.get_lm_head(model) == "LM_HEAD"
    assert gpt2.get_num_heads(config) == 12
    assert gpt2.get_hidden_size(config) == 768
    assert gpt2.get_intermediate_size(config) == 3072


def test_gpt2_adapter_intermediate_size_falls_back_when_n_inner_is_none():
    gpt2 = GPT2Adapter()
    config = SimpleNamespace(n_head=12, n_embd=768, n_inner=None)
    assert gpt2.get_intermediate_size(config) == 768 * 4


def _fake_qwen2_model():
    block = SimpleNamespace(self_attn="SELF_ATTN", mlp="MLP")
    model = SimpleNamespace(
        model=SimpleNamespace(layers=[block, block], norm="NORM"),
        lm_head="LM_HEAD",
    )
    config = SimpleNamespace(
        num_attention_heads=14,
        num_key_value_heads=2,
        hidden_size=896,
        intermediate_size=4864,
        rope_parameters={"rope_theta": 1000000.0},
    )
    return model, config


def test_qwen2_adapter_accessors():
    qwen2 = Qwen2Adapter()
    model, config = _fake_qwen2_model()
    assert qwen2.get_blocks(model) == list(model.model.layers)
    block = qwen2.get_blocks(model)[0]
    assert qwen2.get_attn(block) == "SELF_ATTN"
    assert qwen2.get_mlp(block) == "MLP"
    assert qwen2.get_final_norm(model) == "NORM"
    assert qwen2.get_lm_head(model) == "LM_HEAD"
    assert qwen2.get_num_heads(config) == 14
    assert qwen2.get_hidden_size(config) == 896
    assert qwen2.get_intermediate_size(config) == 4864


def test_qwen2_adapter_gqa_accessors():
    qwen2 = Qwen2Adapter()
    _, config = _fake_qwen2_model()
    assert qwen2.get_num_kv_heads(config) == 2
    assert qwen2.get_num_kv_groups(config) == 7  # 14 query heads / 2 kv heads


def test_qwen2_adapter_head_dim_falls_back_to_hidden_over_heads():
    qwen2 = Qwen2Adapter()
    config = SimpleNamespace(hidden_size=896, num_attention_heads=14, head_dim=None)
    assert qwen2.get_head_dim(config) == 896 // 14


def test_qwen2_adapter_head_dim_uses_explicit_value_when_present():
    qwen2 = Qwen2Adapter()
    config = SimpleNamespace(hidden_size=896, num_attention_heads=14, head_dim=64)
    assert qwen2.get_head_dim(config) == 64


def test_qwen2_adapter_rope_theta_from_rope_parameters():
    qwen2 = Qwen2Adapter()
    _, config = _fake_qwen2_model()
    assert qwen2.get_rope_theta(config) == 1000000.0


def test_qwen2_adapter_rope_theta_falls_back_to_flat_attribute():
    qwen2 = Qwen2Adapter()
    config = SimpleNamespace(rope_theta=10000.0)
    assert qwen2.get_rope_theta(config) == 10000.0


def test_qwen2_adapter_mlp_submodule_accessors():
    qwen2 = Qwen2Adapter()
    mlp = SimpleNamespace(gate_proj="GATE", up_proj="UP", down_proj="DOWN", act_fn="ACT")
    assert qwen2.get_gate_proj(mlp) == "GATE"
    assert qwen2.get_up_proj(mlp) == "UP"
    assert qwen2.get_down_proj(mlp) == "DOWN"
    assert qwen2.get_activation_fn(mlp) == "ACT"
