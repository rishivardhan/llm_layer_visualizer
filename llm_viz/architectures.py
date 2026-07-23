"""Architecture adapters: the small, model-family-specific glue that tells
`ModelRunner` where a given causal LM keeps its decoder blocks, each
block's attention/MLP submodules, the final norm, and the LM head - plus a
couple of config field names that differ by family.

Everything else in model_runner.py (hook registration, hidden-state
capture via output_hidden_states/output_attentions, the logit lens,
generation) is architecture-agnostic and written once; it only calls back
into whichever `ArchitectureAdapter` matches the loaded model's
`config.model_type`.

Adapters are a class hierarchy (not a dataclass-of-lambdas) so that a
family with extra structure - Qwen2's grouped-query attention, RoPE, and
gated MLP - can expose additional methods beyond the shared base surface
without contorting the other families' adapters. `ArchitectureAdapter` is
the abstract base; `GPT2Adapter`/`Qwen2Adapter` are singletons registered
in `_REGISTRY` and returned by `get_architecture(model)`.

To add a new family: write one `ArchitectureAdapter` subclass below (see
GPT2Adapter for the minimal shape) and register an instance in `_REGISTRY`.
If the family doesn't do the usual pre-norm "residual = x; x = x +
attn(norm(x)); x = x + mlp(norm(x))" block shape, `build_transform_steps`
in viz.py (which assumes exactly that) will need a look too.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class UnsupportedModelError(RuntimeError):
    """Raised when a requested model's architecture isn't registered here,
    so ModelRunner has no idea where to attach hooks or find the LM head."""


class ArchitectureAdapter(ABC):
    """Abstract base for one model family's structural accessors.

    Subclasses implement these as plain methods (not lambda fields) so a
    family can add extra methods - see `Qwen2Adapter` - without changing
    this shared surface. Instances are stateless singletons; `name` keys
    the registry and is what `ModelRunner`/tests compare against
    `config.model_type`.
    """

    name: str

    @abstractmethod
    def get_blocks(self, model) -> list:
        """(model) -> list[decoder-block modules], in order."""

    @abstractmethod
    def get_attn(self, block):
        """(block) -> attention submodule."""

    @abstractmethod
    def get_mlp(self, block):
        """(block) -> MLP submodule."""

    @abstractmethod
    def get_final_norm(self, model):
        """(model) -> final norm module (applied before the LM head)."""

    @abstractmethod
    def get_lm_head(self, model):
        """(model) -> LM head module."""

    @abstractmethod
    def get_num_heads(self, config) -> int:
        """(config) -> number of attention (query) heads."""

    @abstractmethod
    def get_hidden_size(self, config) -> int:
        """(config) -> residual-stream / embedding dimension."""

    @abstractmethod
    def get_intermediate_size(self, config) -> int:
        """(config) -> MLP hidden-layer width."""


class GPT2Adapter(ArchitectureAdapter):
    name = "gpt2"

    def get_blocks(self, model) -> list:
        return list(model.transformer.h)

    def get_attn(self, block):
        return block.attn

    def get_mlp(self, block):
        return block.mlp

    def get_final_norm(self, model):
        return model.transformer.ln_f

    def get_lm_head(self, model):
        return model.lm_head

    def get_num_heads(self, config) -> int:
        return config.n_head

    def get_hidden_size(self, config) -> int:
        return config.n_embd

    def get_intermediate_size(self, config) -> int:
        return getattr(config, "n_inner", None) or 4 * config.n_embd


class Qwen2Adapter(ArchitectureAdapter):
    """Qwen2 uses grouped-query attention (fewer KV heads than query heads,
    each KV head shared by a group of query heads), RoPE position encoding,
    and a gated MLP (`down_proj(act_fn(gate_proj(x)) * up_proj(x))`) instead
    of GPT-2's single dense MLP - see `Qwen2MLP.forward` /
    `Qwen2Attention.forward` in `transformers.models.qwen2.modeling_qwen2`.
    The extra accessors below expose that structure for
    `model_runner.py`'s Qwen2-specific hooks and `viz.py`'s Qwen2-specific
    plots; GPT2Adapter has no equivalents since GPT-2 has none of this.
    """

    name = "qwen2"

    def get_blocks(self, model) -> list:
        return list(model.model.layers)

    def get_attn(self, block):
        return block.self_attn

    def get_mlp(self, block):
        return block.mlp

    def get_final_norm(self, model):
        return model.model.norm

    def get_lm_head(self, model):
        return model.lm_head

    def get_num_heads(self, config) -> int:
        return config.num_attention_heads

    def get_hidden_size(self, config) -> int:
        return config.hidden_size

    def get_intermediate_size(self, config) -> int:
        return config.intermediate_size

    def get_num_kv_heads(self, config) -> int:
        return config.num_key_value_heads

    def get_head_dim(self, config) -> int:
        return getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads

    def get_num_kv_groups(self, config) -> int:
        """Number of query heads sharing each KV head
        (`Qwen2Attention.num_key_value_groups`)."""
        return config.num_attention_heads // config.num_key_value_heads

    def get_rope_theta(self, config) -> float:
        """Newer `transformers` versions (>=4.55-ish) nest this under
        `config.rope_parameters['rope_theta']`; older ones expose a plain
        `config.rope_theta`. Both are checked since either may be loaded."""
        rope_params = getattr(config, "rope_parameters", None)
        if rope_params and "rope_theta" in rope_params:
            return float(rope_params["rope_theta"])
        return float(getattr(config, "rope_theta", 10000.0))

    def get_gate_proj(self, mlp):
        return mlp.gate_proj

    def get_up_proj(self, mlp):
        return mlp.up_proj

    def get_down_proj(self, mlp):
        return mlp.down_proj

    def get_activation_fn(self, mlp):
        """The gate activation (`Qwen2MLP.act_fn`, e.g. SiLU) - needed to
        recompute the gated-MLP intermediate product from hooked
        gate_proj/up_proj outputs without a forward-pre-hook."""
        return mlp.act_fn


_REGISTRY = {
    "gpt2": GPT2Adapter(),
    "qwen2": Qwen2Adapter(),
}


def supported_architecture_names() -> list:
    return sorted(_REGISTRY)


def get_architecture(model) -> ArchitectureAdapter:
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    arch = _REGISTRY.get(model_type)
    if arch is None:
        raise UnsupportedModelError(
            f"Model type '{model_type}' isn't supported for layer introspection. "
            f"Supported architectures: {', '.join(supported_architecture_names())}."
        )
    return arch
