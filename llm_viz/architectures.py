"""Architecture adapters: the small, model-family-specific glue that tells
`ModelRunner` where a given causal LM keeps its decoder blocks, each
block's attention/MLP submodules, the final norm, and the LM head - plus a
couple of config field names that differ by family.

Everything else in model_runner.py (hook registration, hidden-state
capture via output_hidden_states/output_attentions, the logit lens,
generation) is architecture-agnostic and written once; it only calls back
into whichever `Architecture` matches the loaded model's `config.model_type`.

To add a new family: write one `Architecture` below (see GPT2/QWEN2 for the
shape) and register it in `_REGISTRY`. If the family doesn't do the usual
pre-norm "residual = x; x = x + attn(norm(x)); x = x + mlp(norm(x))" block
shape, `build_transform_steps` in viz.py (which assumes exactly that) will
need a look too.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


class UnsupportedModelError(RuntimeError):
    """Raised when a requested model's architecture isn't registered here,
    so ModelRunner has no idea where to attach hooks or find the LM head."""


@dataclass(frozen=True)
class Architecture:
    name: str
    get_blocks: Callable  # (model) -> list[decoder-block modules], in order
    get_attn: Callable  # (block) -> attention submodule
    get_mlp: Callable  # (block) -> MLP submodule
    get_final_norm: Callable  # (model) -> final norm module (applied before LM head)
    get_lm_head: Callable  # (model) -> LM head module
    get_num_heads: Callable  # (config) -> int
    get_hidden_size: Callable  # (config) -> int
    get_intermediate_size: Callable  # (config) -> int


GPT2 = Architecture(
    name="gpt2",
    get_blocks=lambda model: list(model.transformer.h),
    get_attn=lambda block: block.attn,
    get_mlp=lambda block: block.mlp,
    get_final_norm=lambda model: model.transformer.ln_f,
    get_lm_head=lambda model: model.lm_head,
    get_num_heads=lambda config: config.n_head,
    get_hidden_size=lambda config: config.n_embd,
    get_intermediate_size=lambda config: getattr(config, "n_inner", None) or 4 * config.n_embd,
)

QWEN2 = Architecture(
    name="qwen2",
    get_blocks=lambda model: list(model.model.layers),
    get_attn=lambda block: block.self_attn,
    get_mlp=lambda block: block.mlp,
    get_final_norm=lambda model: model.model.norm,
    get_lm_head=lambda model: model.lm_head,
    get_num_heads=lambda config: config.num_attention_heads,
    get_hidden_size=lambda config: config.hidden_size,
    get_intermediate_size=lambda config: config.intermediate_size,
)

_REGISTRY = {
    "gpt2": GPT2,
    "qwen2": QWEN2,
}


def supported_architecture_names() -> list:
    return sorted(_REGISTRY)


def get_architecture(model) -> Architecture:
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    arch = _REGISTRY.get(model_type)
    if arch is None:
        raise UnsupportedModelError(
            f"Model type '{model_type}' isn't supported for layer introspection. "
            f"Supported architectures: {', '.join(supported_architecture_names())}."
        )
    return arch
