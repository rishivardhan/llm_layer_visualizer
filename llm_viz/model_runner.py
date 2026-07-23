"""Loads a small local causal LM and runs forward passes while capturing
per-layer internals through non-mutating forward hooks.

Design notes:
  * Model weights are never modified. Hooks only read (`.detach()`) tensors
    that already exist in the forward pass; nothing is added to the graph
    or to the module tree permanently (hooks are removed after each call).
  * `output_hidden_states=True` / `output_attentions=True` already expose
    the residual stream before/after each block and the attention
    probabilities, the same way for every architecture registered in
    `llm_viz.architectures`. Forward hooks are used to additionally
    capture the attention and MLP sub-layer outputs *before* they are
    added back into the residual stream, since HF does not expose those
    directly.
  * Where a decoder block's attention/MLP submodules actually live, and a
    few config field names, differ by model family - that's the only
    architecture-specific part, and it's isolated in
    `llm_viz.architectures.ArchitectureAdapter` rather than scattered
    through this file. Adding a new family means registering one
    `ArchitectureAdapter` subclass there.
  * Everything runs on CPU or CUDA depending on availability; no cloud
    calls are made anywhere in this module.
"""
from __future__ import annotations

import threading
from typing import Iterator, Optional

import numpy as np
import torch

from .architectures import Qwen2Adapter, UnsupportedModelError, get_architecture
from .state import (
    GatedMlpCapture,
    GqaCapture,
    LayerCapture,
    RopeCapture,
    RunCapture,
    TensorStats,
    TokenPrediction,
)
from .utils import (
    clean_token,
    downcast,
    most_changed_indices,
    per_token_delta_norms,
    softmax_topk,
)


class LowMemoryError(RuntimeError):
    """Raised when model loading or a forward pass fails due to running
    out of memory (CPU RAM or CUDA VRAM), instead of letting the raw
    MemoryError/CUDA OOM/RuntimeError propagate as a stack trace."""


_OOM_MESSAGE_MARKERS = ("out of memory", "cuda error: out of memory", "can't allocate memory")


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(marker in msg for marker in _OOM_MESSAGE_MARKERS)
    return False


def _reraise_if_oom(exc: Exception, context: str):
    if _is_oom_error(exc):
        raise LowMemoryError(
            f"Ran out of memory while {context}. Try a smaller model, a shorter "
            f"prompt, or enable 4-bit quantization (requires a CUDA GPU and the "
            f"bitsandbytes package)."
        ) from exc
    raise

# Small, CPU-friendly, publicly available checkpoints across the
# architectures registered in llm_viz.architectures.
SUPPORTED_MODELS = [
    "distilgpt2",
    "gpt2",
    "gpt2-medium",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-Coder-1.5B",
]

__all__ = ["SUPPORTED_MODELS", "ModelRunner", "UnsupportedModelError", "LowMemoryError"]


class ModelRunner:
    def __init__(
        self,
        model_name: str = "distilgpt2",
        device: Optional[str] = None,
        load_in_4bit: bool = False,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.load_in_4bit = load_in_4bit
        self._lock = threading.Lock()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        try:
            if load_in_4bit:
                # Optional path: bitsandbytes has no CPU/Windows wheels in
                # general, so it's imported only here, never at module
                # import time - requirements.txt lists it as an optional
                # extra, not a hard dependency.
                if self.device != "cuda":
                    raise RuntimeError(
                        "4-bit quantization requires a CUDA GPU; the current device is "
                        f"'{self.device}'."
                    )
                try:
                    from transformers import BitsAndBytesConfig
                except ImportError as e:
                    raise RuntimeError(
                        "4-bit quantization requires the optional 'bitsandbytes' package, "
                        "which isn't installed. Install it (CUDA-only) or leave the "
                        "'Load in 4-bit' option off."
                    ) from e
                quant_config = BitsAndBytesConfig(load_in_4bit=True)
                # "eager" attention is required to get real attention-probability
                # tensors back; sdpa/flash implementations silently drop them even
                # when output_attentions=True.
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name, attn_implementation="eager", quantization_config=quant_config
                )
            else:
                # float32 avoids both bf16-on-CPU slowness and bf16 tensors
                # that torch.Tensor.numpy() can't convert directly.
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name, attn_implementation="eager", dtype=torch.float32
                )
        except Exception as e:  # noqa: BLE001 - re-raised as LowMemoryError only if it's actually OOM
            _reraise_if_oom(e, f"loading model '{model_name}'")

        self.model.eval()
        if not load_in_4bit:
            # A bitsandbytes-quantized model is already placed on its
            # target device by from_pretrained; calling .to() on it again
            # raises.
            self.model.to(self.device)

        # Raises UnsupportedModelError if this model's architecture isn't
        # registered - see llm_viz/architectures.py.
        self.arch = get_architecture(self.model)
        self.blocks = self.arch.get_blocks(self.model)

        self.num_layers = len(self.blocks)
        self.num_heads = self.arch.get_num_heads(self.model.config)
        self.hidden_size = self.arch.get_hidden_size(self.model.config)
        self.intermediate_size = self.arch.get_intermediate_size(self.model.config)

    # ------------------------------------------------------------------ #
    # Hooks
    # ------------------------------------------------------------------ #
    def _register_hooks(self):
        """Attach read-only forward hooks on each block's attention and MLP
        submodules (as located by the architecture adapter). Returns
        (captured_dict, handles); caller must remove the handles when
        done.

        For Qwen2 specifically, also hooks each MLP's gate_proj/up_proj
        (down_proj's output is already captured by the generic MLP hook
        above) and the model-level rotary embedding module, so the caller
        can build GatedMlpCapture/RopeCapture. This is purely additive -
        GPT-2 (and any future non-Qwen2 architecture) attaches none of
        these extra hooks."""
        captured = {"attn_output": {}, "mlp_output": {}}
        handles = []

        def make_attn_hook(i):
            def hook(module, inp, out):
                out_tensor = out[0] if isinstance(out, tuple) else out
                captured["attn_output"][i] = out_tensor.detach().to("cpu")
            return hook

        def make_mlp_hook(i):
            def hook(module, inp, out):
                out_tensor = out[0] if isinstance(out, tuple) else out
                captured["mlp_output"][i] = out_tensor.detach().to("cpu")
            return hook

        for i, block in enumerate(self.blocks):
            handles.append(self.arch.get_attn(block).register_forward_hook(make_attn_hook(i)))
            handles.append(self.arch.get_mlp(block).register_forward_hook(make_mlp_hook(i)))

        if isinstance(self.arch, Qwen2Adapter):
            captured["gate_output"] = {}
            captured["up_output"] = {}
            captured["rope"] = {}

            def make_gate_hook(i):
                def hook(module, inp, out):
                    captured["gate_output"][i] = out.detach().to("cpu")
                return hook

            def make_up_hook(i):
                def hook(module, inp, out):
                    captured["up_output"][i] = out.detach().to("cpu")
                return hook

            def rope_hook(module, inp, out):
                cos, sin = out
                captured["rope"]["cos"] = cos.detach().to("cpu")
                captured["rope"]["sin"] = sin.detach().to("cpu")

            for i, block in enumerate(self.blocks):
                mlp = self.arch.get_mlp(block)
                handles.append(self.arch.get_gate_proj(mlp).register_forward_hook(make_gate_hook(i)))
                handles.append(self.arch.get_up_proj(mlp).register_forward_hook(make_up_hook(i)))

            rotary_emb = getattr(self.model.model, "rotary_emb", None)
            if rotary_emb is not None:
                handles.append(rotary_emb.register_forward_hook(rope_hook))

        return captured, handles

    # ------------------------------------------------------------------ #
    # Core forward pass + capture
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _run(self, input_ids: torch.Tensor, top_k: int = 5) -> RunCapture:
        """input_ids: LongTensor of shape (1, seq_len) already on the right
        device."""
        seq_len = input_ids.shape[1]
        if seq_len == 0:
            raise ValueError("Tokenized prompt is empty.")

        captured, handles = self._register_hooks()
        try:
            try:
                with self._lock:
                    outputs = self.model(
                        input_ids=input_ids,
                        output_hidden_states=True,
                        output_attentions=True,
                    )
            except Exception as e:  # noqa: BLE001 - re-raised as LowMemoryError only if it's actually OOM
                _reraise_if_oom(e, "running the forward pass")
        finally:
            for h in handles:
                h.remove()

        hidden_states = [hs[0].to("cpu").float().numpy() for hs in outputs.hidden_states]
        attentions = [a[0].to("cpu").float().numpy() for a in outputs.attentions]

        token_ids = input_ids[0].tolist()
        tokens = [clean_token(t) for t in self.tokenizer.convert_ids_to_tokens(token_ids)]

        embeddings = downcast(hidden_states[0])
        embed_stats = TensorStats.from_array(embeddings)

        final_norm = self.arch.get_final_norm(self.model)
        lm_head = self.arch.get_lm_head(self.model)

        is_qwen2 = isinstance(self.arch, Qwen2Adapter)
        rope_capture = None
        if is_qwen2 and "cos" in captured.get("rope", {}):
            head_dim = self.arch.get_head_dim(self.model.config)
            rope_capture = RopeCapture(
                cos=downcast(captured["rope"]["cos"][0].numpy()),
                sin=downcast(captured["rope"]["sin"][0].numpy()),
                theta=self.arch.get_rope_theta(self.model.config),
                head_dim=head_dim,
            )

        layers = []
        for i in range(self.num_layers):
            h_in = downcast(hidden_states[i])
            h_out = downcast(hidden_states[i + 1])
            attn_w = downcast(attentions[i])
            attn_out = downcast(captured["attn_output"][i][0].numpy())
            mlp_out = downcast(captured["mlp_output"][i][0].numpy())

            delta = per_token_delta_norms(h_in, h_out)

            # "Logit lens": decode what the model would predict if
            # generation stopped right after this layer.
            h_out_t = torch.from_numpy(h_out).to(self.device)
            layer_logits = lm_head(final_norm(h_out_t))[-1].to("cpu").float().numpy()
            topk = softmax_topk(layer_logits, self.tokenizer, k=top_k)
            topk_preds = [TokenPrediction(t, p, tid) for tid, t, p in topk]

            gated_mlp = None
            gqa = None
            if is_qwen2:
                mlp = self.arch.get_mlp(self.blocks[i])
                act_fn = self.arch.get_activation_fn(mlp)
                gate_out = captured["gate_output"][i][0].numpy()
                up_out = captured["up_output"][i][0].numpy()
                # Recompute the intermediate activation/product in numpy
                # from the hooked gate_proj/up_proj outputs, rather than a
                # forward-pre-hook on down_proj, using the exact formula in
                # Qwen2MLP.forward: down_proj(act_fn(gate_proj(x)) * up_proj(x)).
                activated_gate = act_fn(torch.from_numpy(gate_out)).numpy()
                gated_product = activated_gate * up_out
                gated_mlp = GatedMlpCapture(
                    gate_output=downcast(gate_out),
                    up_output=downcast(up_out),
                    activated_gate=downcast(activated_gate),
                    gated_product=downcast(gated_product),
                    down_output=mlp_out,
                )
                gqa = GqaCapture(
                    num_heads=self.num_heads,
                    num_kv_heads=self.arch.get_num_kv_heads(self.model.config),
                    num_kv_groups=self.arch.get_num_kv_groups(self.model.config),
                )

            changed_idx = most_changed_indices(delta, top_n=min(3, seq_len))
            changed_desc = ", ".join(f"'{tokens[j]}' (Δ={delta[j]:.2f})" for j in changed_idx)
            explanation = (
                f"Layer {i}: read the residual stream ({h_in.shape[0]} tokens x "
                f"{h_in.shape[1]} dims), mixed information across positions with "
                f"{self.num_heads}-head self-attention, then applied a position-wise "
                f"MLP ({self.hidden_size}->{self.intermediate_size}->{self.hidden_size}). "
                f"Most-changed token(s): {changed_desc}. If generation stopped here, the "
                f"top next-token guess would be '{topk_preds[0].token}' "
                f"({topk_preds[0].prob:.1%})."
            )

            layers.append(
                LayerCapture(
                    index=i,
                    input_hidden=h_in,
                    output_hidden=h_out,
                    attn_weights=attn_w,
                    attn_output=attn_out,
                    mlp_output=mlp_out,
                    input_stats=TensorStats.from_array(h_in),
                    output_stats=TensorStats.from_array(h_out),
                    token_change_norms=downcast(delta),
                    topk_tokens=topk_preds,
                    explanation=explanation,
                    gated_mlp=gated_mlp,
                    gqa=gqa,
                )
            )

        final_logits = outputs.logits[0, -1].to("cpu").float().numpy()
        final_topk = [
            TokenPrediction(t, p, tid) for tid, t, p in softmax_topk(final_logits, self.tokenizer, k=top_k)
        ]

        return RunCapture(
            prompt=self.tokenizer.decode(token_ids),
            model_name=self.model_name,
            tokens=tokens,
            token_ids=token_ids,
            embeddings=embeddings,
            embed_stats=embed_stats,
            layers=layers,
            final_topk=final_topk,
            num_heads=self.num_heads,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            rope=rope_capture,
        )

    def analyze(self, prompt: str, top_k: int = 5) -> RunCapture:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        return self._run(inputs["input_ids"], top_k=top_k)

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 20,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 5,
    ) -> Iterator[RunCapture]:
        """Yield one RunCapture per generated token. Re-runs the full
        forward pass (with capture) at every step, which is O(n^2) in
        sequence length but keeps the implementation simple and correct;
        acceptable for the short demo sequences this UI targets."""
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"][0].tolist()
        eos_id = self.tokenizer.eos_token_id

        for _ in range(max_new_tokens):
            input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
            capture = self._run(input_ids, top_k=top_k)
            preds = capture.final_topk

            if do_sample:
                weights = np.array([p.prob for p in preds], dtype=np.float64)
                weights = np.power(weights, 1.0 / max(temperature, 1e-4))
                weights = weights / weights.sum()
                choice = int(np.random.choice(len(preds), p=weights))
            else:
                choice = 0

            next_id = preds[choice].token_id
            ids.append(next_id)
            capture.prompt = self.tokenizer.decode(ids)
            yield capture

            if eos_id is not None and next_id == eos_id:
                break
