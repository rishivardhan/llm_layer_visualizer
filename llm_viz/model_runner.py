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
    `llm_viz.architectures.Architecture` rather than scattered through this
    file. Adding a new family means registering one `Architecture` there.
  * Everything runs on CPU or CUDA depending on availability; no cloud
    calls are made anywhere in this module.
"""
from __future__ import annotations

import threading
from typing import Iterator, Optional

import numpy as np
import torch

from .architectures import UnsupportedModelError, get_architecture
from .state import LayerCapture, RunCapture, TensorStats, TokenPrediction
from .utils import (
    clean_token,
    downcast,
    most_changed_indices,
    per_token_delta_norms,
    softmax_topk,
)

# Small, CPU-friendly, publicly available checkpoints across the
# architectures registered in llm_viz.architectures.
SUPPORTED_MODELS = [
    "distilgpt2",
    "gpt2",
    "gpt2-medium",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-Coder-1.5B",
]

__all__ = ["SUPPORTED_MODELS", "ModelRunner", "UnsupportedModelError"]


class ModelRunner:
    def __init__(self, model_name: str = "distilgpt2", device: Optional[str] = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # "eager" attention is required to get real attention-probability
        # tensors back; sdpa/flash implementations silently drop them even
        # when output_attentions=True. float32 avoids both bf16-on-CPU slowness
        # and bf16 tensors that torch.Tensor.numpy() can't convert directly.
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, attn_implementation="eager", dtype=torch.float32
        )
        self.model.eval()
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
        done."""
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
            with self._lock:
                outputs = self.model(
                    input_ids=input_ids,
                    output_hidden_states=True,
                    output_attentions=True,
                )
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
