# Story Brief: LLM Layer Visualizer

Generated: 2026-07-21. Source: `publishing/research/project-analysis.md`.

## Motivation

[INTERPRETATION] Inferred from the problem statement, not from an author
anecdote (author-notes.md is empty): understanding what a transformer does
internally to a prompt normally means writing one-off scripts against
`output_hidden_states`/`output_attentions` for a specific model. This
project turns that inspection into a reusable, interactive tool that works
across any registered model family rather than one hardcoded checkpoint.

## Problem

[VERIFIED] The tool exists to make a transformer's internal processing —
tokenization, embeddings, each block's attention/MLP/residual update, the
LM head, and generation — visible and steppable, live, for a prompt the
user types in. (`README.md:3-6`)

[VERIFIED] It is explicitly scoped to run entirely locally (CPU or GPU) via
Hugging Face Transformers, with no API keys and no network calls beyond
the one-time Hugging Face Hub model download. (`README.md:8-10`)

## What was built

[VERIFIED] A Gradio app (`app.py`, 557 lines) with two tabs:

- **Layer Inspector** — full internals for models registered in
  `llm_viz/architectures.py` (GPT-2 family and Qwen2 today): pipeline view,
  per-layer input/output tensor stats, most-changed-token chart, attention
  heatmap (mean or per-head), hidden-state evolution across layers for a
  chosen token, logit-lens top-k predictions per layer, plain-English
  per-layer explanation, step controls (prev/next/slider/play-pause), live
  token-by-token generation, and an opt-in raw-tensor view. (`README.md:31-58`)
- **Ollama Quick Test** — an intentionally separate "black box" tab against
  any model pulled via Ollama: model list from `GET /api/tags`, streaming
  generation from `POST /api/generate`, load/throughput diagnostics from
  Ollama's own timing data, and best-effort next-token alternatives via the
  OpenAI-compatible `/v1/completions` endpoint if the server version
  supports `logprobs`. (`README.md:80-114`)

[VERIFIED] The core design isolates the one part that's genuinely
model-family-specific — where a model keeps its decoder blocks, attention/
MLP submodules, final norm, and LM head — behind a small `Architecture`
adapter (`llm_viz/architectures.py`), so `model_runner.py` and everything
downstream (hooks, hidden-state capture, logit lens, generation) is written
once and is architecture-agnostic. Adding a new model family means writing
one more `Architecture` entry, not touching `model_runner.py`.
(`llm_viz/architectures.py:1-16`, `README.md:76-78, 127-138`)

[VERIFIED] Internals are captured via non-mutating forward hooks
(`register_forward_hook`) on each block's attention and MLP submodules,
attached and removed around every forward pass; hooks only read
(`.detach()`) tensors, never modify model weights — a property directly
verified by `tests/test_model_runner.py::test_hooks_do_not_modify_weights`.
(`llm_viz/model_runner.py:86-110`, `tests/test_model_runner.py:78`)

## Implementation journey

[VERIFIED] Git history is a single commit (`709a7d2 adding new repo`) — the
repository was published as a complete, already-built project rather than
developed incrementally in tracked history. There is no evidence of phases,
reverts, or rework to describe, and no "build journey" narrative can be
responsibly written beyond that fact.

## Constraints and trade-offs

[VERIFIED] `attn_implementation="eager"` is used specifically because
sdpa/flash attention implementations silently drop attention-probability
tensors even when `output_attentions=True` is requested — eager is the only
mode that returns real per-head attention weights.
(`llm_viz/model_runner.py:63-66`, `README.md:118-122`)

[VERIFIED] `dtype=torch.float32` is a deliberate choice to avoid two
specific problems: bf16-on-CPU slowness, and bf16 tensors that
`torch.Tensor.numpy()` cannot convert directly. (`llm_viz/model_runner.py:65-66`,
`README.md:120-122`)

[VERIFIED] Live token-by-token generation re-runs the entire captured
forward pass once per new token — O(n²) in sequence length — explicitly
accepted as "simple and correct" and adequate for the short demo sequences
the UI targets, rather than optimized with incremental caching.
(`llm_viz/model_runner.py:225-228`, `README.md:157-159`)

[VERIFIED] Raw hidden-state values are capped to the first 16 dimensions in
the UI (`RAW_DIMS_SHOWN = 16` in `app.py`) specifically to keep the UI
responsive and memory use low; only the currently-inspected layer's tensors
are ever rendered. (`app.py:29`, `README.md:153-156`)

[VERIFIED] The Ollama integration is deliberately kept as a separate, honestly
-scoped "black box" mode rather than unified with the Layer Inspector,
because Ollama serves GGUF models through its own C++ runtime — there is no
Python `torch.nn.Module` on that side to attach hooks to, for any model,
regardless of architecture. (`llm_viz/ollama_client.py:1-12`, `README.md:82-91`)

## Challenges

[VERIFIED] The one documented technical pitfall in the code is the
sdpa/flash-attention silent-drop behavior above — a real trap for anyone
trying to get attention weights out of a modern HF model, and the reason
`eager` attention is hardcoded. No other challenges (debugging struggles,
failed approaches, performance firefighting) are evidenced anywhere in the
repo or git history; none should be invented.

## Lessons learned

[INTERPRETATION] Straightforward technical observation directly supported
by the code: isolating the architecture-specific accessors (`get_blocks`,
`get_attn`, `get_mlp`, etc.) behind one small adapter object, rather than
branching on model type throughout `model_runner.py`, is what let two
architecturally different families (GPT-2's `transformer.h[i]` layout vs.
Qwen2's `model.layers[i]`) share one hook-registration and capture
pipeline with zero duplicated logic.

## Limitations

[VERIFIED] Only GPT-2 and Qwen2 are registered for full layer-internals
capture; a new family needs one `Architecture` entry, and if it doesn't use
the standard pre-norm residual block shape, `build_transform_steps` in
`viz.py` needs review too. (`README.md:205-210`)

[VERIFIED] CPU inference on `gpt2-medium` or `Qwen/Qwen2.5-Coder-1.5B` is
noticeably slower than the default `distilgpt2`. (`README.md:211-212`)

[VERIFIED] The Ollama tab cannot show attention heatmaps, hidden-state
evolution, the transform viewer, or the logit lens — none of that data
exists on the other side of Ollama's API. (`README.md:107-110`)

[VERIFIED] Next-token alternatives in the Ollama tab depend on server-version
support for `logprobs` on `/v1/completions`; most current Ollama builds
don't return it, and the UI says so plainly rather than showing a fake
result. (`README.md:101-105`, `llm_viz/ollama_client.py:94-104`)

## Next steps

[NEEDS AUTHOR INPUT] No TODOs, issues, or CHANGELOG "unreleased" section
exist in the repository, and author-notes.md is empty. There is no
evidenced basis for a "next steps" or roadmap section — see
`author-questions.md`.
