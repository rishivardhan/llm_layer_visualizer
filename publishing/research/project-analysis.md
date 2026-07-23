# Project Analysis: LLM Layer Visualizer

Generated: 2026-07-21. Scope: full repo.

## Purpose & audience

A local Gradio app that shows, live and layer-by-layer, how a small
transformer language model turns a prompt into a prediction: tokenization →
embeddings → each transformer block (attention, MLP, residual stream) → LM
head → generated text. — Evidence: `README.md:3-6`

Runs entirely on the user's machine (CPU or GPU) via Hugging Face
Transformers; no API keys, no network calls beyond the one-time model
download from the Hugging Face Hub. — Evidence: `README.md:8-10`

Audience: not stated explicitly in the repo. The level of detail (logit
lens, residual stream, per-head attention, architecture-adapter pattern)
implies an audience already familiar with transformer internals who wants
to *see* them rather than learn what they are from scratch — this is an
interpretation, not a verified claim.

## Problem being solved

Standard tooling for inspecting a transformer's internals (hidden states,
attention weights, per-layer predictions) requires writing ad hoc scripts
against `output_hidden_states`/`output_attentions`. This project packages
that inspection into an interactive UI that works for any registered
architecture, not just one hardcoded model. — Evidence:
`llm_viz/architectures.py:1-16` (module docstring explains the
architecture-agnostic design goal), `README.md:116-138` ("How it works")

## Architecture & runtime flow

- `app.py` (557 lines): Gradio UI — layout, callbacks, event wiring for both
  tabs. — Evidence: `app.py:1-4`, `README.md:164`
- `llm_viz/model_runner.py` (`ModelRunner`, 254 lines): loads the model with
  `AutoModelForCausalLM.from_pretrained(..., attn_implementation="eager",
  dtype=torch.float32)` and runs a forward pass with
  `output_hidden_states=True, output_attentions=True`. — Evidence:
  `llm_viz/model_runner.py:67-69`
- Forward hooks (`register_forward_hook`) are attached to each block's
  attention and MLP submodules to capture their raw outputs before they're
  added back into the residual stream; hooks only read (`.detach()`)
  tensors and are removed immediately after each forward pass — model
  weights are never modified. — Evidence: `llm_viz/model_runner.py:86-110`,
  `llm_viz/model_runner.py:1-7` (module docstring)
- `llm_viz/architectures.py` (83 lines): isolates the one part that differs
  per model family — where decoder blocks/attention/MLP/final-norm/LM-head
  live, plus which config fields hold num-heads/hidden-size/
  intermediate-size — behind a small `Architecture` dataclass with
  `get_blocks`, `get_attn`, `get_mlp`, `get_final_norm`, `get_lm_head`,
  `get_num_heads`, `get_hidden_size`, `get_intermediate_size`. `ModelRunner`
  picks the right one via `get_architecture(model)`, keyed on
  `model.config.model_type`. — Evidence: `llm_viz/architectures.py:28-83`
- "Most changed tokens" is the L2 norm of `hidden_state_out -
  hidden_state_in` per sequence position. — Evidence:
  `llm_viz/model_runner.py:148, 155`, `README.md:148-149`
- "Top predicted next tokens" per layer uses the logit-lens technique:
  apply the model's final layer norm + LM head directly to that layer's
  hidden state, as if generation stopped there. — Evidence:
  `llm_viz/model_runner.py:157-162`, `README.md:150-152`
- Live generation re-runs the full captured forward pass once per new
  token — simple and correct, O(n²) in sequence length, acceptable for the
  short demo sequences this UI targets. — Evidence:
  `llm_viz/model_runner.py:217-228`, `README.md:157-159`
- `llm_viz/ollama_client.py` (128 lines): a separate, intentionally "black
  box" REST client for a locally running Ollama server (`GET /api/tags`,
  `POST /api/generate` streaming, best-effort `POST /v1/completions`
  logprobs). No Python model object exists on Ollama's side to hook into,
  so this path never produces per-layer internals — only generated text and
  Ollama's own timing diagnostics. — Evidence: `llm_viz/ollama_client.py:1-12`,
  `README.md:80-114`
- `llm_viz/state.py` (78 lines): plain dataclasses — `TensorStats`,
  `LayerCapture`, `RunCapture`. — Evidence: `README.md:166`
- `llm_viz/viz.py` (261 lines): Matplotlib figure builders (attention
  heatmap, bar charts, hidden-state evolution, pipeline diagram,
  transform-step viewer). — Evidence: `README.md:169`, `app.py:16-24`
- `llm_viz/utils.py` (58 lines): tensor stats, token cleanup, softmax/top-k
  helpers. — Evidence: `README.md:170`

## Technology stack

| Component | Technology | Evidence |
|---|---|---|
| Model runtime | PyTorch (`torch>=2.9`) | `requirements.txt:1` |
| Model loading/inference | Hugging Face Transformers (`transformers>=4.46`) | `requirements.txt:2` |
| UI | Gradio (`gradio>=5.0`) | `requirements.txt:3` |
| Numerics | NumPy (`numpy>=1.26`) | `requirements.txt:4` |
| Plotting | Matplotlib (`matplotlib>=3.8`) | `requirements.txt:5` |
| Ollama HTTP client | `requests>=2.31` | `requirements.txt:6` |
| Testing | pytest (`pytest>=8.0`) | `requirements.txt:7` |
| Language | Python | inferred from file extensions and `requirements.txt` (no `python_requires` pin found in repo) |

## Setup instructions

```bash
# from this directory
./run.sh          # Linux/macOS/git-bash
run.bat           # Windows cmd/PowerShell
```
— Evidence: `README.md:14-18`

Manual setup:
```bash
python -m venv .venv
source .venv/bin/activate   # .venv\Scripts\activate on Windows
pip install -r requirements.txt
python app.py
```
— Evidence: `README.md:20-27`

Then open the local URL Gradio prints (default `http://127.0.0.1:7860`).
— Evidence: `README.md:29`

Tests:
```bash
python -m pytest tests/ -q
```
— Evidence: `README.md:184-186`

## Key implementation decisions

- `attn_implementation="eager"` is required to get real per-head attention
  probability tensors back — sdpa/flash attention implementations silently
  drop them even when `output_attentions=True`. — Evidence:
  `llm_viz/model_runner.py:63-66`, `README.md:118-122`
- `dtype=torch.float32` avoids both bf16-on-CPU slowness and bf16 tensors
  that `.numpy()` can't convert directly. — Evidence:
  `llm_viz/model_runner.py:65-66`, `README.md:120-122`
- Adding a new model family means writing one `Architecture` entry in
  `llm_viz/architectures.py` — nothing in `model_runner.py` is
  family-specific. This relies on every registered architecture using the
  same pre-norm residual shape (`x = x + attn(norm(x)); x = x + mlp(norm(x))`).
  — Evidence: `llm_viz/architectures.py:11-15`, `README.md:76-78, 127-138, 205-210`
- Raw tensor values are truncated to the first 16 hidden dimensions in the
  UI to keep it responsive and memory-light; only the current layer's
  tensors are ever rendered. — Evidence: `README.md:153-156`,
  `app.py:29` (`RAW_DIMS_SHOWN = 16`)
- The Ollama integration is deliberately kept separate from `model_runner.py`
  rather than unified, because there is no shared internals data between a
  `transformers` model and a GGUF model served by Ollama's own runtime.
  — Evidence: `llm_viz/ollama_client.py:1-12`, `README.md:82-91, 107-110`

## Testing approach

pytest-based, five test files covering distinct layers of the system:
- `tests/test_utils.py` — unit tests for pure helper functions (7 tests:
  token cleanup, `TensorStats`, per-token delta norms, most-changed-index
  ordering). — Evidence: `tests/test_utils.py`
- `tests/test_viz.py` — plotting smoke tests, no model needed (10 tests
  covering heatmap/bar-chart/evolution plots and `build_transform_steps`).
  — Evidence: `tests/test_viz.py`
- `tests/test_architectures.py` — unit tests for the architecture registry
  using fake models, no download required (7 tests). — Evidence:
  `tests/test_architectures.py`
- `tests/test_model_runner.py` — integration tests against tiny real
  checkpoints, parametrized per architecture (9 tests, including
  `test_hooks_do_not_modify_weights`). Downloads tiny checkpoints
  (`sshleifer/tiny-gpt2`, `yujiepan/qwen2-tiny-random`, a few MB each) on
  first run and is skipped automatically if no network is available.
  — Evidence: `tests/test_model_runner.py`, `README.md:188-190`
- `tests/test_ollama_client.py` — mocked unit tests for the Ollama client,
  no server needed (9 tests, including connection-error and
  malformed-response handling). — Evidence: `tests/test_ollama_client.py`

No CI/CD configuration (`.github/workflows/`, `.gitlab-ci.yml`, Dockerfile)
was found in the repository, so there is no evidence of automated test
execution beyond the documented manual `pytest` command — do not claim
"CI" or "automated testing pipeline."

## Privacy & security characteristics

- Runs entirely locally; no API keys required, no network calls beyond the
  one-time Hugging Face model download and (optionally) talking to a
  locally-running or user-specified Ollama server. — Evidence:
  `README.md:8-10`, `README.md:95` (server URL is user-configurable)
- Model weights are never modified — hooks only read (`.detach()`) tensors.
  — Evidence: `llm_viz/model_runner.py:4-7`, verified by
  `test_hooks_do_not_modify_weights` in `tests/test_model_runner.py:78`
- Errors (empty prompts, unsupported models, forward-pass failures, Ollama
  connection issues) raise user-facing `gr.Error` messages instead of
  crashing the app. — Evidence: `README.md:192-201`, `app.py:37-39`

## Limitations & future improvements

- Only architectures registered in `llm_viz/architectures.py` (currently
  GPT-2 and Qwen2) get full layer-internals capture; adding another family
  means writing one `Architecture` entry, and if that family doesn't use
  the standard pre-norm residual block shape, `build_transform_steps` in
  `viz.py` needs a look too. — Evidence: `README.md:205-210`,
  `llm_viz/architectures.py:11-15`
- CPU inference on `gpt2-medium` or `Qwen/Qwen2.5-Coder-1.5B` is noticeably
  slower than the default `distilgpt2`. — Evidence: `README.md:211-212`
- The Ollama Quick Test tab cannot show attention heatmaps, hidden-state
  evolution, the transformation viewer, or the logit lens — none of that
  data exists on the other side of Ollama's API. — Evidence:
  `README.md:107-110`
- Live generation is O(n²) in sequence length (full forward pass re-run per
  token) — described in the repo as an accepted tradeoff for the short demo
  sequences this UI targets, not flagged as something planned to change.
  — Evidence: `README.md:157-159`, `llm_viz/model_runner.py:225-228`
- Next-token alternatives in the Ollama tab are best-effort and depend on
  server-version support for `logprobs` on `/v1/completions`; most current
  Ollama builds don't return it. — Evidence: `README.md:101-105`,
  `llm_viz/ollama_client.py:94-104`

## Existing diagrams / screenshots / benchmarks / examples

None found in the repository. No `docs/images`, `benchmarks/`, or
`examples/` directory exists, and no screenshots or diagram files are
tracked in git (the only image/diagram-like files on disk are third-party
assets under `.venv/`, which is `.gitignore`d and out of scope). Any
diagrams for publishing must be newly generated by the Diagram Generator
skill, illustrating only verified architecture/flow — never invented
benchmark charts.

## Author-provided input (from publishing/input/author-notes.md)

None. `publishing/input/author-notes.md` is empty — no motivation,
real-world usage, anecdotes, or additional limitations were supplied beyond
what's in the repository itself.

## Evidence gaps

Downstream skills must NOT claim any of the following, since no evidence
was found in the repository:
- No stated target audience (beginner vs. expert) — do not assert one.
- No git history beyond a single initial commit (`709a7d2 adding new
  repo`) — do not write "recently changed," "originally built as," or any
  narrative implying iterative development history; there is nothing to
  cite for that.
- No CI/CD pipeline, Dockerfile, or deployment configuration — do not claim
  "runs in CI," "containerized," or "deployed."
- No production usage, user metrics, adoption numbers, or performance
  benchmarks (latency/throughput numbers) are present anywhere in the repo
  — do not fabricate or imply any.
- No stated author identity, motivation for building this, or personal
  anecdote — `author-notes.md` is empty; if the writer skills want a "why I
  built this" framing, it must be flagged as an open question for the
  author rather than invented.
- No explicit Python version requirement was found (no `python_requires`,
  no `.python-version`, no `pyproject.toml`) — do not state a specific
  Python version.
- No license file was found in the repository listing — do not state a
  license.
