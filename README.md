# LLM Layer Visualizer

A local Gradio app that shows, live and layer-by-layer, how a small
transformer language model turns a prompt into a prediction: tokenization →
embeddings → each transformer block (attention, MLP, residual stream) → LM
head → generated text.

Runs entirely on your machine (CPU or GPU) via Hugging Face Transformers.
No API keys, no network calls beyond the one-time model download from the
Hugging Face Hub.

## Quick start

```bash
# from this directory
./run.sh          # Linux/macOS/git-bash
run.bat           # Windows cmd/PowerShell
```

Or manually:

```bash
python -m venv .venv
source .venv/bin/activate   # .venv\Scripts\activate on Windows
pip install -r requirements.txt
python app.py
```

Then open the local URL Gradio prints (default `http://127.0.0.1:7860`).

The app has two tabs: **🔬 Layer Inspector** (full internals, described
below) and **🦙 Ollama Quick Test** (black-box diagnostics against any
model you've pulled with Ollama — see [Ollama Quick Test](#ollama-quick-test-tab)).

## What you can do

- **Analyze a prompt**: type text, hit *Analyze*, and get a full forward
  pass captured layer by layer.
- **Pipeline view**: a diagram of `Prompt → Tokens → Embeddings → Layer
  0..N → LM Head → Output`, with the currently-inspected layer highlighted.
- **Layer inspector**: for the selected layer, see
  - input/output residual-stream tensor shape and statistics (mean, std,
    min, max, L2 norm)
  - which tokens changed the most at this layer (bar chart of per-token
    delta norms)
  - an attention heatmap (averaged over heads, or pick a single head)
  - hidden-state evolution for a chosen token across every layer
  - "logit lens" top-k next-token predictions if generation stopped at this
    layer
  - a plain-English explanation of what the layer consumed and produced
- **Step through**: Prev/Next buttons, a layer slider, Play/Pause with an
  adjustable speed, and a token selector.
- **Live generation**: generate new tokens one at a time (greedy or
  sampled, with temperature), watching the layer inspector update after
  every token.
- **Raw tensor inspection**: an optional checkbox reveals the actual
  (truncated) hidden-state values for the current layer instead of just
  summaries.

## Supported models

Small checkpoints that fit comfortably on CPU, across two architecture
families:

- **GPT-2** (`llm_viz/architectures.py::GPT2`): `distilgpt2` (default),
  `gpt2`, `gpt2-medium`
- **Qwen2** (`llm_viz/architectures.py::QWEN2`): `Qwen/Qwen2.5-0.5B`,
  `Qwen/Qwen2.5-Coder-1.5B`

The first run downloads the chosen checkpoint from the Hugging Face Hub and
caches it locally. Note this is a *separate* download from any GGUF model
you may have pulled with `ollama pull qwen2.5-coder:1.5b` for the Ollama
tab — Transformers and Ollama each need their own copy of the weights, in
their own formats.

Adding another architecture means registering one `Architecture` entry in
`llm_viz/architectures.py` (see below) — nothing in `model_runner.py`
itself is GPT-2-specific anymore.

## Ollama Quick Test tab

The Layer Inspector's hooks need a real `torch.nn.Module` to attach to, and
only work for architectures registered in `llm_viz/architectures.py` (GPT-2
and Qwen2 today). Models served by [Ollama](https://ollama.com) run through
Ollama's own GGUF/C++ runtime as a separate process — there is no Python
model object there to hook into at all, regardless of architecture, and
most models available via `ollama pull` (Llama, Mistral, Gemma, ...) aren't
registered here even if they were loaded via `transformers`.

Rather than pretend otherwise, the **Ollama Quick Test** tab is an
intentionally separate, honestly-scoped "black box" mode:

- **Model list**: populated from Ollama's REST API (`GET /api/tags`, the
  same data `ollama list` shows), refreshable from the UI. Point it at a
  remote Ollama instance by changing the server URL.
- **Live generation**: streams tokens from `POST /api/generate` as they're
  produced.
- **Diagnostics**: model load time, prompt-processing throughput, and
  generation throughput (tokens/sec) — Ollama's own timing breakdown, not a
  substitute for the internals view.
- **Next-token alternatives**: best-effort. If the Ollama server's
  OpenAI-compatible `/v1/completions` endpoint returns `logprobs` for the
  installed version, the top alternatives are shown; if not (true for most
  current Ollama builds), the UI says so plainly instead of showing nothing
  or a plausible-looking fake.

What you will **not** get here, on purpose: attention heatmaps, hidden-state
evolution, the transformation viewer, or the logit lens — none of that data
exists on the other side of Ollama's API. If you want those, load a
GPT-2-family model in the Layer Inspector tab instead.

Requires Ollama running locally (`ollama serve`, or the desktop app) with at
least one model pulled (`ollama pull <model>`); errors when it's unreachable
are shown in the UI rather than crashing the app.

## How it works

- `llm_viz/model_runner.py` loads the model with
  `AutoModelForCausalLM.from_pretrained(..., attn_implementation="eager",
  dtype=torch.float32)` (eager attention is required to get real per-head
  attention-probability tensors back; float32 avoids both bf16-on-CPU
  slowness and bf16 tensors that `.numpy()` can't convert) and runs
  `model(..., output_hidden_states=True, output_attentions=True)`. That
  already exposes the residual stream before/after every block and the
  attention weights identically for every architecture — none of it is
  GPT-2-specific.
- The one thing that *is* architecture-specific is where a model keeps its
  decoder blocks, each block's attention/MLP submodules, its final norm,
  and its LM head — GPT-2 uses `model.transformer.h[i].attn` /`.mlp` and
  `model.transformer.ln_f`; Qwen2 uses `model.model.layers[i].self_attn`
  /`.mlp` and `model.model.norm`. That's isolated in one place,
  `llm_viz/architectures.py`, as a small `Architecture` adapter per family
  (a handful of accessor functions plus which config fields hold
  num-heads/hidden-size/intermediate-size). `ModelRunner` picks the right
  one via `get_architecture(model)`, keyed on `model.config.model_type`,
  and calls everything else — hooks, hidden-state capture, the logit lens,
  generation — through that adapter. Adding a new family is writing one
  more `Architecture` there, not touching `model_runner.py`.
- Forward **hooks** (`register_forward_hook`) are attached (via the
  adapter's `get_attn`/`get_mlp`) to each block's attention and MLP
  submodules to capture their raw outputs *before* they're added back into
  the residual stream — information the standard HF output object doesn't
  expose. Hooks only read (`.detach()`) tensors and are removed
  immediately after each forward pass; model weights are never modified.
  This relies on every registered architecture using the same pre-norm
  residual shape (`x = x + attn(norm(x)); x = x + mlp(norm(x))`), which
  both GPT-2 and Qwen2 do.
- "Most changed tokens" is the L2 norm of `hidden_state_out -
  hidden_state_in` per sequence position.
- "Top predicted next tokens" per layer uses the **logit lens** technique:
  apply the model's final layer norm + LM head directly to that layer's
  hidden state, as if generation stopped there.
- All large tensors are downcast to `float32` numpy and summarized
  (`TensorStats`) for display; only the current layer's tensors are ever
  rendered, and raw-value inspection is opt-in and truncated to the first
  16 hidden dimensions to keep the UI responsive and memory low.
- Live generation re-runs the captured forward pass once per new token
  (simple and correct, at the cost of being O(n²) in sequence length —
  fine for the short demo sequences this UI targets).

## Project layout

```
app.py                  Gradio UI: layout, callbacks, event wiring (both tabs)
llm_viz/
  state.py              Plain dataclasses: TensorStats, LayerCapture, RunCapture
  architectures.py        Per-family adapters (GPT2, QWEN2): where blocks/attn/mlp/norm/head live
  model_runner.py        Model loading, hooks, forward-pass capture, generation (architecture-agnostic)
  viz.py                 Matplotlib figure builders (attention heatmap, bar charts, ...)
  utils.py               Tensor stats, token cleanup, softmax/top-k helpers
  ollama_client.py        Thin REST client for the Ollama Quick Test tab (black box)
tests/
  test_utils.py           Unit tests for pure helper functions
  test_viz.py              Plotting smoke tests (no model needed)
  test_architectures.py    Unit tests for the architecture registry (fake models, no download)
  test_model_runner.py     Integration tests against tiny real checkpoints, parametrized per architecture
  test_ollama_client.py    Mocked unit tests for the Ollama client (no server needed)
requirements.txt
run.sh / run.bat         One-command startup
```

## Tests

```bash
python -m pytest tests/ -q
```

`test_model_runner.py` downloads tiny checkpoints per architecture
(`sshleifer/tiny-gpt2`, `yujiepan/qwen2-tiny-random`, a few MB each) on
first run and is skipped automatically if no network is available.

## Error handling

- Empty prompts, unsupported models, and forward-pass failures raise
  user-facing `gr.Error` messages in the UI instead of crashing the app.
- `ModelRunner` raises `UnsupportedModelError` (from
  `llm_viz.architectures`) for any model whose `config.model_type` isn't
  registered in `llm_viz/architectures.py`.
- `ollama_client` raises `OllamaError` for connection failures or API
  errors; the Quick Test tab surfaces these as either a status banner
  (model-list refresh) or a `gr.Error` (generation).

## Notes / limitations

- Only architectures registered in `llm_viz/architectures.py` (currently
  GPT-2 and Qwen2) get full layer-internals capture. Adding another family
  means writing one `Architecture` entry there; if that family doesn't use
  the standard pre-norm "residual add around attention, residual add
  around MLP" block shape, `build_transform_steps` in `viz.py` (which
  assumes exactly that) needs a look too.
- CPU inference on `gpt2-medium` or `Qwen/Qwen2.5-Coder-1.5B` is
  noticeably slower than `distilgpt2`; start with the default model.
