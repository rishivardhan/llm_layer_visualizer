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

### Hugging Face token (optional)

Only needed for gated/private checkpoints. Copy `.env.example` to `.env` and
set `HUGGINGFACE_TOKEN=<your token>` (get one at
https://huggingface.co/settings/tokens — "Read" access is enough). `.env` is
git-ignored and never committed; `app.py` loads it automatically on startup
via `python-dotenv`.

The app has three tabs: **🔬 Layer Inspector** (full internals, described
below), **⚖️ Model Comparison** (run one prompt through a GPT-2-family and
a Qwen2-family model side by side — see
[Model Comparison](#model-comparison-tab)), and **🦙 Ollama Quick Test**
(black-box diagnostics against any model you've pulled with Ollama — see
[Ollama Quick Test](#ollama-quick-test-tab)).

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
- **Qwen2 internals** (Qwen2-family models only): an extra accordion with
  a grouped-query-attention diagram, a RoPE rotation plot, and a gated-MLP
  path panel — see [Qwen2-specific visualizations](#qwen2-specific-visualizations)
  below. Invisible/empty for GPT-2 models.
- **Optional 4-bit quantization**: a checkbox (off by default) to load the
  model via `bitsandbytes`' `BitsAndBytesConfig(load_in_4bit=True)` instead
  of plain float32 — see [Optional 4-bit quantization](#optional-4-bit-quantization).

## Supported models

Small checkpoints that fit comfortably on CPU, across two architecture
families:

- **GPT-2** (`llm_viz/architectures.py::GPT2Adapter`): `distilgpt2`
  (default), `gpt2`, `gpt2-medium`
- **Qwen2** (`llm_viz/architectures.py::Qwen2Adapter`): `Qwen/Qwen2.5-0.5B`,
  `Qwen/Qwen2.5-Coder-1.5B`

The first run downloads the chosen checkpoint from the Hugging Face Hub and
caches it locally. Note this is a *separate* download from any GGUF model
you may have pulled with `ollama pull qwen2.5-coder:1.5b` for the Ollama
tab — Transformers and Ollama each need their own copy of the weights, in
their own formats.

Adding another architecture means writing one `ArchitectureAdapter`
subclass in `llm_viz/architectures.py` (see below) and registering an
instance in its `_REGISTRY` — nothing in `model_runner.py` itself is
GPT-2-specific.

## Class-based architecture adapters

`llm_viz/architectures.py` defines `ArchitectureAdapter`, an abstract base
class (`abc.ABC` + `@abstractmethod`) with one method per accessor
(`get_blocks`, `get_attn`, `get_mlp`, `get_final_norm`, `get_lm_head`,
`get_num_heads`, `get_hidden_size`, `get_intermediate_size`) plus a `name`
class attribute. `GPT2Adapter` and `Qwen2Adapter` are concrete subclasses,
registered as module-level singleton instances in `_REGISTRY` keyed by
`config.model_type`; `get_architecture(model)` dispatches on that and
returns the matching instance (unchanged public behavior from the earlier
dataclass-of-lambdas design — `UnsupportedModelError` and
`supported_architecture_names()` work the same way).

This moved from a frozen dataclass of lambda fields to a real class
hierarchy specifically so `Qwen2Adapter` could grow *extra* methods with no
GPT-2 equivalent, without contorting the shared interface:
`get_num_kv_heads`, `get_num_kv_groups`, `get_head_dim`, `get_rope_theta`,
and MLP submodule accessors (`get_gate_proj`, `get_up_proj`,
`get_down_proj`, `get_activation_fn`). `ModelRunner` checks
`isinstance(self.arch, Qwen2Adapter)` to decide whether to attach the extra
Qwen2-only hooks described next.

## Qwen2-specific visualizations

Qwen2 has three structural features GPT-2 doesn't: **grouped-query
attention** (fewer key/value heads than query heads, each KV head shared by
a group of query heads), **RoPE** (rotary position embeddings applied
directly to queries/keys, instead of GPT-2's learned absolute positional
embeddings added at the input), and a **gated MLP**
(`down_proj(act_fn(gate_proj(x)) * up_proj(x))` instead of GPT-2's single
dense MLP). Confirmed directly from the installed
`transformers.models.qwen2.modeling_qwen2` source:

- `Qwen2MLP.forward`: `down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))`
- `Qwen2Attention.__init__`: `self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads`;
  `eager_attention_forward` expands K/V via `repeat_kv` before the
  query/key matmul.
- `Qwen2RotaryEmbedding.forward` returns `(cos, sin)` computed once per
  forward pass from `position_ids` and shared across every decoder layer;
  `apply_rotary_pos_emb` applies them to Q/K inside `Qwen2Attention.forward`.
- RoPE theta lives at `config.rope_parameters["rope_theta"]` in the
  installed `transformers` version (5.14.1) rather than a flat
  `config.rope_theta` attribute; `Qwen2Adapter.get_rope_theta` checks both,
  since either shape may be loaded depending on the `transformers` version.

`ModelRunner._register_hooks()` attaches extra read-only hooks only when
`isinstance(self.arch, Qwen2Adapter)`:

- **GQA metadata** needs no hook — it's derived entirely from config
  (`num_attention_heads`, `num_key_value_heads`) and stored per layer as
  `LayerCapture.gqa` (a `GqaCapture`).
- **RoPE** is captured by hooking `model.model.rotary_emb`'s forward
  (called once per forward pass, before the layer loop) and reading the
  returned `(cos, sin)` tensors, stored once per run as `RunCapture.rope`
  (a `RopeCapture`).
- **Gated MLP**: `gate_proj` and `up_proj` are hooked directly (they're
  plain `nn.Linear` submodules); the activation and elementwise product
  that happen *between* those and `down_proj` inside `Qwen2MLP.forward`
  are recomputed in Python from the hooked outputs using the exact formula
  above, rather than adding a forward-pre-hook on `down_proj` — simpler,
  and exact since the formula is unconditional. Stored per layer as
  `LayerCapture.gated_mlp` (a `GatedMlpCapture`).

All three are `None` for GPT-2 runs; `state.py`'s `LayerCapture`/
`RunCapture` fields default to `None`, so nothing about the GPT-2 code path
changed shape.

New Qwen2-only plots in `viz.py` (same dark-theme styling as the rest of
the file — `_FACE`/`_GRID`/`_TEXT`/`_style()`/`_short()`):

- `plot_gqa_diagram(gqa)` — a small colored grid: one column per query
  head, colored by its KV-head group, with the shared KV head labeled
  below.
- `plot_rope_rotation(rope, dim_pair)` — angle-vs-position for one
  cos/sin frequency pair, plus a unit-circle scatter of each position's
  `(cos, sin)` point, so the rotation RoPE applies to Q/K is visible
  directly rather than described.
- `plot_gated_mlp(gated_mlp, tokens)` — five heatmap panels in sequence:
  `gate_proj(x)` → `act_fn(gate_proj(x))` → `up_proj(x)` →
  `activated * up` → `down_proj(...)`, analogous in style to
  `plot_transform_step`'s before/after/delta panels.

In `app.py`, these appear in a "🧩 Qwen2 internals" accordion in the Layer
Inspector tab that's hidden for GPT-2 models (`runner.arch.name ==
"qwen2"` toggles its visibility after Analyze) and otherwise unused —
existing GPT-2 layout/callbacks are unchanged.

## Model Comparison tab

The **⚖️ Model Comparison** tab (`llm_viz/comparison.py` +
`app.py::do_compare`) runs one prompt through a GPT-2-family model and a
Qwen2-family model (dropdowns default to `distilgpt2` and
`Qwen/Qwen2.5-0.5B`) and shows, side by side:

- **Tokenization**: each model's decoded token list, since GPT-2 and Qwen2
  use different tokenizers/vocabularies and won't split the same prompt the
  same way.
- **Architecture metadata**: layer count, hidden size, intermediate size,
  attention-head count, and KV-head count. GPT-2 has no separate KV-head
  count (plain multi-head attention, not GQA); the table shows `n/a (MHA)`
  for that cell rather than a wrong number or crashing —
  `architecture_metadata_rows()` checks `getattr(runner.arch,
  "get_num_kv_heads", None)` before calling it.
- **Final-position top-k token overlap**: the fraction of the smaller
  model's top-k decoded token *strings* that also appear in the other
  model's top-k (`final_topk_agreement`) — a rough, vocab-agnostic
  divergence signal, since token *ids* aren't comparable across
  tokenizers, only decoded strings are.
- **Top-token evolution across layers**: reuses `plot_hidden_state_evolution`
  and `plot_topk_tokens` against each model's own `RunCapture` (no new model
  semantics invented — this is exactly what `analyze()` already computes).
- **Latency**: wall-clock time around each model's `analyze()` call, via
  `time.perf_counter()`.
- **Peak memory**: `tracemalloc` for a CPU/Python-level number, always;
  additionally `torch.cuda.max_memory_allocated()` (reset via
  `torch.cuda.reset_peak_memory_stats()` before each run) if CUDA is
  available. Degrades to tracemalloc-only numbers with no error on a
  CPU-only machine.

`compare_models(prompt, runner_a, runner_b, top_k=5) -> ComparisonResult`
in `llm_viz/comparison.py` is plain Python (no Gradio import), so it's
directly unit-testable; `app.py` calls it and reuses the same `get_runner`
cache as the Layer Inspector tab, so comparing two models already open in
that tab doesn't reload either one.

## Optional 4-bit quantization

The Layer Inspector tab has a "Load in 4-bit" checkbox (off by default).
When checked, `ModelRunner(model_name, load_in_4bit=True)` loads the model
via `transformers.BitsAndBytesConfig(load_in_4bit=True)` instead of the
default plain `dtype=torch.float32` path. This requires:

- a CUDA GPU (`bitsandbytes` quantization doesn't run on CPU) — if the
  runner's device isn't `"cuda"`, loading fails immediately with a clear
  message rather than silently falling back to float32 (a silent fallback
  would be misleading about what's actually running);
- the optional `bitsandbytes` package, imported only inside this code path
  (never at module import time) so it's never a hard dependency of this
  project — `requirements.txt` lists it commented-out as an optional extra,
  since general Windows/CPU wheels aren't available for it.

If either precondition fails, `ModelRunner.__init__` raises a plain
`RuntimeError` with an explanatory message, surfaced in the UI as a
`gr.Error` rather than a stack trace.

**Note:** this repository's dev environment is CPU-only (no CUDA GPU), so
the 4-bit code path could not be exercised end-to-end here — it's exercised
only up to the "requires CUDA" guard clause. Treat it as implemented but
unverified on real 4-bit hardware until tested on a CUDA machine.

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
  `llm_viz/architectures.py`, as an `ArchitectureAdapter` class per family
  (a handful of accessor methods plus which config fields hold
  num-heads/hidden-size/intermediate-size). `ModelRunner` picks the right
  one via `get_architecture(model)`, keyed on `model.config.model_type`,
  and calls everything else — hooks, hidden-state capture, the logit lens,
  generation — through that adapter. Adding a new family is writing one
  more `ArchitectureAdapter` subclass there, not touching `model_runner.py`.
  See [Class-based architecture adapters](#class-based-architecture-adapters)
  above for why this is a class hierarchy rather than a dataclass of
  lambdas, and [Qwen2-specific visualizations](#qwen2-specific-visualizations)
  for the extra Qwen2-only hooks/methods.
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
app.py                  Gradio UI: layout, callbacks, event wiring (all three tabs)
llm_viz/
  state.py              Plain dataclasses: TensorStats, LayerCapture, RunCapture,
                         GqaCapture/RopeCapture/GatedMlpCapture (Qwen2-only), ComparisonResult
  architectures.py        ArchitectureAdapter base + GPT2Adapter/Qwen2Adapter: where blocks/
                          attn/mlp/norm/head live, plus Qwen2-only GQA/RoPE/gated-MLP accessors
  model_runner.py        Model loading (incl. optional 4-bit), hooks, forward-pass capture,
                          generation, LowMemoryError (architecture-agnostic except Qwen2 hooks)
  comparison.py          compare_models(): runs one prompt through two ModelRunners, timing/memory
  viz.py                 Matplotlib figure builders (attention heatmap, bar charts, Qwen2 plots, ...)
  utils.py               Tensor stats, token cleanup, softmax/top-k helpers
  ollama_client.py        Thin REST client for the Ollama Quick Test tab (black box)
tests/
  test_utils.py           Unit tests for pure helper functions
  test_viz.py              Plotting smoke tests (no model needed)
  test_architectures.py    Unit tests for the architecture adapters (fake models, no download)
  test_model_runner.py     Integration tests against tiny real checkpoints, parametrized per
                           architecture, plus Qwen2-only GQA/RoPE/gated-MLP capture tests
  test_comparison.py       Integration tests for compare_models() against tiny real checkpoints
  test_ollama_client.py    Mocked unit tests for the Ollama client (no server needed)
requirements.txt
run.sh / run.bat         One-command startup
```

## Tests

```bash
python -m pytest tests/ -q
```

`test_model_runner.py` and `test_comparison.py` download tiny checkpoints
per architecture (`sshleifer/tiny-gpt2`, `yujiepan/qwen2-tiny-random`, a
few MB each) on first run and are skipped automatically if no network is
available. Only `SUPPORTED_MODELS`/the comparison tab's UI defaults use the
larger `Qwen/Qwen2.5-0.5B` checkpoint — the automated suite always uses the
tiny checkpoints, including for the new GQA/RoPE/gated-MLP tests, to keep
CI fast.

## Error handling

- Empty prompts, unsupported models, forward-pass failures, and
  out-of-memory conditions raise user-facing `gr.Error` messages in the UI
  instead of crashing the app.
- `ModelRunner` raises `UnsupportedModelError` (from
  `llm_viz.architectures`) for any model whose `config.model_type` isn't
  registered in `llm_viz/architectures.py`.
- `ModelRunner` raises `LowMemoryError` (from `llm_viz.model_runner`) when
  model loading or a forward pass fails due to running out of memory
  (`torch.cuda.OutOfMemoryError`, `MemoryError`, or a `RuntimeError`
  whose message indicates OOM) — the message suggests a smaller model or
  enabling 4-bit quantization. Other exceptions are never swallowed or
  reclassified as `LowMemoryError`.
- `ollama_client` raises `OllamaError` for connection failures or API
  errors; the Quick Test tab surfaces these as either a status banner
  (model-list refresh) or a `gr.Error` (generation).

## Notes / limitations

- Only architectures registered in `llm_viz/architectures.py` (currently
  GPT-2 and Qwen2) get full layer-internals capture. Adding another family
  means writing one `ArchitectureAdapter` subclass there; if that family
  doesn't use the standard pre-norm "residual add around attention,
  residual add around MLP" block shape, `build_transform_steps` in
  `viz.py` (which assumes exactly that) needs a look too.
- CPU inference on `gpt2-medium` or `Qwen/Qwen2.5-Coder-1.5B` is
  noticeably slower than `distilgpt2`; start with the default model.
- 4-bit quantization was implemented against the `BitsAndBytesConfig` API
  and guarded to fail clearly off-CUDA, but this project's dev environment
  has no CUDA GPU, so it has not been exercised end-to-end (i.e. an actual
  4-bit forward pass has not been run/verified here).
