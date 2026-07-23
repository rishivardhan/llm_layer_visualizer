---
title: "Build a Live Layer-by-Layer Visualizer for Any Transformer LM"
published: false
description: "A local Gradio app that hooks into a transformer's forward pass to show attention, MLP, and the logit lens, layer by layer."
tags: python, pytorch, machinelearning, gradio
canonical_url:
cover_image:
---

Ever wanted to actually *watch* a transformer process a prompt instead of
just reading about attention in the abstract? Here's how I built a local,
CPU-friendly tool that captures a full forward pass through a small
language model and lets you step through it — layer by layer, token by
token — in a Gradio UI.

## What we're building

A two-tab Gradio app:

- **Layer Inspector** — full internals for GPT-2-family and Qwen2 models:
  a pipeline view, per-layer tensor stats, an attention heatmap, hidden-state
  evolution, logit-lens next-token predictions per layer, and live
  step-by-step generation.
- **Ollama Quick Test** — an intentionally separate black-box mode for
  anything served through Ollama, since there's no Python model object on
  that side to hook into.

Runs entirely locally via Hugging Face Transformers. No API keys, no
network calls beyond the one-time model download.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # .venv\Scripts\activate on Windows
pip install -r requirements.txt
python app.py
```

Or use the one-command scripts: `./run.sh` (Linux/macOS/git-bash) or
`run.bat` (Windows). Then open the local URL Gradio prints — default
`http://127.0.0.1:7860`.

Requirements: `torch>=2.9`, `transformers>=4.46`, `gradio>=5.0`,
`numpy>=1.26`, `matplotlib>=3.8`, `requests>=2.31`, `pytest>=8.0`.

## Step 1: One adapter per model family, not one branch per feature

The core design decision: exactly one place in the codebase should know
that GPT-2 and Qwen2 store their internals differently. GPT-2 keeps its
decoder blocks at `model.transformer.h[i]`, with `.attn`/`.mlp` submodules
and `model.transformer.ln_f` as the final norm. Qwen2 keeps them at
`model.model.layers[i]`, with `.self_attn`/`.mlp` and `model.model.norm`.

That difference is isolated in `llm_viz/architectures.py` as a small
adapter dataclass:

```python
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
```

`ModelRunner` (in `llm_viz/model_runner.py`) picks the right adapter with
`get_architecture(model)`, keyed on `model.config.model_type`, and calls
everything else — hooks, hidden-state capture, the logit lens, generation
— through that adapter. Adding a new model family later means writing one
more `Architecture` entry, not touching `model_runner.py` at all.

## Step 2: Load the model correctly — or attention weights silently vanish

```python
self.model = AutoModelForCausalLM.from_pretrained(
    model_name, attn_implementation="eager", dtype=torch.float32
)
```

Two non-obvious choices here, both load-bearing:

- **`attn_implementation="eager"`** — sdpa and flash-attention backends
  will silently drop the per-head attention-probability tensors even when
  you pass `output_attentions=True`. If you're building something similar
  and getting `None` back for attention weights, this is almost certainly
  why.
- **`dtype=torch.float32`** — avoids bf16-on-CPU slowness and sidesteps
  bf16 tensors that `.numpy()` can't convert directly.

## Step 3: Capture what the standard output doesn't expose

`output_hidden_states=True` and `output_attentions=True` already expose
the residual stream before/after every block and the attention weights.
What they don't expose is each block's raw attention and MLP sub-layer
output *before* it's added back into the residual stream. For that, we
attach forward hooks directly to the submodules the architecture adapter
points us to:

```python
def _register_hooks(self):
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
```

The hooks only `.detach()` tensors that already exist in the forward pass
— nothing gets added to the graph permanently, and handles are removed
right after each call. Model weights are never touched, and that's
directly verified in `tests/test_model_runner.py::test_hooks_do_not_modify_weights`.
This relies on every registered architecture using the standard pre-norm
residual shape (`x = x + attn(norm(x)); x = x + mlp(norm(x))`) — both
GPT-2 and Qwen2 do.

## Step 4: Derive the two interesting views

**Most-changed tokens** — just the L2 norm of
`hidden_state_out - hidden_state_in` per sequence position. Cheap, and it
tells you which tokens a layer actually did something to.

**Logit lens** — apply the model's final layer norm and LM head directly
to a given layer's hidden state, as if generation stopped right there,
using the same adapter's `get_final_norm`/`get_lm_head` accessors. This is
what powers the "if generation stopped at this layer, here's what the
model would guess next" view per layer.

## Architecture at a glance

```mermaid
flowchart TD
    User["User (browser)"]
    App["app.py<br/>Gradio UI"]
    Runner["ModelRunner<br/>llm_viz/model_runner.py"]
    Arch["Architecture adapters<br/>llm_viz/architectures.py"]
    HFModel["Transformers model<br/>AutoModelForCausalLM"]
    Viz["viz.py<br/>Matplotlib figures"]
    Utils["utils.py<br/>tensor/token helpers"]
    OllamaClient["ollama_client.py<br/>REST client"]
    Ollama["Ollama server<br/>(external process)"]
    HFHub["Hugging Face Hub<br/>(external)"]

    User --> App
    App --> Runner
    App --> OllamaClient
    Runner --> Arch
    Runner --> HFModel
    Runner --> HFHub
    Runner --> Viz
    Runner --> Utils
    Viz --> App
    OllamaClient --> Ollama
    OllamaClient --> App
```

## Engineering trade-offs worth knowing

- **Live generation is O(n²)**: each new token re-runs the entire captured
  forward pass rather than using incremental KV caching. Simple and
  correct, and fine for the short demo sequences this UI targets — not
  something to copy for production-scale generation.
- **Raw tensor values are capped to 16 dimensions** in the UI
  (`RAW_DIMS_SHOWN = 16` in `app.py`) to keep things responsive; only the
  currently-inspected layer's tensors are ever rendered.

## Limitations

- Only GPT-2 and Qwen2 are registered for full internals capture today.
  Adding a family that doesn't use the standard pre-norm residual shape
  also means revisiting `build_transform_steps` in `viz.py`.
- CPU inference on larger checkpoints (`gpt2-medium`,
  `Qwen/Qwen2.5-Coder-1.5B`) is noticeably slower than the default
  `distilgpt2`.
- The Ollama tab can never show attention heatmaps, hidden-state
  evolution, or the logit lens — that data doesn't exist on the other side
  of Ollama's HTTP API.

## Testing

```bash
python -m pytest tests/ -q
```

Five test files: pure-helper unit tests, plotting smoke tests, architecture-
registry tests against fake models (no download needed), integration tests
against tiny real checkpoints per architecture, and mocked Ollama-client
tests (no server needed).

## A note on how this was built

Parts of the implementation and article development were assisted by
Claude and GitHub Copilot under my direction, with human review,
repository-based verification, testing, and guardrails.

## Repo

{{REPO_URL}}
