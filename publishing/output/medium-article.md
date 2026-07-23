# LLM Layer Visualizer: Watching a Transformer Think, One Layer at a Time

### A local, architecture-agnostic tool for stepping through what a small language model actually does to a prompt — attention, MLP, residual stream, and logit lens, layer by layer.

Most of the time, working with a transformer means treating it as a black
box: text goes in, text comes out. Understanding what happens in between —
how attention mixes information across tokens, how the MLP transforms it,
how the residual stream carries state forward, and what the model would
predict if it stopped early — usually means writing a one-off script
against `output_hidden_states` and `output_attentions` for whatever model
you happen to be looking at. I built the LLM Layer Visualizer to turn that
kind of ad hoc inspection into a reusable, interactive tool: a local Gradio
app that captures a full forward pass and lets you step through every
layer, live.

## The problem

The tool exists to make a transformer's internal processing —
tokenization, embeddings, each block's attention/MLP/residual update, the
LM head, and generation — visible and steppable for a prompt you type in
yourself. It runs entirely on your own machine, CPU or GPU, through
Hugging Face Transformers. No API keys, no network calls beyond the
one-time model download from the Hugging Face Hub.

## What I built

The app has two tabs.

**Layer Inspector** is the main event: a pipeline view of `Prompt → Tokens
→ Embeddings → Layer 0..N → LM Head → Output`, with the current layer
highlighted. For whichever layer you're inspecting, you get input/output
tensor statistics, a bar chart of which tokens changed the most, an
attention heatmap (averaged over heads or picked per-head), hidden-state
evolution for a chosen token across every layer, "logit lens" top-k
next-token predictions if generation stopped at this layer, and a
plain-English explanation of what the layer consumed and produced. You can
step with prev/next buttons, a slider, or play/pause at an adjustable
speed, and generate new tokens live — sampled or greedy — watching the
inspector update after each one. An opt-in checkbox reveals the raw
(truncated) hidden-state values instead of just the summary statistics.

**Ollama Quick Test** is a deliberately separate, honestly-scoped "black
box" mode. Models served by Ollama run through Ollama's own GGUF/C++
runtime as a separate process — there is no Python model object there to
attach hooks to, regardless of architecture, and most models pulled via
`ollama pull` (Llama, Mistral, Gemma...) aren't registered for full
internals capture anyway. Rather than pretend otherwise, this tab shows
only what Ollama's own API actually exposes: a model list from its REST
API, live streamed generation, load/throughput diagnostics from Ollama's
own timing breakdown, and best-effort next-token alternatives if the
server version's OpenAI-compatible endpoint returns `logprobs` (most
current builds don't — the UI says so plainly instead of faking it).

## Architecture

![Architecture diagram](../diagrams/architecture.jpg)

The design goal was that adding support for a new model family should mean
writing new code in exactly one place. `llm_viz/model_runner.py` does the
actual work — loading the model, registering hooks, running the forward
pass, computing the logit lens — and none of it is specific to any one
architecture. The one thing that genuinely differs between model families
is *where* a given model keeps its decoder blocks, each block's
attention/MLP submodules, its final norm, and its LM head. GPT-2 stores
these at `model.transformer.h[i].attn`/`.mlp` and `model.transformer.ln_f`;
Qwen2 stores them at `model.model.layers[i].self_attn`/`.mlp` and
`model.model.norm`. That difference is isolated in one file,
`llm_viz/architectures.py`, as a small `Architecture` adapter per family —
a handful of accessor functions plus which config fields hold
num-heads/hidden-size/intermediate-size:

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
<!-- source: llm_viz/architectures.py:28-38 -->

`ModelRunner` picks the right adapter via `get_architecture(model)`, keyed
on `model.config.model_type`, and calls everything else — hook
registration, hidden-state capture, the logit lens, generation — through
that adapter. Adding a new family means writing one more `Architecture`
entry, not touching `model_runner.py`.

## How the capture actually works

![Runtime flow diagram](../diagrams/runtime-flow.jpg)

`ModelRunner` loads the model with `attn_implementation="eager"` and
`dtype=torch.float32`. Both choices are load-bearing, not defaults left
alone: eager attention is required because sdpa/flash attention
implementations silently drop the per-head attention-probability tensors
even when you ask for `output_attentions=True`. float32 sidesteps two
separate problems — bf16 being slow on CPU, and bf16 tensors that
`torch.Tensor.numpy()` can't convert directly.

`output_hidden_states=True` and `output_attentions=True` already expose
the residual stream before/after every block and the attention weights,
identically for every registered architecture. What they *don't* expose is
each block's attention and MLP sub-layer outputs before they're added back
into the residual stream — that information only exists momentarily inside
the block's forward pass. To capture it, the app attaches forward hooks
directly to each block's attention and MLP submodules:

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
<!-- source: llm_viz/model_runner.py:86-110 -->

The hooks only read (`.detach()`) tensors that already exist in the
forward pass — nothing is added to the graph or the module tree
permanently, and the handles are removed immediately after each call. This
relies on every registered architecture using the same pre-norm residual
shape (`x = x + attn(norm(x)); x = x + mlp(norm(x))`), which both GPT-2 and
Qwen2 do. It's also directly tested: `test_hooks_do_not_modify_weights` in
`tests/test_model_runner.py` verifies model weights are unchanged after a
captured forward pass.

Two of the derived views are worth calling out specifically. "Most-changed
tokens" is just the L2 norm of `hidden_state_out - hidden_state_in` per
sequence position — a cheap way to see which tokens a given layer actually
touched. "Top predicted next tokens" per layer uses the logit-lens
technique: apply the model's final layer norm and LM head directly to that
layer's hidden state, as if generation had stopped right there, via the
same `Architecture` adapter's `get_final_norm`/`get_lm_head` accessors.

## Engineering decisions

Live generation re-runs the entire captured forward pass once per new
token. That's O(n²) in sequence length rather than using incremental KV
caching — a deliberate trade for simplicity and correctness, acceptable
because the UI targets short demo sequences, not long-form generation.

Raw tensor values shown in the UI are capped to the first 16 hidden
dimensions (`RAW_DIMS_SHOWN = 16` in `app.py`), and only the
currently-inspected layer's tensors are ever rendered — this keeps the UI
responsive and memory use low even for models with a few thousand hidden
dimensions.

## Challenges

The one documented pitfall worth flagging for anyone doing similar work:
if you're trying to pull real attention-probability tensors out of a
recent Hugging Face model and getting `None` back despite passing
`output_attentions=True`, check your attention implementation. sdpa and
flash-attention backends will silently drop those tensors; only
`attn_implementation="eager"` returns them. That's the entire reason it's
hardcoded here rather than left as a default.

## Limitations

Only GPT-2 and Qwen2 are registered for full layer-internals capture today.
Adding another family means writing one more `Architecture` entry, and if
that family doesn't follow the standard pre-norm residual block shape,
`build_transform_steps` in `viz.py` (which assumes exactly that shape)
needs a look too. CPU inference on the larger checkpoints —
`gpt2-medium`, `Qwen/Qwen2.5-Coder-1.5B` — is noticeably slower than the
default `distilgpt2`. And the Ollama tab, by design, can never show
attention heatmaps, hidden-state evolution, the transform viewer, or the
logit lens, because none of that data exists on the other side of Ollama's
API.

## Setup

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
Tests run with `python -m pytest tests/ -q` — five test files cover pure
helpers, plotting smoke tests, the architecture registry (against fake
models, no download needed), integration tests against tiny real
checkpoints per architecture, and the Ollama client (mocked, no server
needed).

## A note on how this was built

Parts of the implementation and article development were assisted by
Claude and GitHub Copilot under my direction, with human review,
repository-based verification, testing, and guardrails.

## Conclusion

The interesting part of this project isn't any one visualization — it's
that the architecture-adapter pattern kept the hard part (hooking into a
live forward pass without touching weights) written exactly once, while
the part that actually varies between model families stayed isolated in a
handful of accessor functions. If you've ever wanted to actually watch a
transformer process a prompt instead of just reading about attention in
the abstract, that's what this gives you — locally, on your own machine,
against models you can pull yourself.
