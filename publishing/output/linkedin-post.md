If you're trying to pull real per-head attention weights out of a modern
Hugging Face model and getting `None` back despite passing
`output_attentions=True`, check your attention implementation — sdpa and
flash-attention backends drop those tensors silently. Only
`attn_implementation="eager"` returns them.

That's one of the things I ran into building the LLM Layer Visualizer, a
local Gradio app that captures a full transformer forward pass and lets
you step through it layer by layer: attention, MLP, residual stream
deltas, and "logit lens" next-token predictions if generation stopped at
that layer. It runs entirely on your own machine via Hugging Face
Transformers — no API keys, no network calls beyond the one-time model
download.

The part I'd actually highlight, though, isn't the visualization — it's
the architecture. GPT-2 and Qwen2 store their decoder blocks and
attention/MLP submodules in structurally different places. Rather than
branching on model type throughout the forward-pass logic, that difference
is isolated behind one small adapter per family. Hooks, hidden-state
capture, and the logit lens are all written once and work identically for
both.

A few things worth remembering from this build:

- sdpa/flash-attention silently drop attention weights — eager attention
  is the only mode that returns them.
- Isolating model-family differences behind one adapter, instead of
  branching per-feature, keeps the core logic written exactly once.
- Read-only forward hooks, removed right after each pass, let you capture
  internals without risking a weight mutation — worth a test that actually
  asserts that.
- Being honest about what a black-box API (Ollama, here) can't expose beats
  faking a feature that isn't really there.

Full writeup: {{ARTICLE_URL}}

Parts of the implementation and article development were assisted by
Claude and GitHub Copilot under my direction, with human review,
repository-based verification, testing, and guardrails.

#SoftwareEngineering #MachineLearning #PyTorch #OpenSource #LLM
