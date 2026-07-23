# Diagram Export Guide

Two diagrams were generated from `publishing/research/architecture-brief.md`:

- `architecture.mmd` — component/module diagram
- `runtime-flow.mmd` — sequence diagram of the Layer Inspector request path

Both were already rendered in this environment via the Mermaid CLI and are
available as `.png` and `.jpg` (Medium-ready) files in this directory. If
you need to re-render after editing a `.mmd` file, here's how.

## Why an image, not raw Mermaid, for Medium

Medium does not natively render Mermaid syntax — pasting a ` ```mermaid `
fenced block there just shows as a plain code block. You need a rendered
image (PNG/JPG/SVG) embedded instead.

Dev.to, GitHub, and most other Markdown renderers **do** support
` ```mermaid ` fenced blocks natively, so `devto-article.md` embeds the raw
Mermaid source directly rather than an image.

## How to re-render

**Option 1 — Mermaid CLI (what was used here):**
```bash
npx -y @mermaid-js/mermaid-cli -i architecture.mmd -o architecture.png -b white
npx -y @mermaid-js/mermaid-cli -i runtime-flow.mmd -o runtime-flow.png -b white
```
Then convert to JPG for Medium:
```python
from PIL import Image
Image.open("architecture.png").convert("RGB").save("architecture.jpg", "JPEG")
```

**Option 2 — Mermaid Live Editor:** paste the `.mmd` contents into
https://mermaid.live, then use its Export panel to download PNG/SVG.

**Option 3 — VS Code Mermaid preview extension:** open the `.mmd` file with
a Mermaid preview extension installed, then use its built-in export-to-image
command.

## Files in this directory

- `architecture.mmd` / `architecture.png` / `architecture.jpg`
- `runtime-flow.mmd` / `runtime-flow.png` / `runtime-flow.jpg`
