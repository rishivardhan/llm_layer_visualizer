# Evidence Report

Generated: 2026-07-21. Scope: all five output drafts (medium-article.md,
devto-article.md, linkedin-post.md, x-post.md, x-thread.md) checked against
`publishing/research/project-analysis.md`.

## Method

1. Claim check — every factual sentence (numbers, feature claims, "tested"
   statements, architecture descriptions) traced against evidence pointers
   in `project-analysis.md` (56 pointers extracted).
2. Command check — every shell command shown (`python -m venv`,
   `pip install -r requirements.txt`, `python app.py`, `./run.sh`,
   `run.bat`, `python -m pytest tests/ -q`) matched verbatim against
   `README.md`.
3. Placeholder check — searched for `{{...}}` placeholders.
4. Sensitive-data scan — ran
   `python ~/.claude/technical-publishing-support/scripts/scan_sensitive_data.py`
   against all five output files.

## Findings

| Severity | Output file | Claim / content | Evidence source | Recommended correction |
|---|---|---|---|---|
| warning | devto-article.md:218 | Unresolved placeholder `{{REPO_URL}}` | N/A — placeholder by design | Replace with the real repository URL before publishing |
| warning | linkedin-post.md:35 | Unresolved placeholder `{{ARTICLE_URL}}` | N/A — placeholder by design | Replace with the real Medium/Dev.to article URL before publishing |
| warning | x-post.md:4 | Unresolved placeholder `{{ARTICLE_URL}}` | N/A — placeholder by design | Replace with the real article URL before publishing |
| warning | x-thread.md:28 | Unresolved placeholders `{{ARTICLE_URL}}` / `{{REPO_URL}}` | N/A — placeholder by design | Replace both with real URLs before publishing |

No **blocker** findings: no secrets, API keys, `.env`-style values, private
hostnames/IPs, or personal/customer data were found in any draft. No
**note**-level style findings recorded.

## Claim verification detail

- All architecture/design claims (hook lifecycle, `attn_implementation="eager"`,
  `dtype=torch.float32`, the `Architecture` adapter pattern, logit lens,
  most-changed-token L2 norm, O(n²) live generation, `RAW_DIMS_SHOWN = 16`,
  Ollama's black-box scoping) trace to specific `path:line` evidence in
  `project-analysis.md`, which itself traces to `README.md` and the source
  files directly.
- All code samples embedded in `medium-article.md` and `devto-article.md`
  (the `Architecture` dataclass, `_register_hooks`) are verbatim excerpts
  from `llm_viz/architectures.py:28-38` and `llm_viz/model_runner.py:86-110`
  respectively, tagged with `<!-- source: path:line -->` comments in the
  Medium draft.
- All setup/test commands shown in every draft match `README.md` verbatim
  (`python -m venv .venv`, `pip install -r requirements.txt`,
  `python app.py`, `./run.sh`, `run.bat`,
  `python -m pytest tests/ -q`).
- No production-usage, adoption, or performance-benchmark claims appear in
  any draft, consistent with the evidence gaps noted in
  `project-analysis.md` (no such data exists in the repository).
- The AI-assistance disclosure line in `medium-article.md`,
  `devto-article.md`, and `linkedin-post.md` matches
  `author-profile.yaml` → `preferred_disclosure` verbatim.

## Automated scanner output

```
[warning] devto-article.md:218 unresolved_placeholder: {{REPO_URL}}
[warning] linkedin-post.md:35 unresolved_placeholder: Full writeup: {{ARTICLE_URL}}
[warning] x-post.md:4 unresolved_placeholder: {{ARTICLE_URL}}
[warning] x-thread.md:28 unresolved_placeholder: 7/ {{ARTICLE_URL}} / {{REPO_URL}}
```
Exit code: 0 (no blockers).

## Outcome

No blockers. All four warnings are the intentional, unresolved
`{{ARTICLE_URL}}`/`{{REPO_URL}}` placeholders, expected to remain until the
author has real URLs to substitute at publish time. Workflow proceeds to
editorial-review.
