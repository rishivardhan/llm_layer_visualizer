#!/usr/bin/env bash
# One-command startup: creates/reuses a venv, installs deps, launches the app.
set -euo pipefail
cd "$(dirname "$0")"

VENV_DIR=".venv"
if [ ! -d "$VENV_DIR" ]; then
    python -m venv "$VENV_DIR"
fi

if [ -f "$VENV_DIR/Scripts/activate" ]; then
    source "$VENV_DIR/Scripts/activate"   # Windows (git-bash)
else
    source "$VENV_DIR/bin/activate"       # Linux/macOS
fi

pip install -q -r requirements.txt
python app.py
