@echo off
REM One-command startup: creates/reuses a venv, installs deps, launches the app.
cd /d "%~dp0"

if not exist ".venv" (
    python -m venv .venv
)

call .venv\Scripts\activate.bat
pip install -q -r requirements.txt
python app.py
