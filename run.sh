#!/usr/bin/env bash
# GD Analyzer launcher (macOS / Linux).
# Creates the virtualenv on first run, installs dependencies, then starts the
# app. Safe to run every time -- the slow steps are skipped once done.

set -euo pipefail
cd "$(dirname "$0")"

VENV=.venv
PY="$VENV/bin/python"
STAMP="$VENV/.deps-installed"

die() { printf '\n[X] %s\n' "$1" >&2; exit 1; }

# ---- Python -----------------------------------------------------------------
PYBIN=""
for c in python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1; then PYBIN="$c"; break; fi
done
[ -n "$PYBIN" ] || die "No Python 3.10-3.12 found. Install one and retry."

# ---- ffmpeg -----------------------------------------------------------------
command -v ffmpeg >/dev/null 2>&1 || die \
"ffmpeg is not installed. Every upload is decoded with it.
    macOS:         brew install ffmpeg
    Debian/Ubuntu: sudo apt install ffmpeg"

# ---- virtualenv -------------------------------------------------------------
if [ ! -x "$PY" ]; then
    echo "[1/3] Creating virtual environment in $VENV ..."
    "$PYBIN" -m venv "$VENV"
else
    echo "[1/3] Virtual environment present."
fi

# ---- dependencies -----------------------------------------------------------
# The stamp file avoids a slow pip resolve on every launch. Delete .venv or the
# stamp to force a reinstall after changing requirements.txt.
if [ ! -f "$STAMP" ]; then
    echo "[2/3] Installing dependencies. First run downloads ~500 MB, please wait."
    "$PY" -m pip install --upgrade pip --quiet
    "$PY" -m pip install -r requirements.txt
    echo installed > "$STAMP"
else
    echo "[2/3] Dependencies already installed."
fi

# ---- env file ---------------------------------------------------------------
if [ ! -f .env ]; then
    cp .env.example .env
    cat <<'EOF'

    Created .env from the template. You can paste your keys into it,
    or just type them into the app sidebar -- either works.

EOF
fi

echo "[3/3] Starting GD Analyzer at http://localhost:8501"
echo "      Press Ctrl+C to stop."
echo
exec "$PY" -m streamlit run app.py
