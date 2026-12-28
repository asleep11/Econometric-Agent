#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

VENV_PY=".venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
  echo "[1/3] Creating local Python virtual environment .venv ..."
  if command -v python3.12 >/dev/null 2>&1; then
    SYS_PY="python3.12"
  elif command -v python3.13 >/dev/null 2>&1; then
    SYS_PY="python3.13"
  elif command -v python3 >/dev/null 2>&1; then
    SYS_PY="python3"
  else
    echo "[ERROR] Python 3.11+ not found. Please install Python 3.12+ first."
    exit 1
  fi
  "$SYS_PY" -m venv .venv
fi

if ! "$VENV_PY" -c "import pydantic_monty, pypdf, econ_agent, starlette, uvicorn, httpx, statsmodels, pyarrow, langchain, langgraph.checkpoint.sqlite.aio" >/dev/null 2>&1; then
  echo "[2/3] Installing dependencies (first run only)..."
  if ! "$VENV_PY" -m pip install -r requirements.txt -e .; then
    echo "Default PyPI failed, retrying with Tsinghua mirror..."
    "$VENV_PY" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt -e .
  fi
fi

if [ "${ECON_OPENBB:-0}" = "1" ]; then
  "$VENV_PY" -m pip install -r requirements.txt -r requirements-live.txt
fi
export ECON_AUTO_BROWSER=1
exec "$VENV_PY" -m econ_agent serve --host 127.0.0.1 --port 8765
