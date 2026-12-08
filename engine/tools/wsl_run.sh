#!/usr/bin/env bash
set -euo pipefail
export VIRTUAL_ENV="$HOME/me-wsl/.venv"
export PATH="$VIRTUAL_ENV/bin:$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export CARGO_TARGET_DIR="$HOME/me-wsl/cargo-target"
export TORCHINDUCTOR_CACHE_DIR="$HOME/me-wsl/inductor-cache"
export TRITON_CACHE_DIR="$HOME/me-wsl/triton-cache"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export PYTHONPATH="/mnt/d/Projects/Magna-Europa/engine/python"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
cd /mnt/d/Projects/Magna-Europa/engine
exec "$VIRTUAL_ENV/bin/python" "$@"
