#!/usr/bin/env bash
set -euo pipefail

# Opportunistic background launcher for MEGA v5 in Debian WSL2.
# Automatically yields GPU + WSL2 RAM whenever a high-priority lease or
# watched external workload (e.g. prism_v3 / ModernGL) is active, and
# resumes from checkpoints/<run_name>_state.pt after cooldown.

ARBITER_SCRIPT="${GPU_ARBITER_SCRIPT:-/mnt/c/Users/AzurCrystal/.gpu_arbiter/gpu_arbiter.py}"
COOLDOWN="${GPU_ARBITER_COOLDOWN:-45}"
INIT_COOLDOWN="${GPU_ARBITER_INIT_COOLDOWN:-10}"
WATCH_PROC="${GPU_ARBITER_WATCH_PROC:-prism_v3,train_phase,moderngl}"
PY_BIN="${GPU_ARBITER_PYTHON:-$HOME/me-wsl/.venv/bin/python}"
if [ ! -x "$PY_BIN" ]; then
  PY_BIN="$(command -v python3 || command -v python)"
fi

exec "$PY_BIN" "$ARBITER_SCRIPT" run-bg \
  --name mega_v5 \
  --cooldown "$COOLDOWN" \
  --initial-cooldown "$INIT_COOLDOWN" \
  --watch-proc "$WATCH_PROC" \
  -- "$HOME/me-wsl/run_me.sh" -m me_rl.train_mega_v5_league --auto-resume "$@"
