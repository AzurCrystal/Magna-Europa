"""
M4 Gate Verification on `checkpoints/europe_10y_m4_league_best.pt`:
  - Warmed-up B=1 BF16 3-layer latency on 19,340-province 3-faction Europe (< 80 ms gate)
  - Live HTTP + WebSocket E2E (`policy_server.py` + `me-server.exe`) in BOTH `brain` & `micro` modes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE_DIR / "tools"))

from verify_m3_v4_e2e import bench_v4_m3_latency, run_v4_m3_e2e


def main() -> None:
    sc = "data/europe_1936_m3_3faction.bin"
    ckpt = "checkpoints/europe_10y_m4_league_best.pt"
    results = {
        "latency_m4_league_europe": bench_v4_m3_latency(sc, ckpt),
        "e2e_m4_league_brain": run_v4_m3_e2e("brain", sc, ckpt, 18490, 18480, ws_steps=4),
        "e2e_m4_league_micro": run_v4_m3_e2e("micro", sc, ckpt, 18491, 18481, ws_steps=4),
    }
    out_path = ENGINE_DIR / "data" / "m4_league_e2e_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
