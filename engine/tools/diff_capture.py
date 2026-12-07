"""
Automated real `hoi4.exe` daily-autosave capture & me-diff runner.

Wraps `tools/hoi4_spectate.py` to safely run `hoi4.exe -hands_off --autosave DAILY`
without modifying any files in `mods/Magna-Europa/` while the game is alive (AGENTS.md Rule 6),
then snapshots consecutive plaintext `.hoi4` saves into `engine/data/hoi4_captures/`
and runs `me-diff` against them.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = REPO_ROOT / "engine"
SPECTATE = REPO_ROOT / "tools" / "hoi4_spectate.py"
HOI4_SAVES = Path(os.path.expanduser("~/Documents/Paradox Interactive/Hearts of Iron IV/save games"))
CAPTURE_DIR = ENGINE_DIR / "data" / "hoi4_captures"


def run_diff_on_existing() -> None:
    saves = sorted(HOI4_SAVES.glob("*.hoi4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not saves:
        print("No .hoi4 saves found in", HOI4_SAVES)
        return
    me_diff = ENGINE_DIR / "target" / "release" / "me-diff.exe"
    print(f"Running me-diff verify-formulas...")
    subprocess.run([str(me_diff), "verify-formulas"], cwd=ENGINE_DIR, check=True)
    print(f"\nInspecting latest real save: {saves[0].name}")
    subprocess.run([str(me_diff), "inspect-save", "--save", str(saves[0])], cwd=ENGINE_DIR, check=True)
    if len(saves) >= 2:
        print(f"\nComparing two real saves: {saves[1].name} -> {saves[0].name}")
        subprocess.run(
            [str(me_diff), "compare-saves", "--save-a", str(saves[1]), "--save-b", str(saves[0])],
            cwd=ENGINE_DIR,
            check=True,
        )
        print(f"\nReplaying T0 -> T1 inside me-sim (division-level diff)...")
        subprocess.run(
            [str(me_diff), "replay-save", "--save-a", str(saves[1]), "--save-b", str(saves[0])],
            cwd=ENGINE_DIR,
            check=False,
        )


def capture_live_daily(seconds: int, start_save: str | None = None) -> None:
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(SPECTATE), "fast", "--autosave", "DAILY"]
    if start_save:
        cmd.extend(["--start-save", start_save])
    print(f"Launching hoi4.exe via {SPECTATE} ({' '.join(cmd[3:])}) for up to {seconds}s...")
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    captured: list[Path] = []
    last_mtime = (HOI4_SAVES / "autosave.hoi4").stat().st_mtime if (HOI4_SAVES / "autosave.hoi4").exists() else 0.0
    deadline = time.time() + seconds
    try:
        while time.time() < deadline:
            auto = HOI4_SAVES / "autosave.hoi4"
            if auto.exists():
                mt = auto.stat().st_mtime
                if mt > last_mtime + 0.5:
                    # Wait briefly until hoi4.exe finishes flushing the ~80 MB file
                    time.sleep(0.8)
                    last_mtime = auto.stat().st_mtime
                    dst = CAPTURE_DIR / f"capture_{len(captured):03d}.hoi4"
                    shutil.copy2(auto, dst)
                    captured.append(dst)
                    print(f"  Captured {dst.name} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
                    if len(captured) >= 4:
                        print("  Reached 4 consecutive daily captures; ending live session early.", flush=True)
                        break
            time.sleep(1.5)
    finally:
        print("Stopping hoi4.exe and restoring graphics profile...", flush=True)
        subprocess.run(["taskkill", "/IM", "hoi4.exe", "/F"], capture_output=True)
        time.sleep(2.5)
        subprocess.run([sys.executable, str(SPECTATE), "restore"], cwd=REPO_ROOT, check=False)

    if len(captured) >= 2:
        me_diff = ENGINE_DIR / "target" / "release" / "me-diff.exe"
        subprocess.run(
            [str(me_diff), "compare-saves", "--save-a", str(captured[0]), "--save-b", str(captured[-1])],
            cwd=ENGINE_DIR,
            check=True,
        )
        print(f"\nRunning division-level me-sim replay diff on {captured[0].name} -> {captured[1].name}...")
        subprocess.run(
            [str(me_diff), "replay-save", "--save-a", str(captured[0]), "--save-b", str(captured[1])],
            cwd=ENGINE_DIR,
            check=False,
        )
    else:
        print(f"Captured only {len(captured)} daily saves within {seconds}s window.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Real hoi4.exe differential capture & verification")
    ap.add_argument("--live", action="store_true", help="Launch hoi4.exe -hands_off --autosave DAILY")
    ap.add_argument("--seconds", type=int, default=180, help="Capture window in seconds when --live")
    ap.add_argument("--start-save", type=str, default=None, help="Optional save name (no .hoi4) to load directly")
    args = ap.parse_args()
    if args.live:
        capture_live_daily(args.seconds, start_save=args.start_save)
    else:
        run_diff_on_existing()


if __name__ == "__main__":
    main()
