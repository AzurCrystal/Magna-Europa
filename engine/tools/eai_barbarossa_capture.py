"""
Automated Full-Campaign Expert AI (Zero-Cheat Standard Full-Tryhard Mode) GER vs SOV Capture Harness.

Runs Magna Europa: Reforged + Expert AI for Magna Europa (`ME_EAI_DIFF_STANDARD` + `ME_EAI_BLOC_NONE`
— zero hidden numerical buffs, full Expert AI meta templates/designs/CSR battle commander/air sectors):

  Phase A (1936.1.1 -> Barbarossa outbreak):
    Launches `hoi4.exe` via `tools/hoi4_spectate.py fast --autosave MONTHLY` (strictly observing
    AGENTS.md Rule 6), verifies `MER_EAI_enabled=1` & zero-cheat Standard mode, archives key
    monthly milestones (1939.9 Poland, 1940.6 France, 1941.6 Barbarossa), and stops cleanly once
    GER <-> SOV active war is detected (or `--max-minutes` reached).

  Phase B (Consecutive 24h Active GER-SOV Combat Capture):
    Loads the captured Barbarossa start save with `--autosave DAILY`, records 5 consecutive 24h
    plaintext `.hoi4` combat saves (`barb_day00.hoi4` .. `barb_day04.hoi4`), stops `hoi4.exe`,
    restores graphics settings, runs `me-diff barbarossa-audit` across the series, and renders
    the Eastern Front War Atlas via `tools/render_eai_war_atlas.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = REPO_ROOT / "engine"
SPECTATE = REPO_ROOT / "tools" / "hoi4_spectate.py"
ATLAS = REPO_ROOT / "tools" / "render_eai_war_atlas.py"
ME_DIFF = ENGINE_DIR / "target" / "release" / "me-diff.exe"
HOI4_DOCS = Path(os.path.expanduser("~/Documents/Paradox Interactive/Hearts of Iron IV"))
HOI4_SAVES = HOI4_DOCS / "save games"
DLC_LOAD = HOI4_DOCS / "dlc_load.json"
OUT_DIR = ENGINE_DIR / "data" / "eai_barbarossa"


def verify_eai_enabled_in_launcher() -> None:
    if not DLC_LOAD.exists():
        raise RuntimeError(f"Missing {DLC_LOAD}")
    data = json.loads(DLC_LOAD.read_text(encoding="utf-8"))
    mods = data.get("enabled_mods", [])
    has_me = any("magna-europa" in m.lower() for m in mods)
    has_eai = any("eai" in m.lower() for m in mods)
    print(f"dlc_load.json enabled_mods: {mods}", flush=True)
    if not (has_me and has_eai):
        raise RuntimeError("Both Magna Europa and Expert AI for Magna Europa must be enabled in dlc_load.json!")


def quick_probe_save(save_path: Path) -> dict:
    """Fast scan of save date, EAI zero-cheat flags, and GER<->SOV war status."""
    date = ""
    eai = False
    std = False
    buff = False
    ger_sov_war = False
    in_flags = False
    in_combat = False
    in_lc = False
    w_depth = 0
    w_ger = False
    w_sov = False
    with save_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            st = line.strip()
            if not line.startswith(("\t", " ")):
                if st.startswith("date="):
                    date = st[5:].strip('"')
                    continue
                elif st == "flags={":
                    in_flags, in_combat = True, False
                    continue
                elif st == "combat={":
                    in_flags, in_combat = False, True
                    continue
                elif st.endswith("={") and len(st) > 2 and st[0].isalpha():
                    if in_combat:
                        break
                    in_flags, in_combat = False, False
                    continue
            if in_flags:
                low = st.lower()
                if low.startswith("mer_eai_enabled="):
                    eai = True
                elif low.startswith("me_eai_diff_standard="):
                    std = True
                elif low.startswith(("me_eai_diff_challenging=", "me_eai_diff_brutal=", "me_eai_bloc_")):
                    buff = True
            elif in_combat:
                if st == "land_combat={":
                    in_lc, w_depth, w_ger, w_sov = True, 1, False, False
                elif in_lc:
                    if '"GER"' in st or '"ROM"' in st or '"HUN"' in st:
                        w_ger = True
                    if '"SOV"' in st:
                        w_sov = True
                    w_depth += st.count("{") - st.count("}")
                    if w_depth <= 0:
                        in_lc = False
                        if w_ger and w_sov:
                            ger_sov_war = True
    return {"date": date, "eai": eai, "zero_cheat": std and not buff, "ger_sov_war": ger_sov_war}


def stop_hoi4_and_restore() -> None:
    subprocess.run(["taskkill", "/IM", "hoi4.exe", "/F"], capture_output=True)
    time.sleep(2.5)
    subprocess.run([sys.executable, str(SPECTATE), "restore"], cwd=REPO_ROOT, check=False)


def run_phase_a(max_minutes: int, start_save: str | None = None) -> Path | None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(SPECTATE), "fast", "--autosave", "MONTHLY"]
    if start_save:
        cmd.extend(["--start-save", start_save])
    print(f"[Phase A] Launching hoi4.exe Expert AI Standard (Zero-Cheat) run (budget={max_minutes}m)...", flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    auto = HOI4_SAVES / "autosave.hoi4"
    last_mtime = auto.stat().st_mtime if auto.exists() else 0.0
    deadline = time.time() + max_minutes * 60
    saved_milestones: set[str] = set()
    barb_t0: Path | None = None
    latest_save: Path | None = None

    try:
        while time.time() < deadline:
            if auto.exists():
                mt = auto.stat().st_mtime
                if mt > last_mtime + 0.5:
                    time.sleep(1.0)
                    last_mtime = auto.stat().st_mtime
                    tmp = OUT_DIR / "_probe_latest.hoi4"
                    shutil.copy2(auto, tmp)
                    info = quick_probe_save(tmp)
                    date = info["date"]
                    print(
                        f"  [Monthly] date={date:13s} | EAI={info['eai']} | ZeroCheat={info['zero_cheat']} | GER-SOV_War={info['ger_sov_war']} | size={tmp.stat().st_size/1e6:.1f}MB",
                        flush=True,
                    )
                    if date:
                        parts = date.split(".")
                        ym = f"{parts[0]}_{int(parts[1]):02d}" if len(parts) >= 2 else date
                        latest_save = OUT_DIR / f"eai_{ym}.hoi4"
                        if ym in ("1936_02", "1939_09", "1939_10", "1940_06", "1941_05", "1941_06", "1941_07") and ym not in saved_milestones:
                            shutil.copy2(tmp, latest_save)
                            saved_milestones.add(ym)
                            print(f"    -> Archived milestone {latest_save.name}", flush=True)
                    if info["ger_sov_war"]:
                        barb_t0 = OUT_DIR / "eai_barbarossa_t0.hoi4"
                        shutil.copy2(tmp, barb_t0)
                        print(f"  [Phase A] GER <-> SOV ACTIVE WAR DETECTED at {date}! Saved {barb_t0.name}", flush=True)
                        break
            time.sleep(2.5)
    finally:
        print("[Phase A] Stopping hoi4.exe and restoring graphics settings...", flush=True)
        stop_hoi4_and_restore()

    return barb_t0 or (OUT_DIR / "_probe_latest.hoi4" if (OUT_DIR / "_probe_latest.hoi4").exists() else None)


def run_phase_b(barb_t0: Path, daily_count: int = 5, max_seconds: int = 360) -> list[Path]:
    temp_save_name = "me_eai_barb_t0"
    temp_save_path = HOI4_SAVES / f"{temp_save_name}.hoi4"
    shutil.copy2(barb_t0, temp_save_path)
    print(f"[Phase B] Launching hoi4.exe DAILY combat capture from {barb_t0.name} (target={daily_count} days)...", flush=True)

    captured: list[Path] = []
    auto = HOI4_SAVES / "autosave.hoi4"
    last_mtime = auto.stat().st_mtime if auto.exists() else 0.0
    try:
        subprocess.run(
            [sys.executable, str(SPECTATE), "fast", "--autosave", "DAILY", "--start-save", temp_save_name],
            cwd=REPO_ROOT,
            check=True,
        )
        deadline = time.time() + max_seconds
        while time.time() < deadline and len(captured) < daily_count:
            if auto.exists():
                mt = auto.stat().st_mtime
                if mt > last_mtime + 0.5:
                    time.sleep(1.0)
                    last_mtime = auto.stat().st_mtime
                    dst = OUT_DIR / f"barb_day{len(captured):02d}.hoi4"
                    shutil.copy2(auto, dst)
                    info = quick_probe_save(dst)
                    captured.append(dst)
                    print(
                        f"  [Daily {len(captured)}/{daily_count}] {dst.name} | date={info['date']} | GER-SOV_War={info['ger_sov_war']} | {dst.stat().st_size/1e6:.1f}MB",
                        flush=True,
                    )
            time.sleep(1.5)
    finally:
        print("[Phase B] Stopping hoi4.exe, cleaning temp save, and restoring settings...", flush=True)
        stop_hoi4_and_restore()
        if temp_save_path.exists():
            temp_save_path.unlink()
    return captured


def main() -> None:
    ap = argparse.ArgumentParser(description="Expert AI (Zero-Cheat Standard) GER-SOV Live Capture & Audit")
    ap.add_argument("--max-minutes", type=int, default=22, help="Phase A timeout in minutes (1936->Barbarossa)")
    ap.add_argument("--daily-count", type=int, default=5, help="Phase B consecutive 24h combat captures")
    ap.add_argument("--start-save", type=str, default=None, help="Optional existing save (no .hoi4) to resume Phase A")
    ap.add_argument("--daily-only-save", type=str, default=None, help="Skip Phase A and run Phase B directly on this save path")
    args = ap.parse_args()

    verify_eai_enabled_in_launcher()
    if args.daily_only_save:
        t0_save = Path(args.daily_only_save)
    else:
        t0_save = run_phase_a(args.max_minutes, start_save=args.start_save)

    if not t0_save or not t0_save.exists():
        print("No save captured in Phase A.")
        return

    print("\n=== Running me-diff barbarossa-audit on Phase A endpoint ===", flush=True)
    subprocess.run([str(ME_DIFF), "barbarossa-audit", "--save", str(t0_save)], cwd=ENGINE_DIR, check=False)

    info = quick_probe_save(t0_save)
    if info["ger_sov_war"]:
        daily_saves = run_phase_b(t0_save, daily_count=args.daily_count)
        if len(daily_saves) >= 2:
            print("\n=== Running me-diff barbarossa-audit (Day 0 -> Day N) ===", flush=True)
            subprocess.run(
                [str(ME_DIFF), "barbarossa-audit", "--save", str(daily_saves[0]), "--save-b", str(daily_saves[-1])],
                cwd=ENGINE_DIR,
                check=False,
            )
        if daily_saves and ATLAS.exists():
            atlas_out = OUT_DIR / "atlas_east_front.png"
            print(f"\n=== Rendering Expert AI Eastern Front Atlas -> {atlas_out} ===", flush=True)
            subprocess.run(
                [sys.executable, str(ATLAS), str(daily_saves[-1]), "--view", "east_front", "-o", str(atlas_out)],
                cwd=REPO_ROOT,
                check=False,
            )
    else:
        print(
            f"Note: GER-SOV war had not started by {info['date']} within {args.max_minutes}m budget. "
            f"Resume seamlessly with `--start-save` after copying {t0_save} into HOI4 save games.",
            flush=True,
        )


if __name__ == "__main__":
    main()
