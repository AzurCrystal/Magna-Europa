#!/usr/bin/env python3
"""
Cross-Platform Windows <-> WSL2 Priority GPU Arbiter & Background Supervisor.

Zero external dependencies (Python 3.9+ stdlib only). Works identically from
Windows PowerShell/CMD and Debian/Linux WSL2 against a single shared directory:
  Windows: C:\\Users\\<User>\\.gpu_arbiter
  WSL2   : /mnt/c/Users/<User>/.gpu_arbiter

Typical usage:
  1. High-priority task (e.g., FFXIV Prism training or rendering):
       python /mnt/c/Users/AzurCrystal/.gpu_arbiter/gpu_arbiter.py hold --owner prism_v3 -- <cmd...>
       python C:\\Users\\AzurCrystal\\.gpu_arbiter\\gpu_arbiter.py hold --owner prism_v3 -- <cmd...>

  2. Manual multi-command lock (optional):
       python gpu_arbiter.py acquire --owner prism_v3 --ttl 1800
       ... run commands ...
       python gpu_arbiter.py release --owner prism_v3

  3. Low-priority opportunistic background training (e.g., MEGA v5 in WSL2):
       python gpu_arbiter.py run-bg --name mega_v5 --cooldown 45 -- ~/me-wsl/run_me.sh -m me_rl.train_mega_v5_league --auto-resume ...

  4. Inspect live state:
       python gpu_arbiter.py status
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

DEFAULT_WATCH_PROCS = ("prism_v3", "train_phase", "moderngl")
YIELD_EXIT_CODE = 75


def current_host_os() -> str:
    if os.name == "nt":
        return "windows"
    try:
        rel = os.uname().release.lower()
        if "microsoft" in rel or "wsl" in rel:
            return "wsl"
    except Exception:
        pass
    return "linux"


def resolve_arbiter_dir(explicit: str = "") -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env_dir = os.environ.get("GPU_ARBITER_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    if os.name == "nt":
        return Path.home() / ".gpu_arbiter"

    # Under WSL2, prefer the shared Windows user home so Windows & WSL2 share one lock dir.
    mnt_users = Path("/mnt/c/Users")
    if mnt_users.is_dir():
        skip = {"public", "default", "default user", "all users", "desktop.ini"}
        linux_user = os.environ.get("USER", "").lower()
        candidates: list[Path] = []
        try:
            for entry in sorted(mnt_users.iterdir()):
                if not entry.is_dir():
                    continue
                if entry.name.lower() in skip:
                    continue
                if linux_user and entry.name.lower() == linux_user:
                    return entry / ".gpu_arbiter"
                if (entry / ".gpu_arbiter").exists():
                    return entry / ".gpu_arbiter"
                candidates.append(entry)
        except Exception:
            pass
        if len(candidates) == 1:
            return candidates[0] / ".gpu_arbiter"
    return Path.home() / ".gpu_arbiter"


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
    data = json.dumps(payload, indent=2, ensure_ascii=False)
    tmp.write_text(data, encoding="utf-8")
    # Windows/9p can occasionally raise transient PermissionError during rapid replace; retry briefly.
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except OSError:
            if attempt == 4:
                try:
                    tmp.unlink(missing_ok=True)
                except Exception:
                    pass
                raise
            time.sleep(0.05)


def read_json_safe(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def pid_is_alive_local(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == STILL_ACTIVE
                return True
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return True


def list_live_leases(arbiter_dir: Path, prune: bool = True) -> list[dict[str, Any]]:
    leases_dir = arbiter_dir / "leases"
    if not leases_dir.is_dir():
        return []
    now = time.time()
    my_os = current_host_os()
    live: list[dict[str, Any]] = []
    for lp in sorted(leases_dir.glob("*.json")):
        data = read_json_safe(lp)
        if not isinstance(data, dict):
            if prune:
                try:
                    if now - lp.stat().st_mtime > 5.0:
                        lp.unlink(missing_ok=True)
                except Exception:
                    pass
            continue
        ttl = float(data.get("ttl_sec", 90.0))
        hb = float(data.get("heartbeat_at", data.get("created_at", 0.0)))
        expired = ttl > 0.0 and (now - hb) > ttl
        pid = int(data.get("pid", 0) or 0)
        dead_local = pid > 0 and data.get("host_os") == my_os and not pid_is_alive_local(pid)
        if expired or dead_local:
            if prune:
                try:
                    lp.unlink(missing_ok=True)
                except Exception:
                    pass
            continue
        data["_path"] = str(lp)
        data["_age_sec"] = round(max(0.0, now - float(data.get("created_at", hb))), 1)
        data["_ttl_left_sec"] = round(max(0.0, ttl - (now - hb)), 1) if ttl > 0.0 else -1.0
        live.append(data)
    return live


def query_gpu_stats() -> dict[str, int] | None:
    """Return {'util_pct', 'vram_used_mb', 'vram_total_mb'} via nvidia-smi, or None."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3.0,
            text=True,
        ).strip()
        if not out:
            return None
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 3:
            return None
        return {
            "util_pct": int(float(parts[0])),
            "vram_used_mb": int(float(parts[1])),
            "vram_total_mb": int(float(parts[2])),
        }
    except Exception:
        return None


def _posix_descendant_pids(root_pid: int) -> set[int]:
    """Return root_pid and all its descendant PIDs on Linux/WSL2 via /proc."""
    if os.name == "nt":
        return {root_pid}
    children_map: dict[int, list[int]] = {}
    proc_root = Path("/proc")
    try:
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                stat = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
                rparen = stat.rfind(")")
                if rparen == -1:
                    continue
                fields = stat[rparen + 2 :].split()
                if len(fields) >= 2:
                    ppid = int(fields[1])
                    children_map.setdefault(ppid, []).append(pid)
            except Exception:
                continue
    except Exception:
        return {root_pid}

    tree: set[int] = set()
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        if cur in tree:
            continue
        tree.add(cur)
        stack.extend(children_map.get(cur, ()))
    return tree


def scan_watched_procs(patterns: list[str], exclude_pids: set[int] | None = None) -> list[dict[str, Any]]:
    """Scan local /proc (Linux/WSL2) for external processes matching any pattern."""
    clean_pats = [p.strip().lower() for p in patterns if p.strip()]
    if not clean_pats or os.name == "nt":
        return []
    excl = exclude_pids or set()
    matches: list[dict[str, Any]] = []
    proc_root = Path("/proc")
    try:
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid in excl:
                continue
            try:
                raw = (entry / "cmdline").read_bytes()
            except Exception:
                continue
            if not raw:
                continue
            cmdline = raw.replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip()
            low = cmdline.lower()
            if "gpu_arbiter.py" in low:
                continue
            for pat in clean_pats:
                if pat in low:
                    matches.append({"pid": pid, "pattern": pat, "cmdline": cmdline[:200]})
                    break
    except Exception:
        pass
    return matches


def bg_status_path(arbiter_dir: Path) -> Path:
    return arbiter_dir / "bg_worker.json"


def bg_worker_is_busy(arbiter_dir: Path) -> tuple[bool, dict[str, Any] | None]:
    """Return (is_busy, status_dict) indicating whether a live bg worker still holds GPU/RAM."""
    st = read_json_safe(bg_status_path(arbiter_dir))
    if not isinstance(st, dict):
        return False, None
    state = str(st.get("state", ""))
    updated = float(st.get("updated_at", 0.0))
    now = time.time()
    # Consider stale if supervisor hasn't updated heartbeat in >30s
    if now - updated > 30.0:
        return False, st
    my_os = current_host_os()
    sup_pid = int(st.get("supervisor_pid", 0) or 0)
    if sup_pid > 0 and st.get("host_os") == my_os and not pid_is_alive_local(sup_pid):
        return False, st
    wrk_pid = int(st.get("worker_pid", 0) or 0)
    if wrk_pid > 0 and st.get("host_os") == my_os and not pid_is_alive_local(wrk_pid):
        return False, st
    if state in ("running", "yielding", "starting"):
        return True, st
    return False, st


def wait_for_bg_yield(arbiter_dir: Path, timeout_sec: float, owner: str) -> None:
    busy, st = bg_worker_is_busy(arbiter_dir)
    if not busy:
        return
    bg_name = st.get("name", "bg_worker") if st else "bg_worker"
    print(
        f"[gpu-arbiter] High-prio lease active ({owner}). Waiting for `{bg_name}` to save & yield GPU/RAM...",
        flush=True,
    )
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_sec:
        time.sleep(0.25)
        busy, st = bg_worker_is_busy(arbiter_dir)
        if not busy:
            dt = time.monotonic() - t0
            state = st.get("state", "yielded") if st else "stopped"
            print(
                f"[gpu-arbiter] `{bg_name}` yielded cleanly in {dt:.1f}s (state={state}). GPU/RAM clear!",
                flush=True,
            )
            return
    print(
        f"[gpu-arbiter] Warning: `{bg_name}` did not report yielded within {timeout_sec:.0f}s; proceeding anyway.",
        flush=True,
    )


def _create_lease_file(
    arbiter_dir: Path,
    owner: str,
    pid: int,
    ttl_sec: float,
    cmd_str: str,
) -> tuple[str, Path, dict[str, Any]]:
    my_os = current_host_os()
    ts = time.strftime("%Y%m%d-%H%M%S")
    lease_id = f"{ts}-{my_os}-{pid}-{uuid.uuid4().hex[:6]}"
    now = time.time()
    payload = {
        "lease_id": lease_id,
        "owner": owner,
        "host_os": my_os,
        "pid": int(pid),
        "cmd": cmd_str[:300],
        "created_at": now,
        "heartbeat_at": now,
        "ttl_sec": float(ttl_sec),
    }
    lp = arbiter_dir / "leases" / f"{lease_id}.json"
    atomic_write_json(lp, payload)
    return lease_id, lp, payload


def cmd_hold(args: argparse.Namespace, arbiter_dir: Path) -> int:
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("[gpu-arbiter] Error: provide a command after `--`.", file=sys.stderr)
        return 2

    ttl = max(15.0, float(args.ttl))
    lease_id, lease_path, payload = _create_lease_file(
        arbiter_dir=arbiter_dir,
        owner=args.owner,
        pid=os.getpid(),
        ttl_sec=ttl,
        cmd_str=" ".join(cmd),
    )
    stop_hb = threading.Event()

    def _heartbeat() -> None:
        interval = max(2.0, min(15.0, ttl / 3.0))
        while not stop_hb.wait(interval):
            payload["heartbeat_at"] = time.time()
            try:
                atomic_write_json(lease_path, payload)
            except Exception:
                pass

    hb_thread = threading.Thread(target=_heartbeat, name="gpu-arbiter-hb", daemon=True)
    hb_thread.start()

    child: subprocess.Popen | None = None

    def _forward_sig(signum: int, _frame: Any) -> None:
        if child is not None and child.poll() is None:
            try:
                child.send_signal(signum)
            except Exception:
                pass

    signal.signal(signal.SIGINT, _forward_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _forward_sig)

    rc = 1
    try:
        wait_for_bg_yield(arbiter_dir, float(args.wait_yield), args.owner)
        env = os.environ.copy()
        env["GPU_ARBITER_DIR"] = str(arbiter_dir)
        env["GPU_ARBITER_LEASE_ID"] = lease_id
        child = subprocess.Popen(cmd, env=env)
        while True:
            try:
                rc = child.wait()
                break
            except KeyboardInterrupt:
                if child.poll() is None:
                    try:
                        child.send_signal(signal.SIGINT)
                    except Exception:
                        pass
    finally:
        stop_hb.set()
        hb_thread.join(timeout=1.0)
        try:
            lease_path.unlink(missing_ok=True)
        except Exception:
            pass
    return int(rc)


def cmd_acquire(args: argparse.Namespace, arbiter_dir: Path) -> int:
    ttl = max(30.0, float(args.ttl))
    # pid=0 so manual leases persist across shells until `release` or TTL expiry.
    lease_id, lease_path, _ = _create_lease_file(
        arbiter_dir=arbiter_dir,
        owner=args.owner,
        pid=0,
        ttl_sec=ttl,
        cmd_str="manual-acquire",
    )
    wait_for_bg_yield(arbiter_dir, float(args.wait_yield), args.owner)
    print(f"[gpu-arbiter] Acquired manual lease `{lease_id}` (owner={args.owner}, ttl={ttl:.0f}s, path={lease_path})", flush=True)
    return 0


def cmd_release(args: argparse.Namespace, arbiter_dir: Path) -> int:
    leases_dir = arbiter_dir / "leases"
    if not leases_dir.is_dir():
        print("[gpu-arbiter] No active leases.", flush=True)
        return 0
    removed = 0
    for lp in sorted(leases_dir.glob("*.json")):
        data = read_json_safe(lp) or {}
        if args.all:
            match = True
        elif args.lease_id:
            match = data.get("lease_id") == args.lease_id or lp.stem == args.lease_id
        elif args.owner:
            match = data.get("owner") == args.owner
        else:
            match = True
        if match:
            try:
                lp.unlink(missing_ok=True)
                removed += 1
            except Exception:
                pass
    print(f"[gpu-arbiter] Released {removed} lease(s).", flush=True)
    return 0


def cmd_status(args: argparse.Namespace, arbiter_dir: Path) -> int:
    leases = list_live_leases(arbiter_dir, prune=True)
    bg = read_json_safe(bg_status_path(arbiter_dir))
    bg_busy, _ = bg_worker_is_busy(arbiter_dir)
    watch_pats = [p.strip() for p in args.watch_proc.split(",") if p.strip()]
    excl = _posix_descendant_pids(os.getpid())
    if isinstance(bg, dict) and bg.get("host_os") == current_host_os():
        sup_pid = int(bg.get("supervisor_pid", 0) or 0)
        if sup_pid > 0 and pid_is_alive_local(sup_pid):
            excl |= _posix_descendant_pids(sup_pid)
    watched = scan_watched_procs(watch_pats, exclude_pids=excl)
    gpu = query_gpu_stats()

    report = {
        "arbiter_dir": str(arbiter_dir),
        "host_os": current_host_os(),
        "gpu": gpu,
        "high_prio_leases": [
            {k: v for k, v in item.items() if not k.startswith("_path")} for item in leases
        ],
        "watched_external_procs": watched,
        "bg_worker": bg,
        "bg_worker_busy": bg_busy,
    }
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    print(f"=== GPU Arbiter Status ({report['host_os']}) ===")
    print(f"Dir    : {arbiter_dir}")
    if gpu:
        print(f"GPU    : util={gpu['util_pct']}% | VRAM={gpu['vram_used_mb']}/{gpu['vram_total_mb']} MiB")
    else:
        print("GPU    : nvidia-smi unavailable")
    print(f"Leases : {len(leases)} active")
    for item in leases:
        print(
            f"  - {item['lease_id']} | owner={item['owner']} os={item['host_os']} pid={item['pid']} "
            f"age={item['_age_sec']}s ttl_left={item['_ttl_left_sec']}s | {item.get('cmd', '')[:80]}"
        )
    print(f"Watched: {len(watched)} external proc(s)")
    for w in watched:
        print(f"  - pid={w['pid']} pat={w['pattern']} | {w['cmdline'][:100]}")
    if isinstance(bg, dict):
        age = max(0.0, time.time() - float(bg.get("updated_at", 0.0)))
        print(
            f"BG     : name={bg.get('name')} state={bg.get('state')} busy={bg_busy} "
            f"sup_pid={bg.get('supervisor_pid')} wrk_pid={bg.get('worker_pid')} "
            f"yields={bg.get('yield_count', 0)} age={age:.1f}s reason={bg.get('reason', '')}"
        )
    else:
        print("BG     : none")
    return 0


def _terminate_worker_gracefully(
    proc: subprocess.Popen,
    grace_sec: float,
    write_status_fn: Any,
    reason: str,
) -> int:
    """Send SIGTERM to worker so it saves checkpoint & exits cleanly; escalate only after grace_sec."""
    if proc.poll() is not None:
        return int(proc.returncode)
    try:
        if os.name == "nt":
            proc.terminate()
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                os.kill(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return int(proc.poll() or 0)
    except Exception:
        pass

    t0 = time.monotonic()
    last_hb = t0
    while time.monotonic() - t0 < grace_sec:
        rc = proc.poll()
        if rc is not None:
            return int(rc)
        now = time.monotonic()
        if now - last_hb >= 1.0:
            write_status_fn("yielding", proc.pid, reason)
            last_hb = now
        time.sleep(0.25)

    # Grace period exceeded — force-kill entire process group so high-prio is never starved.
    print(f"[gpu-arbiter] Worker pid={proc.pid} exceeded {grace_sec:.0f}s yield grace; force-killing.", flush=True)
    try:
        if os.name == "nt":
            proc.kill()
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        return int(proc.wait(timeout=5.0))
    except Exception:
        return -9


def cmd_run_bg(args: argparse.Namespace, arbiter_dir: Path) -> int:
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("[gpu-arbiter] Error: provide background worker command after `--`.", file=sys.stderr)
        return 2

    my_os = current_host_os()
    my_pid = os.getpid()

    # Prevent accidental duplicate supervisor instances.
    existing = read_json_safe(bg_status_path(arbiter_dir))
    if isinstance(existing, dict) and existing.get("name") == args.name:
        ex_pid = int(existing.get("supervisor_pid", 0) or 0)
        ex_age = time.time() - float(existing.get("updated_at", 0.0))
        if (
            ex_pid > 0
            and ex_pid != my_pid
            and existing.get("host_os") == my_os
            and ex_age < 30.0
            and existing.get("state") not in ("stopped", "failed")
            and pid_is_alive_local(ex_pid)
        ):
            print(
                f"[gpu-arbiter] Another live supervisor for `{args.name}` is already running (pid={ex_pid}). Aborting.",
                file=sys.stderr,
            )
            return 3

    watch_pats = [p.strip() for p in args.watch_proc.split(",") if p.strip()]
    poll_sec = max(0.25, float(args.poll))
    cooldown_sec = max(0.0, float(args.cooldown))
    init_cooldown_sec = max(0.0, float(args.initial_cooldown))
    yield_grace_sec = max(3.0, float(args.yield_grace))
    idle_vram_mb = int(args.gpu_idle_vram_mb)
    idle_util_pct = int(args.gpu_idle_util)
    spike_vram_mb = int(args.vram_spike_mb)
    max_crashes = max(1, int(args.max_crashes))
    yield_rc = int(args.yield_exit_code)

    yield_count = 0
    last_rc: int | None = None
    consecutive_crashes = 0
    stop_requested = False
    active_proc: subprocess.Popen | None = None

    def _write_status(state: str, worker_pid: int | None, reason: str = "") -> None:
        atomic_write_json(
            bg_status_path(arbiter_dir),
            {
                "name": args.name,
                "state": state,
                "supervisor_pid": my_pid,
                "worker_pid": worker_pid,
                "host_os": my_os,
                "updated_at": time.time(),
                "reason": reason,
                "yield_count": yield_count,
                "last_exit_code": last_rc,
            },
        )

    def _on_stop_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[gpu-arbiter] Supervisor received signal {signum}; shutting down cleanly...", flush=True)

    signal.signal(signal.SIGINT, _on_stop_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_stop_signal)

    def _check_blockers(worker_running: bool, spike_streak: int) -> tuple[str, int]:
        leases = list_live_leases(arbiter_dir, prune=True)
        if leases:
            owners = ",".join(sorted({str(x.get("owner", "high_prio")) for x in leases}))
            return f"high_prio_lease:{owners}", 0

        if watch_pats:
            excl = _posix_descendant_pids(my_pid)
            watched = scan_watched_procs(watch_pats, exclude_pids=excl)
            if watched:
                first = watched[0]
                return f"external_proc:{first['pattern']}(pid={first['pid']})", 0

        if not args.no_gpu_sensor:
            gpu = query_gpu_stats()
            if gpu is not None:
                if not worker_running:
                    if gpu["vram_used_mb"] >= idle_vram_mb or gpu["util_pct"] >= idle_util_pct:
                        return f"external_gpu:{gpu['vram_used_mb']}MiB,{gpu['util_pct']}%", 0
                else:
                    if spike_vram_mb > 0 and gpu["vram_used_mb"] >= spike_vram_mb:
                        spike_streak += 1
                        if spike_streak >= 3:
                            return f"external_vram_spike:{gpu['vram_used_mb']}MiB", spike_streak
                        return "", spike_streak
        return "", 0

    print(
        f"[gpu-arbiter] Supervisor `{args.name}` started (os={my_os}, pid={my_pid}, dir={arbiter_dir})\n"
        f"              cooldown={cooldown_sec:.0f}s (init={init_cooldown_sec:.0f}s) | "
        f"watch_proc={watch_pats} | gpu_idle=<{idle_vram_mb}MiB,<{idle_util_pct}% | spike>={spike_vram_mb}MiB",
        flush=True,
    )

    has_launched_once = False
    has_ever_yielded = False
    clear_since: float | None = None
    last_log_state = ""

    try:
        while not stop_requested:
            blocker, _ = _check_blockers(worker_running=False, spike_streak=0)
            if blocker:
                clear_since = None
                st_name = "yielded" if has_ever_yielded else "idle_waiting"
                _write_status(st_name, None, blocker)
                if last_log_state != f"blocked:{blocker}":
                    print(f"[gpu-arbiter] Waiting ({st_name}): {blocker}", flush=True)
                    last_log_state = f"blocked:{blocker}"
                time.sleep(poll_sec)
                continue

            now = time.monotonic()
            if clear_since is None:
                clear_since = now
            req_cd = cooldown_sec if has_launched_once else init_cooldown_sec
            rem = req_cd - (now - clear_since)
            if rem > 0.0:
                reason = f"cooldown:{rem:.0f}s"
                _write_status("cooldown", None, reason)
                if last_log_state != "cooldown":
                    print(f"[gpu-arbiter] GPU/leases clear; cooling down {req_cd:.0f}s before launch...", flush=True)
                    last_log_state = "cooldown"
                time.sleep(min(poll_sec, max(0.2, rem)))
                continue

            # Clear & cooldown satisfied — launch background worker!
            has_launched_once = True
            last_log_state = "running"
            env = os.environ.copy()
            env["GPU_ARBITER_DIR"] = str(arbiter_dir)
            print(f"[gpu-arbiter] Launching `{args.name}`: {' '.join(cmd)}", flush=True)
            _write_status("starting", None, "")
            popen_kwargs: dict[str, Any] = {"env": env}
            if os.name != "nt":
                popen_kwargs["start_new_session"] = True
            active_proc = subprocess.Popen(cmd, **popen_kwargs)
            t_launch = time.monotonic()
            _write_status("running", active_proc.pid, "")

            spike_streak = 0
            yielded_this_run = False
            yield_reason = ""
            last_hb_ts = time.monotonic()

            while active_proc.poll() is None:
                if stop_requested:
                    _write_status("yielding", active_proc.pid, "supervisor_stop")
                    last_rc = _terminate_worker_gracefully(active_proc, yield_grace_sec, _write_status, "supervisor_stop")
                    active_proc = None
                    break

                blocker, spike_streak = _check_blockers(worker_running=True, spike_streak=spike_streak)
                if blocker:
                    yielded_this_run = True
                    yield_reason = blocker
                    print(f"[gpu-arbiter] Preempting `{args.name}` (pid={active_proc.pid}) due to: {blocker}", flush=True)
                    _write_status("yielding", active_proc.pid, blocker)
                    last_rc = _terminate_worker_gracefully(active_proc, yield_grace_sec, _write_status, blocker)
                    active_proc = None
                    yield_count += 1
                    has_ever_yielded = True
                    consecutive_crashes = 0
                    clear_since = None
                    _write_status("yielded", None, blocker)
                    print(
                        f"[gpu-arbiter] `{args.name}` yielded (rc={last_rc}, total_yields={yield_count}). Waiting for high-prio to finish.",
                        flush=True,
                    )
                    break

                now_m = time.monotonic()
                if now_m - last_hb_ts >= 2.0:
                    _write_status("running", active_proc.pid, "")
                    last_hb_ts = now_m
                time.sleep(poll_sec)

            if stop_requested:
                break
            if yielded_this_run:
                continue

            # Worker exited on its own.
            assert active_proc is not None
            last_rc = int(active_proc.returncode)
            run_dur = time.monotonic() - t_launch
            active_proc = None

            if last_rc == 0:
                print(f"[gpu-arbiter] `{args.name}` completed normally (exit 0, dur={run_dur:.1f}s).", flush=True)
                _write_status("stopped", None, "completed")
                return 0

            if last_rc == yield_rc:
                yield_count += 1
                has_ever_yielded = True
                consecutive_crashes = 0
                clear_since = None
                _write_status("yielded", None, "worker_self_yield")
                print(
                    f"[gpu-arbiter] `{args.name}` self-yielded (exit {yield_rc}, total_yields={yield_count}).",
                    flush=True,
                )
                continue

            # Unexpected non-zero exit
            if run_dur >= 120.0:
                consecutive_crashes = 1
            else:
                consecutive_crashes += 1
            print(
                f"[gpu-arbiter] `{args.name}` exited unexpectedly (rc={last_rc}, dur={run_dur:.1f}s, "
                f"crashes={consecutive_crashes}/{max_crashes}).",
                flush=True,
            )
            if consecutive_crashes >= max_crashes:
                _write_status("failed", None, f"exit_{last_rc}")
                return last_rc
            clear_since = None
            _write_status("cooldown", None, f"crash_backoff:{last_rc}")
            time.sleep(min(30.0, max(5.0, cooldown_sec)))

    finally:
        if active_proc is not None and active_proc.poll() is None:
            _terminate_worker_gracefully(active_proc, yield_grace_sec, _write_status, "supervisor_exit")
        cur_st = read_json_safe(bg_status_path(arbiter_dir)) or {}
        if cur_st.get("state") not in ("stopped", "failed"):
            _write_status("stopped", None, "supervisor_stopped")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cross-platform Windows <-> WSL2 GPU Priority Arbiter")
    parser.add_argument("--dir", dest="arbiter_dir", default="", help="Override shared arbiter directory.")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_hold = sub.add_parser("hold", help="Acquire high-priority GPU lease, wait for bg yield, run command, release.")
    p_hold.add_argument("--owner", default="high_prio", help="Logical owner name (e.g. prism_v3).")
    p_hold.add_argument("--ttl", type=float, default=90.0, help="Lease heartbeat TTL seconds (auto-refreshed while running).")
    p_hold.add_argument("--wait-yield", type=float, default=25.0, help="Max seconds to wait for background worker to yield.")
    p_hold.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute (prefix with `--`).")

    p_acq = sub.add_parser("acquire", help="Manually acquire a high-priority lease until `release` or TTL.")
    p_acq.add_argument("--owner", default="manual", help="Logical owner name.")
    p_acq.add_argument("--ttl", type=float, default=1800.0, help="Lease TTL seconds.")
    p_acq.add_argument("--wait-yield", type=float, default=25.0, help="Max seconds to wait for background worker to yield.")

    p_rel = sub.add_parser("release", help="Release high-priority lease(s).")
    p_rel.add_argument("--owner", default="", help="Release all leases matching owner.")
    p_rel.add_argument("--lease-id", default="", help="Release specific lease ID.")
    p_rel.add_argument("--all", action="store_true", help="Release all leases.")

    p_st = sub.add_parser("status", help="Show live arbiter leases, watched processes, GPU stats, and bg worker state.")
    p_st.add_argument("--watch-proc", default=",".join(DEFAULT_WATCH_PROCS))
    p_st.add_argument("--json", action="store_true")

    p_bg = sub.add_parser("run-bg", help="Supervise a low-priority background job that yields automatically to high-prio work.")
    p_bg.add_argument("--name", default="mega_v5", help="Background worker logical name.")
    p_bg.add_argument("--cooldown", type=float, default=45.0, help="Seconds GPU must stay clear after yield before resuming.")
    p_bg.add_argument("--initial-cooldown", type=float, default=10.0, help="Seconds GPU must stay clear before very first launch.")
    p_bg.add_argument("--poll", type=float, default=1.0, help="Polling interval seconds.")
    p_bg.add_argument("--yield-grace", type=float, default=25.0, help="Seconds to wait after SIGTERM before SIGKILL.")
    p_bg.add_argument("--watch-proc", default=",".join(DEFAULT_WATCH_PROCS), help="Comma-separated /proc substrings to yield to.")
    p_bg.add_argument("--gpu-idle-vram-mb", type=int, default=5500, help="Idle gate: require GPU VRAM < N MiB before launch.")
    p_bg.add_argument("--gpu-idle-util", type=int, default=30, help="Idle gate: require GPU util < N%% before launch.")
    p_bg.add_argument("--vram-spike-mb", type=int, default=30500, help="Running gate: yield if total VRAM >= N MiB for 3 polls (0=off).")
    p_bg.add_argument("--no-gpu-sensor", action="store_true", help="Disable nvidia-smi sensor (rely only on leases & watch-proc).")
    p_bg.add_argument("--max-crashes", type=int, default=5, help="Max consecutive unexpected crashes before stopping.")
    p_bg.add_argument("--yield-exit-code", type=int, default=YIELD_EXIT_CODE)
    p_bg.add_argument("cmd", nargs=argparse.REMAINDER, help="Background worker command (prefix with `--`).")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    arbiter_dir = resolve_arbiter_dir(args.arbiter_dir)
    arbiter_dir.mkdir(parents=True, exist_ok=True)
    (arbiter_dir / "leases").mkdir(parents=True, exist_ok=True)

    if args.subcmd == "hold":
        return cmd_hold(args, arbiter_dir)
    if args.subcmd == "acquire":
        return cmd_acquire(args, arbiter_dir)
    if args.subcmd == "release":
        return cmd_release(args, arbiter_dir)
    if args.subcmd == "status":
        return cmd_status(args, arbiter_dir)
    if args.subcmd == "run-bg":
        return cmd_run_bg(args, arbiter_dir)
    return 2


if __name__ == "__main__":
    sys.exit(main())
