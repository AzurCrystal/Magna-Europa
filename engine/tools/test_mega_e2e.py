"""
Live End-to-End Verification of Unified 3-Layer HOI4 MEGA AI Policy Server + Rust Lockstep Host (`me-server`).

Tests BOTH co-existing runtime modes (`--mode brain` micro_budget=0.15 AND `--mode micro` micro_budget=1.0):
  1. HTTP `/health`, `/macro` (Layer 3 Focus/Tech/Laws/Construction/Production/Recruitment), and `/act` latency
  2. Live Rust `me-server` HTTP `/api/scenario` + WebSocket `/ws` stepping 48 simulated hours with `ger_ctrl="ai_nn"`
  3. Guaranteed clean teardown of all spawned servers in `finally` blocks.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import me_sim_py


def http_get_json(url: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        assert resp.status == 200, f"GET {url} returned {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict, timeout: float = 5.0) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"POST {url} returned {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def wait_http(url: str, timeout_s: float = 20.0) -> dict:
    t0 = time.perf_counter()
    last_err = None
    while time.perf_counter() - t0 < timeout_s:
        try:
            return http_get_json(url, timeout=2.0)
        except Exception as e:
            last_err = e
            time.sleep(0.25)
    raise RuntimeError(f"Server at {url} failed to start within {timeout_s}s: {last_err}")


class SimpleWsClient:
    """Minimal pure-stdlib RFC-6455 WebSocket client (text frames, supports >64KB frames)."""

    def __init__(self, host: str, port: int, path: str = "/ws", timeout: float = 15.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake closed")
            buf += chunk
        head, self._extra = buf.split(b"\r\n\r\n", 1)
        if b"101 " not in head.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"WebSocket handshake failed: {head!r}")

    def _recv_exact(self, n: int) -> bytes:
        out = bytearray()
        if self._extra:
            take = min(n, len(self._extra))
            out.extend(self._extra[:take])
            self._extra = self._extra[take:]
        while len(out) < n:
            chunk = self.sock.recv(n - len(out))
            if not chunk:
                raise RuntimeError("WebSocket EOF")
            out.extend(chunk)
        return bytes(out)

    def send_text(self, text: str) -> None:
        data = text.encode("utf-8")
        mask = os.urandom(4)
        n = len(data)
        hdr = bytearray([0x81])
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", n))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
        self.sock.sendall(bytes(hdr) + masked)

    def recv_text(self) -> str:
        while True:
            b1, b2 = self._recv_exact(2)
            op = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            ln = b2 & 0x7F
            if ln == 126:
                ln = struct.unpack("!H", self._recv_exact(2))[0]
            elif ln == 127:
                ln = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            payload = self._recv_exact(ln)
            if masked:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if op == 1:
                return payload.decode("utf-8")
            if op == 9:  # ping -> pong
                self.sock.sendall(bytes([0x8A, 0x80]) + os.urandom(4))
            elif op == 8:
                raise RuntimeError("WebSocket closed by peer")

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


def ws_step_test(port: int, steps: int = 8, hours_per_step: int = 6) -> dict:
    t_lat = []
    ws = SimpleWsClient("127.0.0.1", port, "/ws")
    try:
        init_msg = json.loads(ws.recv_text())
        assert init_msg["kind"] == "frame"
        ws.send_text(json.dumps({
            "cmd": "reset",
            "seed": 42,
            "ger_ctrl": "ai_nn",
            "pol_ctrl": "bot",
            "doctrine_ger": 0,
            "doctrine_pol": 0,
        }))
        _ = json.loads(ws.recv_text())

        nn_online_hits = 0
        last_frame = None
        for _ in range(steps):
            t0 = time.perf_counter()
            ws.send_text(json.dumps({"cmd": "step", "hours": hours_per_step}))
            msg = json.loads(ws.recv_text())
            t_lat.append((time.perf_counter() - t0) * 1000.0)
            if msg.get("nn_online"):
                nn_online_hits += 1
            last_frame = msg["frame"]
        return {
            "steps": steps,
            "sim_hours": last_frame["hour"],
            "nn_online_hits": nn_online_hits,
            "ger_divs": last_frame["ger_divs_alive"],
            "pol_divs": last_frame["pol_divs_alive"],
            "avg_step_ms": round(sum(t_lat) / len(t_lat), 2),
            "max_step_ms": round(max(t_lat), 2),
        }
    finally:
        ws.close()


def run_mode_e2e(mode: str, scenario: str, ckpt: str, port_pol: int, port_srv: int) -> dict:
    engine_dir = Path(__file__).resolve().parent.parent
    py_exe = str(engine_dir / ".venv" / "Scripts" / "python.exe")
    srv_exe = str(engine_dir / "target" / "release" / "me-server.exe")
    env_vars = os.environ.copy()
    env_vars["PYTHONPATH"] = str(engine_dir / "python")

    pol_proc = None
    srv_proc = None
    try:
        pol_proc = subprocess.Popen(
            [
                py_exe, "-m", "me_rl.policy_server",
                "--scenario", scenario,
                "--checkpoint", ckpt,
                "--mode", mode,
                "--port", str(port_pol),
                "--deterministic",
            ],
            cwd=str(engine_dir),
            env=env_vars,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        health = wait_http(f"http://127.0.0.1:{port_pol}/health", timeout_s=25.0)
        assert health["ok"] and health["mode"] == mode, f"Bad health: {health}"

        # Direct Layer 3 `/macro` smoke test with live MeVecEnv obs + masks
        venv = me_sim_py.MeVecEnv(str(engine_dir / scenario), num_envs=1, step_hours=4, seed=42, domain_randomize=False)
        mob = venv.get_macro_obs_both()[0].tolist()
        masks = venv.get_macro_masks_both()
        t_m0 = time.perf_counter()
        macro_resp = http_post_json(f"http://127.0.0.1:{port_pol}/macro", {
            "country": 0,
            "macro_obs": mob,
            "focus_mask": masks["focus_mask"][0].tolist(),
            "tech_mask": masks["tech_mask"][0].tolist(),
            "decision_mask": masks["decision_mask"][0].tolist(),
        })
        macro_ms = round((time.perf_counter() - t_m0) * 1000.0, 2)
        assert len(macro_resp["build_weights"]) == 6
        assert len(macro_resp["prod_weights"]) == 8
        assert len(macro_resp["recruit_weights"]) == 3

        srv_proc = subprocess.Popen(
            [
                srv_exe,
                "--scenario", scenario,
                "--port", str(port_srv),
                "--policy-url", f"http://127.0.0.1:{port_pol}/act",
            ],
            cwd=str(engine_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        sc_meta = wait_http(f"http://127.0.0.1:{port_srv}/api/scenario", timeout_s=15.0)
        assert len(sc_meta["provinces"]) > 100

        ws_res = ws_step_test(port_srv, steps=8, hours_per_step=6)
        assert ws_res["nn_online_hits"] == 8, f"Expected 8/8 nn_online, got {ws_res}"
        assert ws_res["sim_hours"] == 48, f"Expected 48h, got {ws_res}"

        return {
            "mode": mode,
            "health": health,
            "macro_ms": macro_ms,
            "macro_sample": {
                "focus_id": macro_resp["focus_id"],
                "tech_id": macro_resp["tech_id"],
                "decision_id": macro_resp["decision_id"],
                "build_sum": round(sum(macro_resp["build_weights"]), 4),
                "prod_sum": round(sum(macro_resp["prod_weights"]), 4),
            },
            "ws_e2e": ws_res,
            "passed": True,
        }
    finally:
        for p in (srv_proc, pol_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()


def main() -> None:
    engine_dir = Path(__file__).resolve().parent.parent
    ckpt = "checkpoints/poland_1939_mega_v3_best.pt"
    if not (engine_dir / ckpt).exists():
        ckpt = "checkpoints/poland_1939_mega_v3_latest.pt"
    res = {
        "brain": run_mode_e2e("brain", "data/poland_1939.bin", ckpt, port_pol=18090, port_srv=18080),
        "micro": run_mode_e2e("micro", "data/poland_1939.bin", ckpt, port_pol=18091, port_srv=18081),
    }
    out_path = engine_dir / "data" / "mega_e2e_results.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
