"""
M3 Gate Verification:
  1. Warmed-up single-step (`B=1`) BF16 inference latency benchmark of M3 3-Faction Full-Europe
     `mega_v4` (`128`-dim macro_obs + M1+M2+M3 Factorized Binary-Gate sub-heads) on 19,340-province
     `data/europe_1936_m3_3faction.bin` (`< 80 ms` gate).
  2. Live End-to-End HTTP + WebSocket Server verification (`policy_server.py` + `me-server.exe`)
     verifying all M1+M2+M3 `/macro` fields (`naval_op`, `diplo_proj_op`, `tank_op`, `plane_op`,
     `mio_op`, `occ_intel_op`, `expansion_line`, `sticky_op`, `design_op`) in BOTH `--mode brain`
     and `--mode micro` on 3-faction Europe + 2-faction Poland!
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

ENGINE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE_DIR / "python"))
sys.path.insert(0, str(ENGINE_DIR / "tools"))

import me_sim_py
from me_rl.mega_v4_model import (
    MegaV4TacticalGNNNet,
    TemporalMacroTransformerV4,
    TheaterTransformerV4,
)
from me_rl.mega_v45_model import (
    MegaV45TacticalGNNNet,
    TemporalMacroTransformerV45,
    TheaterTransformerV45,
)
from me_rl.obs_gpu import GpuObsBuilder
from test_mega_e2e import http_post_json, wait_http, ws_step_test


def bench_v4_m3_latency(scenario_rel: str, ckpt_rel: str, n_warmup: int = 8, n_iters: int = 30) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    env = me_sim_py.MeVecEnv(str(ENGINE_DIR / scenario_rel), num_envs=1, step_hours=4, seed=42, domain_randomize=False)
    graph = env.get_graph_tensors()
    init_c = env.get_compact_state()
    uc = init_c["unit_meta"][0, :, 0].copy()

    ckpt = torch.load(str(ENGINE_DIR / ckpt_rel), map_location=dev, weights_only=True)
    arch = ckpt.get("arch")
    assert arch in ("mega_v4", "mega_v4_5") and int(ckpt["macro_feat_dim"]) == 128
    is_v45 = arch == "mega_v4_5"
    H, W = int(ckpt["grid_h"]), int(ckpt["grid_w"])
    obs_b = GpuObsBuilder(graph, max_days=env.max_days, max_degree=env.max_degree, grid_h=H, grid_w=W, unit_countries=uc, device=dev)

    L1Cls = MegaV45TacticalGNNNet if is_v45 else MegaV4TacticalGNNNet
    L2Cls = TheaterTransformerV45 if is_v45 else TheaterTransformerV4
    L3Cls = TemporalMacroTransformerV45 if is_v45 else TemporalMacroTransformerV4
    l1 = L1Cls(
        int(ckpt["prov_feat_dim"]), int(ckpt["unit_feat_dim"]),
        torch.from_numpy(graph["neighbor_table"]),
        torch.from_numpy(graph["neighbor_attr"]),
        torch.from_numpy(graph["prov_xy"]),
        int(ckpt["hidden_dim"]), H, W,
    ).to(dev).eval()
    l2 = L2Cls(int(ckpt["prov_feat_dim"]), int(ckpt["num_regions"]), int(ckpt["macro_feat_dim"]), 256, 3, 8).to(dev).eval()
    l3 = L3Cls(
        int(ckpt["macro_feat_dim"]), 320, 3, 8, 16,
        int(ckpt["num_focuses"]), int(ckpt["num_techs"]), int(ckpt["num_decisions"]),
    ).to(dev).eval()
    l1.load_state_dict(ckpt["layer1"])
    l2.load_state_dict(ckpt["layer2"])
    l3.load_state_dict(ckpt["layer3"])

    ob = obs_b.build_v6(env.get_compact_state(), sides=(0,))
    mob = torch.from_numpy(env.get_macro_obs_both()[:1]).to(dev)
    h_obs = mob.unsqueeze(1).expand(1, 16, -1).contiguous()
    ms = env.get_macro_masks_both()
    fm = torch.from_numpy(ms["focus_mask"][:1]).to(dev)
    tm = torch.from_numpy(ms["tech_mask"][:1]).to(dev)
    dm = torch.from_numpy(ms["decision_mask"][:1]).to(dev)
    ctx3 = torch.tensor([[0.15, 1.0, 0.25]], dtype=torch.float32, device=dev)

    def _sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    with torch.no_grad():
        for _ in range(n_warmup):
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, _, dp, _, _, _, _ = l2.act(ob["actor_grid"], None, mob, ob["side_id"], deterministic=True)
                l1_kw = {"nb_hop2": ob["nb_hop2"], "u_cell_hi": ob["u_cell_hi"], "nb_cell_hi": ob["nb_cell_hi"]} if is_v45 else {}
                _ = l1.act_fast(
                    ob["actor_grid"], ob["u_raw"], ob["nb_raw"], ob["u_cell"], ob["nb_cell"],
                    ob["unit_feats"], ob["unit_provs"], ob["unit_target_slot"], ob["unit_alive"],
                    ob["action_mask"], ob["side_id"], dp, ctx3, deterministic=True, **l1_kw,
                )
            _ = l3.act(h_obs, fm, tm, dm, deterministic=True)
        _sync()

        t_l1, t_l2, t_l3, t_obs, t_tot = [], [], [], [], []
        for _ in range(n_iters):
            _sync(); t0 = time.perf_counter()
            ob = obs_b.build_v6(env.get_compact_state(), sides=(0,))
            _sync(); t1 = time.perf_counter()
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, _, dp, _, _, _, _ = l2.act(ob["actor_grid"], None, mob, ob["side_id"], deterministic=True)
            _sync(); t2 = time.perf_counter()
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                l1_kw = {"nb_hop2": ob["nb_hop2"], "u_cell_hi": ob["u_cell_hi"], "nb_cell_hi": ob["nb_cell_hi"]} if is_v45 else {}
                _ = l1.act_fast(
                    ob["actor_grid"], ob["u_raw"], ob["nb_raw"], ob["u_cell"], ob["nb_cell"],
                    ob["unit_feats"], ob["unit_provs"], ob["unit_target_slot"], ob["unit_alive"],
                    ob["action_mask"], ob["side_id"], dp, ctx3, deterministic=True, **l1_kw,
                )
            _sync(); t3 = time.perf_counter()
            _ = l3.act(h_obs, fm, tm, dm, deterministic=True)
            _sync(); t4 = time.perf_counter()

            t_obs.append((t1 - t0) * 1000.0)
            t_l2.append((t2 - t1) * 1000.0)
            t_l1.append((t3 - t2) * 1000.0)
            t_l3.append((t4 - t3) * 1000.0)
            t_tot.append((t4 - t0) * 1000.0)

    def _stats(xs):
        xs_s = sorted(xs)
        return {
            "mean_ms": round(statistics.mean(xs_s), 2),
            "p50_ms": round(statistics.median(xs_s), 2),
            "p95_ms": round(xs_s[int(0.95 * (len(xs_s) - 1))], 2),
        }

    total_params = sum(p.numel() for m in (l1, l2, l3) for p in m.parameters())
    return {
        "scenario": scenario_rel,
        "num_provs": env.num_provs,
        "num_units": env.num_units,
        "u_side": obs_b.u_side,
        "macro_feat_dim": int(ckpt["macro_feat_dim"]),
        "total_params": total_params,
        "obs_build": _stats(t_obs),
        "l1_96x128_gnn": _stats(t_l1),
        "l2_theater_trans": _stats(t_l2),
        "l3_temporal_macro": _stats(t_l3),
        "full_3layer_step": _stats(t_tot),
        "gate_under_80ms": statistics.median(t_tot) < 80.0,
    }


def run_v4_m3_e2e(mode: str, scenario: str, ckpt: str, port_pol: int, port_srv: int, ws_steps: int = 6) -> dict:
    py_exe = str(ENGINE_DIR / ".venv" / "Scripts" / "python.exe")
    srv_exe = str(ENGINE_DIR / "target" / "release" / "me-server.exe")
    env_vars = os.environ.copy()
    env_vars["PYTHONPATH"] = str(ENGINE_DIR / "python")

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
            cwd=str(ENGINE_DIR),
            env=env_vars,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        health = wait_http(f"http://127.0.0.1:{port_pol}/health", timeout_s=30.0)
        assert health["ok"] and health["arch"] in ("mega_v4", "mega_v4_5") and health["mode"] == mode, f"Bad health: {health}"

        venv = me_sim_py.MeVecEnv(str(ENGINE_DIR / scenario), num_envs=1, step_hours=4, seed=42, domain_randomize=False)
        mob = venv.get_macro_obs_both()[0].tolist()
        assert len(mob) == 128, f"Expected 128-dim M3 macro_obs, got {len(mob)}"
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
        req_keys = (
            "expansion_line", "sticky_op", "design_op",
            "tank_op", "plane_op", "mio_op", "occ_intel_op",
            "naval_op", "diplo_proj_op",
            "focus_id", "tech_id", "decision_id",
        )
        for key in req_keys:
            assert key in macro_resp, f"Missing M3 /macro field {key}: {macro_resp}"

        srv_proc = subprocess.Popen(
            [
                srv_exe,
                "--scenario", scenario,
                "--port", str(port_srv),
                "--policy-url", f"http://127.0.0.1:{port_pol}/act",
            ],
            cwd=str(ENGINE_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        sc_meta = wait_http(f"http://127.0.0.1:{port_srv}/api/scenario", timeout_s=20.0)
        assert len(sc_meta["provinces"]) > 100

        ws_res = ws_step_test(port_srv, steps=ws_steps, hours_per_step=6)
        assert ws_res["nn_online_hits"] == ws_steps, f"Expected {ws_steps}/{ws_steps} nn_online, got {ws_res}"
        assert ws_res["sim_hours"] == ws_steps * 6, f"Expected {ws_steps * 6}h, got {ws_res}"

        return {
            "scenario": scenario,
            "mode": mode,
            "health": health,
            "macro_ms": macro_ms,
            "m3_macro_fields": {k: macro_resp[k] for k in req_keys},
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
    results = {
        "latency_europe_10y_m3_3faction": bench_v4_m3_latency(
            "data/europe_1936_m3_3faction.bin", "checkpoints/europe_10y_m3_3faction_best.pt"
        ),
        "e2e_europe_m3_3faction_brain": run_v4_m3_e2e(
            "brain", "data/europe_1936_m3_3faction.bin", "checkpoints/europe_10y_m3_3faction_best.pt", 18390, 18380, ws_steps=4
        ),
        "e2e_europe_m3_3faction_micro": run_v4_m3_e2e(
            "micro", "data/europe_1936_m3_3faction.bin", "checkpoints/europe_10y_m3_3faction_best.pt", 18391, 18381, ws_steps=4
        ),
        "e2e_poland_m3_brain": run_v4_m3_e2e(
            "brain", "data/poland_1939.bin", "checkpoints/poland_m3_v4_best.pt", 18392, 18382, ws_steps=8
        ),
    }
    out_path = ENGINE_DIR / "data" / "m3_v4_e2e_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
