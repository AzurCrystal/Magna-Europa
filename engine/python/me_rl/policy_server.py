"""
Local PyTorch inference HTTP server for me-server Web 2D Client & Lockstep Host Bridge.
Supports BOTH:
  - Unified 3-Layer Full-System HOI4 MEGA AI (`mega_fullsys_v3`) in co-existing
    "大脑版" (`--mode brain`, Human-APM + Battleplan) and "精细版" (`--mode micro`, Full-Micro),
  - Legacy v4/v5/v6 `SpatialPointerPolicy` checkpoints (100% backward compatible).
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

import me_sim_py
from me_rl.mega_model import (
    GoalConditionedTacticalNet,
    GrandStrategyMacroNet,
    TheaterChiefOfStaffNet,
)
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
from me_rl.mega_v5_model import (
    NATION_FACTION_8,
    MegaV5TacticalGNNNet,
    TemporalMacroTransformerV5,
    TheaterTransformerV5,
)
from me_rl.model import SpatialPointerPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description="Magna Europa RL / MEGA AI Policy Inference Server")
    parser.add_argument("--scenario", type=str, default="data/poland_1939.bin")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/poland_1939_mega_v3_best.pt")
    parser.add_argument("--mode", type=str, choices=["micro", "brain"], default="micro")
    parser.add_argument("--micro-budget", type=float, default=-1.0, help="Override micro_budget (default: 1.0 micro / 0.15 brain)")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()

    micro_budget = args.micro_budget if args.micro_budget >= 0.0 else (0.15 if args.mode == "brain" else 1.0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    env = me_sim_py.MeVecEnv(args.scenario, num_envs=1, step_hours=4, seed=1, domain_randomize=False)
    graph = env.get_graph_tensors()

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    arch_name = ckpt.get("arch", "spatial_unet_v4")
    is_mega_v5 = arch_name == "mega_v5"
    is_mega_v45 = arch_name == "mega_v4_5"
    is_mega_v4 = arch_name == "mega_v4" or is_mega_v45
    is_mega = arch_name.startswith("mega_fullsys") or is_mega_v4 or is_mega_v5
    num_nations = int(ckpt.get("num_nations", 8 if is_mega_v5 else 2))

    nb_table = torch.from_numpy(graph["neighbor_table"]).to(device)
    nb_attr = torch.from_numpy(graph["neighbor_attr"]).to(device)
    prov_xy = torch.from_numpy(graph["prov_xy"]).to(device)
    H = int(ckpt.get("grid_h", 48))
    W = int(ckpt.get("grid_w", 64))

    # Precompute fast province -> NHWC grid scatter indices for live `/act` requests
    gx = (prov_xy[:, 0].float() * (W - 1)).round().long().clamp(0, W - 1)
    gy = (prov_xy[:, 1].float() * (H - 1)).round().long().clamp(0, H - 1)
    grid_idx = gy * W + gx
    out_grid_idx = (gy // 2).clamp(0, H // 2 - 1) * (W // 2) + (gx // 2).clamp(0, W // 2 - 1)
    hw = H * W
    cell_cnt = torch.zeros(hw, dtype=torch.float32, device=device)
    cell_cnt.scatter_add_(0, grid_idx, torch.ones(grid_idx.shape[0], dtype=torch.float32, device=device))
    grid_inv = (1.0 / cell_cnt.clamp_min(1.0)).view(1, hw, 1)
    nb_idx_clamped = nb_table.clamp_min(0).long()
    ei = torch.from_numpy(graph["edge_index"]).long().to(device)
    edge_src = ei[0]
    edge_dst = ei[1]
    deg = torch.zeros(nb_table.shape[0], dtype=torch.float32, device=device)
    deg.index_add_(0, edge_src, torch.ones(edge_src.shape[0], dtype=torch.float32, device=device))
    prov_inv_deg = (1.0 / deg.clamp_min(1.0)).view(1, -1, 1)

    layer1 = layer2 = layer3 = policy = None
    if is_mega_v5:
        Fm = int(ckpt.get("macro_feat_dim", 160))
        Nf = int(ckpt.get("num_focuses", 32))
        Nt = int(ckpt.get("num_techs", 40))
        Nd = int(ckpt.get("num_decisions", 20))
        R = int(ckpt.get("num_regions", env.num_regions))
        layer3 = TemporalMacroTransformerV5(Fm, 384, 3, 8, 16, Nf, Nt, Nd, num_nations=num_nations).to(device).eval()
        layer2 = TheaterTransformerV5(ckpt["prov_feat_dim"], R, Fm, 256, 3, 8, num_nations=num_nations).to(device).eval()
        layer1 = MegaV5TacticalGNNNet(
            ckpt["prov_feat_dim"], ckpt["unit_feat_dim"], nb_table.cpu(), nb_attr.cpu(), prov_xy.cpu(),
            ckpt["hidden_dim"], H, W, num_nations=num_nations,
        ).to(device).eval()
        layer3.load_state_dict(ckpt["layer3"])
        layer2.load_state_dict(ckpt["layer2"])
        layer1.load_state_dict(ckpt["layer1"])
    elif is_mega_v45:
        Fm = int(ckpt.get("macro_feat_dim", 128))
        Nf = int(ckpt.get("num_focuses", 32))
        Nt = int(ckpt.get("num_techs", 40))
        Nd = int(ckpt.get("num_decisions", 20))
        R = int(ckpt.get("num_regions", env.num_regions))
        layer3 = TemporalMacroTransformerV45(Fm, 320, 3, 8, 16, Nf, Nt, Nd).to(device).eval()
        layer2 = TheaterTransformerV45(ckpt["prov_feat_dim"], R, Fm, 256, 3, 8).to(device).eval()
        layer1 = MegaV45TacticalGNNNet(
            ckpt["prov_feat_dim"], ckpt["unit_feat_dim"], nb_table.cpu(), nb_attr.cpu(), prov_xy.cpu(),
            ckpt["hidden_dim"], H, W,
        ).to(device).eval()
        layer3.load_state_dict(ckpt["layer3"])
        layer2.load_state_dict(ckpt["layer2"])
        layer1.load_state_dict(ckpt["layer1"])
    elif is_mega_v4:
        Fm = int(ckpt.get("macro_feat_dim", 96))
        Nf = int(ckpt.get("num_focuses", 32))
        Nt = int(ckpt.get("num_techs", 40))
        Nd = int(ckpt.get("num_decisions", 20))
        R = int(ckpt.get("num_regions", env.num_regions))
        layer3 = TemporalMacroTransformerV4(Fm, 320, 3, 8, 16, Nf, Nt, Nd).to(device).eval()
        layer2 = TheaterTransformerV4(ckpt["prov_feat_dim"], R, Fm, 256, 3, 8).to(device).eval()
        layer1 = MegaV4TacticalGNNNet(
            ckpt["prov_feat_dim"], ckpt["unit_feat_dim"], nb_table.cpu(), nb_attr.cpu(), prov_xy.cpu(),
            ckpt["hidden_dim"], H, W,
        ).to(device).eval()
        layer3.load_state_dict(ckpt["layer3"])
        layer2.load_state_dict(ckpt["layer2"])
        layer1.load_state_dict(ckpt["layer1"])
    elif is_mega:
        Fm = int(ckpt.get("macro_feat_dim", 96))
        Nf = int(ckpt.get("num_focuses", 32))
        Nt = int(ckpt.get("num_techs", 40))
        Nd = int(ckpt.get("num_decisions", 20))
        R = int(ckpt.get("num_regions", env.num_regions))
        layer3 = GrandStrategyMacroNet(Fm, 256, Nf, Nt, Nd).to(device).eval()
        layer2 = TheaterChiefOfStaffNet(ckpt["prov_feat_dim"], R, Fm, base_ch=32).to(device).eval()
        layer1 = GoalConditionedTacticalNet(
            ckpt["prov_feat_dim"], ckpt["unit_feat_dim"], nb_table.cpu(), nb_attr.cpu(), prov_xy.cpu(),
            ckpt["hidden_dim"], H, W,
        ).to(device).eval()
        layer3.load_state_dict(ckpt["layer3"])
        layer2.load_state_dict(ckpt["layer2"])
        layer1.load_state_dict(ckpt["layer1"])
    else:
        policy = SpatialPointerPolicy(
            prov_feat_dim=ckpt["prov_feat_dim"],
            unit_feat_dim=ckpt["unit_feat_dim"],
            neighbor_table=nb_table.cpu(),
            neighbor_attr=nb_attr.cpu(),
            prov_xy=prov_xy.cpu(),
            hidden_dim=ckpt["hidden_dim"],
            grid_h=H,
            grid_w=W,
        ).to(device).eval()
        policy.load_state_dict(ckpt["model"])

    print(
        f"=== ME RL / MEGA AI Policy Server ({arch_name}) ===\n"
        f"Checkpoint : {args.checkpoint} (update={ckpt.get('update', '?')})\n"
        f"Mode       : {args.mode} (micro_budget={micro_budget:.2f}) | Device={device} (bf16={use_bf16})\n"
        f"Listening  : http://127.0.0.1:{args.port}/act  (and /macro, /health)",
        flush=True,
    )

    # Per-country 16-frame macro history ring & 9-dim factorized op cooldown tracker (matches V5 training 1:1!)
    macro_hist_len = 16
    v5_hist_rings: dict[int, torch.Tensor] = {}
    v5_hist_ready: dict[int, bool] = {}
    v5_cd_state: dict[int, torch.Tensor] = {}
    v5_cd_steps = torch.tensor([4.0, 6.0, 5.0, 5.0, 2.0, 4.0, 6.0, 3.0, 4.0], dtype=torch.float32, device=device)

    def _fit_macro_obs(raw_mob: torch.Tensor, target_dim: int) -> torch.Tensor:
        if raw_mob.shape[-1] == target_dim:
            return raw_mob
        out = torch.zeros((raw_mob.shape[0], target_dim), dtype=raw_mob.dtype, device=raw_mob.device)
        k = min(raw_mob.shape[-1], target_dim)
        out[:, :k] = raw_mob[:, :k]
        return out

    def _push_v5_hist(cid: int, mob_1: torch.Tensor) -> torch.Tensor:
        if cid not in v5_hist_rings or not v5_hist_ready.get(cid, False):
            v5_hist_rings[cid] = mob_1.unsqueeze(1).repeat(1, macro_hist_len, 1).clone()
            v5_hist_ready[cid] = True
        else:
            ring = v5_hist_rings[cid]
            ring[:, :-1] = ring[:, 1:].clone()
            ring[:, -1] = mob_1
        return v5_hist_rings[cid]

    def _get_v5_cd(cid: int) -> torch.Tensor:
        if cid not in v5_cd_state:
            v5_cd_state[cid] = torch.ones((1, 9), dtype=torch.float32, device=device)
        return v5_cd_state[cid]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *a):
            pass

        def _send_json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {
                    "ok": True,
                    "arch": arch_name,
                    "mode": args.mode,
                    "micro_budget": micro_budget,
                    "update": ckpt.get("update", 0),
                })
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw)

            if self.path == "/macro" and is_mega:
                raw_mob = torch.tensor(req["macro_obs"], dtype=torch.float32, device=device).view(1, -1)
                mob = _fit_macro_obs(raw_mob, layer3.macro_dim)
                fm = torch.tensor(req["focus_mask"], dtype=torch.uint8, device=device).view(1, -1)
                tm = torch.tensor(req["tech_mask"], dtype=torch.uint8, device=device).view(1, -1)
                dm = torch.tensor(req["decision_mask"], dtype=torch.uint8, device=device).view(1, -1)
                if is_mega_v5:
                    country = max(0, min(int(req.get("country", 0)), num_nations - 1))
                    nid = torch.tensor([country], dtype=torch.long, device=device)
                    if req.get("reset", False):
                        v5_hist_ready[country] = False
                        v5_cd_state.pop(country, None)
                    hist = _push_v5_hist(country, mob)
                    if "op_cooldowns" in req:
                        cd = torch.tensor(req["op_cooldowns"], dtype=torch.float32, device=device).view(1, 9)
                    else:
                        cd = _get_v5_cd(country)
                    _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, lla, _, val = layer3.act_grouped(
                        hist, nid, fm, tm, dm, op_cooldowns=cd, deterministic=args.deterministic
                    )
                    # Advance live op cooldown tracker identically to V5 training
                    if "op_cooldowns" not in req:
                        fired = torch.tensor(
                            [[
                                int(soa[0].item()) > 0, int(dsa[0].item()) > 0,
                                int(m2a[0, 0].item()) > 0, int(m2a[0, 1].item()) > 0,
                                int(m2a[0, 2].item()) > 0, int(m2a[0, 3].item()) > 0,
                                int(m3a[0, 0].item()) > 0, int(m3a[0, 1].item()) > 0,
                                int(lla[0].item()) > 0,
                            ]],
                            dtype=torch.bool,
                            device=device,
                        )
                        v5_cd_state[country] = torch.where(
                            fired, torch.zeros_like(cd), (cd + 1.0 / v5_cd_steps).clamp_max(1.0)
                        )
                    w = wm[0].cpu().tolist()
                    m2_l = m2a[0].cpu().tolist()
                    m3_l = m3a[0].cpu().tolist()
                    self._send_json(200, {
                        "country": country,
                        "faction": int(NATION_FACTION_8[country]) if country < len(NATION_FACTION_8) else 0,
                        "build_weights": w[0:6],
                        "prod_weights": w[6:14],
                        "recruit_weights": w[14:17],
                        "focus_id": int(fa[0].item()),
                        "tech_id": int(ta[0].item()),
                        "decision_id": int(da[0].item()),
                        "expansion_line": int(exa[0].item()),
                        "sticky_op": int(soa[0].item()),
                        "design_op": int(dsa[0].item()),
                        "tank_op": int(m2_l[0]),
                        "plane_op": int(m2_l[1]),
                        "mio_op": int(m2_l[2]),
                        "occ_intel_op": int(m2_l[3]),
                        "naval_op": int(m3_l[0]),
                        "diplo_proj_op": int(m3_l[1]),
                        "lend_lease_op": int(lla[0].item()),
                        "value": float(val[0].item()),
                    })
                elif is_mega_v4:
                    _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, _, val = layer3.act(mob.unsqueeze(1), fm, tm, dm, deterministic=args.deterministic)
                    w = wm[0].cpu().tolist()
                    m2_l = m2a[0].cpu().tolist()
                    m3_l = m3a[0].cpu().tolist()
                    self._send_json(200, {
                        "build_weights": w[0:6],
                        "prod_weights": w[6:14],
                        "recruit_weights": w[14:17],
                        "focus_id": int(fa[0].item()),
                        "tech_id": int(ta[0].item()),
                        "decision_id": int(da[0].item()),
                        "expansion_line": int(exa[0].item()),
                        "sticky_op": int(soa[0].item()),
                        "design_op": int(dsa[0].item()),
                        "tank_op": int(m2_l[0]),
                        "plane_op": int(m2_l[1]),
                        "mio_op": int(m2_l[2]),
                        "occ_intel_op": int(m2_l[3]),
                        "naval_op": int(m3_l[0]),
                        "diplo_proj_op": int(m3_l[1]),
                        "value": float(val[0].item()),
                    })
                else:
                    _, wm, fa, ta, da, _, val = layer3.act(mob, fm, tm, dm, deterministic=args.deterministic)
                    w = wm[0].cpu().tolist()
                    self._send_json(200, {
                        "build_weights": w[0:6],
                        "prod_weights": w[6:14],
                        "recruit_weights": w[14:17],
                        "focus_id": int(fa[0].item()),
                        "tech_id": int(ta[0].item()),
                        "decision_id": int(da[0].item()),
                        "value": float(val[0].item()),
                    })
                return

            if self.path != "/act":
                self.send_response(404)
                self.end_headers()
                return

            t0 = time.perf_counter()
            n = req["num_provs"]
            u = req["num_units"]
            d = req["max_degree"]
            country = int(req.get("country", 0))

            ap = torch.tensor(req["actor_prov"], dtype=torch.float32, device=device).view(1, n, -1)
            uf = torch.tensor(req["unit_feats"], dtype=torch.float32, device=device).view(1, u, -1)
            up = torch.tensor(req["unit_provs"], dtype=torch.int32, device=device).view(1, u)
            ut = torch.tensor(req["unit_target_slot"], dtype=torch.uint8, device=device).view(1, u)
            ua = torch.tensor(req["unit_alive"], dtype=torch.uint8, device=device).view(1, u)
            am = torch.tensor(req["action_mask"], dtype=torch.uint8, device=device).view(1, u, d + 1)
            if is_mega_v5:
                c_id = max(0, min(country, num_nations - 1))
                fac_id = int(NATION_FACTION_8[c_id]) if c_id < len(NATION_FACTION_8) else 0
                sid_val = (1.0, -1.0, 0.0)[fac_id]
                sid = torch.tensor([sid_val], dtype=torch.float32, device=device)
            else:
                sid = torch.tensor([1.0 if country == 0 else -1.0], dtype=torch.float32, device=device)

            with torch.no_grad(), torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                if is_mega:
                    # Scatter `[1, N, Fp]` -> NHWC `[1, H, W, Fp+1]` on GPU
                    fp = ap.shape[-1]
                    grid = torch.zeros((1, hw, fp), dtype=torch.float32, device=device)
                    grid.scatter_add_(1, grid_idx.view(1, n, 1).expand(1, n, fp), ap)
                    grid = grid * grid_inv
                    side_ch = sid.view(1, 1, 1).expand(1, hw, 1)
                    ag = torch.cat([grid, side_ch], dim=-1).view(1, H, W, fp + 1)

                    up_l = up.clamp_min(0).long()
                    u_raw = ap[0, up_l[0]].unsqueeze(0)
                    nb_provs = nb_idx_clamped[up_l]
                    nb_raw = ap[0, nb_provs[0]].unsqueeze(0)
                    u_cell = out_grid_idx[up_l]
                    nb_cell = out_grid_idx[nb_provs]

                    if "macro_obs" in req:
                        raw_mob = torch.tensor(req["macro_obs"], dtype=torch.float32, device=device).view(1, -1)
                        mob = _fit_macro_obs(raw_mob, layer3.macro_dim)
                    else:
                        mob = torch.zeros((1, layer3.macro_dim), dtype=torch.float32, device=device)
                        mob[0, 10] = 1.0
                        mob[0, 84] = 1.0
                        mob[0, 94] = micro_budget
                        mob[0, 95] = float(sid[0].item())

                    if is_mega_v5:
                        c_id = max(0, min(country, num_nations - 1))
                        fac_id = int(NATION_FACTION_8[c_id]) if c_id < len(NATION_FACTION_8) else 0
                        dp_1, air_1, cp_1 = layer2.act_single_nation(ag, mob, c_id, deterministic=args.deterministic)
                        dir_map_bn = torch.full((1, num_nations, 4, 24, 36), 0.5, dtype=dp_1.dtype, device=device)
                        dir_map_bn[:, c_id] = dp_1
                        ctx3_bn = torch.zeros((1, num_nations, 3), dtype=torch.float32, device=device)
                        ctx3_bn[:, c_id] = torch.tensor(
                            [[micro_budget, float(mob[0, 10].item()), 0.5 * float(mob[0, 41].item() + mob[0, 42].item())]],
                            dtype=torch.float32,
                            device=device,
                        )
                        if "unit_nation" in req:
                            unat = torch.tensor(req["unit_nation"], dtype=torch.uint8, device=device).view(1, u)
                        else:
                            unat = torch.full((1, u), c_id, dtype=torch.uint8, device=device)
                        undef_e = ap[:, :, 1] * ap[:, :, 2] * (ap[:, :, 12] < 0.01).float()
                        vp_hub = (ap[:, :, 3] + ap[:, :, 4]).clamp_max(2.0)
                        hop_in = torch.stack([ap[:, :, 1], undef_e, ap[:, :, 12], vp_hub, ap[:, :, 9], ap[:, :, 0]], dim=-1)
                        p_hop1 = torch.zeros((1, n, 6), dtype=torch.float32, device=device)
                        p_hop1.index_add_(1, edge_src, hop_in[:, edge_dst, :])
                        p_hop1 = p_hop1 * prov_inv_deg
                        nb_hop2 = p_hop1[0, nb_provs[0]].unsqueeze(0)
                        acts, sr_f, urg, _, _, _, _ = layer1.act_all_nations(
                            ag, u_raw, nb_raw, u_cell, nb_cell, uf, up, ut, ua, unat, am, sid,
                            dir_map_bn, ctx3_bn, deterministic=args.deterministic, nb_hop2=nb_hop2, need_lp=False,
                        )
                        resp = {
                            "country": c_id,
                            "faction": fac_id,
                            "actions": acts[0].cpu().tolist(),
                            "sr_flags": sr_f[0].cpu().tolist(),
                            "urgency": urg[0].cpu().tolist(),
                            "dir_map": dp_1[0].float().cpu().tolist(),
                            "air_priority": air_1[0].cpu().tolist(),
                            "cp_abilities": cp_1[0].cpu().tolist(),
                            "mode": args.mode,
                            "micro_budget": micro_budget,
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        }
                    else:
                        if is_mega_v4:
                            _, _, dp, _, _, _, _ = layer2.act(ag, None, mob, sid, deterministic=args.deterministic)
                        else:
                            _, _, dp, _, _, _ = layer2.act(ag, None, mob, sid, deterministic=args.deterministic)
                        ctx3 = torch.tensor(
                            [[micro_budget, float(mob[0, 10].item()), 0.5 * float(mob[0, 41].item() + mob[0, 42].item())]],
                            dtype=torch.float32,
                            device=device,
                        )
                        if is_mega_v45:
                            # Compute exact strict-FoW 2-hop province neighbor summary on GPU (<0.1ms for B=1)
                            undef_e = ap[:, :, 1] * ap[:, :, 2] * (ap[:, :, 12] < 0.01).float()
                            vp_hub = (ap[:, :, 3] + ap[:, :, 4]).clamp_max(2.0)
                            hop_in = torch.stack([ap[:, :, 1], undef_e, ap[:, :, 12], vp_hub, ap[:, :, 9], ap[:, :, 0]], dim=-1)
                            p_hop1 = torch.zeros((1, n, 6), dtype=torch.float32, device=device)
                            p_hop1.index_add_(1, edge_src, hop_in[:, edge_dst, :])
                            p_hop1 = p_hop1 * prov_inv_deg
                            nb_hop2 = p_hop1[0, nb_provs[0]].unsqueeze(0)
                            acts, sr_f, urg, _, _, _ = layer1.act_fast(
                                ag, u_raw, nb_raw, u_cell, nb_cell, uf, up, ut, ua, am, sid, dp, ctx3,
                                deterministic=args.deterministic, nb_hop2=nb_hop2,
                            )
                        else:
                            acts, sr_f, urg, _, _, _ = layer1.act_fast(
                                ag, u_raw, nb_raw, u_cell, nb_cell, uf, up, ut, ua, am, sid, dp, ctx3,
                                deterministic=args.deterministic,
                            )
                        resp = {
                            "actions": acts[0].cpu().tolist(),
                            "sr_flags": sr_f[0].cpu().tolist(),
                            "urgency": urg[0].cpu().tolist(),
                            "mode": args.mode,
                            "micro_budget": micro_budget,
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        }
                else:
                    acts, _, _ = policy.act(
                        ap, uf, up, ut, ua, am, critic_prov=None, side_id=sid, deterministic=args.deterministic
                    )
                    resp = {"actions": acts[0].cpu().tolist()}

            self._send_json(200, resp)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.serve_forever()


if __name__ == "__main__":
    main()
