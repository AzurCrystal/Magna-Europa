"""
MEGA v4.5 2-Hour Superhuman Emergence, Direct v4.5-vs-v4 Head-to-Head, & 1941 Barbarossa Transfer Audit.

Apples-to-apples comparison on 19,340-province 3-faction Europe (`europe_1936_m3_3faction.bin` & `europe_1941_m3_3faction.bin`):
  1. 1936->1940.3 (180 war days) deterministic benchmark:
     - `MEGA v4.5 Best MICRO` & `MEGA v4.5 Best BRAIN` (with Cooldown-Guarded L3 & True 2-Hop GNN)
     - `MEGA v4.5 Latest MICRO`
     - `MEGA v4 Best MICRO` (`europe_10y_m4_league_best.pt`, u0480 baseline!)
     - `EAI Balanced` / `Veteran CIV-Pivot` / `Armor Blitz Bot`
  2. Symmetric Head-to-Head (90 war days):
     - `v4.5 Best (Axis)` vs `v4 Best u0480 (Allies)` AND `v4 Best u0480 (Axis)` vs `v4.5 Best (Allies)` (both MICRO & BRAIN!)
     - `v4.5 Best` vs `v4.5 Early Snap`, `v4.5 Mid Snap`, `v4.5 Latest`, and `v4.5 Full-Stack Exploiter`!
  3. Zero-Shot Transfer on 1941 Operation Barbarossa (`europe_1941_m3_3faction.bin`).
  4. Saves complete structured audit JSON -> `data/m45_superhuman_audit.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ENGINE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ENGINE_DIR / "python"))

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
from me_rl.train_mega import extract_ctx3, unpack_dual_f32, unpack_dual_u8, unpack_single_f32
from me_rl.train_mega_v4 import MacroHistoryRing
from me_rl.train_mega_v4_league import _apply_l2_side, _apply_l3_side
from me_rl.train_mega_v45_league import OpCooldownTracker


def load_any_triplet(ckpt_path: Path, graph: dict, device: torch.device):
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    is_v45 = ckpt.get("arch") == "mega_v4_5"
    H, W = int(ckpt["grid_h"]), int(ckpt["grid_w"])
    Fm = int(ckpt["macro_feat_dim"])
    L1Cls = MegaV45TacticalGNNNet if is_v45 else MegaV4TacticalGNNNet
    L2Cls = TheaterTransformerV45 if is_v45 else TheaterTransformerV4
    L3Cls = TemporalMacroTransformerV45 if is_v45 else TemporalMacroTransformerV4
    l1 = L1Cls(
        int(ckpt["prov_feat_dim"]), int(ckpt["unit_feat_dim"]),
        torch.from_numpy(graph["neighbor_table"]),
        torch.from_numpy(graph["neighbor_attr"]),
        torch.from_numpy(graph["prov_xy"]),
        int(ckpt["hidden_dim"]), H, W,
    ).to(device).eval()
    l2 = L2Cls(int(ckpt["prov_feat_dim"]), int(ckpt["num_regions"]), Fm, 256, 3, 8).to(device).eval()
    l3 = L3Cls(
        Fm, 320, 3, 8, 16,
        int(ckpt["num_focuses"]), int(ckpt["num_techs"]), int(ckpt["num_decisions"]),
    ).to(device).eval()
    l1.load_state_dict(ckpt["layer1"])
    l2.load_state_dict(ckpt["layer2"])
    l3.load_state_dict(ckpt["layer3"])
    return (l1, l2, l3, is_v45), ckpt


def _call_l3(trip, h_obs, fm, tm, dm, cd_trk: OpCooldownTracker | None):
    _, _, l3, is_v45 = trip
    if is_v45 and cd_trk is not None:
        out = l3.act(h_obs, fm, tm, dm, deterministic=True, op_cooldowns=cd_trk.get())
        cd_trk.step_after_ops(out[6], out[7], out[8], out[9])
        return out
    return l3.act(h_obs, fm, tm, dm, deterministic=True)


def _call_l2(trip, ag, mob, si, fm24):
    _, l2, _, is_v45 = trip
    if is_v45:
        return l2.act(ag, None, mob, si, deterministic=True, front_mask=fm24)
    return l2.act(ag, None, mob, si, deterministic=True)


def _call_l1(trip, ob_slice, dp, ctx3):
    l1, _, _, is_v45 = trip
    if is_v45:
        return l1.act_fast(
            ob_slice["actor_grid"], ob_slice["u_raw"], ob_slice["nb_raw"], ob_slice["u_cell"], ob_slice["nb_cell"],
            ob_slice["unit_feats"], ob_slice["unit_provs"], ob_slice["unit_target_slot"], ob_slice["unit_alive"],
            ob_slice["action_mask"], ob_slice["side_id"], dp, ctx3, deterministic=True,
            nb_hop2=ob_slice["nb_hop2"], u_cell_hi=ob_slice["u_cell_hi"], nb_cell_hi=ob_slice["nb_cell_hi"],
        )
    return l1.act_fast(
        ob_slice["actor_grid"], ob_slice["u_raw"], ob_slice["nb_raw"], ob_slice["u_cell"], ob_slice["nb_cell"],
        ob_slice["unit_feats"], ob_slice["unit_provs"], ob_slice["unit_target_slot"], ob_slice["unit_alive"],
        ob_slice["action_mask"], ob_slice["side_id"], dp, ctx3, deterministic=True,
    )


@torch.no_grad()
def run_campaign_audit(
    scenario_path: Path,
    device: torch.device,
    use_bf16: bool,
    mode_name: str,
    trip=None,
    micro_budget: float = 1.0,
    bot_arch_ger: int = 0,
    war_days: int = 180,
    num_envs: int = 4,
    seed: int = 20261207,
) -> dict:
    env = me_sim_py.MeVecEnv(str(scenario_path), num_envs=num_envs, step_hours=4, seed=seed, domain_randomize=False)
    graph = env.get_graph_tensors()
    uc = env.get_compact_state()["unit_meta"][0, :, 0].copy()
    obs_b = GpuObsBuilder(graph, max_days=env.max_days, max_degree=env.max_degree, grid_h=96, grid_w=128, unit_countries=uc, device=device)
    env.reset_all(0, 0)
    env.set_micro_budget(np.full(num_envs, micro_budget, dtype=np.float32), np.ones(num_envs, dtype=np.float32))
    opp_arch = np.array([i % 5 for i in range(num_envs)], dtype=np.uint8)
    ger_arch_arr = np.full(num_envs, bot_arch_ger, dtype=np.uint8)

    timeline = []
    hist_ring = MacroHistoryRing(num_envs, 16, env.macro_feat_dim, device) if trip is not None else None
    cd_trk = OpCooldownTracker(num_envs, device) if (trip is not None and trip[3]) else None

    def _record_snap(phase: str, wm_np=None):
        tel = env.get_grand_telemetry(); m1 = env.get_m1_telemetry(); m2 = env.get_m2_telemetry(); m3 = env.get_m3_telemetry()
        mob0 = env.get_macro_obs_both()[:num_envs]
        yr = 1936.0 + float(np.mean(mob0[:, 86])) * 8.0
        rec = {
            "phase": phase, "year": round(yr, 2),
            "civ": round(float(np.mean(tel["ger_civ"])), 1), "mil": round(float(np.mean(tel["ger_mil"])), 1),
            "sticky_eff": round(float(np.mean(m1["ger_sticky_eff"])) * 100.0, 1),
            "spec_ic": round(float(np.mean(m1["ger_specialty_ic"])), 0),
            "eq_fill": round(float(np.mean(m1["ger_div_eq_fill"])) * 100.0, 1),
            "uk_conv": round(float(np.mean(m3["allies_convoy_eff"])) * 100.0, 1),
            "ger_ships": round(float(np.mean(m3["ger_ships"])), 0),
        }
        if wm_np is not None:
            rec["w_civ"] = round(float(np.mean(wm_np[:, 0])) * 100.0, 1)
            rec["w_mil"] = round(float(np.mean(wm_np[:, 1])) * 100.0, 1)
            rec["w_syn"] = round(float(np.mean(wm_np[:, 2])) * 100.0, 1)
            rec["w_inf"] = round(float(np.mean(wm_np[:, 3])) * 100.0, 1)
        timeline.append(rec)

    p_step = 0
    for _ in range(120):
        if np.all(env.get_war_clock()["war_active"] == 1):
            break
        wm_np = None
        if trip is not None:
            mob = torch.from_numpy(env.get_macro_obs_both()[:num_envs]).to(device)
            ms = env.get_macro_masks_both()
            _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, _, _ = _call_l3(
                trip, hist_ring.push_and_get(mob),
                torch.from_numpy(ms["focus_mask"][:num_envs]).to(device),
                torch.from_numpy(ms["tech_mask"][:num_envs]).to(device),
                torch.from_numpy(ms["decision_mask"][:num_envs]).to(device),
                cd_trk,
            )
            wm_np = wm.cpu().numpy()
            _apply_l3_side(env, 0, wm_np, fa.cpu().numpy(), ta.cpu().numpy(), da.cpu().numpy(), exa.cpu().numpy(), soa.cpu().numpy(), dsa.cpu().numpy(), m2a.cpu().numpy(), m3a.cpu().numpy())
        else:
            env.apply_macro_archetype(0, ger_arch_arr)
        env.apply_macro_archetype(1, opp_arch)
        if p_step % 4 == 0:
            _record_snap("peace", wm_np)
        env.step_peace_days(14); p_step += 1

    n_steps = max(1, (war_days * 24) // 4)
    tot_rew = np.zeros(num_envs, dtype=np.float64)
    dir_map = torch.full((num_envs, 4, 24, 36), 0.5, dtype=torch.float32, device=device)

    for st in range(n_steps):
        wm_np = None
        if st % 72 == 0:
            if trip is not None:
                mob = torch.from_numpy(env.get_macro_obs_both()[:num_envs]).to(device)
                ms = env.get_macro_masks_both()
                _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, _, _ = _call_l3(
                    trip, hist_ring.push_and_get(mob),
                    torch.from_numpy(ms["focus_mask"][:num_envs]).to(device),
                    torch.from_numpy(ms["tech_mask"][:num_envs]).to(device),
                    torch.from_numpy(ms["decision_mask"][:num_envs]).to(device),
                    cd_trk,
                )
                wm_np = wm.cpu().numpy()
                _apply_l3_side(env, 0, wm_np, fa.cpu().numpy(), ta.cpu().numpy(), da.cpu().numpy(), exa.cpu().numpy(), soa.cpu().numpy(), dsa.cpu().numpy(), m2a.cpu().numpy(), m3a.cpu().numpy())
            else:
                env.apply_macro_archetype(0, ger_arch_arr)
            _record_snap("war", wm_np)

        if trip is not None:
            ob = obs_b.build_v6(env.get_compact_state(), sides=(0,))
            mob = torch.from_numpy(env.get_macro_obs_both()[:num_envs]).to(device)
            if st % 6 == 0:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    _, _, dir_map, ap, cp_a, _, _ = _call_l2(trip, ob["actor_grid"], mob, ob["side_id"], ob["front_mask_24x36"])
                _apply_l2_side(env, 0, dir_map.float().cpu().numpy(), ap.float().cpu().numpy(), cp_a.cpu().numpy())
            ctx3 = extract_ctx3(mob)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                acts, sr_f, urg, _, _, _ = _call_l1(trip, ob, dir_map, ctx3)
            res = env.step_dual_mode_vs_bot(
                0,
                np.ascontiguousarray(obs_b.unpack_actions(acts, 0).cpu().numpy()),
                np.ascontiguousarray(obs_b.unpack_actions(sr_f, 0).cpu().numpy()),
                np.ascontiguousarray(unpack_single_f32(obs_b, urg, 0).cpu().numpy()),
                opp_arch,
            )
        else:
            res = env.step_both(env.get_bot_actions(0), env.get_bot_actions(1))
        tot_rew += res["reward_ger"]

    _record_snap("end")
    tel = env.get_grand_telemetry(); m1 = env.get_m1_telemetry(); m2 = env.get_m2_telemetry(); m3 = env.get_m3_telemetry()
    return {
        "name": mode_name,
        "score": round(float(np.mean(tot_rew)), 2),
        "civ": round(float(np.mean(tel["ger_civ"])), 1), "mil": round(float(np.mean(tel["ger_mil"])), 1),
        "sticky_eff": round(float(np.mean(m1["ger_sticky_eff"])) * 100.0, 1),
        "delivered_ic": round(float(np.mean(m1["ger_delivered_ic"])), 0),
        "spec_ic": round(float(np.mean(m1["ger_specialty_ic"])), 0),
        "eq_fill": round(float(np.mean(m1["ger_div_eq_fill"])) * 100.0, 1),
        "muts": round(float(np.mean(m1["ger_template_mutations"])), 1),
        "cp_ab": round(float(np.mean(m1["ger_cp_abilities"])), 1),
        "tank_d": round(float(np.mean(m2["ger_tank_designs"])), 1),
        "plane_d": round(float(np.mean(m2["ger_plane_designs"])), 1),
        "mio_t": round(float(np.mean(m2["ger_mio_traits"])), 1),
        "mio_lvl": round(float(np.mean(m2["ger_mio_lvl"])), 2),
        "rail_hits": round(float(np.mean(m2["ger_rail_hits"])), 1),
        "intel_ops": round(float(np.mean(m2["ger_intel_ops"])), 1),
        "uk_conv": round(float(np.mean(m3["allies_convoy_eff"])) * 100.0, 1),
        "ger_ships": round(float(np.mean(m3["ger_ships"])), 0),
        "ger_subs": round(float(np.mean(m3["ger_subs"])), 0),
        "ger_proj": round(float(np.mean(m3["ger_projects"])), 1),
        "ger_inv": round(float(np.mean(m3["ger_invasions"])), 1),
        "mefo_cg": round(float(np.mean(m3["ger_mefo_cg"])) * 100.0, 1),
        "maj_dec": round(float(np.mean(m3["ger_major_decisions"])), 1),
        "barb": int(np.mean(m3["barbarossa_active"]) > 0.5),
        "timeline": timeline,
    }


@torch.no_grad()
def run_h2h_any(
    scenario_path: Path, device: torch.device, use_bf16: bool,
    trip_a, mb_a: float, trip_b, mb_b: float,
    war_days: int = 90, num_envs: int = 4, seed: int = 424242,
) -> float:
    """Symmetric Axis (trip_a) vs Allies (trip_b) H2H supporting ANY mix of `mega_v4` and `mega_v4_5`!"""
    env = me_sim_py.MeVecEnv(str(scenario_path), num_envs=num_envs, step_hours=4, seed=seed, domain_randomize=False)
    graph = env.get_graph_tensors()
    uc = env.get_compact_state()["unit_meta"][0, :, 0].copy()
    obs_b = GpuObsBuilder(graph, max_days=env.max_days, max_degree=env.max_degree, grid_h=96, grid_w=128, unit_countries=uc, device=device)
    env.reset_all(0, 0)
    env.set_micro_budget(np.full(num_envs, mb_a, dtype=np.float32), np.full(num_envs, mb_b, dtype=np.float32))
    h0 = MacroHistoryRing(num_envs, 16, env.macro_feat_dim, device)
    h1 = MacroHistoryRing(num_envs, 16, env.macro_feat_dim, device)
    cd0 = OpCooldownTracker(num_envs, device) if trip_a[3] else None
    cd1 = OpCooldownTracker(num_envs, device) if trip_b[3] else None

    for _ in range(120):
        if np.all(env.get_war_clock()["war_active"] == 1):
            break
        m_both = torch.from_numpy(env.get_macro_obs_both()).to(device)
        ms = env.get_macro_masks_both()
        for side, trip, hr, cd, sl in [(0, trip_a, h0, cd0, slice(0, num_envs)), (1, trip_b, h1, cd1, slice(num_envs, 2 * num_envs))]:
            _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, _, _ = _call_l3(
                trip, hr.push_and_get(m_both[sl]),
                torch.from_numpy(ms["focus_mask"][sl]).to(device),
                torch.from_numpy(ms["tech_mask"][sl]).to(device),
                torch.from_numpy(ms["decision_mask"][sl]).to(device),
                cd,
            )
            _apply_l3_side(env, side, wm.cpu().numpy(), fa.cpu().numpy(), ta.cpu().numpy(), da.cpu().numpy(), exa.cpu().numpy(), soa.cpu().numpy(), dsa.cpu().numpy(), m2a.cpu().numpy(), m3a.cpu().numpy())
        env.step_peace_days(14)

    n_steps = max(1, (war_days * 24) // 4)
    tot_r = np.zeros(num_envs, dtype=np.float64)
    d0 = torch.full((num_envs, 4, 24, 36), 0.5, dtype=torch.float32, device=device)
    d1 = torch.full((num_envs, 4, 24, 36), 0.5, dtype=torch.float32, device=device)

    def _slice_ob(ob, sl):
        return {k: v[sl] for k, v in ob.items()}

    for st in range(n_steps):
        if st % 72 == 0:
            m_both = torch.from_numpy(env.get_macro_obs_both()).to(device)
            ms = env.get_macro_masks_both()
            for side, trip, hr, cd, sl in [(0, trip_a, h0, cd0, slice(0, num_envs)), (1, trip_b, h1, cd1, slice(num_envs, 2 * num_envs))]:
                _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, _, _ = _call_l3(
                    trip, hr.push_and_get(m_both[sl]),
                    torch.from_numpy(ms["focus_mask"][sl]).to(device),
                    torch.from_numpy(ms["tech_mask"][sl]).to(device),
                    torch.from_numpy(ms["decision_mask"][sl]).to(device),
                    cd,
                )
                _apply_l3_side(env, side, wm.cpu().numpy(), fa.cpu().numpy(), ta.cpu().numpy(), da.cpu().numpy(), exa.cpu().numpy(), soa.cpu().numpy(), dsa.cpu().numpy(), m2a.cpu().numpy(), m3a.cpu().numpy())
        ob = obs_b.build_v6(env.get_compact_state(), sides=(0, 1))
        m_both = torch.from_numpy(env.get_macro_obs_both()).to(device)
        ob0 = _slice_ob(ob, slice(0, num_envs)); ob1 = _slice_ob(ob, slice(num_envs, 2 * num_envs))
        if st % 6 == 0:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, _, d0, ap0, cp0, _, _ = _call_l2(trip_a, ob0["actor_grid"], m_both[:num_envs], ob0["side_id"], ob0["front_mask_24x36"])
                _, _, d1, ap1, cp1, _, _ = _call_l2(trip_b, ob1["actor_grid"], m_both[num_envs:], ob1["side_id"], ob1["front_mask_24x36"])
            _apply_l2_side(env, 0, d0.float().cpu().numpy(), ap0.float().cpu().numpy(), cp0.cpu().numpy())
            _apply_l2_side(env, 1, d1.float().cpu().numpy(), ap1.float().cpu().numpy(), cp1.cpu().numpy())
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            a0, s0, u0, _, _, _ = _call_l1(trip_a, ob0, d0, extract_ctx3(m_both[:num_envs]))
            a1, s1, u1, _, _, _ = _call_l1(trip_b, ob1, d1, extract_ctx3(m_both[num_envs:]))
        act_d = unpack_dual_u8(obs_b, torch.cat([a0, a1], 0), num_envs).cpu().numpy()
        sr_d = unpack_dual_u8(obs_b, torch.cat([s0, s1], 0), num_envs).cpu().numpy()
        urg_d = unpack_dual_f32(obs_b, torch.cat([u0, u1], 0), num_envs).cpu().numpy()
        res = env.step_dual_mode(
            np.ascontiguousarray(act_d[0]), np.ascontiguousarray(sr_d[0]), np.ascontiguousarray(urg_d[0]),
            np.ascontiguousarray(act_d[1]), np.ascontiguousarray(sr_d[1]), np.ascontiguousarray(urg_d[1]),
        )
        tot_r += res["reward_ger"]
    return round(float(np.mean(tot_r)), 2)


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    sc_1936 = ENGINE_DIR / "data" / "europe_1936_m3_3faction.bin"
    sc_1941 = ENGINE_DIR / "data" / "europe_1941_m3_3faction.bin"
    v45_best = ENGINE_DIR / "checkpoints" / "europe_10y_m45_league_best.pt"
    v45_latest = ENGINE_DIR / "checkpoints" / "europe_10y_m45_league_latest.pt"
    v45_exp = ENGINE_DIR / "checkpoints" / "europe_10y_m45_league_exploiter.pt"
    v4_best = ENGINE_DIR / "checkpoints" / "europe_10y_m4_league_best.pt"

    env_tmp = me_sim_py.MeVecEnv(str(sc_1936), num_envs=1, step_hours=4, seed=1, domain_randomize=False)
    graph = env_tmp.get_graph_tensors(); del env_tmp

    t_best, meta_best = load_any_triplet(v45_best, graph, dev)
    t_latest = load_any_triplet(v45_latest, graph, dev)[0] if v45_latest.exists() else None
    t_v4 = load_any_triplet(v4_best, graph, dev)[0] if v4_best.exists() else None
    print(f"[M4.5 Audit] Loaded v4.5 best upd={meta_best.get('update')} comb={meta_best.get('combined_score')}", flush=True)

    cmp_results = [
        run_campaign_audit(sc_1936, dev, use_bf16, "MEGA v4.5 Best MICRO", t_best, 1.00, 0, war_days=180, num_envs=4),
        run_campaign_audit(sc_1936, dev, use_bf16, "MEGA v4.5 Best BRAIN", t_best, 0.15, 0, war_days=180, num_envs=4),
    ]
    if t_latest is not None:
        cmp_results.append(run_campaign_audit(sc_1936, dev, use_bf16, "MEGA v4.5 Latest MICRO", t_latest, 1.00, 0, war_days=180, num_envs=4))
    if t_v4 is not None:
        cmp_results.append(run_campaign_audit(sc_1936, dev, use_bf16, "MEGA v4 Best MICRO (u480)", t_v4, 1.00, 0, war_days=180, num_envs=4))
    cmp_results.extend([
        run_campaign_audit(sc_1936, dev, use_bf16, "EAI Balanced", None, 1.00, 0, war_days=180, num_envs=4),
        run_campaign_audit(sc_1936, dev, use_bf16, "Veteran CIV-Pivot", None, 1.00, 1, war_days=180, num_envs=4),
        run_campaign_audit(sc_1936, dev, use_bf16, "Armor Blitz Bot", None, 1.00, 3, war_days=180, num_envs=4),
    ])
    for r in cmp_results:
        print(
            f"  [1936->1940.3 180d] {r['name']:25s} | score={r['score']:+7.2f} | C={r['civ']:5.1f} M={r['mil']:5.1f} "
            f"sEff={r['sticky_eff']:4.1f}% SpecIC={r['spec_ic']:8.0f} Eq={r['eq_fill']:4.1f}% "
            f"Mut={r['muts']:.1f} Tk/Pl={r['tank_d']:.0f}/{r['plane_d']:.0f} MIO={r['mio_t']:.0f}t Int={r['intel_ops']:.0f} "
            f"Proj={r['ger_proj']:.1f} Maj={r['maj_dec']:.0f} RH={r['rail_hits']:5.0f} UKc={r['uk_conv']:4.0f}% Sh={r['ger_ships']:3.0f}({r['ger_subs']:3.0f}s)",
            flush=True,
        )

    # Direct Head-to-Head Matrix (v4.5 vs v4 u0480 + League snapshots + Full-Stack Exploiter!)
    h2h = {}
    if t_v4 is not None:
        h2h["v45_axis_vs_v4_allies_micro"] = run_h2h_any(sc_1936, dev, use_bf16, t_best, 1.0, t_v4, 1.0, war_days=90, num_envs=4)
        h2h["v4_axis_vs_v45_allies_micro"] = run_h2h_any(sc_1936, dev, use_bf16, t_v4, 1.0, t_best, 1.0, war_days=90, num_envs=4)
        h2h["v45_axis_vs_v4_allies_brain"] = run_h2h_any(sc_1936, dev, use_bf16, t_best, 0.15, t_v4, 0.15, war_days=90, num_envs=4)
        h2h["v4_axis_vs_v45_allies_brain"] = run_h2h_any(sc_1936, dev, use_bf16, t_v4, 0.15, t_best, 0.15, war_days=90, num_envs=4)
    snaps = sorted((ENGINE_DIR / "checkpoints" / "league_snapshots").glob("europe_10y_m45_league_u*.pt"))
    if snaps:
        t_early = load_any_triplet(snaps[0], graph, dev)[0]
        h2h["v45_best_vs_early_micro"] = run_h2h_any(sc_1936, dev, use_bf16, t_best, 1.0, t_early, 1.0, war_days=90, num_envs=4)
        h2h["v45_best_vs_early_brain"] = run_h2h_any(sc_1936, dev, use_bf16, t_best, 0.15, t_early, 0.15, war_days=90, num_envs=4)
        if len(snaps) >= 3:
            t_mid = load_any_triplet(snaps[len(snaps) // 2], graph, dev)[0]
            h2h["v45_best_vs_mid_micro"] = run_h2h_any(sc_1936, dev, use_bf16, t_best, 1.0, t_mid, 1.0, war_days=90, num_envs=4)
    if t_latest is not None:
        h2h["v45_best_vs_latest_micro"] = run_h2h_any(sc_1936, dev, use_bf16, t_best, 1.0, t_latest, 1.0, war_days=90, num_envs=4)
    if v45_exp.exists():
        t_exp = load_any_triplet(v45_exp, graph, dev)[0]
        h2h["v45_best_vs_fullstack_exploiter"] = run_h2h_any(sc_1936, dev, use_bf16, t_best, 1.0, t_exp, 1.0, war_days=90, num_envs=4)
    print(f"  [Direct & League H2H 90d] {h2h}", flush=True)

    # Zero-Shot 1941 Barbarossa Transfer
    barb = []
    if sc_1941.exists():
        barb = [
            run_campaign_audit(sc_1941, dev, use_bf16, "MEGA v4.5 MICRO (1941 Zero-Shot)", t_best, 1.00, 0, war_days=120, num_envs=4, seed=194106),
            run_campaign_audit(sc_1941, dev, use_bf16, "MEGA v4.5 BRAIN (1941 Zero-Shot)", t_best, 0.15, 0, war_days=120, num_envs=4, seed=194106),
            run_campaign_audit(sc_1941, dev, use_bf16, "Baseline Bot (1941)", None, 1.00, 0, war_days=120, num_envs=4, seed=194106),
        ]
        for r in barb:
            print(f"  [1941 Barbarossa 120d] {r['name']:32s} | score={r['score']:+7.2f} | Eq={r['eq_fill']:4.1f}% sEff={r['sticky_eff']:4.1f}% UKc={r['uk_conv']:4.0f}% Barb={r['barb']}", flush=True)

    out = {
        "best_update": meta_best.get("update"),
        "best_combined_score": meta_best.get("combined_score"),
        "snapshots_count": len(snaps),
        "europe_1936_comparison": cmp_results,
        "h2h": h2h,
        "barbarossa_1941_zero_shot": barb,
        "audit_elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_path = ENGINE_DIR / "data" / "m45_superhuman_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[M4.5 Audit] Saved complete audit JSON in {time.perf_counter()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
