"""
Milestone 4 (M4) Superhuman Paradigm Emergence, League Round-Robin, & 1941 Barbarossa Zero-Shot Audit!

Evaluates the trained `europe_10y_m4_league_best.pt` (`MEGA v4`, 16.94M params, zero economic shaping) on:
  1. Training trajectory analysis (`data/train_europe_10y_m4_league.jsonl`): BRAIN(15%) vs MICRO(100%),
     KL-prior-free emergence region, and 1936->1939 CIV->MIL pivot evolution.
  2. Multi-year (1936-02 -> 1940-03, 180 war days) deterministic replay comparing:
     - `MEGA v4 League (MICRO 100%)`
     - `MEGA v4 League (BRAIN 15%)`
     - `EAI-Style Balanced Bot (Arch 0)`
     - `Veteran Early-CIV Pivot Bot (Arch 1)`
     - `Armor Blitzkrieg Bot (Arch 3)`
     recording full monthly CIV/MIL/Synth/Infra curves, Sticky Production Efficiency, Delivered Specialty IC,
     Division Equipment Fill, MIO/NSB/BBA/Occupation/LogisticsStrike/Naval Convoy Strangulation!
  3. League Head-to-Head Progression Check (`Main MICRO`, `Main BRAIN`, `Early Snap`, `Mid Snap`, `Exploiter`, `Bot`).
  4. Zero-Shot Transfer on 1941 Operation Barbarossa 3-Faction Total War (`data/europe_1941_m3_3faction.bin`).
  5. High-resolution Matplotlib emergence plots (`data/m4_audit_learning_curves.png`, `data/m4_audit_emergence_profile.png`)
     and complete JSON audit dump (`data/m4_superhuman_audit.json`).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    plt = None
    HAS_MPL = False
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
from me_rl.obs_gpu import GpuObsBuilder
from me_rl.train_mega import extract_ctx3, unpack_dual_f32, unpack_dual_u8, unpack_single_f32
from me_rl.train_mega_v4 import MacroHistoryRing
from me_rl.train_mega_v4_league import _apply_l2_side, _apply_l3_side


def load_v4_triplet(ckpt_path: Path, graph: dict, device: torch.device):
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    H, W = int(ckpt["grid_h"]), int(ckpt["grid_w"])
    Fm = int(ckpt["macro_feat_dim"])
    l1 = MegaV4TacticalGNNNet(
        int(ckpt["prov_feat_dim"]), int(ckpt["unit_feat_dim"]),
        torch.from_numpy(graph["neighbor_table"]),
        torch.from_numpy(graph["neighbor_attr"]),
        torch.from_numpy(graph["prov_xy"]),
        int(ckpt["hidden_dim"]), H, W,
    ).to(device).eval()
    l2 = TheaterTransformerV4(int(ckpt["prov_feat_dim"]), int(ckpt["num_regions"]), Fm, 256, 3, 8).to(device).eval()
    l3 = TemporalMacroTransformerV4(
        Fm, 320, 3, 8, 16,
        int(ckpt["num_focuses"]), int(ckpt["num_techs"]), int(ckpt["num_decisions"]),
    ).to(device).eval()
    l1.load_state_dict(ckpt["layer1"])
    l2.load_state_dict(ckpt["layer2"])
    l3.load_state_dict(ckpt["layer3"])
    return l1, l2, l3, ckpt


@torch.no_grad()
def run_campaign_audit(
    scenario_path: Path,
    device: torch.device,
    use_bf16: bool,
    mode_name: str,
    triplet=None,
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
    hist_ring = MacroHistoryRing(num_envs, 16, env.macro_feat_dim, device) if triplet is not None else None

    def _record_snap(phase: str, wm_np=None):
        tel = env.get_grand_telemetry()
        m1 = env.get_m1_telemetry()
        m2 = env.get_m2_telemetry()
        m3 = env.get_m3_telemetry()
        mob0 = env.get_macro_obs_both()[:num_envs]
        yr = 1936.0 + float(np.mean(mob0[:, 86])) * 8.0
        rec = {
            "phase": phase,
            "year": round(yr, 2),
            "civ": round(float(np.mean(tel["ger_civ"])), 1),
            "mil": round(float(np.mean(tel["ger_mil"])), 1),
            "sticky_eff": round(float(np.mean(m1["ger_sticky_eff"])) * 100.0, 1),
            "delivered_ic": round(float(np.mean(m1["ger_delivered_ic"])), 0),
            "spec_ic": round(float(np.mean(m1["ger_specialty_ic"])), 0),
            "eq_fill": round(float(np.mean(m1["ger_div_eq_fill"])) * 100.0, 1),
            "mio_lvl": round(float(np.mean(m2["ger_mio_lvl"])), 2),
            "uk_conv": round(float(np.mean(m3["allies_convoy_eff"])) * 100.0, 1),
            "ger_ships": round(float(np.mean(m3["ger_ships"])), 0),
            "mefo_cg": round(float(np.mean(m3["ger_mefo_cg"])) * 100.0, 1),
        }
        if wm_np is not None:
            rec["w_civ"] = round(float(np.mean(wm_np[:, 0])) * 100.0, 1)
            rec["w_mil"] = round(float(np.mean(wm_np[:, 1])) * 100.0, 1)
            rec["w_syn"] = round(float(np.mean(wm_np[:, 2])) * 100.0, 1)
            rec["w_inf"] = round(float(np.mean(wm_np[:, 3])) * 100.0, 1)
            rec["w_rad"] = round(float(np.mean(wm_np[:, 4])) * 100.0, 1)
            rec["w_frt"] = round(float(np.mean(wm_np[:, 5])) * 100.0, 1)
        timeline.append(rec)

    # 1. Peace buildup (if 1936 start)
    p_step = 0
    for _ in range(120):
        wc = env.get_war_clock()
        if np.all(wc["war_active"] == 1):
            break
        wm_np = None
        if triplet is not None:
            _, _, l3 = triplet
            mob = torch.from_numpy(env.get_macro_obs_both()[:num_envs]).to(device)
            ms = env.get_macro_masks_both()
            h_obs = hist_ring.push_and_get(mob)
            _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, _, _ = l3.act(
                h_obs,
                torch.from_numpy(ms["focus_mask"][:num_envs]).to(device),
                torch.from_numpy(ms["tech_mask"][:num_envs]).to(device),
                torch.from_numpy(ms["decision_mask"][:num_envs]).to(device),
                deterministic=True,
            )
            wm_np = wm.cpu().numpy()
            _apply_l3_side(
                env, 0, wm_np, fa.cpu().numpy(), ta.cpu().numpy(), da.cpu().numpy(),
                exa.cpu().numpy(), soa.cpu().numpy(), dsa.cpu().numpy(),
                m2a.cpu().numpy(), m3a.cpu().numpy(),
            )
        else:
            env.apply_macro_archetype(0, ger_arch_arr)
        env.apply_macro_archetype(1, opp_arch)
        if p_step % 4 == 0:
            _record_snap("peace", wm_np)
        env.step_peace_days(14)
        p_step += 1

    # 2. Wartime execution (`war_days` days)
    n_steps = max(1, (war_days * 24) // 4)
    tot_rew = np.zeros(num_envs, dtype=np.float64)
    dir_map = torch.full((num_envs, 4, 24, 36), 0.5, dtype=torch.float32, device=device)
    enc0_sum = enc1_sum = 0.0
    fin = wins = 0

    for st in range(n_steps):
        wm_np = None
        if st % 72 == 0:
            if triplet is not None:
                _, _, l3 = triplet
                mob = torch.from_numpy(env.get_macro_obs_both()[:num_envs]).to(device)
                ms = env.get_macro_masks_both()
                h_obs = hist_ring.push_and_get(mob)
                _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, _, _ = l3.act(
                    h_obs,
                    torch.from_numpy(ms["focus_mask"][:num_envs]).to(device),
                    torch.from_numpy(ms["tech_mask"][:num_envs]).to(device),
                    torch.from_numpy(ms["decision_mask"][:num_envs]).to(device),
                    deterministic=True,
                )
                wm_np = wm.cpu().numpy()
                _apply_l3_side(
                    env, 0, wm_np, fa.cpu().numpy(), ta.cpu().numpy(), da.cpu().numpy(),
                    exa.cpu().numpy(), soa.cpu().numpy(), dsa.cpu().numpy(),
                    m2a.cpu().numpy(), m3a.cpu().numpy(),
                )
            else:
                env.apply_macro_archetype(0, ger_arch_arr)
            _record_snap("war", wm_np)

        if triplet is not None:
            l1, l2, _ = triplet
            ob = obs_b.build_v6(env.get_compact_state(), sides=(0,))
            mob = torch.from_numpy(env.get_macro_obs_both()[:num_envs]).to(device)
            if st % 6 == 0:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    _, _, dir_map, ap, cp_a, _, _ = l2.act(ob["actor_grid"], None, mob, ob["side_id"], deterministic=True)
                _apply_l2_side(env, 0, dir_map.float().cpu().numpy(), ap.float().cpu().numpy(), cp_a.cpu().numpy())
            ctx3 = extract_ctx3(mob)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                acts, sr_f, urg, _, _, _ = l1.act_fast(
                    ob["actor_grid"], ob["u_raw"], ob["nb_raw"], ob["u_cell"], ob["nb_cell"],
                    ob["unit_feats"], ob["unit_provs"], ob["unit_target_slot"], ob["unit_alive"],
                    ob["action_mask"], ob["side_id"], dir_map, ctx3, deterministic=True,
                )
            res = env.step_dual_mode_vs_bot(
                0,
                np.ascontiguousarray(obs_b.unpack_actions(acts, 0).cpu().numpy()),
                np.ascontiguousarray(obs_b.unpack_actions(sr_f, 0).cpu().numpy()),
                np.ascontiguousarray(unpack_single_f32(obs_b, urg, 0).cpu().numpy()),
                opp_arch,
            )
        else:
            ag_bot = env.get_bot_actions(0)
            ap_bot = env.get_bot_actions(1)
            res = env.step_both(ag_bot, ap_bot)

        tot_rew += res["reward_ger"]
        dm = res["done"] == 1
        if np.any(dm):
            fin += int(np.sum(dm))
            wins += int(np.sum(res["winner"][dm] == 0))
            enc0_sum += float(np.sum(res["ep_ger_enc_kills"][dm]))
            enc1_sum += float(np.sum(res["ep_pol_enc_kills"][dm]))

    _record_snap("end")
    tel = env.get_grand_telemetry()
    m1 = env.get_m1_telemetry()
    m2 = env.get_m2_telemetry()
    m3 = env.get_m3_telemetry()
    return {
        "name": mode_name,
        "score": round(float(np.mean(tot_rew)), 2),
        "civ": round(float(np.mean(tel["ger_civ"])), 1),
        "mil": round(float(np.mean(tel["ger_mil"])), 1),
        "sticky_eff": round(float(np.mean(m1["ger_sticky_eff"])) * 100.0, 1),
        "delivered_ic": round(float(np.mean(m1["ger_delivered_ic"])), 0),
        "spec_ic": round(float(np.mean(m1["ger_specialty_ic"])), 0),
        "eq_fill": round(float(np.mean(m1["ger_div_eq_fill"])) * 100.0, 1),
        "muts": round(float(np.mean(m1["ger_template_mutations"])), 1),
        "cp_ab": round(float(np.mean(m1["ger_cp_abilities"])), 1),
        "rail_hub": round(float(np.mean(m1["ger_built_rail_hubs"])), 1),
        "forts": round(float(np.mean(m1["ger_built_forts"])), 1),
        "tank_d": round(float(np.mean(m2["ger_tank_designs"])), 1),
        "plane_d": round(float(np.mean(m2["ger_plane_designs"])), 1),
        "mio_t": round(float(np.mean(m2["ger_mio_traits"])), 1),
        "mio_lvl": round(float(np.mean(m2["ger_mio_lvl"])), 2),
        "rail_hits": round(float(np.mean(m2["ger_rail_hits"])), 1),
        "occ_res": round(float(np.mean(m2["ger_occ_res"])), 1),
        "spy_net": round(float(np.mean(m2["ger_spy_net"])) * 100.0, 1),
        "intel_ops": round(float(np.mean(m2["ger_intel_ops"])), 1),
        "crowd": round(float(np.mean(m2["ger_airbase_crowd"])) * 100.0, 1),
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
def run_head_to_head(
    scenario_path: Path,
    device: torch.device,
    use_bf16: bool,
    trip_a,
    mb_a: float,
    trip_b,
    mb_b: float,
    war_days: int = 90,
    num_envs: int = 4,
    seed: int = 424242,
) -> float:
    """Symmetric Axis-vs-Allies head-to-head match between two MEGA v4 checkpoints (returns mean Axis score)."""
    env = me_sim_py.MeVecEnv(str(scenario_path), num_envs=num_envs, step_hours=4, seed=seed, domain_randomize=False)
    graph = env.get_graph_tensors()
    uc = env.get_compact_state()["unit_meta"][0, :, 0].copy()
    obs_b = GpuObsBuilder(graph, max_days=env.max_days, max_degree=env.max_degree, grid_h=96, grid_w=128, unit_countries=uc, device=device)
    env.reset_all(0, 0)
    env.set_micro_budget(np.full(num_envs, mb_a, dtype=np.float32), np.full(num_envs, mb_b, dtype=np.float32))
    h0 = MacroHistoryRing(num_envs, 16, env.macro_feat_dim, device)
    h1 = MacroHistoryRing(num_envs, 16, env.macro_feat_dim, device)

    for _ in range(120):
        if np.all(env.get_war_clock()["war_active"] == 1):
            break
        m_both = torch.from_numpy(env.get_macro_obs_both()).to(device)
        ms = env.get_macro_masks_both()
        for side, trip, hr, sl in [(0, trip_a, h0, slice(0, num_envs)), (1, trip_b, h1, slice(num_envs, 2 * num_envs))]:
            _, _, l3 = trip
            ho = hr.push_and_get(m_both[sl])
            _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, _, _ = l3.act(
                ho,
                torch.from_numpy(ms["focus_mask"][sl]).to(device),
                torch.from_numpy(ms["tech_mask"][sl]).to(device),
                torch.from_numpy(ms["decision_mask"][sl]).to(device),
                deterministic=True,
            )
            _apply_l3_side(env, side, wm.cpu().numpy(), fa.cpu().numpy(), ta.cpu().numpy(), da.cpu().numpy(), exa.cpu().numpy(), soa.cpu().numpy(), dsa.cpu().numpy(), m2a.cpu().numpy(), m3a.cpu().numpy())
        env.step_peace_days(14)

    n_steps = max(1, (war_days * 24) // 4)
    tot_r = np.zeros(num_envs, dtype=np.float64)
    d0 = torch.full((num_envs, 4, 24, 36), 0.5, dtype=torch.float32, device=device)
    d1 = torch.full((num_envs, 4, 24, 36), 0.5, dtype=torch.float32, device=device)
    for st in range(n_steps):
        if st % 72 == 0:
            m_both = torch.from_numpy(env.get_macro_obs_both()).to(device)
            ms = env.get_macro_masks_both()
            for side, trip, hr, sl in [(0, trip_a, h0, slice(0, num_envs)), (1, trip_b, h1, slice(num_envs, 2 * num_envs))]:
                _, _, l3 = trip
                ho = hr.push_and_get(m_both[sl])
                _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, _, _ = l3.act(
                    ho,
                    torch.from_numpy(ms["focus_mask"][sl]).to(device),
                    torch.from_numpy(ms["tech_mask"][sl]).to(device),
                    torch.from_numpy(ms["decision_mask"][sl]).to(device),
                    deterministic=True,
                )
                _apply_l3_side(env, side, wm.cpu().numpy(), fa.cpu().numpy(), ta.cpu().numpy(), da.cpu().numpy(), exa.cpu().numpy(), soa.cpu().numpy(), dsa.cpu().numpy(), m2a.cpu().numpy(), m3a.cpu().numpy())
        ob = obs_b.build_v6(env.get_compact_state(), sides=(0, 1))
        m_both = torch.from_numpy(env.get_macro_obs_both()).to(device)
        if st % 6 == 0:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, _, d0, ap0, cp0, _, _ = trip_a[1].act(ob["actor_grid"][:num_envs], None, m_both[:num_envs], ob["side_id"][:num_envs], deterministic=True)
                _, _, d1, ap1, cp1, _, _ = trip_b[1].act(ob["actor_grid"][num_envs:], None, m_both[num_envs:], ob["side_id"][num_envs:], deterministic=True)
            _apply_l2_side(env, 0, d0.float().cpu().numpy(), ap0.float().cpu().numpy(), cp0.cpu().numpy())
            _apply_l2_side(env, 1, d1.float().cpu().numpy(), ap1.float().cpu().numpy(), cp1.cpu().numpy())
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            a0, s0, u0, _, _, _ = trip_a[0].act_fast(
                ob["actor_grid"][:num_envs], ob["u_raw"][:num_envs], ob["nb_raw"][:num_envs],
                ob["u_cell"][:num_envs], ob["nb_cell"][:num_envs], ob["unit_feats"][:num_envs],
                ob["unit_provs"][:num_envs], ob["unit_target_slot"][:num_envs], ob["unit_alive"][:num_envs],
                ob["action_mask"][:num_envs], ob["side_id"][:num_envs], d0, extract_ctx3(m_both[:num_envs]), deterministic=True,
            )
            a1, s1, u1, _, _, _ = trip_b[0].act_fast(
                ob["actor_grid"][num_envs:], ob["u_raw"][num_envs:], ob["nb_raw"][num_envs:],
                ob["u_cell"][num_envs:], ob["nb_cell"][num_envs:], ob["unit_feats"][num_envs:],
                ob["unit_provs"][num_envs:], ob["unit_target_slot"][num_envs:], ob["unit_alive"][num_envs:],
                ob["action_mask"][num_envs:], ob["side_id"][num_envs:], d1, extract_ctx3(m_both[num_envs:]), deterministic=True,
            )
        act_d = unpack_dual_u8(obs_b, torch.cat([a0, a1], dim=0), num_envs).cpu().numpy()
        sr_d = unpack_dual_u8(obs_b, torch.cat([s0, s1], dim=0), num_envs).cpu().numpy()
        urg_d = unpack_dual_f32(obs_b, torch.cat([u0, u1], dim=0), num_envs).cpu().numpy()
        res = env.step_dual_mode(
            np.ascontiguousarray(act_d[0]), np.ascontiguousarray(sr_d[0]), np.ascontiguousarray(urg_d[0]),
            np.ascontiguousarray(act_d[1]), np.ascontiguousarray(sr_d[1]), np.ascontiguousarray(urg_d[1]),
        )
        tot_r += res["reward_ger"]
    return round(float(np.mean(tot_r)), 2)


def generate_plots(log_path: Path, audit_data: dict) -> None:
    if not HAS_MPL or plt is None:
        print("[M4 Audit] matplotlib not installed; skipping PNG plots (full JSON + Mermaid charts used).", flush=True)
        return
    plt.style.use("dark_background")
    # 1. Learning curves from JSONL
    rows = []
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))

    if rows:
        mins = [r["elapsed_min"] for r in rows]
        b_sc = [r["brain"]["score"] for r in rows]
        m_sc = [r["micro"]["score"] for r in rows]
        c_sc = [r["combined_score"] for r in rows]
        p36 = [r["brain"].get("p36_civ", 0) for r in rows]
        p37 = [r["brain"].get("p37_civ", 0) for r in rows]
        p38 = [r["brain"].get("p38_civ", 0) for r in rows]
        p39 = [r["brain"].get("p39_civ", 0) for r in rows]
        seff = [r["brain"]["sticky_eff"] for r in rows]
        eqf = [r["brain"]["eq_fill"] for r in rows]
        kl0_min = next((r["elapsed_min"] for r in rows if r.get("kl_prior", 1.0) <= 1e-5), None)

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)
        fig.patch.set_facecolor("#0f141e")
        for ax in axes:
            ax.set_facecolor("#161d2b")
            ax.grid(True, alpha=0.22, linestyle="--")

        axes[0].plot(mins, m_sc, "-o", color="#38bdf8", lw=2.2, label="MICRO (100% APM)")
        axes[0].plot(mins, b_sc, "-s", color="#f59e0b", lw=2.2, label="BRAIN (15% APM + Battleplan)")
        axes[0].plot(mins, c_sc, "--", color="#4ade80", lw=2.0, label="Combined Score")
        if kl0_min is not None:
            axes[0].axvline(kl0_min, color="#f43f5e", ls=":", lw=1.6, label="KL Prior = 0 (Unconstrained)")
        axes[0].set_title("M4 League Evaluation Score (Zero Shaping)", fontsize=11, fontweight="bold")
        axes[0].set_xlabel("Training Time (min)"); axes[0].set_ylabel("120d War Score")
        axes[0].legend(fontsize=8, loc="lower right")

        axes[1].plot(mins, p36, "-o", color="#60a5fa", lw=1.8, label="1936 CIV%")
        axes[1].plot(mins, p37, "-s", color="#34d399", lw=2.0, label="1937 CIV%")
        axes[1].plot(mins, p38, "-^", color="#fbbf24", lw=2.0, label="1938 CIV%")
        axes[1].plot(mins, p39, "-d", color="#f87171", lw=2.0, label="1939 Pre-War CIV%")
        if kl0_min is not None:
            axes[1].axvline(kl0_min, color="#f43f5e", ls=":", lw=1.6)
        axes[1].set_title("Emergent 1936-1939 CIV->MIL Pivot Curve", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Training Time (min)"); axes[1].set_ylabel("CIV Build Weight (%)")
        axes[1].set_ylim(0, 100); axes[1].legend(fontsize=8)

        axes[2].plot(mins, seff, "-o", color="#a78bfa", lw=2.2, label="Sticky Production Eff (%)")
        axes[2].plot(mins, eqf, "-s", color="#2dd4bf", lw=2.2, label="Division Equip Fill (%)")
        axes[2].set_title("Production Warmth & Division Readiness", fontsize=11, fontweight="bold")
        axes[2].set_xlabel("Training Time (min)"); axes[2].set_ylabel("Percentage (%)")
        axes[2].set_ylim(30, 105); axes[2].legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(ENGINE_DIR / "data" / "m4_audit_learning_curves.png", facecolor=fig.get_facecolor())
        plt.close(fig)

    # 2. Multi-Year Buildup & Comparison Chart
    cmp_list = audit_data.get("europe_1936_comparison", [])
    if cmp_list:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)
        fig.patch.set_facecolor("#0f141e")
        for ax in axes:
            ax.set_facecolor("#161d2b")
            ax.grid(True, alpha=0.22, linestyle="--")

        # Panel 1: 1936->1940.2 Monthly Construction Mix of MEGA v4 MICRO
        micro_tl = [r for r in cmp_list[0]["timeline"] if "w_civ" in r]
        if micro_tl:
            yrs = [r["year"] for r in micro_tl]
            axes[0].plot(yrs, [r["w_civ"] for r in micro_tl], "-o", color="#38bdf8", lw=2.2, label="CIV %")
            axes[0].plot(yrs, [r["w_mil"] for r in micro_tl], "-s", color="#f87171", lw=2.2, label="MIL %")
            axes[0].plot(yrs, [r["w_syn"] for r in micro_tl], "-^", color="#fbbf24", lw=1.8, label="Synth Oil/Rub %")
            axes[0].plot(yrs, [r["w_inf"] for r in micro_tl], "--", color="#a78bfa", lw=1.6, label="Rail/Infra %")
            axes[0].axvline(1939.67, color="#f43f5e", ls=":", lw=1.6, label="WWII Outbreak (1939.9)")
            axes[0].set_title("MEGA v4 Monthly Construction Trajectory", fontsize=11, fontweight="bold")
            axes[0].set_xlabel("Year"); axes[0].set_ylabel("CIV Build Allocation (%)")
            axes[0].set_ylim(0, 100); axes[0].legend(fontsize=7.5)

        # Panel 2: Score comparison bar chart
        names = [c["name"] for c in cmp_list]
        scores = [c["score"] for c in cmp_list]
        colors = ["#38bdf8", "#f59e0b", "#94a3b8", "#64748b", "#475569"][: len(names)]
        bars = axes[1].bar(range(len(names)), scores, color=colors, width=0.58)
        axes[1].axhline(0.0, color="#ffffff", lw=0.8, alpha=0.5)
        axes[1].set_xticks(range(len(names)))
        axes[1].set_xticklabels(names, rotation=18, ha="right", fontsize=8)
        axes[1].set_title("180-Day 3-Faction Europe War Score", fontsize=11, fontweight="bold")
        axes[1].set_ylabel("Zero-Shaping Battlefield Score")
        for b, val in zip(bars, scores):
            axes[1].text(b.get_x() + b.get_width() / 2, val + (3 if val >= 0 else -8), f"{val:+.1f}", ha="center", fontsize=8, fontweight="bold")

        # Panel 3: Sticky Efficiency vs Delivered Specialty Equipment IC
        spec_k = [c["spec_ic"] / 1000.0 for c in cmp_list]
        seff_v = [c["sticky_eff"] for c in cmp_list]
        x = np.arange(len(names))
        axes[2].bar(x - 0.18, seff_v, width=0.36, color="#a78bfa", label="Sticky Eff (%)")
        ax2_r = axes[2].twinx()
        ax2_r.bar(x + 0.18, spec_k, width=0.36, color="#2dd4bf", label="Specialty Equip IC (k)")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(names, rotation=18, ha="right", fontsize=8)
        axes[2].set_ylabel("Sticky Efficiency (%)", color="#a78bfa")
        ax2_r.set_ylabel("Delivered Specialty IC (k)", color="#2dd4bf")
        axes[2].set_title("Warm Lines vs Specialty Equipment Output", fontsize=11, fontweight="bold")

        plt.tight_layout()
        plt.savefig(ENGINE_DIR / "data" / "m4_audit_emergence_profile.png", facecolor=fig.get_facecolor())
        plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    sc_1936 = ENGINE_DIR / "data" / "europe_1936_m3_3faction.bin"
    sc_1941 = ENGINE_DIR / "data" / "europe_1941_m3_3faction.bin"
    best_ckpt = ENGINE_DIR / "checkpoints" / "europe_10y_m4_league_best.pt"
    latest_ckpt = ENGINE_DIR / "checkpoints" / "europe_10y_m4_league_latest.pt"
    exp_ckpt = ENGINE_DIR / "checkpoints" / "europe_10y_m4_league_exploiter.pt"
    log_path = ENGINE_DIR / "data" / "train_europe_10y_m4_league.jsonl"

    env_tmp = me_sim_py.MeVecEnv(str(sc_1936), num_envs=1, step_hours=4, seed=1, domain_randomize=False)
    graph = env_tmp.get_graph_tensors()
    del env_tmp

    l1, l2, l3, ckpt_meta = load_v4_triplet(best_ckpt, graph, dev)
    main_trip = (l1, l2, l3)
    latest_trip = load_v4_triplet(latest_ckpt, graph, dev)[:3] if latest_ckpt.exists() else None
    print(f"[M4 Audit] Loaded best checkpoint update={ckpt_meta.get('update')} combined={ckpt_meta.get('combined_score')}", flush=True)

    # 1. Multi-Year (1936 -> 1940.3, 180 war days) Comparison vs Classical/EAI Archetypes
    cmp_results = [
        run_campaign_audit(sc_1936, dev, use_bf16, "MEGA v4 Best MICRO", main_trip, 1.00, 0, war_days=180, num_envs=4),
        run_campaign_audit(sc_1936, dev, use_bf16, "MEGA v4 Best BRAIN", main_trip, 0.15, 0, war_days=180, num_envs=4),
    ]
    if latest_trip is not None:
        cmp_results.append(run_campaign_audit(sc_1936, dev, use_bf16, "MEGA v4 Latest MICRO", latest_trip, 1.00, 0, war_days=180, num_envs=4))
    cmp_results.extend([
        run_campaign_audit(sc_1936, dev, use_bf16, "EAI Balanced", None, 1.00, 0, war_days=180, num_envs=4),
        run_campaign_audit(sc_1936, dev, use_bf16, "Veteran CIV-Pivot", None, 1.00, 1, war_days=180, num_envs=4),
        run_campaign_audit(sc_1936, dev, use_bf16, "Armor Blitz Bot", None, 1.00, 3, war_days=180, num_envs=4),
    ])
    for r in cmp_results:
        print(
            f"  [1936->1940.3 180d] {r['name']:20s} | score={r['score']:+7.2f} | C={r['civ']:5.1f} M={r['mil']:5.1f} "
            f"sEff={r['sticky_eff']:4.1f}% SpecIC={r['spec_ic']:8.0f} Eq={r['eq_fill']:4.1f}% "
            f"Mut={r['muts']:.1f} Tk/Pl={r['tank_d']:.0f}/{r['plane_d']:.0f} MIO=L{r['mio_lvl']:.1f}({r['mio_t']:.0f}t) "
            f"Int={r['intel_ops']:.0f} Maj={r['maj_dec']:.0f} RH={r['rail_hits']:5.0f} UKc={r['uk_conv']:4.0f}% Sh={r['ger_ships']:3.0f}({r['ger_subs']:3.0f}s)",
            flush=True,
        )

    # 2. League Progression Head-to-Head vs Early Snapshots, Latest & Exploiter
    snap_files = sorted((ENGINE_DIR / "checkpoints" / "league_snapshots").glob("europe_10y_m4_league_u*.pt"))
    h2h = {}
    if snap_files:
        early_trip = load_v4_triplet(snap_files[0], graph, dev)[:3]
        h2h["main_micro_vs_early_snap"] = run_head_to_head(sc_1936, dev, use_bf16, main_trip, 1.0, early_trip, 1.0, war_days=90, num_envs=4)
        h2h["main_brain_vs_early_snap"] = run_head_to_head(sc_1936, dev, use_bf16, main_trip, 0.15, early_trip, 0.15, war_days=90, num_envs=4)
        if len(snap_files) >= 3:
            mid_trip = load_v4_triplet(snap_files[len(snap_files) // 2], graph, dev)[:3]
            h2h["main_micro_vs_mid_snap"] = run_head_to_head(sc_1936, dev, use_bf16, main_trip, 1.0, mid_trip, 1.0, war_days=90, num_envs=4)
    if latest_trip is not None:
        h2h["main_best_vs_latest_u1024"] = run_head_to_head(sc_1936, dev, use_bf16, main_trip, 1.0, latest_trip, 1.0, war_days=90, num_envs=4)
        h2h["latest_u1024_vs_early_snap"] = run_head_to_head(sc_1936, dev, use_bf16, latest_trip, 1.0, early_trip, 1.0, war_days=90, num_envs=4)
    if exp_ckpt.exists():
        exp_trip = load_v4_triplet(exp_ckpt, graph, dev)[:3]
        h2h["main_micro_vs_exploiter"] = run_head_to_head(sc_1936, dev, use_bf16, main_trip, 1.0, exp_trip, 1.0, war_days=90, num_envs=4)
    print(f"  [League H2H 90d] {h2h}", flush=True)

    # 3. Zero-Shot Transfer on 1941 Operation Barbarossa 3-Faction Total War (`europe_1941_m3_3faction.bin`)
    barbarossa_transfer = []
    if sc_1941.exists():
        barbarossa_transfer = [
            run_campaign_audit(sc_1941, dev, use_bf16, "MEGA v4 MICRO (1941 Zero-Shot)", main_trip, 1.00, 0, war_days=120, num_envs=4, seed=194106),
            run_campaign_audit(sc_1941, dev, use_bf16, "MEGA v4 BRAIN (1941 Zero-Shot)", main_trip, 0.15, 0, war_days=120, num_envs=4, seed=194106),
            run_campaign_audit(sc_1941, dev, use_bf16, "Baseline Bot (1941)", None, 1.00, 0, war_days=120, num_envs=4, seed=194106),
        ]
        for r in barbarossa_transfer:
            print(
                f"  [1941 Barbarossa 120d] {r['name']:30s} | score={r['score']:+7.2f} | Eq={r['eq_fill']:4.1f}% "
                f"sEff={r['sticky_eff']:4.1f}% UKc={r['uk_conv']:4.0f}% Barb={r['barb']}",
                flush=True,
            )

    out = {
        "best_update": ckpt_meta.get("update"),
        "best_combined_score": ckpt_meta.get("combined_score"),
        "snapshots_count": len(snap_files),
        "europe_1936_comparison": cmp_results,
        "league_h2h": h2h,
        "barbarossa_1941_zero_shot": barbarossa_transfer,
        "audit_elapsed_s": round(time.perf_counter() - t0, 1),
    }
    generate_plots(log_path, out)
    out_path = ENGINE_DIR / "data" / "m4_superhuman_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[M4 Audit] Saved complete audit JSON + 2 charts in {time.perf_counter()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
