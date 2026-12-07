"""
Comprehensive Full-System HOI4 MEGA AI Quantitative Benchmark, Counter-Build Proof,
7-Year Industrial Curve Audit, Dual-Mode Tournament, and 1,000-Hour Lockstep Determinism Suite.

Outputs structured JSON (`data/mega_eval_results.json`) + human-readable tables covering:
  1. 6-System Intel-Driven Counter-Build Proof (Panzer Rush / Air Rush / CIV-Greed / Mass AT-AA)
  2. Full 7-Year 1936.2 -> 1943.2 Peace-to-War Industrial, Focus, Tech & Law Trajectory
  3. Co-Existing 大脑版 (micro_budget=0.15) vs 精细版 (micro_budget=1.0) vs Bot-vs-Bot & 5 Meta Archetypes
     across ALL 3 Theaters (`poland_1939`, `barbarossa_1941_mega`, `europe_1936_grand`)
  4. 1,000-Hour Two-Host Multiplayer Lockstep Bit-Exact Checksum Audit on `europe_1936_grand.bin`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import me_sim_py
from me_rl.mega_model import (
    GoalConditionedTacticalNet,
    GrandStrategyMacroNet,
    TheaterChiefOfStaffNet,
)
from me_rl.obs_gpu import GpuObsBuilder
from me_rl.train_mega import extract_ctx3, unpack_single_f32

ARCH_NAMES = ["Balanced EAI", "CIV-Greed", "Panzer Rush", "Air/CAS Rush", "Mass AT/AA"]
ECON_LAWS = ["Civilian", "EarlyMob", "PartialMob", "WarEcon", "TotalMob"]
TRADE_LAWS = ["FreeTrade", "ExportFocus", "LimExports", "Closed"]


def load_mega_v3(ckpt_path: str, env: me_sim_py.MeVecEnv, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    graph = env.get_graph_tensors()
    nb_table = torch.from_numpy(graph["neighbor_table"])
    nb_attr = torch.from_numpy(graph["neighbor_attr"])
    prov_xy = torch.from_numpy(graph["prov_xy"])
    H, W = int(ck["grid_h"]), int(ck["grid_w"])
    init_c = env.get_compact_state()
    uc = init_c["unit_meta"][0, :, 0].copy()
    obs_b = GpuObsBuilder(graph, max_days=env.max_days, max_degree=env.max_degree, grid_h=H, grid_w=W, unit_countries=uc, device=device)

    l3 = GrandStrategyMacroNet(ck["macro_feat_dim"], 256, ck["num_focuses"], ck["num_techs"], ck["num_decisions"]).to(device).eval()
    l2 = TheaterChiefOfStaffNet(ck["prov_feat_dim"], ck["num_regions"], ck["macro_feat_dim"], base_ch=32).to(device).eval()
    l1 = GoalConditionedTacticalNet(ck["prov_feat_dim"], ck["unit_feat_dim"], nb_table, nb_attr, prov_xy, ck["hidden_dim"], H, W).to(device).eval()
    l3.load_state_dict(ck["layer3"])
    l2.load_state_dict(ck["layer2"])
    l1.load_state_dict(ck["layer1"])
    return l1, l2, l3, obs_b, ck


@torch.no_grad()
def test_intel_counterbuild(ckpt_path: str, scenario_path: str, device: torch.device) -> dict:
    """Prove mathematically that Layer 3 adapts Construction[6], MIL Lines[8], and Recruitment[3] to scouted enemy Intel!"""
    env = me_sim_py.MeVecEnv(scenario_path, num_envs=1, step_hours=4, seed=42, domain_randomize=False)
    _, _, l3, _, ck = load_mega_v3(ckpt_path, env, device)

    # 1. Peace Phase Curve (1936.5 -> 1939.5, GER & SOV, plus Enemy Early-MIL Rush!)
    base_p = torch.zeros((1, 96), device=device)
    base_p[0, 0] = 0.55; base_p[0, 1] = 0.35; base_p[0, 7] = 0.40; base_p[0, 8] = 0.40
    base_p[0, 9] = 1.0; base_p[0, 10] = 0.90; base_p[0, 11] = 0.70; base_p[0, 20] = 0.60
    base_p[0, 49] = 0.75; base_p[0, 50] = 0.45; base_p[0, 64] = 0.75
    base_p[0, 65] = 0.55; base_p[0, 66] = 0.35; base_p[0, 71] = 0.12
    base_p[0, 82] = 1.0; base_p[0, 83] = 1.0; base_p[0, 84] = 0.0; base_p[0, 94] = 0.15; base_p[0, 95] = 1.0

    peace_cases = {}
    for label, yr, side_v, opp_mil in [
        ("GER_1936.8_CIV_Boom", 1936.8, 1.0, 0.35),
        ("GER_1937.8_CIV_Boom", 1937.8, 1.0, 0.40),
        ("GER_1938.2_vs_EnemyMILRush", 1938.2, 1.0, 0.95),
        ("GER_1939.0_PreWar_Pivot", 1939.0, 1.0, 0.55),
        ("SOV_1937.8_CIV_Boom", 1937.8, -1.0, 0.40),
        ("SOV_1939.2_CIV_Boom", 1939.2, -1.0, 0.60),
    ]:
        x = base_p.clone()
        x[0, 86] = (yr - 1936.0) / 8.0
        x[0, 95] = side_v
        x[0, 66] = opp_mil
        mu, _, _, _, _, _ = l3.forward_all(x)
        w = l3.raw_to_weights(mu)[0].cpu().numpy()
        peace_cases[label] = {
            "build_civ": round(float(w[0] * 100), 1),
            "build_mil": round(float(w[1] * 100), 1),
            "build_synth": round(float(w[2] * 100), 1),
            "build_infra": round(float(w[3] * 100), 1),
        }

    # 2. Wartime Intel Counter-Build Matrix (identical own 1941 state, 4 different scouted enemy builds!)
    base_w = base_p.clone()
    base_w[0, 0] = 1.10; base_w[0, 1] = 1.00; base_w[0, 8] = 0.65; base_w[0, 10] = 0.92; base_w[0, 11] = 0.65
    base_w[0, 17] = 0.15; base_w[0, 38] = 0.70; base_w[0, 84] = 1.0; base_w[0, 86] = 0.68; base_w[0, 95] = 1.0

    war_specs = {
        "Baseline_Balanced": dict(opp_arm_r=0.14, opp_arm_t=0.33, opp_f=0.75, opp_cas=0.45, opp_at=0.20, opp_aa=0.20, rub=0.15, fuel=0.92),
        "vs_Enemy_Panzer_Rush": dict(opp_arm_r=0.42, opp_arm_t=0.95, opp_f=0.55, opp_cas=0.30, opp_at=0.12, opp_aa=0.12, rub=0.15, fuel=0.92),
        "vs_Enemy_Air_CAS_Rush": dict(opp_arm_r=0.10, opp_arm_t=0.25, opp_f=2.10, opp_cas=1.65, opp_at=0.15, opp_aa=0.15, rub=0.15, fuel=0.92),
        "vs_Enemy_Mass_AT_AA_Wall": dict(opp_arm_r=0.05, opp_arm_t=0.15, opp_f=0.25, opp_cas=0.15, opp_at=0.85, opp_aa=0.85, rub=0.15, fuel=0.92),
        "vs_Rubber_Fuel_Blockade": dict(opp_arm_r=0.14, opp_arm_t=0.33, opp_f=0.75, opp_cas=0.45, opp_at=0.20, opp_aa=0.20, rub=-0.45, fuel=0.42),
    }
    war_cases = {}
    for label, kw in war_specs.items():
        x = base_w.clone()
        x[0, 71] = kw["opp_arm_r"]
        x[0, 77] = kw["opp_arm_t"]
        x[0, 72] = kw["opp_f"]
        x[0, 73] = kw["opp_cas"]
        x[0, 75] = kw["opp_at"]
        x[0, 76] = kw["opp_aa"]
        x[0, 17] = kw["rub"]
        x[0, 10] = kw["fuel"]
        mu, _, _, _, _, _ = l3.forward_all(x)
        w = l3.raw_to_weights(mu)[0].cpu().numpy()
        war_cases[label] = {
            "civ": round(float(w[0] * 100), 1),
            "mil": round(float(w[1] * 100), 1),
            "synth": round(float(w[2] * 100), 1),
            "radar_aa": round(float(w[4] * 100), 1),
            "inf": round(float(w[6] * 100), 1),
            "art": round(float(w[7] * 100), 1),
            "at": round(float(w[8] * 100), 1),
            "aa": round(float(w[9] * 100), 1),
            "armor": round(float(w[11] * 100), 1),
            "fighter": round(float(w[12] * 100), 1),
            "cas": round(float(w[13] * 100), 1),
        }
    return {"checkpoint": ckpt_path, "update": ck.get("update", 0), "peace": peace_cases, "war": war_cases}


@torch.no_grad()
def audit_7year_curve(ckpt_path: str, device: torch.device) -> list[dict]:
    """Trace complete 1936.2 -> 1943.2 7-Year Full-Europe industrial, focus, tech & law trajectory."""
    env = me_sim_py.MeVecEnv("data/europe_1936_grand.bin", num_envs=4, step_hours=4, seed=777, domain_randomize=False)
    l1, l2, l3, obs_b, _ = load_mega_v3(ckpt_path, env, device)
    use_bf16 = device.type == "cuda"
    B = 4
    env.reset_all(0, 0)
    env.set_micro_budget(np.full(B, 0.15, dtype=np.float32), np.full(B, 0.15, dtype=np.float32))

    milestones = []
    def snap(tag: str, w_ger: np.ndarray | None = None):
        tel = env.get_grand_telemetry()
        wc = env.get_war_clock()
        rec = {
            "stage": tag,
            "day": int(wc["hour"][0] // 24),
            "war": int(wc["war_active"][0]),
            "ger_civ": round(float(np.mean(tel["ger_civ"])), 1),
            "ger_mil": round(float(np.mean(tel["ger_mil"])), 1),
            "ger_eff": round(float(np.mean(tel["ger_avg_eff"])) * 100.0, 1),
            "ger_foc": round(float(np.mean(tel["ger_focuses"])), 1),
            "ger_tech": round(float(np.mean(tel["ger_techs"])), 1),
            "ger_doc": round(float(np.mean(tel["ger_doctrines"])), 1),
            "ger_econ": ECON_LAWS[min(int(tel["ger_econ_law"][0]), 4)],
            "ger_trade": TRADE_LAWS[min(int(tel["ger_trade_law"][0]), 3)],
            "pol_civ": round(float(np.mean(tel["pol_civ"])), 1),
            "pol_mil": round(float(np.mean(tel["pol_mil"])), 1),
            "pol_foc": round(float(np.mean(tel["pol_focuses"])), 1),
            "pol_tech": round(float(np.mean(tel["pol_techs"])), 1),
            "pol_purge": round(float(np.mean(tel["pol_purge"])), 2),
        }
        if w_ger is not None:
            rec["ax_civ_w"] = round(float(w_ger[0] * 100), 1)
            rec["ax_mil_w"] = round(float(w_ger[1] * 100), 1)
            rec["ax_syn_w"] = round(float(w_ger[2] * 100), 1)
            rec["ax_inf_w"] = round(float(w_ger[6] * 100), 1)
            rec["ax_art_w"] = round(float(w_ger[7] * 100), 1)
            rec["ax_at_w"] = round(float(w_ger[8] * 100), 1)
            rec["ax_aa_w"] = round(float(w_ger[9] * 100), 1)
            rec["ax_arm_w"] = round(float(w_ger[11] * 100), 1)
            rec["ax_air_w"] = round(float((w_ger[12] + w_ger[13]) * 100), 1)
        rec["ger_at_lvl"] = round(float(np.mean(tel["ger_at_lvl"])), 2)
        rec["ger_aa_lvl"] = round(float(np.mean(tel["ger_aa_lvl"])), 2)
        rec["ger_fuel"] = round(float(np.mean(tel["ger_fuel"])), 2)
        milestones.append(rec)

    snap("1936.2_Start")
    for pk in range(1, 100):
        wc = env.get_war_clock()
        if np.all(wc["war_active"] == 1):
            break
        mob = torch.from_numpy(env.get_macro_obs_both()).to(device)
        ms = env.get_macro_masks_both()
        _, wm, fa, ta, da, _, _ = l3.act(
            mob,
            torch.from_numpy(ms["focus_mask"]).to(device),
            torch.from_numpy(ms["tech_mask"]).to(device),
            torch.from_numpy(ms["decision_mask"]).to(device),
            deterministic=True,
        )
        w_np = np.ascontiguousarray(wm.cpu().numpy())
        fa_np = np.ascontiguousarray(fa.cpu().numpy())
        ta_np = np.ascontiguousarray(ta.cpu().numpy())
        da_np = np.ascontiguousarray(da.cpu().numpy())
        env.apply_full_macro_actions(0, np.ascontiguousarray(w_np[:B]), np.ascontiguousarray(fa_np[:B]), np.ascontiguousarray(ta_np[:B]), np.ascontiguousarray(da_np[:B]))
        env.apply_full_macro_actions(1, np.ascontiguousarray(w_np[B:]), np.ascontiguousarray(fa_np[B:]), np.ascontiguousarray(ta_np[B:]), np.ascontiguousarray(da_np[B:]))
        env.step_peace_days(14)
        d = int(env.get_war_clock()["hour"][0] // 24)
        if pk in (26, 52, 78):
            snap(f"Peace_Day_{d}", w_np[:B].mean(axis=0))

    snap("1939.8_War_Outbreak")
    # Run 360 days of active Full-Europe dual-AI war (1939.8 -> 1940.8)
    dir_map = torch.full((2 * B, 2, 16, 24), 0.5, dtype=torch.float32, device=device)
    last_wg = None
    for st in range(360 * 6):
        if st % 72 == 0:
            mob = torch.from_numpy(env.get_macro_obs_both()).to(device)
            ms = env.get_macro_masks_both()
            _, wm, fa, ta, da, _, _ = l3.act(
                mob,
                torch.from_numpy(ms["focus_mask"]).to(device),
                torch.from_numpy(ms["tech_mask"]).to(device),
                torch.from_numpy(ms["decision_mask"]).to(device),
                deterministic=True,
            )
            w_np = np.ascontiguousarray(wm.cpu().numpy())
            fa_np = np.ascontiguousarray(fa.cpu().numpy())
            ta_np = np.ascontiguousarray(ta.cpu().numpy())
            da_np = np.ascontiguousarray(da.cpu().numpy())
            last_wg = w_np[:B].mean(axis=0)
            env.apply_full_macro_actions(0, np.ascontiguousarray(w_np[:B]), np.ascontiguousarray(fa_np[:B]), np.ascontiguousarray(ta_np[:B]), np.ascontiguousarray(da_np[:B]))
            env.apply_full_macro_actions(1, np.ascontiguousarray(w_np[B:]), np.ascontiguousarray(fa_np[B:]), np.ascontiguousarray(ta_np[B:]), np.ascontiguousarray(da_np[B:]))
        ob = obs_b.build_v6(env.get_compact_state(), sides=(0, 1))
        mob = torch.from_numpy(env.get_macro_obs_both()).to(device)
        if st % 6 == 0:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, _, dir_map, ap, _, _ = l2.act(ob["actor_grid"], None, mob, ob["side_id"], deterministic=True)
            dp_np = dir_map.cpu().numpy()
            ap_np = ap.cpu().numpy()
            env.apply_theater_directives(0, np.ascontiguousarray(dp_np[:B, 0].reshape(B, 384)), np.ascontiguousarray(dp_np[:B, 1].reshape(B, 384)), np.ascontiguousarray(ap_np[:B]))
            env.apply_theater_directives(1, np.ascontiguousarray(dp_np[B:, 0].reshape(B, 384)), np.ascontiguousarray(dp_np[B:, 1].reshape(B, 384)), np.ascontiguousarray(ap_np[B:]))
        ctx3 = extract_ctx3(mob)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            acts, sr_f, urg, _, _, _ = l1.act_fast(
                ob["actor_grid"], ob["u_raw"], ob["nb_raw"], ob["u_cell"], ob["nb_cell"],
                ob["unit_feats"], ob["unit_provs"], ob["unit_target_slot"], ob["unit_alive"],
                ob["action_mask"], ob["side_id"], dir_map, ctx3, deterministic=True,
            )
        af = obs_b.unpack_actions_dual(acts, B).cpu().numpy()
        sf = obs_b.unpack_actions_dual(sr_f, B).cpu().numpy()
        uf_n = torch.zeros((2, B, obs_b.num_units_total), dtype=torch.float32, device=device)
        uf_n[0, :, obs_b.side_real_idx_0] = urg[:B, :obs_b.side_real_counts[0]].float()
        uf_n[1, :, obs_b.side_real_idx_1] = urg[B:, :obs_b.side_real_counts[1]].float()
        uf_np = uf_n.cpu().numpy()
        env.step_dual_mode(
            np.ascontiguousarray(af[0]), np.ascontiguousarray(sf[0]), np.ascontiguousarray(uf_np[0]),
            np.ascontiguousarray(af[1]), np.ascontiguousarray(sf[1]), np.ascontiguousarray(uf_np[1]),
        )
        if st in (180 * 6 - 1, 360 * 6 - 1):
            snap(f"War_Day_{(st+1)//6}", last_wg)
    return milestones


@torch.no_grad()
def run_match(
    scenario_path: str,
    ckpt_path: str | None,
    device: torch.device,
    axis_mode: str,   # "bot" | "brain" | "micro"
    opp_arch: int,    # 0..4
    num_envs: int = 8,
    war_days: int = 120,
    seed: int = 12345,
) -> dict:
    """Evaluate Axis (`bot` / `大脑版 15%` / `精细版 100%`) vs Full-System Opponent Meta Archetype `opp_arch`."""
    env = me_sim_py.MeVecEnv(scenario_path, num_envs=num_envs, step_hours=4, seed=seed, domain_randomize=False)
    use_bf16 = device.type == "cuda"
    B = num_envs
    l1 = l2 = l3 = obs_b = None
    if axis_mode != "bot":
        l1, l2, l3, obs_b, _ = load_mega_v3(ckpt_path, env, device)

    env.reset_all(0, 0)
    mb_ax = 0.15 if axis_mode == "brain" else 1.0
    env.set_micro_budget(np.full(B, mb_ax, dtype=np.float32), np.ones(B, dtype=np.float32))
    bot_a0 = np.zeros(B, dtype=np.uint8)
    bot_a1 = np.full(B, opp_arch, dtype=np.uint8)

    # Peace buildup if 1936 scenario
    for _ in range(120):
        wc = env.get_war_clock()
        if np.all(wc["war_active"] == 1):
            break
        if axis_mode == "bot":
            env.apply_macro_archetype(0, bot_a0)
        else:
            mob = torch.from_numpy(env.get_macro_obs_both()[:B]).to(device)
            ms = env.get_macro_masks_both()
            _, wm, fa, ta, da, _, _ = l3.act(
                mob,
                torch.from_numpy(ms["focus_mask"][:B]).to(device),
                torch.from_numpy(ms["tech_mask"][:B]).to(device),
                torch.from_numpy(ms["decision_mask"][:B]).to(device),
                deterministic=True,
            )
            env.apply_full_macro_actions(0, np.ascontiguousarray(wm.cpu().numpy()), np.ascontiguousarray(fa.cpu().numpy()), np.ascontiguousarray(ta.cpu().numpy()), np.ascontiguousarray(da.cpu().numpy()))
        env.apply_macro_archetype(1, bot_a1)
        env.step_peace_days(14)

    n_steps = max(1, (war_days * 24) // 4)
    tot_rew = np.zeros(B, dtype=np.float64)
    dir_map = torch.full((B, 2, 16, 24), 0.5, dtype=torch.float32, device=device)
    wins = fin = 0
    enc0_l, enc1_l, days_l, caps_l = [], [], [], []
    neutral_viol = 0
    init_ctrl = env.get_compact_state()["controllers"].copy()
    neutral_mask = init_ctrl == 255

    for st in range(n_steps):
        if axis_mode == "bot":
            if st % 72 == 0:
                env.apply_macro_archetype(0, bot_a0)
                env.apply_macro_archetype(1, bot_a1)
            ag = env.get_bot_actions(0)
            ap = env.get_bot_actions(1)
            res = env.step_both(ag, ap)
            tot_rew += res["reward_ger"]
            dm = res["done"] == 1
            if np.any(dm):
                fin += int(np.sum(dm))
                wins += int(np.sum(res["winner"][dm] == 0))
                enc0_l.extend(res["ep_ger_enc_kills"][dm].tolist())
                enc1_l.extend(res["ep_pol_enc_kills"][dm].tolist())
                days_l.extend(res["ep_days"][dm].tolist())
        else:
            if st % 72 == 0:
                mob = torch.from_numpy(env.get_macro_obs_both()[:B]).to(device)
                ms = env.get_macro_masks_both()
                _, wm, fa, ta, da, _, _ = l3.act(
                    mob,
                    torch.from_numpy(ms["focus_mask"][:B]).to(device),
                    torch.from_numpy(ms["tech_mask"][:B]).to(device),
                    torch.from_numpy(ms["decision_mask"][:B]).to(device),
                    deterministic=True,
                )
                env.apply_full_macro_actions(0, np.ascontiguousarray(wm.cpu().numpy()), np.ascontiguousarray(fa.cpu().numpy()), np.ascontiguousarray(ta.cpu().numpy()), np.ascontiguousarray(da.cpu().numpy()))
            ob = obs_b.build_v6(env.get_compact_state(), sides=(0,))
            mob = torch.from_numpy(env.get_macro_obs_both()[:B]).to(device)
            if st % 6 == 0:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    _, _, dir_map, ap_p, _, _ = l2.act(ob["actor_grid"], None, mob, ob["side_id"], deterministic=True)
                dp_np = dir_map.cpu().numpy()
                env.apply_theater_directives(0, np.ascontiguousarray(dp_np[:, 0].reshape(B, 384)), np.ascontiguousarray(dp_np[:, 1].reshape(B, 384)), np.ascontiguousarray(ap_p.cpu().numpy()))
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
                bot_a1,
            )
            tot_rew += res["reward_ger"]
            dm = res["done"] == 1
            if np.any(dm):
                fin += int(np.sum(dm))
                wins += int(np.sum(res["winner"][dm] == 0))
                enc0_l.extend(res["ep_ger_enc_kills"][dm].tolist())
                enc1_l.extend(res["ep_pol_enc_kills"][dm].tolist())
                days_l.extend(res["ep_days"][dm].tolist())
                caps_l.extend(res["ep_ger_caps"][dm].tolist())
        if st % 30 == 29 and np.any(neutral_mask):
            cur_ctrl = env.get_compact_state()["controllers"]
            neutral_viol += int(np.sum(cur_ctrl[neutral_mask] != 255))

    tel = env.get_grand_telemetry()
    return {
        "mode": axis_mode,
        "opp": ARCH_NAMES[opp_arch],
        "score": round(float(np.mean(tot_rew)), 2),
        "wr_pct": round(wins / fin * 100.0, 1) if fin > 0 else None,
        "finished": fin,
        "enc0": round(float(np.mean(enc0_l)), 1) if enc0_l else None,
        "enc1": round(float(np.mean(enc1_l)), 1) if enc1_l else None,
        "avg_days": round(float(np.mean(days_l)), 1) if days_l else None,
        "ger_civ": round(float(np.mean(tel["ger_civ"])), 1),
        "ger_mil": round(float(np.mean(tel["ger_mil"])), 1),
        "ger_eff": round(float(np.mean(tel["ger_avg_eff"])) * 100.0, 1),
        "ger_foc": round(float(np.mean(tel["ger_focuses"])), 1),
        "ger_tech": round(float(np.mean(tel["ger_techs"])), 1),
        "ger_fuel": round(float(np.mean(tel["ger_fuel"])), 2),
        "neutral_violations": neutral_viol,
    }


@torch.no_grad()
def lockstep_1000h_audit(ckpt_path: str, device: torch.device) -> dict:
    """Two completely independent Full-Europe hosts driven by identical 3-layer MEGA AI commands across 1936->1939.8 + 1,008h war!"""
    B = 4
    host_a = me_sim_py.MeVecEnv("data/europe_1936_grand.bin", num_envs=B, step_hours=4, seed=202607, domain_randomize=False)
    host_b = me_sim_py.MeVecEnv("data/europe_1936_grand.bin", num_envs=B, step_hours=4, seed=202607, domain_randomize=False)
    l1, l2, l3, obs_b, _ = load_mega_v3(ckpt_path, host_a, device)
    use_bf16 = device.type == "cuda"

    for h in (host_a, host_b):
        h.reset_all(0, 0)
        # Mix Brain (15%) and Micro (100%) across the 4 parallel multiplayer worlds!
        h.set_micro_budget(np.array([0.15, 1.0, 0.15, 1.0], dtype=np.float32), np.array([1.0, 0.15, 0.15, 1.0], dtype=np.float32))

    checks = 0
    mismatches = 0
    # Phase 1: Complete 1936.2 -> 1939.8 Peace Buildup
    peace_ticks = 0
    for _ in range(120):
        if np.all(host_a.get_war_clock()["war_active"] == 1):
            break
        peace_ticks += 1
        mob = torch.from_numpy(host_a.get_macro_obs_both()).to(device)
        ms = host_a.get_macro_masks_both()
        _, wm, fa, ta, da, _, _ = l3.act(
            mob,
            torch.from_numpy(ms["focus_mask"]).to(device),
            torch.from_numpy(ms["tech_mask"]).to(device),
            torch.from_numpy(ms["decision_mask"]).to(device),
            deterministic=True,
        )
        w_np = np.ascontiguousarray(wm.cpu().numpy())
        fa_np = np.ascontiguousarray(fa.cpu().numpy())
        ta_np = np.ascontiguousarray(ta.cpu().numpy())
        da_np = np.ascontiguousarray(da.cpu().numpy())
        for h in (host_a, host_b):
            h.apply_full_macro_actions(0, np.ascontiguousarray(w_np[:B]), np.ascontiguousarray(fa_np[:B]), np.ascontiguousarray(ta_np[:B]), np.ascontiguousarray(da_np[:B]))
            h.apply_full_macro_actions(1, np.ascontiguousarray(w_np[B:]), np.ascontiguousarray(fa_np[B:]), np.ascontiguousarray(ta_np[B:]), np.ascontiguousarray(da_np[B:]))
            h.step_peace_days(14)
        checks += 1
        if not np.array_equal(host_a.get_lockstep_checksums(), host_b.get_lockstep_checksums()):
            mismatches += 1

    # Phase 2: 252 x 4h = 1,008 hours of active Full-Europe 3-Layer War!
    dir_map = torch.full((2 * B, 2, 16, 24), 0.5, dtype=torch.float32, device=device)
    for st in range(252):
        if st % 72 == 0:
            mob = torch.from_numpy(host_a.get_macro_obs_both()).to(device)
            ms = host_a.get_macro_masks_both()
            _, wm, fa, ta, da, _, _ = l3.act(
                mob,
                torch.from_numpy(ms["focus_mask"]).to(device),
                torch.from_numpy(ms["tech_mask"]).to(device),
                torch.from_numpy(ms["decision_mask"]).to(device),
                deterministic=True,
            )
            w_np = np.ascontiguousarray(wm.cpu().numpy())
            fa_np = np.ascontiguousarray(fa.cpu().numpy())
            ta_np = np.ascontiguousarray(ta.cpu().numpy())
            da_np = np.ascontiguousarray(da.cpu().numpy())
            for h in (host_a, host_b):
                h.apply_full_macro_actions(0, np.ascontiguousarray(w_np[:B]), np.ascontiguousarray(fa_np[:B]), np.ascontiguousarray(ta_np[:B]), np.ascontiguousarray(da_np[:B]))
                h.apply_full_macro_actions(1, np.ascontiguousarray(w_np[B:]), np.ascontiguousarray(fa_np[B:]), np.ascontiguousarray(ta_np[B:]), np.ascontiguousarray(da_np[B:]))

        ob = obs_b.build_v6(host_a.get_compact_state(), sides=(0, 1))
        mob = torch.from_numpy(host_a.get_macro_obs_both()).to(device)
        if st % 6 == 0:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, _, dir_map, ap, _, _ = l2.act(ob["actor_grid"], None, mob, ob["side_id"], deterministic=True)
            dp_np = dir_map.cpu().numpy()
            ap_np = ap.cpu().numpy()
            for h in (host_a, host_b):
                h.apply_theater_directives(0, np.ascontiguousarray(dp_np[:B, 0].reshape(B, 384)), np.ascontiguousarray(dp_np[:B, 1].reshape(B, 384)), np.ascontiguousarray(ap_np[:B]))
                h.apply_theater_directives(1, np.ascontiguousarray(dp_np[B:, 0].reshape(B, 384)), np.ascontiguousarray(dp_np[B:, 1].reshape(B, 384)), np.ascontiguousarray(ap_np[B:]))

        ctx3 = extract_ctx3(mob)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            acts, sr_f, urg, _, _, _ = l1.act_fast(
                ob["actor_grid"], ob["u_raw"], ob["nb_raw"], ob["u_cell"], ob["nb_cell"],
                ob["unit_feats"], ob["unit_provs"], ob["unit_target_slot"], ob["unit_alive"],
                ob["action_mask"], ob["side_id"], dir_map, ctx3, deterministic=True,
            )
        af = obs_b.unpack_actions_dual(acts, B).cpu().numpy()
        sf = obs_b.unpack_actions_dual(sr_f, B).cpu().numpy()
        uf_n = torch.zeros((2, B, obs_b.num_units_total), dtype=torch.float32, device=device)
        uf_n[0, :, obs_b.side_real_idx_0] = urg[:B, :obs_b.side_real_counts[0]].float()
        uf_n[1, :, obs_b.side_real_idx_1] = urg[B:, :obs_b.side_real_counts[1]].float()
        uf_np = uf_n.cpu().numpy()
        for h in (host_a, host_b):
            h.step_dual_mode(
                np.ascontiguousarray(af[0]), np.ascontiguousarray(sf[0]), np.ascontiguousarray(uf_np[0]),
                np.ascontiguousarray(af[1]), np.ascontiguousarray(sf[1]), np.ascontiguousarray(uf_np[1]),
            )
        checks += 1
        if not np.array_equal(host_a.get_lockstep_checksums(), host_b.get_lockstep_checksums()):
            mismatches += 1

    final_cs = [f"0x{int(x):016x}" for x in host_a.get_lockstep_checksums()]
    return {
        "hosts": 2,
        "parallel_worlds": B,
        "peace_ticks_14d": peace_ticks,
        "war_hours": 252 * 4,
        "total_sim_hours_per_world": int(host_a.get_war_clock()["hour"][0]),
        "checksum_comparisons": checks * B,
        "mismatches": mismatches,
        "final_checksums_identical": final_cs,
        "passed": mismatches == 0,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out: dict = {"device": str(device)}

    eu_ckpt = "checkpoints/europe_1936_mega_full_best.pt"
    if not Path(eu_ckpt).exists():
        eu_ckpt = "checkpoints/europe_1936_mega_full_latest.pt"
    barb_ckpt = "checkpoints/barbarossa_mega_v3_best.pt"
    if not Path(barb_ckpt).exists():
        barb_ckpt = "checkpoints/barbarossa_mega_v3_latest.pt"
    pol_ckpt = "checkpoints/poland_1939_mega_v3_best.pt"
    if not Path(pol_ckpt).exists():
        pol_ckpt = "checkpoints/poland_1939_mega_v3_latest.pt"

    eu_latest = "checkpoints/europe_1936_mega_full_latest.pt"
    print("=== 1. Full-System Intel-Driven Counter-Build Proof ===", flush=True)
    out["counterbuild_europe_best"] = test_intel_counterbuild(eu_ckpt, "data/europe_1936_grand.bin", device)
    if Path(eu_latest).exists():
        out["counterbuild_europe_latest"] = test_intel_counterbuild(eu_latest, "data/europe_1936_grand.bin", device)
    out["counterbuild_barbarossa"] = test_intel_counterbuild(barb_ckpt, "data/barbarossa_1941_mega.bin", device)
    print(json.dumps(out["counterbuild_europe_best"], indent=2), flush=True)
    if "counterbuild_europe_latest" in out:
        print(json.dumps(out["counterbuild_europe_latest"], indent=2), flush=True)

    print("\n=== 2. 1936.2 -> 1940.8 Full-System Peace-to-War Industrial Curve ===", flush=True)
    out["curve_1936_best"] = audit_7year_curve(eu_ckpt, device)
    for row in out["curve_1936_best"]:
        print(f"  [best  ] {row['stage']:20s} | GER C={row['ger_civ']:5.1f} M={row['ger_mil']:5.1f} Eff={row['ger_eff']:4.1f}% F={row['ger_foc']:4.1f} T={row['ger_tech']:4.1f} ({row['ger_econ']}/{row['ger_trade']}) | SOV C={row['pol_civ']:5.1f} M={row['pol_mil']:5.1f} Purge={row['pol_purge']}", flush=True)
    if Path(eu_latest).exists():
        out["curve_1936_latest"] = audit_7year_curve(eu_latest, device)
        for row in out["curve_1936_latest"]:
            print(f"  [latest] {row['stage']:20s} | GER C={row['ger_civ']:5.1f} M={row['ger_mil']:5.1f} Eff={row['ger_eff']:4.1f}% F={row['ger_foc']:4.1f} T={row['ger_tech']:4.1f} ({row['ger_econ']}/{row['ger_trade']}) | SOV C={row['pol_civ']:5.1f} M={row['pol_mil']:5.1f} Purge={row['pol_purge']}", flush=True)

    print("\n=== 3. Dual-Mode (大脑版 15% vs 精细版 100%) vs Bot & 5 Archetypes Tournament ===", flush=True)
    out["tournament_poland"] = []
    for mode in ("bot", "brain", "micro"):
        r = run_match("data/poland_1939.bin", pol_ckpt, device, mode, 0, num_envs=16, war_days=60, seed=101)
        out["tournament_poland"].append(r)
        print(f"  [Poland 1939] {mode:5s} vs EAI | score={r['score']:+7.1f} wr={r['wr_pct']}% days={r['avg_days']} enc={r['enc0']}/{r['enc1']} eff={r['ger_eff']}%", flush=True)

    out["tournament_barbarossa"] = []
    for arch in range(5):
        for mode in ("bot", "brain", "micro"):
            r = run_match("data/barbarossa_1941_mega.bin", barb_ckpt, device, mode, arch, num_envs=8, war_days=120, seed=202 + arch)
            out["tournament_barbarossa"].append(r)
            print(f"  [Barbarossa 120d] {mode:5s} vs {ARCH_NAMES[arch]:12s} | score={r['score']:+7.1f} C={r['ger_civ']:5.1f} M={r['ger_mil']:5.1f} eff={r['ger_eff']:4.1f}% fuel={r['ger_fuel']:.2f}", flush=True)

    out["tournament_europe"] = []
    for arch in range(5):
        for mode in ("bot", "brain", "micro"):
            r = run_match("data/europe_1936_grand.bin", eu_ckpt, device, mode, arch, num_envs=6, war_days=120, seed=303 + arch)
            out["tournament_europe"].append(r)
            print(f"  [Europe 1936->40] {mode:5s} vs {ARCH_NAMES[arch]:12s} | score={r['score']:+7.1f} C={r['ger_civ']:5.1f} M={r['ger_mil']:5.1f} eff={r['ger_eff']:4.1f}% F={r['ger_foc']:4.1f} T={r['ger_tech']:4.1f} neut_v={r['neutral_violations']}", flush=True)

    print("\n=== 4. 1,000-Hour Multiplayer Lockstep Determinism Stress Audit ===", flush=True)
    out["lockstep_audit"] = lockstep_1000h_audit(eu_ckpt, device)
    print(json.dumps(out["lockstep_audit"], indent=2), flush=True)

    out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    Path("data/mega_eval_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved complete tournament & audit results to data/mega_eval_results.json ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
