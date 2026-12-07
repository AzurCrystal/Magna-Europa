"""
Magna Europa: Reforged — Milestone 4 (M4) AlphaStar Population League 10-Year Trainer (`MEGA v4`).

Architecture & Training Innovations:
  1. True AlphaStar Population League (`LeaguePool`):
     - `DUAL_SP`   (35%): Main Agent (`Axis` vs `Allies`) simultaneous self-play.
     - `PFSP_HIST` (30%): Main Agent vs PFSP-sampled frozen historical snapshots (`p_i ~ (1 - wr_i)^2`)
                          running full 3-layer `L1+L2+L3` on GPU (`no_grad`) to prevent cyclical forgetting.
     - `EXPLOITER` (20%): Dedicated Exploiter Agent (periodically forked from Main, trained against frozen
                          Main to uncover counter-builds/weaknesses, then pitted against Main to harden it).
     - `VS_BOT`    (15%): Multi-Archetype Expert-Baseline & EAI-inspired sparring partner.
  2. Staggered Multi-Era Horizon (`env_a` Fast 1936->1940 Cycle + `env_b` Deep 1936->1941+ Total-War Cycle)
     on full 3-faction 19,340-province `europe_1936_m3_3faction.bin` (Axis / Allies / Autonomous Comintern).
  3. Zero Economic/Building Shaping (`peace_reward == 0.0`, `gamma_peace = 1.0`, `gamma_war = 0.999`)
     with Decaying Imitation KL Anchor (`0.04 -> 0.0` by 35% progress -> 65% pure unconstrained emergence!).
  4. Layer 2 (`24x36` Theater Transformer) Spatial Schwerpunkt Warm-Start + Adaptive L1 Entropy Floor
     so BOTH `BRAIN(15%)` and `MICRO(100%)` climb stably across 1,000+ updates without entropy collapse!
  5. Wall-clock budget guard (`--max-minutes`) with periodic checkpointing & rich per-era JSONL telemetry.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import me_sim_py
from me_rl.mega_v4_model import (
    MegaV4TacticalGNNNet,
    TemporalMacroTransformerV4,
    TheaterTransformerV4,
)
from me_rl.obs_gpu import GpuObsBuilder
from me_rl.train_mega import (
    extract_ctx3,
    sample_dual_mode_budgets,
    unpack_dual_f32,
    unpack_dual_u8,
    unpack_single_f32,
)
from me_rl.train_mega_v4 import MacroHistoryRing, run_l1_v4_bc, warmstart_l3_v4
from me_rl.train_ppo import RunningReturnNorm, compute_gae


def _cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


@dataclass
class LeagueSnapshot:
    snap_id: int
    update: int
    tag: str
    l1: dict[str, torch.Tensor]
    l2: dict[str, torch.Tensor]
    l3: dict[str, torch.Tensor]
    games: int = 0
    ema_main_win: float = 0.50
    ema_main_score: float = 0.0


class AlphaStarLeaguePool:
    """PFSP Historical Snapshot Pool (AlphaStar `p_i ~ (1 - wr_i)^2 + 0.05`)."""

    def __init__(self, max_snapshots: int = 16) -> None:
        self.max_snapshots = max_snapshots
        self.snapshots: list[LeagueSnapshot] = []
        self._next_id = 1

    def add_snapshot(
        self,
        update: int,
        tag: str,
        l1: nn.Module,
        l2: nn.Module,
        l3: nn.Module,
    ) -> LeagueSnapshot:
        snap = LeagueSnapshot(
            snap_id=self._next_id,
            update=update,
            tag=tag,
            l1=_cpu_state_dict(l1),
            l2=_cpu_state_dict(l2),
            l3=_cpu_state_dict(l3),
        )
        self._next_id += 1
        self.snapshots.append(snap)
        # Keep pool bounded while preserving oldest anchor + toughest/newest snapshots
        if len(self.snapshots) > self.max_snapshots:
            # Drop the easiest middle snapshot (highest main win rate, skipping index 0 and last 3)
            candidates = list(range(1, len(self.snapshots) - 3))
            if candidates:
                drop_i = max(candidates, key=lambda idx: self.snapshots[idx].ema_main_win)
                self.snapshots.pop(drop_i)
        return snap

    def sample_pfsp(self) -> LeagueSnapshot | None:
        if not self.snapshots:
            return None
        weights = np.array(
            [((1.0 - s.ema_main_win) ** 2) + 0.06 for s in self.snapshots],
            dtype=np.float64,
        )
        probs = weights / weights.sum()
        idx = int(np.random.choice(len(self.snapshots), p=probs))
        return self.snapshots[idx]

    def record_outcome(self, snap: LeagueSnapshot, main_score: float) -> None:
        snap.games += 1
        win_prob = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, main_score / 15.0))))
        alpha = 0.20 if snap.games > 3 else (1.0 / snap.games)
        snap.ema_main_win = (1.0 - alpha) * snap.ema_main_win + alpha * win_prob
        snap.ema_main_score = (1.0 - alpha) * snap.ema_main_score + alpha * main_score


def calibrate_m4_event_head_biases(layer3: TemporalMacroTransformerV4) -> None:
    """Protect warm sticky lines (`sticky_op=1.6`) while keeping constructive M2/M3 sub-heads nimble!"""
    for br in (layer3.peace_branch, layer3.war_branch):
        br.sticky_op_head.gate.bias.data[0] = 1.60
        br.design_op_head.gate.bias.data[0] = 0.65
        br.tank_op_head.gate.bias.data[0] = 0.45
        br.plane_op_head.gate.bias.data[0] = 0.45
        br.mio_op_head.gate.bias.data[0] = 0.25
        br.occ_intel_head.gate.bias.data[0] = 0.55
        br.naval_op_head.gate.bias.data[0] = 0.40
        br.diplo_proj_head.gate.bias.data[0] = 0.40


def warmstart_l2_schwerpunkt(
    env: me_sim_py.MeVecEnv,
    obs_b: GpuObsBuilder,
    layer2: TheaterTransformerV4,
    device: torch.device,
    use_bf16: bool,
    steps: int = 80,
) -> None:
    """Fast 3-second Spatial Schwerpunkt warm-start so BRAIN(15%) Battleplan immediately targets real frontlines/VPs!"""
    t0 = time.perf_counter()
    env.reset_all(0, 0)
    B = env.num_envs
    arch0 = np.zeros(B, dtype=np.uint8)
    for _ in range(110):
        if np.all(env.get_war_clock()["war_active"] == 1):
            break
        env.apply_macro_archetype(0, arch0)
        env.apply_macro_archetype(1, arch0)
        env.step_peace_days(28)

    ag_list, mob_list, tgt_list = [], [], []
    for _ in range(6):
        ob = obs_b.build_v6(env.get_compact_state(), sides=(0, 1))
        mob = torch.from_numpy(env.get_macro_obs_both()).to(device)
        ag = ob["actor_grid"].float()  # [2B, 96, 128, 19]
        # Downsample spatial channels `[owned=0, is_enemy=1, vp=3, hub=4, on_front=15]` -> `24x36` target Schwerpunkt!
        ag_nchw = ag.permute(0, 3, 1, 2)
        ds = F.interpolate(ag_nchw, size=(24, 36), mode="area")
        owned = ds[:, 0]
        is_enemy = ds[:, 1]
        vp = ds[:, 3]
        hub = ds[:, 4]
        on_front = ds[:, 15]
        # Offensive Schwerpunkt: strong on enemy frontline tiles, VPs, and supply hubs (0.15..0.92)
        off_inf = (0.25 + 0.50 * is_enemy + 0.35 * (is_enemy * (vp + hub)) + 0.25 * on_front).clamp(0.12, 0.92)
        # Defensive Hold: high on own frontline & own VPs, low on enemy territory so `nb_off > nb_def` on attack!
        def_hold = (0.20 + 0.55 * owned * on_front + 0.25 * owned * vp).clamp(0.10, 0.88)
        # Armor spearhead: concentrates on enemy hubs & VPs
        off_arm = (0.20 + 0.55 * is_enemy * (0.5 + vp + hub) + 0.20 * on_front).clamp(0.10, 0.95)
        # Specialist assault: frontline + VPs
        off_spec = (0.22 + 0.45 * is_enemy + 0.30 * on_front).clamp(0.12, 0.90)
        tgt = torch.stack([off_inf, def_hold, off_arm, off_spec], dim=1)  # [2B, 4, 24, 36]
        ag_list.append(ob["actor_grid"])
        mob_list.append(mob)
        tgt_list.append(tgt)
        env.step_both(env.get_bot_actions(0), env.get_bot_actions(1))

    ag_all = torch.cat(ag_list, dim=0)
    mob_all = torch.cat(mob_list, dim=0)
    tgt_all = torch.cat(tgt_list, dim=0)
    N = ag_all.shape[0]
    opt = torch.optim.AdamW(layer2.actor_parameters(), lr=6e-4, weight_decay=0.0, fused=(device.type == "cuda"))
    layer2.train()
    last_loss = 0.0
    for _ in range(steps):
        idx = torch.randint(0, N, (min(32, N),), device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            dir_mu, _, _, _ = layer2._encode(ag_all[idx], mob_all[idx])
        loss = F.mse_loss(torch.sigmoid(dir_mu.float()), tgt_all[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(layer2.actor_parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
    print(f"[L2 v4 Theater Warm-Start] 24x36 4-Role Schwerpunkt init done in {time.perf_counter()-t0:.2f}s (mse={last_loss:.5f})", flush=True)


def _apply_l3_side(env_obj: me_sim_py.MeVecEnv, side: int, wm_np, fa_np, ta_np, da_np, ex_np, so_np, ds_np, m2_np, m3_np) -> None:
    env_obj.apply_full_macro_actions(
        side,
        np.ascontiguousarray(wm_np),
        np.ascontiguousarray(fa_np),
        np.ascontiguousarray(ta_np),
        np.ascontiguousarray(da_np),
    )
    env_obj.apply_m1_sticky_and_designer(
        side,
        np.ascontiguousarray(ex_np),
        np.ascontiguousarray(so_np),
        np.ascontiguousarray(ds_np),
    )
    env_obj.apply_m2_actions(
        side,
        np.ascontiguousarray(m2_np[:, 0]),
        np.ascontiguousarray(m2_np[:, 1]),
        np.ascontiguousarray(m2_np[:, 2]),
        np.ascontiguousarray(m2_np[:, 3]),
    )
    env_obj.apply_m3_actions(
        side,
        np.ascontiguousarray(m3_np[:, 0]),
        np.ascontiguousarray(m3_np[:, 1]),
    )


def _apply_l2_side(env_obj: me_sim_py.MeVecEnv, side: int, dp_np, ap_np, cp_np) -> None:
    b = dp_np.shape[0]
    env_obj.apply_theater_directives_v4(
        side,
        np.ascontiguousarray(dp_np[:, 0].reshape(b, 864)),
        np.ascontiguousarray(dp_np[:, 1].reshape(b, 864)),
        np.ascontiguousarray(dp_np[:, 2].reshape(b, 864)),
        np.ascontiguousarray(dp_np[:, 3].reshape(b, 864)),
        np.ascontiguousarray(ap_np),
        np.ascontiguousarray(cp_np),
    )


@torch.no_grad()
def eval_m4_comprehensive(
    eval_env: me_sim_py.MeVecEnv,
    obs_b: GpuObsBuilder,
    layer1: MegaV4TacticalGNNNet,
    layer2: TheaterTransformerV4,
    layer3: TemporalMacroTransformerV4,
    device: torch.device,
    use_bf16: bool,
    micro_budget: float,
    eval_war_days: int = 120,
) -> dict:
    """Fixed-seed deterministic M4 evaluation capturing full 1936->1939.9 CIV/MIL curve + M1+M2+M3 emergence!"""
    B = eval_env.num_envs
    layer1.eval(); layer2.eval(); layer3.eval()
    eval_env.reset_all(0, 0)
    eval_env.set_micro_budget(np.full(B, micro_budget, dtype=np.float32), np.ones(B, dtype=np.float32))
    bot_arch = np.array([i % 5 for i in range(B)], dtype=np.uint8)
    hist_ring = MacroHistoryRing(B, layer3.max_hist, layer3.macro_dim, device)

    yr_civ = {"36": [], "37": [], "38": [], "39": []}
    yr_mil = {"36": [], "37": [], "38": [], "39": []}
    for _ in range(120):
        wc = eval_env.get_war_clock()
        if np.all(wc["war_active"] == 1):
            break
        mob = torch.from_numpy(eval_env.get_macro_obs_both()[:B]).to(device)
        ms = eval_env.get_macro_masks_both()
        h_obs = hist_ring.push_and_get(mob)
        _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, _, _ = layer3.act(
            h_obs,
            torch.from_numpy(ms["focus_mask"][:B]).to(device),
            torch.from_numpy(ms["tech_mask"][:B]).to(device),
            torch.from_numpy(ms["decision_mask"][:B]).to(device),
            deterministic=True,
        )
        yr = 1936.0 + float(mob[:, 86].mean().item()) * 8.0
        c_pct = float(wm[:, 0].mean().item()) * 100.0
        m_pct = float(wm[:, 1].mean().item()) * 100.0
        if yr < 1937.0:
            yr_civ["36"].append(c_pct); yr_mil["36"].append(m_pct)
        elif yr < 1938.0:
            yr_civ["37"].append(c_pct); yr_mil["37"].append(m_pct)
        elif yr < 1939.0:
            yr_civ["38"].append(c_pct); yr_mil["38"].append(m_pct)
        else:
            yr_civ["39"].append(c_pct); yr_mil["39"].append(m_pct)

        _apply_l3_side(
            eval_env, 0,
            wm.cpu().numpy(), fa.cpu().numpy(), ta.cpu().numpy(), da.cpu().numpy(),
            exa.cpu().numpy(), soa.cpu().numpy(), dsa.cpu().numpy(),
            m2a.cpu().numpy(), m3a.cpu().numpy(),
        )
        eval_env.apply_macro_archetype(1, bot_arch)
        eval_env.step_peace_days(14)

    n_steps = max(1, (eval_war_days * 24) // 4)
    tot_rew = np.zeros(B, dtype=np.float64)
    dir_map = torch.full((B, 4, 24, 36), 0.5, dtype=torch.float32, device=device)
    wins = fin = 0
    enc0_l, enc1_l = [], []
    for st in range(n_steps):
        if st % 72 == 0:
            mob = torch.from_numpy(eval_env.get_macro_obs_both()[:B]).to(device)
            ms = eval_env.get_macro_masks_both()
            h_obs = hist_ring.push_and_get(mob)
            _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, _, _ = layer3.act(
                h_obs,
                torch.from_numpy(ms["focus_mask"][:B]).to(device),
                torch.from_numpy(ms["tech_mask"][:B]).to(device),
                torch.from_numpy(ms["decision_mask"][:B]).to(device),
                deterministic=True,
            )
            _apply_l3_side(
                eval_env, 0,
                wm.cpu().numpy(), fa.cpu().numpy(), ta.cpu().numpy(), da.cpu().numpy(),
                exa.cpu().numpy(), soa.cpu().numpy(), dsa.cpu().numpy(),
                m2a.cpu().numpy(), m3a.cpu().numpy(),
            )
        ob = obs_b.build_v6(eval_env.get_compact_state(), sides=(0,))
        mob = torch.from_numpy(eval_env.get_macro_obs_both()[:B]).to(device)
        if st % 6 == 0:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, _, dir_map, ap, cp_a, _, _ = layer2.act(ob["actor_grid"], None, mob, ob["side_id"], deterministic=True)
            _apply_l2_side(eval_env, 0, dir_map.float().cpu().numpy(), ap.float().cpu().numpy(), cp_a.cpu().numpy())
        ctx3 = extract_ctx3(mob)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            acts, sr_f, urg, _, _, _ = layer1.act_fast(
                ob["actor_grid"], ob["u_raw"], ob["nb_raw"], ob["u_cell"], ob["nb_cell"],
                ob["unit_feats"], ob["unit_provs"], ob["unit_target_slot"], ob["unit_alive"],
                ob["action_mask"], ob["side_id"], dir_map, ctx3, deterministic=True,
            )
        res = eval_env.step_dual_mode_vs_bot(
            0,
            np.ascontiguousarray(obs_b.unpack_actions(acts, 0).cpu().numpy()),
            np.ascontiguousarray(obs_b.unpack_actions(sr_f, 0).cpu().numpy()),
            np.ascontiguousarray(unpack_single_f32(obs_b, urg, 0).cpu().numpy()),
            bot_arch,
        )
        tot_rew += res["reward_ger"]
        dm = res["done"] == 1
        if np.any(dm):
            fin += int(np.sum(dm))
            wins += int(np.sum(res["winner"][dm] == 0))
            enc0_l.extend(res["ep_ger_enc_kills"][dm].tolist())
            enc1_l.extend(res["ep_pol_enc_kills"][dm].tolist())

    tel = eval_env.get_grand_telemetry()
    m1 = eval_env.get_m1_telemetry()
    m2 = eval_env.get_m2_telemetry()
    m3 = eval_env.get_m3_telemetry()
    def _avg(xs):
        return round(float(np.mean(xs)), 1) if xs else 0.0
    return {
        "score": round(float(np.mean(tot_rew)), 2),
        "p36_civ": _avg(yr_civ["36"]),
        "p37_civ": _avg(yr_civ["37"]),
        "p38_civ": _avg(yr_civ["38"]),
        "p39_civ": _avg(yr_civ["39"]),
        "p38_mil": _avg(yr_mil["38"]),
        "p39_mil": _avg(yr_mil["39"]),
        "civ": round(float(np.mean(tel["ger_civ"])), 1),
        "mil": round(float(np.mean(tel["ger_mil"])), 1),
        "sticky_eff": round(float(np.mean(m1["ger_sticky_eff"])) * 100.0, 1),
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
        "enc0": round(float(np.mean(enc0_l)), 1) if enc0_l else 0.0,
        "enc1": round(float(np.mean(enc1_l)), 1) if enc1_l else 0.0,
        "wr": round(wins / fin * 100.0, 1) if fin > 0 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Magna Europa MEGA v4 — M4 AlphaStar Population League Trainer")
    parser.add_argument("--scenario", type=str, default="data/europe_1936_m3_3faction.bin")
    parser.add_argument("--run-name", type=str, default="europe_10y_m4_league")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--rollout-steps", type=int, default=20)
    parser.add_argument("--op-interval", type=int, default=6)
    parser.add_argument("--macro-interval", type=int, default=3)
    parser.add_argument("--peace-tick-days", type=int, default=14)
    parser.add_argument("--updates", type=int, default=1600)
    parser.add_argument("--max-minutes", type=float, default=112.0, help="Hard wall-clock budget in minutes (0 = unlimited)")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--micro-batch", type=int, default=32)
    parser.add_argument("--grid-h", type=int, default=96)
    parser.add_argument("--grid-w", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--brain-frac", type=float, default=0.50)
    parser.add_argument("--bc-rounds", type=int, default=6)
    parser.add_argument("--bc-steps", type=int, default=8)
    parser.add_argument("--l2-warm-steps", type=int, default=80)
    parser.add_argument("--l2-actor-start", type=int, default=6)
    parser.add_argument("--l3-actor-start", type=int, default=10)
    parser.add_argument("--snapshot-every", type=int, default=60)
    parser.add_argument("--exploiter-reset-every", type=int, default=240)
    parser.add_argument("--kl-prior-coef", type=float, default=0.04)
    parser.add_argument("--kl-zero-frac", type=float, default=0.35, help="Fraction of run after which KL prior == 0.0")
    parser.add_argument("--gamma-war", type=float, default=0.999)
    parser.add_argument("--l3-flush-war-steps", type=int, default=6)
    parser.add_argument("--fast-cycle-updates", type=int, default=28, help="env_a fast 1936->1940 cycle cap")
    parser.add_argument("--deep-cycle-updates", type=int, default=96, help="env_b deep 1936->1941+ cycle cap")
    parser.add_argument("--eval-every", type=int, default=60)
    parser.add_argument("--eval-war-days", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--log-jsonl", type=str, default="data/train_europe_10y_m4_league.jsonl")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    B_half = max(4, args.num_envs // 2)
    B_tot = 2 * B_half

    env_a = me_sim_py.MeVecEnv(args.scenario, num_envs=B_half, step_hours=4, seed=args.seed, domain_randomize=True)
    env_b = me_sim_py.MeVecEnv(args.scenario, num_envs=B_half, step_hours=4, seed=args.seed + 77777, domain_randomize=True)
    eval_env = me_sim_py.MeVecEnv(args.scenario, num_envs=6, step_hours=4, seed=args.seed + 999999, domain_randomize=False)

    graph = env_a.get_graph_tensors()
    nb_table = torch.from_numpy(graph["neighbor_table"])
    nb_attr = torch.from_numpy(graph["neighbor_attr"])
    prov_xy = torch.from_numpy(graph["prov_xy"])
    init_c = env_a.get_compact_state()
    uc = init_c["unit_meta"][0, :, 0].copy()

    H, W = args.grid_h, args.grid_w
    obs_b = GpuObsBuilder(graph, max_days=env_a.max_days, max_degree=env_a.max_degree, grid_h=H, grid_w=W, unit_countries=uc, device=device)

    Fp, Fu, R = env_a.prov_feat_dim, env_a.unit_feat_dim, env_a.num_regions
    D, A = env_a.max_degree, env_a.max_degree + 1
    U_s = obs_b.u_side if obs_b.compact_units else env_a.num_units
    Fm, Nf, Nt, Nd = env_a.macro_feat_dim, env_a.num_focuses, env_a.num_techs, env_a.num_decisions

    def _build_triplet():
        l3 = TemporalMacroTransformerV4(Fm, 320, 3, 8, 16, Nf, Nt, Nd).to(device)
        l2 = TheaterTransformerV4(Fp, R, Fm, 256, 3, 8).to(device)
        l1 = MegaV4TacticalGNNNet(Fp, Fu, nb_table, nb_attr, prov_xy, args.hidden_dim, H, W).to(device)
        return l1, l2, l3

    # Main Agent + Frozen Opponent Slot (for PFSP Historical & Exploiter sparring) + Live Exploiter Agent
    layer1, layer2, layer3 = _build_triplet()
    opp_l1, opp_l2, opp_l3 = _build_triplet()
    exp_l1, exp_l2, exp_l3 = _build_triplet()
    for m in (opp_l1, opp_l2, opp_l3):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    calibrate_m4_event_head_biases(layer3)
    p1 = sum(p.numel() for p in layer1.parameters())
    p2 = sum(p.numel() for p in layer2.parameters())
    p3 = sum(p.numel() for p in layer3.parameters())
    print(
        f"=== Magna Europa M4 AlphaStar Population League [{args.run_name}] ===\n"
        f"Device : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | bf16={use_bf16}\n"
        f"Theater: {env_a.num_provs:,} provs (96x128 + 2-Hop GNN) | {env_a.num_units} unit slots -> {U_s}/side | {R} air | max_days={env_a.max_days}\n"
        f"MEGA v4: L3={p3:,} | L2={p2:,} | L1={p1:,} (TOTAL={p1+p2+p3:,} params | Fm={Fm})\n"
        f"League : 35% DUAL_SP | 30% PFSP_HIST | 20% EXPLOITER | 15% VS_BOT | Budget={args.max_minutes:.0f}m\n"
        f"Horizon: env_a fast={args.fast_cycle_updates}u (~1940.1) | env_b deep={args.deep_cycle_updates}u (~1941+) | ZERO Economic Shaping!",
        flush=True,
    )

    # Warm-start L3 (Temporal Macro) + L2 (24x36 Schwerpunkt) + L1 (96x128 + 2-Hop GNN)
    ret_norm1 = RunningReturnNorm()
    ret_norm2 = RunningReturnNorm()
    ret_norm3 = RunningReturnNorm()
    exp_ret_norm1 = RunningReturnNorm()

    prior_l3_sd = warmstart_l3_v4(env_a, layer3, device, steps=180)
    layer3_prior = TemporalMacroTransformerV4(Fm, 320, 3, 8, 16, Nf, Nt, Nd).to(device).eval()
    layer3_prior.load_state_dict(prior_l3_sd)
    for p in layer3_prior.parameters():
        p.requires_grad_(False)

    if args.l2_warm_steps > 0:
        warmstart_l2_schwerpunkt(env_a, obs_b, layer2, device, use_bf16, steps=args.l2_warm_steps)

    bc_acc = run_l1_v4_bc(env_a, obs_b, layer1, ret_norm1, device, use_bf16, args.bc_rounds, args.bc_steps, args.minibatch_size, 0.995)

    # Initialize Exploiter & League Pool with warm-started baseline snapshot #0
    exp_l1.load_state_dict(layer1.state_dict())
    exp_l2.load_state_dict(layer2.state_dict())
    exp_l3.load_state_dict(layer3.state_dict())
    league = AlphaStarLeaguePool(max_snapshots=16)
    league.add_snapshot(0, "seed_bc", layer1, layer2, layer3)

    # Optimizers (zero weight decay on Peace/War L3 branches for zero forgetting!)
    l1_a_opt = torch.optim.AdamW(layer1.actor_parameters(), lr=1.0e-4, eps=1e-5, fused=(device.type == "cuda"))
    l1_c_opt = torch.optim.AdamW(layer1.critic_parameters(), lr=4.5e-4, eps=1e-5, fused=(device.type == "cuda"))
    l2_a_opt = torch.optim.AdamW(layer2.actor_parameters(), lr=7.0e-5, eps=1e-5, fused=(device.type == "cuda"))
    l2_c_opt = torch.optim.AdamW(layer2.critic_parameters(), lr=4.0e-4, eps=1e-5, fused=(device.type == "cuda"))
    l3_p_opt = torch.optim.AdamW(layer3.peace_actor_parameters(), lr=3.5e-5, weight_decay=0.0, eps=1e-5, fused=(device.type == "cuda"))
    l3_w_opt = torch.optim.AdamW(layer3.war_actor_parameters(), lr=3.5e-5, weight_decay=0.0, eps=1e-5, fused=(device.type == "cuda"))
    l3_c_opt = torch.optim.AdamW(layer3.critic_parameters(), lr=4.5e-4, eps=1e-5, fused=(device.type == "cuda"))

    # Exploiter optimizer (trains Exploiter against frozen Main to invent counter-tactics!)
    exp_l1_a_opt = torch.optim.AdamW(exp_l1.actor_parameters(), lr=1.2e-4, eps=1e-5, fused=(device.type == "cuda"))
    exp_l1_c_opt = torch.optim.AdamW(exp_l1.critic_parameters(), lr=4.5e-4, eps=1e-5, fused=(device.type == "cuda"))

    ckpt_dir = Path("checkpoints")
    snap_dir = ckpt_dir / "league_snapshots"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)
    log_fp = open(args.log_jsonl, "w", encoding="utf-8") if args.log_jsonl else None

    for env in (env_a, env_b):
        env.reset_all(0, 0)
        bg, bp = sample_dual_mode_budgets(B_half, args.brain_frac)
        env.set_micro_budget(bg, bp)

    T = args.rollout_steps
    T_op = max(1, (T + args.op_interval - 1) // args.op_interval)
    hist_a = MacroHistoryRing(2 * B_half, layer3.max_hist, Fm, device)
    hist_b = MacroHistoryRing(2 * B_half, layer3.max_hist, Fm, device)
    dir_a = torch.full((2 * B_half, 4, 24, 36), 0.5, dtype=torch.float32, device=device)
    dir_b = torch.full((2 * B_half, 4, 24, 36), 0.5, dtype=torch.float32, device=device)

    # Pre-allocated L1 & L2 rollout buffers
    b1_ag = torch.empty((T, 2 * B_tot, H, W, Fp + 1), dtype=torch.bfloat16, device=device)
    b1_cg = torch.empty((T, 2 * B_tot, H, W, Fp + 1), dtype=torch.bfloat16, device=device)
    b1_ur = torch.empty((T, 2 * B_tot, U_s, Fp), dtype=torch.bfloat16, device=device)
    b1_nr = torch.empty((T, 2 * B_tot, U_s, D, Fp), dtype=torch.bfloat16, device=device)
    b1_uc = torch.empty((T, 2 * B_tot, U_s), dtype=torch.int16, device=device)
    b1_nc = torch.empty((T, 2 * B_tot, U_s, D), dtype=torch.int16, device=device)
    b1_uf = torch.empty((T, 2 * B_tot, U_s, Fu), dtype=torch.bfloat16, device=device)
    b1_up = torch.empty((T, 2 * B_tot, U_s), dtype=torch.int32, device=device)
    b1_ut = torch.empty((T, 2 * B_tot, U_s), dtype=torch.uint8, device=device)
    b1_ua = torch.empty((T, 2 * B_tot, U_s), dtype=torch.uint8, device=device)
    b1_am = torch.empty((T, 2 * B_tot, U_s, A), dtype=torch.uint8, device=device)
    b1_si = torch.empty((T, 2 * B_tot), dtype=torch.float32, device=device)
    b1_dir = torch.empty((T, 2 * B_tot, 4, 24, 36), dtype=torch.bfloat16, device=device)
    b1_ctx = torch.empty((T, 2 * B_tot, 3), dtype=torch.float32, device=device)
    b1_act = torch.empty((T, 2 * B_tot, U_s), dtype=torch.uint8, device=device)
    b1_sr = torch.empty((T, 2 * B_tot, U_s), dtype=torch.uint8, device=device)
    b1_exm = torch.empty((T, 2 * B_tot, U_s), dtype=torch.uint8, device=device)
    b1_lp = torch.empty((T, 2 * B_tot), dtype=torch.float32, device=device)
    b1_val = torch.empty((T, 2 * B_tot), dtype=torch.float32, device=device)
    b1_rew = torch.empty((T, 2 * B_tot), dtype=torch.float32, device=device)
    b1_done = torch.empty((T, 2 * B_tot), dtype=torch.float32, device=device)

    b2_ag = torch.empty((T_op, 2 * B_tot, H, W, Fp + 1), dtype=torch.bfloat16, device=device)
    b2_cg = torch.empty((T_op, 2 * B_tot, H, W, Fp + 1), dtype=torch.bfloat16, device=device)
    b2_mob = torch.empty((T_op, 2 * B_tot, Fm), dtype=torch.float32, device=device)
    b2_si = torch.empty((T_op, 2 * B_tot), dtype=torch.float32, device=device)
    b2_rdir = torch.empty((T_op, 2 * B_tot, 4, 24, 36), dtype=torch.float32, device=device)
    b2_rair = torch.empty((T_op, 2 * B_tot, R), dtype=torch.float32, device=device)
    b2_cp = torch.empty((T_op, 2 * B_tot, 6), dtype=torch.uint8, device=device)
    b2_lp = torch.empty((T_op, 2 * B_tot), dtype=torch.float32, device=device)
    b2_val = torch.empty((T_op, 2 * B_tot), dtype=torch.float32, device=device)
    b2_rew = torch.empty((T_op, 2 * B_tot), dtype=torch.float32, device=device)
    b2_done = torch.empty((T_op, 2 * B_tot), dtype=torch.float32, device=device)

    # Layer 3 Zero-Economic-Shaping Trajectory Buffer (canonical `[2, B_tot]`)
    l3_hobs, l3_rc, l3_fa, l3_ta, l3_da, l3_exa, l3_soa, l3_dsa, l3_m2a, l3_m3a = [], [], [], [], [], [], [], [], [], []
    l3_fm, l3_tm, l3_dm, l3_lp, l3_val, l3_rew, l3_done, l3_actm, l3_iswar = [], [], [], [], [], [], [], [], []
    l3_war_ticks = 0
    war_u_a = 0
    war_u_b = 0
    gens_a = 0
    gens_b = 0
    last_kl3 = 0.0
    l3_flushes = 0
    league_counts = {"DUAL_SP": 0, "PFSP_HIST": 0, "EXP_HARD": 0, "EXP_TRN": 0, "VS_BOT": 0}

    best_score = -1e9
    total_agent_steps = 0
    total_sim_hours = 0
    t_global = time.perf_counter()
    max_secs = args.max_minutes * 60.0 if args.max_minutes > 0 else 1e18
    executor = ThreadPoolExecutor(max_workers=2)
    last_update_done = 0

    def _save_ckpt(path: Path, upd: int, comb_val: float) -> None:
        torch.save(
            {
                "arch": "mega_v4",
                "run_name": args.run_name,
                "update": upd,
                "combined_score": round(comb_val, 2),
                "hidden_dim": args.hidden_dim,
                "grid_h": H,
                "grid_w": W,
                "prov_feat_dim": Fp,
                "unit_feat_dim": Fu,
                "macro_feat_dim": Fm,
                "num_focuses": Nf,
                "num_techs": Nt,
                "num_decisions": Nd,
                "num_regions": R,
                "bc_acc": round(bc_acc, 2),
                "layer1": layer1.state_dict(),
                "layer2": layer2.state_dict(),
                "layer3": layer3.state_dict(),
            },
            path,
        )

    try:
        for update in range(1, args.updates + 1):
            elapsed_s = time.perf_counter() - t_global
            if elapsed_s >= max_secs:
                print(f"[M4 League] Reached wall-clock budget ({elapsed_s/60.0:.1f}m >= {args.max_minutes:.0f}m) at update {update-1}.", flush=True)
                break
            last_update_done = update
            t_u0 = time.perf_counter()
            layer1.eval(); layer2.eval(); layer3.eval()
            exp_l1.eval(); exp_l2.eval(); exp_l3.eval()

            # Compute normalized training progress for KL prior decay (-> 0.0 by 35% of budget!) & gentle L1 LR schedule
            prog_t = min(1.0, elapsed_s / max_secs) if args.max_minutes > 0 else (update / max(args.updates, 1))
            prog_u = update / max(args.updates, 1)
            prog = max(prog_t, prog_u)
            kl_prior_cur = args.kl_prior_coef * max(0.0, 1.0 - prog / max(args.kl_zero_frac, 0.05))
            l1_lr_cur = 1.0e-4 * (0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in l1_a_opt.param_groups:
                pg["lr"] = l1_lr_cur

            # Stratified 20-Slot AlphaStar Population League Schedule (exact 35% DUAL_SP / 30% PFSP / 20% EXPLOITER / 15% BOT)
            LEAGUE_CYCLE = (
                "DUAL_SP", "PFSP_HIST", "DUAL_SP", "VS_BOT", "PFSP_HIST",
                "EXP_TRN", "DUAL_SP", "EXP_HARD", "PFSP_HIST", "DUAL_SP",
                "VS_BOT", "PFSP_HIST", "DUAL_SP", "EXP_TRN", "PFSP_HIST",
                "EXP_HARD", "DUAL_SP", "VS_BOT", "PFSP_HIST", "DUAL_SP",
            )
            rl_side = 0 if (update % 2 == 1) else 1
            active_snap: LeagueSnapshot | None = None
            if update <= 3:
                mode = "VS_BOT"
            else:
                mode = LEAGUE_CYCLE[(update - 4) % len(LEAGUE_CYCLE)]
                if mode == "PFSP_HIST":
                    active_snap = league.sample_pfsp()
                    if active_snap is not None:
                        opp_l1.load_state_dict(active_snap.l1)
                        opp_l2.load_state_dict(active_snap.l2)
                        opp_l3.load_state_dict(active_snap.l3)
                    else:
                        mode = "DUAL_SP"
                elif mode == "EXP_HARD":
                    opp_l1.load_state_dict(exp_l1.state_dict())
                    opp_l2.load_state_dict(exp_l2.state_dict())
                    opp_l3.load_state_dict(exp_l3.state_dict())
                elif mode == "EXP_TRN":
                    opp_l1.load_state_dict(layer1.state_dict())
                    opp_l2.load_state_dict(layer2.state_dict())
                    opp_l3.load_state_dict(layer3.state_dict())
            league_counts[mode] += 1

            # Active learner nets (Main everywhere except EXP_TRN where Exploiter learns!)
            trn_l1 = exp_l1 if mode == "EXP_TRN" else layer1
            trn_l2 = exp_l2 if mode == "EXP_TRN" else layer2
            trn_l3 = exp_l3 if mode == "EXP_TRN" else layer3
            use_nn_opp = mode in ("PFSP_HIST", "EXP_HARD", "EXP_TRN")

            bot_arch_a = np.random.randint(0, 5, size=B_half, dtype=np.uint8)
            bot_arch_b = np.random.randint(0, 5, size=B_half, dtype=np.uint8)

            # 1. Fast-forward Peace Buildup envs (1936 -> 1939.9) with STRICT 0.0 economic shaping!
            for _ in range(110):
                wc_a = env_a.get_war_clock()["war_active"]
                wc_b = env_b.get_war_clock()["war_active"]
                if np.all(wc_a == 1) and np.all(wc_b == 1):
                    break
                ma = torch.from_numpy(env_a.get_macro_obs_both()).to(device)
                mb = torch.from_numpy(env_b.get_macro_obs_both()).to(device)
                ha = hist_a.push_and_get(ma); hb = hist_b.push_and_get(mb)
                msa = env_a.get_macro_masks_both(); msb = env_b.get_macro_masks_both()
                h_all = torch.cat([ha[:B_half], hb[:B_half], ha[B_half:], hb[B_half:]], dim=0)
                fm_all = torch.from_numpy(np.concatenate([msa["focus_mask"][:B_half], msb["focus_mask"][:B_half], msa["focus_mask"][B_half:], msb["focus_mask"][B_half:]], axis=0)).to(device)
                tm_all = torch.from_numpy(np.concatenate([msa["tech_mask"][:B_half], msb["tech_mask"][:B_half], msa["tech_mask"][B_half:], msb["tech_mask"][B_half:]], axis=0)).to(device)
                dm_all = torch.from_numpy(np.concatenate([msa["decision_mask"][:B_half], msb["decision_mask"][:B_half], msa["decision_mask"][B_half:], msb["decision_mask"][B_half:]], axis=0)).to(device)

                with torch.no_grad():
                    rc, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, lp3, v3 = layer3.act(h_all, fm_all, tm_all, dm_all)
                w_np = wm.cpu().numpy(); fa_np = fa.cpu().numpy(); ta_np = ta.cpu().numpy(); da_np = da.cpu().numpy()
                ex_np = exa.cpu().numpy(); so_np = soa.cpu().numpy(); ds_np = dsa.cpu().numpy(); m2_np = m2a.cpu().numpy(); m3_np = m3a.cpu().numpy()

                if use_nn_opp:
                    opp_s = 1 - rl_side
                    opp_sl = slice(opp_s * B_tot, (opp_s + 1) * B_tot)
                    with torch.no_grad():
                        _, owm, ofa, ota, oda, oex, oso, ods, om2, om3, _, _ = opp_l3.act(
                            h_all[opp_sl], fm_all[opp_sl], tm_all[opp_sl], dm_all[opp_sl]
                        )
                    w_np[opp_sl] = owm.cpu().numpy(); fa_np[opp_sl] = ofa.cpu().numpy(); ta_np[opp_sl] = ota.cpu().numpy()
                    da_np[opp_sl] = oda.cpu().numpy(); ex_np[opp_sl] = oex.cpu().numpy(); so_np[opp_sl] = oso.cpu().numpy()
                    ds_np[opp_sl] = ods.cpu().numpy(); m2_np[opp_sl] = om2.cpu().numpy(); m3_np[opp_sl] = om3.cpu().numpy()

                for e_obj, sl in [(env_a, slice(0, B_half)), (env_b, slice(B_half, B_tot))]:
                    _apply_l3_side(e_obj, 0, w_np[sl], fa_np[sl], ta_np[sl], da_np[sl], ex_np[sl], so_np[sl], ds_np[sl], m2_np[sl], m3_np[sl])
                    sl1 = slice(B_tot + sl.start, B_tot + sl.stop)
                    _apply_l3_side(e_obj, 1, w_np[sl1], fa_np[sl1], ta_np[sl1], da_np[sl1], ex_np[sl1], so_np[sl1], ds_np[sl1], m2_np[sl1], m3_np[sl1])

                fa_p = executor.submit(env_a.step_peace_days, args.peace_tick_days)
                fb_p = executor.submit(env_b.step_peace_days, args.peace_tick_days)
                ra_p, rb_p = fa_p.result(), fb_p.result()
                total_sim_hours += int((np.sum(wc_a == 0) + np.sum(wc_b == 0))) * args.peace_tick_days * 24

                p_mask = torch.from_numpy(np.concatenate([wc_a == 0, wc_b == 0]).astype(np.float32)).to(device)
                act_m = torch.stack([p_mask, p_mask], dim=0)
                if mode != "DUAL_SP":
                    act_m[1 - rl_side].zero_()
                r0 = torch.from_numpy(np.concatenate([ra_p["reward_ger"], rb_p["reward_ger"]])).to(device)
                r1 = torch.from_numpy(np.concatenate([ra_p["reward_pol"], rb_p["reward_pol"]])).to(device)

                if mode != "EXP_TRN":
                    l3_hobs.append(h_all.view(2, B_tot, layer3.max_hist, Fm))
                    l3_rc.append(rc.view(2, B_tot, 17)); l3_fa.append(fa.view(2, B_tot)); l3_ta.append(ta.view(2, B_tot)); l3_da.append(da.view(2, B_tot))
                    l3_exa.append(exa.view(2, B_tot)); l3_soa.append(soa.view(2, B_tot)); l3_dsa.append(dsa.view(2, B_tot))
                    l3_m2a.append(m2a.view(2, B_tot, 4)); l3_m3a.append(m3a.view(2, B_tot, 2))
                    l3_fm.append(fm_all.view(2, B_tot, Nf)); l3_tm.append(tm_all.view(2, B_tot, Nt)); l3_dm.append(dm_all.view(2, B_tot, Nd))
                    l3_lp.append(lp3.view(2, B_tot)); l3_val.append(v3.view(2, B_tot))
                    l3_rew.append(torch.stack([r0, r1], dim=0))
                    l3_done.append(torch.zeros((2, B_tot), dtype=torch.float32, device=device))
                    l3_actm.append(act_m)
                    l3_iswar.append(torch.zeros((2, B_tot), dtype=torch.bool, device=device))

            # 2. Wartime L3 Macro Decision every `macro_interval` updates
            if (update == 1 or update % args.macro_interval == 0) and mode != "EXP_TRN":
                ma = torch.from_numpy(env_a.get_macro_obs_both()).to(device)
                mb = torch.from_numpy(env_b.get_macro_obs_both()).to(device)
                ha = hist_a.push_and_get(ma); hb = hist_b.push_and_get(mb)
                msa = env_a.get_macro_masks_both(); msb = env_b.get_macro_masks_both()
                h_all = torch.cat([ha[:B_half], hb[:B_half], ha[B_half:], hb[B_half:]], dim=0)
                fm_all = torch.from_numpy(np.concatenate([msa["focus_mask"][:B_half], msb["focus_mask"][:B_half], msa["focus_mask"][B_half:], msb["focus_mask"][B_half:]], axis=0)).to(device)
                tm_all = torch.from_numpy(np.concatenate([msa["tech_mask"][:B_half], msb["tech_mask"][:B_half], msa["tech_mask"][B_half:], msb["tech_mask"][B_half:]], axis=0)).to(device)
                dm_all = torch.from_numpy(np.concatenate([msa["decision_mask"][:B_half], msb["decision_mask"][:B_half], msa["decision_mask"][B_half:], msb["decision_mask"][B_half:]], axis=0)).to(device)
                with torch.no_grad():
                    rc, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, lp3, v3 = layer3.act(h_all, fm_all, tm_all, dm_all)
                w_np = wm.cpu().numpy(); fa_np = fa.cpu().numpy(); ta_np = ta.cpu().numpy(); da_np = da.cpu().numpy()
                ex_np = exa.cpu().numpy(); so_np = soa.cpu().numpy(); ds_np = dsa.cpu().numpy(); m2_np = m2a.cpu().numpy(); m3_np = m3a.cpu().numpy()
                if use_nn_opp:
                    opp_s = 1 - rl_side
                    opp_sl = slice(opp_s * B_tot, (opp_s + 1) * B_tot)
                    with torch.no_grad():
                        _, owm, ofa, ota, oda, oex, oso, ods, om2, om3, _, _ = opp_l3.act(
                            h_all[opp_sl], fm_all[opp_sl], tm_all[opp_sl], dm_all[opp_sl]
                        )
                    w_np[opp_sl] = owm.cpu().numpy(); fa_np[opp_sl] = ofa.cpu().numpy(); ta_np[opp_sl] = ota.cpu().numpy()
                    da_np[opp_sl] = oda.cpu().numpy(); ex_np[opp_sl] = oex.cpu().numpy(); so_np[opp_sl] = oso.cpu().numpy()
                    ds_np[opp_sl] = ods.cpu().numpy(); m2_np[opp_sl] = om2.cpu().numpy(); m3_np[opp_sl] = om3.cpu().numpy()
                for e_obj, sl in [(env_a, slice(0, B_half)), (env_b, slice(B_half, B_tot))]:
                    _apply_l3_side(e_obj, 0, w_np[sl], fa_np[sl], ta_np[sl], da_np[sl], ex_np[sl], so_np[sl], ds_np[sl], m2_np[sl], m3_np[sl])
                    sl1 = slice(B_tot + sl.start, B_tot + sl.stop)
                    _apply_l3_side(e_obj, 1, w_np[sl1], fa_np[sl1], ta_np[sl1], da_np[sl1], ex_np[sl1], so_np[sl1], ds_np[sl1], m2_np[sl1], m3_np[sl1])
                act_m_w = torch.ones((2, B_tot), dtype=torch.float32, device=device)
                if mode != "DUAL_SP":
                    act_m_w[1 - rl_side].zero_()
                l3_hobs.append(h_all.view(2, B_tot, layer3.max_hist, Fm))
                l3_rc.append(rc.view(2, B_tot, 17)); l3_fa.append(fa.view(2, B_tot)); l3_ta.append(ta.view(2, B_tot)); l3_da.append(da.view(2, B_tot))
                l3_exa.append(exa.view(2, B_tot)); l3_soa.append(soa.view(2, B_tot)); l3_dsa.append(dsa.view(2, B_tot))
                l3_m2a.append(m2a.view(2, B_tot, 4)); l3_m3a.append(m3a.view(2, B_tot, 2))
                l3_fm.append(fm_all.view(2, B_tot, Nf)); l3_tm.append(tm_all.view(2, B_tot, Nt)); l3_dm.append(dm_all.view(2, B_tot, Nd))
                l3_lp.append(lp3.view(2, B_tot)); l3_val.append(v3.view(2, B_tot))
                l3_rew.append(torch.zeros((2, B_tot), dtype=torch.float32, device=device))
                l3_done.append(torch.zeros((2, B_tot), dtype=torch.float32, device=device))
                l3_actm.append(act_m_w)
                l3_iswar.append(torch.ones((2, B_tot), dtype=torch.bool, device=device))
                l3_war_ticks += 1

            # 3. Pipelined L2 + L1 Wartime Rollout (`T` 4-hour steps across `B_tot` worlds)
            op_idx = 0
            active_batch = 2 * B_tot if mode == "DUAL_SP" else B_tot
            b2_rew.zero_(); b2_done.zero_()
            pfsp_score_acc = 0.0

            for t in range(T):
                sides_t = (0, 1) if (mode == "DUAL_SP" or use_nn_opp) else (rl_side,)
                ob_a = obs_b.build_v6(env_a.get_compact_state(), sides=sides_t)
                ob_b = obs_b.build_v6(env_b.get_compact_state(), sides=sides_t)
                ma = torch.from_numpy(env_a.get_macro_obs_both()).to(device)
                mb = torch.from_numpy(env_b.get_macro_obs_both()).to(device)

                def _cat_side(side_i: int):
                    sl_o = slice(0, B_half) if (len(sides_t) == 1 or side_i == 0) else slice(B_half, 2 * B_half)
                    sl_m = slice(0, B_half) if side_i == 0 else slice(B_half, 2 * B_half)
                    return (
                        torch.cat([ob_a["actor_grid"][sl_o], ob_b["actor_grid"][sl_o]], dim=0),
                        torch.cat([ob_a["critic_grid"][sl_o], ob_b["critic_grid"][sl_o]], dim=0),
                        torch.cat([ob_a["u_raw"][sl_o], ob_b["u_raw"][sl_o]], dim=0),
                        torch.cat([ob_a["nb_raw"][sl_o], ob_b["nb_raw"][sl_o]], dim=0),
                        torch.cat([ob_a["u_cell"][sl_o], ob_b["u_cell"][sl_o]], dim=0),
                        torch.cat([ob_a["nb_cell"][sl_o], ob_b["nb_cell"][sl_o]], dim=0),
                        torch.cat([ob_a["unit_feats"][sl_o], ob_b["unit_feats"][sl_o]], dim=0),
                        torch.cat([ob_a["unit_provs"][sl_o], ob_b["unit_provs"][sl_o]], dim=0),
                        torch.cat([ob_a["unit_target_slot"][sl_o], ob_b["unit_target_slot"][sl_o]], dim=0),
                        torch.cat([ob_a["unit_alive"][sl_o], ob_b["unit_alive"][sl_o]], dim=0),
                        torch.cat([ob_a["action_mask"][sl_o], ob_b["action_mask"][sl_o]], dim=0),
                        torch.cat([ob_a["side_id"][sl_o], ob_b["side_id"][sl_o]], dim=0),
                        torch.cat([ma[sl_m], mb[sl_m]], dim=0),
                    )

                if mode == "DUAL_SP":
                    s0_t = _cat_side(0); s1_t = _cat_side(1)
                    ag, cg, ur, nr, uc_t, nc_t, uf, up, ut, ua, am, si, mob = [
                        torch.cat([a, b], dim=0) for a, b in zip(s0_t, s1_t)
                    ]
                    opp_pack = None
                else:
                    ag, cg, ur, nr, uc_t, nc_t, uf, up, ut, ua, am, si, mob = _cat_side(rl_side)
                    opp_pack = _cat_side(1 - rl_side) if use_nn_opp else None

                if t % args.op_interval == 0:
                    op_idx = t // args.op_interval
                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        rdir, rair, dm_sig, air_p, cp_a, lp2, v2 = trn_l2.act(ag, cg, mob, si)
                    b2_ag[op_idx, :active_batch].copy_(ag); b2_cg[op_idx, :active_batch].copy_(cg)
                    b2_mob[op_idx, :active_batch].copy_(mob); b2_si[op_idx, :active_batch].copy_(si)
                    b2_rdir[op_idx, :active_batch].copy_(rdir.float()); b2_rair[op_idx, :active_batch].copy_(rair.float())
                    b2_cp[op_idx, :active_batch].copy_(cp_a); b2_lp[op_idx, :active_batch].copy_(lp2.float()); b2_val[op_idx, :active_batch].copy_(v2.float())
                    dp_np = dm_sig.float().cpu().numpy(); ap_np = air_p.float().cpu().numpy(); cp_np = cp_a.cpu().numpy()

                    if mode == "DUAL_SP":
                        dir_a[:B_half].copy_(dm_sig[:B_half]); dir_b[:B_half].copy_(dm_sig[B_half:B_tot])
                        dir_a[B_half:].copy_(dm_sig[B_tot : B_tot + B_half]); dir_b[B_half:].copy_(dm_sig[B_tot + B_half :])
                        for e_obj, s0, s1 in [(env_a, slice(0, B_half), slice(B_tot, B_tot + B_half)), (env_b, slice(B_half, B_tot), slice(B_tot + B_half, 2 * B_tot))]:
                            _apply_l2_side(e_obj, 0, dp_np[s0], ap_np[s0], cp_np[s0])
                            _apply_l2_side(e_obj, 1, dp_np[s1], ap_np[s1], cp_np[s1])
                    else:
                        sl_s = slice(0, B_half) if rl_side == 0 else slice(B_half, 2 * B_half)
                        dir_a[sl_s].copy_(dm_sig[:B_half]); dir_b[sl_s].copy_(dm_sig[B_half:])
                        for e_obj, sl in [(env_a, slice(0, B_half)), (env_b, slice(B_half, B_tot))]:
                            _apply_l2_side(e_obj, rl_side, dp_np[sl], ap_np[sl], cp_np[sl])
                        if opp_pack is not None:
                            opp_s = 1 - rl_side
                            o_ag, _, _, _, _, _, _, _, _, _, _, o_si, o_mob = opp_pack
                            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                _, _, odm_sig, oair_p, ocp_a, _, _ = opp_l2.act(o_ag, None, o_mob, o_si)
                            sl_o = slice(0, B_half) if opp_s == 0 else slice(B_half, 2 * B_half)
                            dir_a[sl_o].copy_(odm_sig[:B_half]); dir_b[sl_o].copy_(odm_sig[B_half:])
                            odp_np = odm_sig.float().cpu().numpy(); oap_np = oair_p.float().cpu().numpy(); ocp_np = ocp_a.cpu().numpy()
                            for e_obj, sl in [(env_a, slice(0, B_half)), (env_b, slice(B_half, B_tot))]:
                                _apply_l2_side(e_obj, opp_s, odp_np[sl], oap_np[sl], ocp_np[sl])

                if mode == "DUAL_SP":
                    cur_dir = torch.cat([dir_a[:B_half], dir_b[:B_half], dir_a[B_half:], dir_b[B_half:]], dim=0)
                else:
                    sl_s = slice(0, B_half) if rl_side == 0 else slice(B_half, 2 * B_half)
                    cur_dir = torch.cat([dir_a[sl_s], dir_b[sl_s]], dim=0)
                ctx3 = extract_ctx3(mob)

                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    acts, sr_f, urg, lp1, v1, exm = trn_l1.act_fast(
                        ag, ur, nr, uc_t, nc_t, uf, up, ut, ua, am, si, cur_dir, ctx3, cg
                    )

                b1_ag[t, :active_batch].copy_(ag); b1_cg[t, :active_batch].copy_(cg)
                b1_ur[t, :active_batch].copy_(ur); b1_nr[t, :active_batch].copy_(nr)
                b1_uc[t, :active_batch].copy_(uc_t); b1_nc[t, :active_batch].copy_(nc_t)
                b1_uf[t, :active_batch].copy_(uf); b1_up[t, :active_batch].copy_(up)
                b1_ut[t, :active_batch].copy_(ut); b1_ua[t, :active_batch].copy_(ua)
                b1_am[t, :active_batch].copy_(am); b1_si[t, :active_batch].copy_(si)
                b1_dir[t, :active_batch].copy_(cur_dir.to(torch.bfloat16)); b1_ctx[t, :active_batch].copy_(ctx3)
                b1_act[t, :active_batch].copy_(acts); b1_sr[t, :active_batch].copy_(sr_f)
                b1_exm[t, :active_batch].copy_(exm.to(torch.uint8))
                b1_lp[t, :active_batch].copy_(lp1.float()); b1_val[t, :active_batch].copy_(v1.float())

                if mode == "DUAL_SP":
                    act_a = unpack_dual_u8(obs_b, torch.cat([acts[:B_half], acts[B_tot : B_tot + B_half]], dim=0), B_half).cpu().numpy()
                    sr_a = unpack_dual_u8(obs_b, torch.cat([sr_f[:B_half], sr_f[B_tot : B_tot + B_half]], dim=0), B_half).cpu().numpy()
                    urg_a = unpack_dual_f32(obs_b, torch.cat([urg[:B_half], urg[B_tot : B_tot + B_half]], dim=0), B_half).cpu().numpy()
                    act_b = unpack_dual_u8(obs_b, torch.cat([acts[B_half:B_tot], acts[B_tot + B_half :]], dim=0), B_half).cpu().numpy()
                    sr_b = unpack_dual_u8(obs_b, torch.cat([sr_f[B_half:B_tot], sr_f[B_tot + B_half :]], dim=0), B_half).cpu().numpy()
                    urg_b = unpack_dual_f32(obs_b, torch.cat([urg[B_half:B_tot], urg[B_tot + B_half :]], dim=0), B_half).cpu().numpy()
                    fa_s = executor.submit(env_a.step_dual_mode, np.ascontiguousarray(act_a[0]), np.ascontiguousarray(sr_a[0]), np.ascontiguousarray(urg_a[0]), np.ascontiguousarray(act_a[1]), np.ascontiguousarray(sr_a[1]), np.ascontiguousarray(urg_a[1]))
                    fb_s = executor.submit(env_b.step_dual_mode, np.ascontiguousarray(act_b[0]), np.ascontiguousarray(sr_b[0]), np.ascontiguousarray(urg_b[0]), np.ascontiguousarray(act_b[1]), np.ascontiguousarray(sr_b[1]), np.ascontiguousarray(urg_b[1]))
                elif use_nn_opp and opp_pack is not None:
                    opp_s = 1 - rl_side
                    o_ag, _, o_ur, o_nr, o_uc, o_nc, o_uf, o_up, o_ut, o_ua, o_am, o_si, o_mob = opp_pack
                    sl_o = slice(0, B_half) if opp_s == 0 else slice(B_half, 2 * B_half)
                    o_dir = torch.cat([dir_a[sl_o], dir_b[sl_o]], dim=0)
                    o_ctx = extract_ctx3(o_mob)
                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        o_acts, o_sr, o_urg, _, _, _ = opp_l1.act_fast(
                            o_ag, o_ur, o_nr, o_uc, o_nc, o_uf, o_up, o_ut, o_ua, o_am, o_si, o_dir, o_ctx
                        )
                    # Assemble `[side0, side1]` for `env_a` and `env_b`
                    if rl_side == 0:
                        g_act, g_sr, g_urg = acts, sr_f, urg
                        p_act, p_sr, p_urg = o_acts, o_sr, o_urg
                    else:
                        g_act, g_sr, g_urg = o_acts, o_sr, o_urg
                        p_act, p_sr, p_urg = acts, sr_f, urg
                    act_a = unpack_dual_u8(obs_b, torch.cat([g_act[:B_half], p_act[:B_half]], dim=0), B_half).cpu().numpy()
                    sr_a = unpack_dual_u8(obs_b, torch.cat([g_sr[:B_half], p_sr[:B_half]], dim=0), B_half).cpu().numpy()
                    urg_a = unpack_dual_f32(obs_b, torch.cat([g_urg[:B_half], p_urg[:B_half]], dim=0), B_half).cpu().numpy()
                    act_b = unpack_dual_u8(obs_b, torch.cat([g_act[B_half:], p_act[B_half:]], dim=0), B_half).cpu().numpy()
                    sr_b = unpack_dual_u8(obs_b, torch.cat([g_sr[B_half:], p_sr[B_half:]], dim=0), B_half).cpu().numpy()
                    urg_b = unpack_dual_f32(obs_b, torch.cat([g_urg[B_half:], p_urg[B_half:]], dim=0), B_half).cpu().numpy()
                    fa_s = executor.submit(env_a.step_dual_mode, np.ascontiguousarray(act_a[0]), np.ascontiguousarray(sr_a[0]), np.ascontiguousarray(urg_a[0]), np.ascontiguousarray(act_a[1]), np.ascontiguousarray(sr_a[1]), np.ascontiguousarray(urg_a[1]))
                    fb_s = executor.submit(env_b.step_dual_mode, np.ascontiguousarray(act_b[0]), np.ascontiguousarray(sr_b[0]), np.ascontiguousarray(urg_b[0]), np.ascontiguousarray(act_b[1]), np.ascontiguousarray(sr_b[1]), np.ascontiguousarray(urg_b[1]))
                else:
                    a_a = obs_b.unpack_actions(acts[:B_half], rl_side).cpu().numpy()
                    s_a = obs_b.unpack_actions(sr_f[:B_half], rl_side).cpu().numpy()
                    u_a = unpack_single_f32(obs_b, urg[:B_half], rl_side).cpu().numpy()
                    a_b = obs_b.unpack_actions(acts[B_half:], rl_side).cpu().numpy()
                    s_b = obs_b.unpack_actions(sr_f[B_half:], rl_side).cpu().numpy()
                    u_b = unpack_single_f32(obs_b, urg[B_half:], rl_side).cpu().numpy()
                    fa_s = executor.submit(env_a.step_dual_mode_vs_bot, rl_side, np.ascontiguousarray(a_a), np.ascontiguousarray(s_a), np.ascontiguousarray(u_a), bot_arch_a)
                    fb_s = executor.submit(env_b.step_dual_mode_vs_bot, rl_side, np.ascontiguousarray(a_b), np.ascontiguousarray(s_b), np.ascontiguousarray(u_b), bot_arch_b)

                ra, rb = fa_s.result(), fb_s.result()
                total_agent_steps += active_batch
                total_sim_hours += B_tot * 4

                r0 = torch.from_numpy(np.concatenate([ra["reward_ger"], rb["reward_ger"]])).to(device)
                r1 = torch.from_numpy(np.concatenate([ra["reward_pol"], rb["reward_pol"]])).to(device)
                dn = torch.from_numpy(np.concatenate([ra["done"], rb["done"]]).astype(np.float32)).to(device)
                if mode == "DUAL_SP":
                    r_cat = torch.cat([r0, r1], dim=0); d_cat = torch.cat([dn, dn], dim=0)
                else:
                    r_cat = r0 if rl_side == 0 else r1; d_cat = dn
                    if active_snap is not None:
                        pfsp_score_acc += float(r_cat.mean().item())
                b1_rew[t, :active_batch].copy_(r_cat); b1_done[t, :active_batch].copy_(d_cat)
                b2_rew[op_idx, :active_batch] += r_cat
                b2_done[op_idx, :active_batch] = torch.maximum(b2_done[op_idx, :active_batch], d_cat)
                if l3_rew and mode != "EXP_TRN":
                    l3_rew[-1][0] += r0; l3_rew[-1][1] += r1
                    l3_done[-1][0] = torch.maximum(l3_done[-1][0], dn)
                    l3_done[-1][1] = torch.maximum(l3_done[-1][1], dn)
                for res_x, h_ring in [(ra, hist_a), (rb, hist_b)]:
                    dm = res_x["done"] == 1
                    if np.any(dm):
                        rm = torch.from_numpy(np.concatenate([dm, dm])).to(device)
                        h_ring.initialized[rm] = False

            if active_snap is not None:
                league.record_outcome(active_snap, pfsp_score_acc)

            # 4. PPO Update Layer 1 (Main or Exploiter, with Adaptive Entropy Floor!)
            sides_f = (0, 1) if mode == "DUAL_SP" else (rl_side,)
            ob_fa = obs_b.build_v6(env_a.get_compact_state(), sides=sides_f)
            ob_fb = obs_b.build_v6(env_b.get_compact_state(), sides=sides_f)
            if mode == "DUAL_SP":
                cg_f = torch.cat([ob_fa["critic_grid"][:B_half], ob_fb["critic_grid"][:B_half], ob_fa["critic_grid"][B_half:], ob_fb["critic_grid"][B_half:]], dim=0)
                si_f = torch.cat([ob_fa["side_id"][:B_half], ob_fb["side_id"][:B_half], ob_fa["side_id"][B_half:], ob_fb["side_id"][B_half:]], dim=0)
            else:
                cg_f = torch.cat([ob_fa["critic_grid"], ob_fb["critic_grid"]], dim=0)
                si_f = torch.cat([ob_fa["side_id"], ob_fb["side_id"]], dim=0)
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                lv1 = trn_l1.critic_value_fast(cg_f, si_f).float()
                lv2 = trn_l2.critic_value(cg_f, si_f).float()

            rn1 = exp_ret_norm1 if mode == "EXP_TRN" else ret_norm1
            a1_opt = exp_l1_a_opt if mode == "EXP_TRN" else l1_a_opt
            c1_opt = exp_l1_c_opt if mode == "EXP_TRN" else l1_c_opt
            adv1, ret1 = compute_gae(b1_rew[:, :active_batch], b1_val[:, :active_batch], b1_done[:, :active_batch], lv1, 0.995, 0.95)
            rn1.update(ret1.flatten())
            ret1_n = rn1.normalize(ret1).flatten()
            adv1_f = ((adv1 - adv1.mean()) / (adv1.std() + 1e-8)).flatten()

            N1 = T * active_batch
            f_ag = b1_ag[:, :active_batch].reshape(N1, H, W, Fp + 1); f_cg = b1_cg[:, :active_batch].reshape(N1, H, W, Fp + 1)
            f_ur = b1_ur[:, :active_batch].reshape(N1, U_s, Fp); f_nr = b1_nr[:, :active_batch].reshape(N1, U_s, D, Fp)
            f_uc = b1_uc[:, :active_batch].reshape(N1, U_s); f_nc = b1_nc[:, :active_batch].reshape(N1, U_s, D)
            f_uf = b1_uf[:, :active_batch].reshape(N1, U_s, Fu); f_up = b1_up[:, :active_batch].reshape(N1, U_s)
            f_ut = b1_ut[:, :active_batch].reshape(N1, U_s); f_ua = b1_ua[:, :active_batch].reshape(N1, U_s)
            f_am = b1_am[:, :active_batch].reshape(N1, U_s, A); f_si = b1_si[:, :active_batch].reshape(N1)
            f_dir = b1_dir[:, :active_batch].reshape(N1, 4, 24, 36); f_ctx = b1_ctx[:, :active_batch].reshape(N1, 3)
            f_act = b1_act[:, :active_batch].reshape(N1, U_s); f_sr = b1_sr[:, :active_batch].reshape(N1, U_s)
            f_exm = b1_exm[:, :active_batch].reshape(N1, U_s); f_olp = b1_lp[:, :active_batch].reshape(N1)

            trn_l1.train()
            kl1_m = vf1_m = ent1_m = cnt1 = 0.0
            stop1 = False
            ub1 = max(16, min(args.micro_batch, args.minibatch_size))
            for _ in range(args.epochs):
                if stop1:
                    break
                perm = torch.randperm(N1, device=device)
                for s in range(0, N1, args.minibatch_size):
                    mb_full = perm[s : s + args.minibatch_size]
                    m_full = mb_full.shape[0]
                    a1_opt.zero_grad(set_to_none=True); c1_opt.zero_grad(set_to_none=True)
                    mb_kl = mb_vf = mb_ent = 0.0
                    bad_mb = False
                    for ms0 in range(0, m_full, ub1):
                        mb = mb_full[ms0 : ms0 + ub1]
                        w_frac = float(mb.shape[0]) / float(m_full)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            nlp, ent, vp = trn_l1.evaluate_fast(
                                f_ag[mb], f_cg[mb], f_ur[mb], f_nr[mb], f_uc[mb], f_nc[mb],
                                f_uf[mb], f_up[mb], f_ut[mb], f_ua[mb], f_am[mb], f_si[mb],
                                f_dir[mb], f_ctx[mb], f_act[mb], f_sr[mb], f_exm[mb],
                            )
                        lr_d = (nlp.float() - f_olp[mb]).clamp(-8.0, 8.0)
                        ratio = lr_d.exp()
                        kl = float(((ratio - 1.0) - lr_d).mean().item())
                        if not math.isfinite(kl):
                            bad_mb = True
                            break
                        ent_mean = ent.float().mean()
                        # Adaptive entropy safeguard prevents L1 premature entropy collapse across 1,000+ updates!
                        ent_coef = 0.055 if float(ent_mean.item()) < 0.45 else 0.022
                        pg = -torch.min(adv1_f[mb] * ratio, adv1_f[mb] * ratio.clamp(0.85, 1.15)).mean()
                        vf = 0.5 * F.mse_loss(vp.float(), ret1_n[mb])
                        ((pg - ent_coef * ent_mean + vf) * w_frac).backward()
                        mb_kl += kl * w_frac; mb_vf += float(vf.item()) * w_frac; mb_ent += float(ent_mean.item()) * w_frac
                    if bad_mb:
                        a1_opt.zero_grad(set_to_none=True); c1_opt.zero_grad(set_to_none=True)
                        continue
                    if mb_kl > 0.028:
                        a1_opt.zero_grad(set_to_none=True); c1_opt.zero_grad(set_to_none=True)
                        stop1 = True
                        break
                    nn.utils.clip_grad_norm_(trn_l1.actor_parameters(), 0.5)
                    nn.utils.clip_grad_norm_(trn_l1.critic_parameters(), 0.5)
                    a1_opt.step(); c1_opt.step()
                    kl1_m += mb_kl; vf1_m += mb_vf; ent1_m += mb_ent; cnt1 += 1.0

            # 5. PPO Update Layer 2 (`24x36` Theater Transformer, Main Agent)
            kl2_m = cnt2 = 0.0
            if mode != "EXP_TRN":
                adv2, ret2 = compute_gae(b2_rew[:, :active_batch], b2_val[:, :active_batch], b2_done[:, :active_batch], lv2, 0.995, 0.95)
                ret_norm2.update(ret2.flatten())
                ret2_n = ret_norm2.normalize(ret2).flatten()
                adv2_f = ((adv2 - adv2.mean()) / (adv2.std() + 1e-8)).flatten()
                N2 = T_op * active_batch
                f2_ag = b2_ag[:, :active_batch].reshape(N2, H, W, Fp + 1)
                f2_cg = b2_cg[:, :active_batch].reshape(N2, H, W, Fp + 1)
                f2_mob = b2_mob[:, :active_batch].reshape(N2, Fm)
                f2_si = b2_si[:, :active_batch].reshape(N2)
                f2_rdir = b2_rdir[:, :active_batch].reshape(N2, 4, 24, 36)
                f2_rair = b2_rair[:, :active_batch].reshape(N2, R)
                f2_cp = b2_cp[:, :active_batch].reshape(N2, 6)
                f2_olp = b2_lp[:, :active_batch].reshape(N2)
                layer2.train()
                stop2 = False
                mb2_sz = min(256, N2)
                ub2 = max(16, min(args.micro_batch, mb2_sz))
                for _ in range(args.epochs):
                    if stop2:
                        break
                    perm = torch.randperm(N2, device=device)
                    for s in range(0, N2, mb2_sz):
                        mb_full = perm[s : s + mb2_sz]
                        m_full = mb_full.shape[0]
                        l2_c_opt.zero_grad(set_to_none=True)
                        if update >= args.l2_actor_start:
                            l2_a_opt.zero_grad(set_to_none=True)
                        mb_kl2 = 0.0
                        bad2 = False
                        for ms0 in range(0, m_full, ub2):
                            mb = mb_full[ms0 : ms0 + ub2]
                            wf = float(mb.shape[0]) / float(m_full)
                            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                nlp, ent, vp = layer2.evaluate(
                                    f2_ag[mb], f2_cg[mb], f2_mob[mb], f2_si[mb],
                                    f2_rdir[mb], f2_rair[mb], f2_cp[mb],
                                )
                            vf = 0.5 * F.mse_loss(vp.float(), ret2_n[mb])
                            if update >= args.l2_actor_start:
                                lr_d = (nlp.float() - f2_olp[mb]).clamp(-6.0, 6.0)
                                ratio = lr_d.exp()
                                kl = float(((ratio - 1.0) - lr_d).mean().item())
                                if not math.isfinite(kl):
                                    bad2 = True
                                    break
                                pg = -torch.min(adv2_f[mb] * ratio, adv2_f[mb] * ratio.clamp(0.85, 1.15)).mean()
                                ((pg - 0.008 * ent.float().mean() + vf) * wf).backward()
                                mb_kl2 += kl * wf
                            else:
                                (vf * wf).backward()
                        if bad2:
                            l2_c_opt.zero_grad(set_to_none=True)
                            if update >= args.l2_actor_start:
                                l2_a_opt.zero_grad(set_to_none=True)
                            continue
                        if update >= args.l2_actor_start:
                            if mb_kl2 > 0.030:
                                l2_a_opt.zero_grad(set_to_none=True); l2_c_opt.zero_grad(set_to_none=True)
                                stop2 = True
                                break
                            nn.utils.clip_grad_norm_(layer2.actor_parameters(), 0.5)
                            nn.utils.clip_grad_norm_(layer2.critic_parameters(), 0.5)
                            l2_a_opt.step(); l2_c_opt.step()
                            kl2_m += mb_kl2; cnt2 += 1.0
                        else:
                            nn.utils.clip_grad_norm_(layer2.critic_parameters(), 0.5)
                            l2_c_opt.step()

            # 6. Staggered Multi-Era Horizon Cycling (`env_a` fast 1936->1940, `env_b` deep 1936->1941+) & L3 GAE Flush!
            war_u_a += 1
            war_u_b += 1
            hit_a = args.fast_cycle_updates > 0 and war_u_a >= args.fast_cycle_updates
            hit_b = args.deep_cycle_updates > 0 and war_u_b >= args.deep_cycle_updates
            if len(l3_done) > 0:
                if hit_a:
                    l3_done[-1][:, :B_half] = 1.0
                if hit_b:
                    l3_done[-1][:, B_half:] = 1.0

            kl3_m = cnt3 = 0.0
            if (hit_a or hit_b or l3_war_ticks >= args.l3_flush_war_steps) and len(l3_hobs) > 0:
                Tm = len(l3_hobs)
                t_ho = torch.stack(l3_hobs, dim=0); t_rc = torch.stack(l3_rc, dim=0)
                t_fa = torch.stack(l3_fa, dim=0); t_ta = torch.stack(l3_ta, dim=0); t_da = torch.stack(l3_da, dim=0)
                t_ex = torch.stack(l3_exa, dim=0); t_so = torch.stack(l3_soa, dim=0); t_ds = torch.stack(l3_dsa, dim=0)
                t_m2 = torch.stack(l3_m2a, dim=0); t_m3 = torch.stack(l3_m3a, dim=0)
                t_fm = torch.stack(l3_fm, dim=0); t_tm = torch.stack(l3_tm, dim=0); t_dm = torch.stack(l3_dm, dim=0)
                t_olp = torch.stack(l3_lp, dim=0); t_val = torch.stack(l3_val, dim=0)
                t_rew = torch.stack(l3_rew, dim=0); t_don = torch.stack(l3_done, dim=0)
                t_am = torch.stack(l3_actm, dim=0); t_iw = torch.stack(l3_iswar, dim=0)

                h_next = torch.cat([hist_a.buf[:B_half], hist_b.buf[:B_half], hist_a.buf[B_half:], hist_b.buf[B_half:]], dim=0)
                with torch.no_grad():
                    lv3 = layer3.critic_value(h_next).view(2, B_tot)

                # Exact Undiscounted Peace (`gamma=1.0`) + Long-Horizon War (`gamma=0.999`) Reversed-Time GAE!
                adv3 = torch.zeros_like(t_rew)
                last_gae = torch.zeros((2, B_tot), dtype=torch.float32, device=device)
                next_v = lv3
                for k in range(Tm - 1, -1, -1):
                    active = t_am[k] > 0.5
                    g_k = torch.where(t_iw[k], torch.full_like(t_rew[k], args.gamma_war), torch.ones_like(t_rew[k]))
                    nonterm = 1.0 - t_don[k]
                    delta = t_rew[k] + g_k * next_v * nonterm - t_val[k]
                    new_gae = delta + g_k * 0.96 * nonterm * last_gae
                    adv3[k] = torch.where(active, new_gae, torch.zeros_like(new_gae))
                    last_gae = torch.where(active, new_gae, last_gae)
                    next_v = torch.where(active, t_val[k], next_v)
                ret3 = adv3 + t_val

                valid = t_am > 0.5
                if valid.any():
                    ret_norm3.update(ret3[valid])
                    v_ret_n = ret_norm3.normalize(ret3[valid])
                    v_adv = adv3[valid]
                    v_adv = (v_adv - v_adv.mean()) / (v_adv.std() + 1e-8)
                    v_ho = t_ho[valid]; v_rc = t_rc[valid]; v_fa = t_fa[valid]; v_ta = t_ta[valid]; v_da = t_da[valid]
                    v_ex = t_ex[valid]; v_so = t_so[valid]; v_ds = t_ds[valid]; v_m2 = t_m2[valid]; v_m3 = t_m3[valid]
                    v_fm = t_fm[valid]; v_tm = t_tm[valid]; v_dm = t_dm[valid]; v_olp = t_olp[valid]
                    v_iw = t_iw[valid]
                    N3 = v_ho.shape[0]
                    layer3.train()
                    stop3 = False
                    for _ in range(2):
                        if stop3:
                            break
                        perm = torch.randperm(N3, device=device)
                        for s in range(0, N3, min(256, N3)):
                            mb = perm[s : s + min(256, N3)]
                            nlp, ent, vp = layer3.evaluate(
                                v_ho[mb], v_rc[mb], v_fa[mb], v_ta[mb], v_da[mb],
                                v_ex[mb], v_so[mb], v_ds[mb], v_m2[mb], v_m3[mb], v_fm[mb], v_tm[mb], v_dm[mb],
                            )
                            vf = 0.5 * F.mse_loss(vp.float(), v_ret_n[mb])
                            l3_c_opt.zero_grad(set_to_none=True)
                            if update >= args.l3_actor_start:
                                lr_d = (nlp.float() - v_olp[mb]).clamp(-5.0, 5.0)
                                ratio = lr_d.exp()
                                kl = float(((ratio - 1.0) - lr_d).mean().item())
                                if not math.isfinite(kl):
                                    continue
                                if kl > 0.032:
                                    stop3 = True
                                    break
                                pg = -torch.min(v_adv[mb] * ratio, v_adv[mb] * ratio.clamp(0.88, 1.12)).mean()
                                kl_anc = torch.zeros((), device=device)
                                if kl_prior_cur > 1e-5:
                                    with torch.no_grad():
                                        p_mu, *_ = layer3_prior.forward_all(v_ho[mb])
                                    c_mu, *_ = layer3.forward_all(v_ho[mb])
                                    kl_anc = kl_prior_cur * F.mse_loss(layer3.raw_to_weights(c_mu), layer3.raw_to_weights(p_mu))
                                has_p = bool((~v_iw[mb]).any().item())
                                has_w = bool(v_iw[mb].any().item())
                                if has_p: l3_p_opt.zero_grad(set_to_none=True)
                                if has_w: l3_w_opt.zero_grad(set_to_none=True)
                                (pg - 0.010 * ent.float().mean() + kl_anc + vf).backward()
                                if has_p:
                                    nn.utils.clip_grad_norm_(layer3.peace_actor_parameters(), 0.5)
                                    l3_p_opt.step()
                                if has_w:
                                    nn.utils.clip_grad_norm_(layer3.war_actor_parameters(), 0.5)
                                    l3_w_opt.step()
                                nn.utils.clip_grad_norm_(layer3.critic_parameters(), 0.5)
                                l3_c_opt.step()
                                kl3_m += kl; cnt3 += 1.0
                            else:
                                vf.backward()
                                nn.utils.clip_grad_norm_(layer3.critic_parameters(), 0.5)
                                l3_c_opt.step()

                if cnt3 > 0:
                    last_kl3 = kl3_m / cnt3
                    l3_flushes += 1
                l3_hobs.clear(); l3_rc.clear(); l3_fa.clear(); l3_ta.clear(); l3_da.clear()
                l3_exa.clear(); l3_soa.clear(); l3_dsa.clear(); l3_m2a.clear(); l3_m3a.clear(); l3_fm.clear(); l3_tm.clear()
                l3_dm.clear(); l3_lp.clear(); l3_val.clear(); l3_rew.clear(); l3_done.clear()
                l3_actm.clear(); l3_iswar.clear()
                l3_war_ticks = 0

            # Reset cycled env pools independently (staggered fast/deep horizons!)
            if hit_a:
                war_u_a = 0
                gens_a += 1
                env_a.reset_all(0, 0)
                bg, bp = sample_dual_mode_budgets(B_half, args.brain_frac)
                env_a.set_micro_budget(bg, bp)
                hist_a.initialized.zero_()
            if hit_b:
                war_u_b = 0
                gens_b += 1
                env_b.reset_all(0, 0)
                bg, bp = sample_dual_mode_budgets(B_half, args.brain_frac)
                env_b.set_micro_budget(bg, bp)
                hist_b.initialized.zero_()

            # League Snapshot & Exploiter Re-fork Schedule!
            if update % args.snapshot_every == 0:
                sn = league.add_snapshot(update, f"main_u{update}", layer1, layer2, layer3)
                _save_ckpt(snap_dir / f"{args.run_name}_u{update:04d}.pt", update, best_score)
                print(f"  [League] Added Snapshot #{sn.snap_id} ({sn.tag}) | pool={len(league.snapshots)} | modes={league_counts}", flush=True)
            if update % args.exploiter_reset_every == 0:
                exp_l1.load_state_dict(layer1.state_dict())
                exp_l2.load_state_dict(layer2.state_dict())
                exp_l3.load_state_dict(layer3.state_dict())
                print(f"  [League] Re-forked Exploiter from Main @ update {update}", flush=True)

            dt_u = time.perf_counter() - t_u0
            sps = (T * active_batch) / max(dt_u, 1e-6)
            vram = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            if update == 1 or update % 10 == 0 or update == args.updates:
                m1 = env_a.get_m1_telemetry()
                m2 = env_a.get_m2_telemetry()
                m3 = env_a.get_m3_telemetry()
                el_min = (time.perf_counter() - t_global) / 60.0
                print(
                    f"[Upd {update:04d} {el_min:5.1f}m] {mode:9s} | SPS={sps:4.0f} VRAM={vram:4.1f}G klP={kl_prior_cur:.3f} | "
                    f"L1(k={kl1_m/max(cnt1,1):.4f} e={ent1_m/max(cnt1,1):.2f}) L2(k={kl2_m/max(cnt2,1):.4f}) L3(k={last_kl3:.4f} f={l3_flushes}) | "
                    f"M1[Eff={np.mean(m1['ger_sticky_eff'])*100:4.1f}% Eq={np.mean(m1['ger_div_eq_fill'])*100:4.1f}%] "
                    f"M2[MIO=L{np.mean(m2['ger_mio_lvl']):.1f} RH={np.mean(m2['ger_rail_hits']):.0f}] "
                    f"M3[Sh={np.mean(m3['ger_ships']):.0f} UKc={np.mean(m3['allies_convoy_eff'])*100:.0f}% gA/B={gens_a}/{gens_b}]",
                    flush=True,
                )

            if update % args.eval_every == 0 or update == args.updates:
                ev_b = eval_m4_comprehensive(eval_env, obs_b, layer1, layer2, layer3, device, use_bf16, 0.15, args.eval_war_days)
                ev_m = eval_m4_comprehensive(eval_env, obs_b, layer1, layer2, layer3, device, use_bf16, 1.00, args.eval_war_days)
                comb = 0.5 * (ev_b["score"] + ev_m["score"])
                is_best = comb >= best_score
                _save_ckpt(ckpt_dir / f"{args.run_name}_latest.pt", update, comb)
                if is_best:
                    best_score = comb
                    _save_ckpt(ckpt_dir / f"{args.run_name}_best.pt", update, comb)
                el_min = (time.perf_counter() - t_global) / 60.0
                print(
                    f"  >>> [M4 LEAGUE EVAL @ Upd {update:04d} | {el_min:.1f}m | simH={total_sim_hours/1e6:.2f}M] "
                    f"CIV_curve(36/37/38/39)={ev_b['p36_civ']:.0f}/{ev_b['p37_civ']:.0f}/{ev_b['p38_civ']:.0f}/{ev_b['p39_civ']:.0f}% | "
                    f"BRAIN(15%): {ev_b['score']:+6.1f} C={ev_b['civ']:.0f} M={ev_b['mil']:.0f} sEff={ev_b['sticky_eff']:.0f}% Eq={ev_b['eq_fill']:.0f}% | "
                    f"MICRO(100%): {ev_m['score']:+6.1f} Mut={ev_m['muts']:.1f} Tk/Pl={ev_m['tank_d']:.0f}/{ev_m['plane_d']:.0f} MIO={ev_m['mio_t']:.0f} RH={ev_m['rail_hits']:.0f} UKc={ev_m['uk_conv']:.0f}% Sh={ev_m['ger_ships']:.0f} | "
                    f"comb={comb:+6.1f} {'*NEW BEST*' if is_best else ''}",
                    flush=True,
                )
                if log_fp is not None:
                    log_fp.write(
                        json.dumps(
                            {
                                "event": "eval",
                                "update": update,
                                "elapsed_min": round(el_min, 2),
                                "total_sim_hours": total_sim_hours,
                                "total_agent_steps": total_agent_steps,
                                "kl_prior": round(kl_prior_cur, 5),
                                "gens_a": gens_a,
                                "gens_b": gens_b,
                                "league_pool": len(league.snapshots),
                                "league_modes": dict(league_counts),
                                "combined_score": round(comb, 2),
                                "is_best": is_best,
                                "brain": ev_b,
                                "micro": ev_m,
                            }
                        )
                        + "\n"
                    )
                    log_fp.flush()

        # Final save & eval if loop ended early due to wall-clock budget
        if last_update_done > 0 and last_update_done % args.eval_every != 0:
            ev_b = eval_m4_comprehensive(eval_env, obs_b, layer1, layer2, layer3, device, use_bf16, 0.15, args.eval_war_days)
            ev_m = eval_m4_comprehensive(eval_env, obs_b, layer1, layer2, layer3, device, use_bf16, 1.00, args.eval_war_days)
            comb = 0.5 * (ev_b["score"] + ev_m["score"])
            is_best = comb >= best_score
            _save_ckpt(ckpt_dir / f"{args.run_name}_latest.pt", last_update_done, comb)
            if is_best:
                best_score = comb
                _save_ckpt(ckpt_dir / f"{args.run_name}_best.pt", last_update_done, comb)
            el_min = (time.perf_counter() - t_global) / 60.0
            print(
                f"  >>> [M4 FINAL EVAL @ Upd {last_update_done:04d} | {el_min:.1f}m | simH={total_sim_hours/1e6:.2f}M] "
                f"CIV(36/37/38/39)={ev_b['p36_civ']:.0f}/{ev_b['p37_civ']:.0f}/{ev_b['p38_civ']:.0f}/{ev_b['p39_civ']:.0f}% | "
                f"BRAIN(15%)={ev_b['score']:+6.1f} | MICRO(100%)={ev_m['score']:+6.1f} | comb={comb:+6.1f} {'*NEW BEST*' if is_best else ''}",
                flush=True,
            )
            if log_fp is not None:
                log_fp.write(
                    json.dumps(
                        {
                            "event": "eval_final",
                            "update": last_update_done,
                            "elapsed_min": round(el_min, 2),
                            "total_sim_hours": total_sim_hours,
                            "total_agent_steps": total_agent_steps,
                            "kl_prior": 0.0,
                            "gens_a": gens_a,
                            "gens_b": gens_b,
                            "league_pool": len(league.snapshots),
                            "league_modes": dict(league_counts),
                            "combined_score": round(comb, 2),
                            "is_best": is_best,
                            "brain": ev_b,
                            "micro": ev_m,
                        }
                    )
                    + "\n"
                )
                log_fp.flush()
    finally:
        # Also save Exploiter checkpoint for round-robin League Elo Audit!
        torch.save(
            {
                "arch": "mega_v4",
                "run_name": f"{args.run_name}_exploiter",
                "update": last_update_done,
                "hidden_dim": args.hidden_dim,
                "grid_h": H,
                "grid_w": W,
                "prov_feat_dim": Fp,
                "unit_feat_dim": Fu,
                "macro_feat_dim": Fm,
                "num_focuses": Nf,
                "num_techs": Nt,
                "num_decisions": Nd,
                "num_regions": R,
                "layer1": exp_l1.state_dict(),
                "layer2": exp_l2.state_dict(),
                "layer3": exp_l3.state_dict(),
            },
            ckpt_dir / f"{args.run_name}_exploiter.pt",
        )
        executor.shutdown(wait=False)
        if log_fp is not None:
            log_fp.close()

    dt_m = (time.perf_counter() - t_global) / 60.0
    print(
        f"\nM4 AlphaStar League [{args.run_name}] finished in {dt_m:.1f}m "
        f"(updates={last_update_done}, agent_steps={total_agent_steps:,}, sim_hours={total_sim_hours:,}, best_comb={best_score:+.1f}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
