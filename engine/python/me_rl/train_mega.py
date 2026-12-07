"""
Unified 3-Layer Full-System HOI4 v1.20.1 Hierarchical MEGA AI RTX 5090 Trainer.

Couples ALL HOI4 global systems end-to-end across 3 synchronized timescales:
  - Layer 3 (`GrandStrategyMacroNet`, 14d peace / 4d war):
      National Focus DAG (32 GER / 32 SOV), Research Tree (40 techs, 3-5 slots),
      PP Laws / Advisors / Intel Agency / Land & Air Doctrines (19 decisions),
      6-Type Construction Queue, 8-Line MIL Production Efficiency + 6 Resources,
      and 3-Type Division Recruitment — driven by 96-dim Legal Fog-of-War Intelligence Ledger!
  - Layer 2 (`TheaterChiefOfStaffNet`, 24h war):
      16x24 Schwerpunkt/Defense Operational Directives + Strategic Air Region Allocation.
  - Layer 1 (`GoalConditionedTacticalNet`, 4h war):
      Co-existing "大脑版" (`micro_budget=0.08..0.25`, Human-APM + Battleplan) AND
      "精细版" (`micro_budget=1.0`, Full-Micro + Strategic Redeployment).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import me_sim_py
from me_rl.mega_model import (
    MACRO_CONT_DIM,
    MACRO_FEAT_DIM,
    NUM_DECISIONS,
    NUM_FOCUSES,
    NUM_TECHS,
    GoalConditionedTacticalNet,
    GrandStrategyMacroNet,
    TheaterChiefOfStaffNet,
    intel_counter_teacher_weights,
)
from me_rl.obs_gpu import GpuObsBuilder
from me_rl.train_ppo import RunningReturnNorm, compute_gae, load_eai_demo_tensors


def unpack_dual_u8(obs_b: GpuObsBuilder, t_cat: torch.Tensor, b_half: int) -> torch.Tensor:
    return obs_b.unpack_actions_dual(t_cat, b_half)


def unpack_single_f32(obs_b: GpuObsBuilder, t: torch.Tensor, side: int) -> torch.Tensor:
    if not obs_b.compact_units:
        return t
    b = t.shape[0]
    full = torch.zeros((b, obs_b.num_units_total), dtype=torch.float32, device=t.device)
    n_real = obs_b.side_real_counts[side]
    if n_real > 0:
        idx = obs_b.side_real_idx_0 if side == 0 else obs_b.side_real_idx_1
        full[:, idx] = t[:, :n_real].float()
    return full


def unpack_dual_f32(obs_b: GpuObsBuilder, t_cat: torch.Tensor, b_half: int) -> torch.Tensor:
    if not obs_b.compact_units:
        return t_cat.view(2, b_half, -1).float()
    full = torch.zeros((2, b_half, obs_b.num_units_total), dtype=torch.float32, device=t_cat.device)
    n0 = obs_b.side_real_counts[0]
    if n0 > 0:
        full[0, :, obs_b.side_real_idx_0] = t_cat[:b_half, :n0].float()
    n1 = obs_b.side_real_counts[1]
    if n1 > 0:
        full[1, :, obs_b.side_real_idx_1] = t_cat[b_half:, :n1].float()
    return full


def sample_dual_mode_budgets(b_half: int, brain_frac: float = 0.50) -> tuple[np.ndarray, np.ndarray]:
    """Sample co-existing 大脑版 (`0.08..0.25`) and 精细版 (`1.0`) budgets independently for each side."""
    choices = [0.08, 0.15, 0.25]
    bg = np.ones(b_half, dtype=np.float32)
    bp = np.ones(b_half, dtype=np.float32)
    for i in range(b_half):
        if random.random() < brain_frac:
            bg[i] = random.choice(choices)
        if random.random() < brain_frac:
            bp[i] = random.choice(choices)
    return bg, bp


def extract_ctx3(macro_obs: torch.Tensor) -> torch.Tensor:
    """Extract `[micro_budget, fuel_ratio, at_aa_level]` from full `[B, 96]` macro_obs."""
    at_aa = 0.5 * (macro_obs[:, 41] + macro_obs[:, 42])
    return torch.stack([macro_obs[:, 94], macro_obs[:, 10], at_aa], dim=-1)


def _masked_ce_smooth(
    logits: torch.Tensor, mask: torch.Tensor, target: torch.Tensor, eps: float = 0.12
) -> torch.Tensor:
    """Exact masked cross-entropy with label smoothing strictly over LEGAL (`mask == 1`) actions."""
    log_p = F.log_softmax(logits.float().masked_fill(mask == 0, -1e9), dim=-1)
    nll = -log_p.gather(-1, target.long().unsqueeze(-1)).squeeze(-1)
    m_f = mask.float()
    smooth = -(log_p.clamp_min(-50.0) * m_f).sum(dim=-1) / m_f.sum(dim=-1).clamp_min(1.0)
    return ((1.0 - eps) * nll + eps * smooth).mean()


def _teacher_discrete_targets(
    m_np: np.ndarray, fm_np: np.ndarray, tm_np: np.ndarray, dm_np: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Historically grounded + Intel-Counter-Build Focus / Tech / Decision targets for Layer 3 BC warm-start."""
    n = m_np.shape[0]
    f_tgt = np.zeros(n, dtype=np.int64)
    t_tgt = np.zeros(n, dtype=np.int64)
    d_tgt = np.zeros(n, dtype=np.int64)

    ger_f_prio = [0, 1, 3, 4, 11, 16, 7, 8, 14, 17, 18, 5, 10, 12, 21, 22, 23, 27, 28, 29, 15, 20, 6, 24, 30, 31, 9, 13, 19, 25, 26, 2]
    sov_f_prio = [0, 11, 12, 13, 1, 3, 8, 5, 4, 7, 6, 9, 15, 21, 25, 26, 10, 20, 16, 18, 22, 24, 27, 28, 29, 31, 17, 19, 23, 30, 14, 2]
    tech_years = [
        1936, 1937, 1939, 1941, 1936, 1937, 1939, 1936, 1937, 1939,
        1936, 1937, 1939, 1936, 1939, 1937, 1940, 1936, 1936, 1938,
        1940, 1936, 1937, 1940, 1936, 1939, 1942, 1940, 1936, 1939,
        1942, 1936, 1940, 1936, 1940, 1939, 1941, 1942, 1940, 1940,
    ]
    base_t_prio = [17, 18, 0, 10, 21, 1, 11, 19, 22, 2, 12, 13, 15, 20, 23, 3]

    for i in range(n):
        is_ger = m_np[i, 95] > 0.0
        cur_yr = 1936.0 + m_np[i, 86] * 8.0
        opp_arm_r = m_np[i, 71]
        opp_cas = m_np[i, 73]
        opp_f = m_np[i, 72]
        own_f = m_np[i, 38]
        war = m_np[i, 84] > 0.5

        # 1. Focus target (counter-reacts to enemy armor/air!)
        fp = ger_f_prio if is_ger else sov_f_prio
        if fm_np[i].sum() > 0:
            picked = int(np.argmax(fm_np[i]))
            for fid in fp:
                if fm_np[i, fid] == 1:
                    picked = fid
                    break
            f_tgt[i] = picked

        # 2. Tech target (respects historical year + counter-researches AT II vs Panzer / AA II & Fighter II vs Air!)
        if tm_np[i].sum() > 0:
            ind_b = [4, 5, 6] if is_ger else [7, 8, 9]
            counter_t = []
            if opp_arm_r > 0.18:
                counter_t.extend([31, 32])
            if opp_cas > 0.35 or opp_f > own_f * 1.1:
                counter_t.extend([33, 34, 38, 22, 23])
            tp = base_t_prio + ind_b + counter_t + [25, 29, 35, 31, 33, 38, 39, 36, 32, 34, 16, 14, 27, 26, 30, 37]
            picked = int(np.argmax(tm_np[i]))
            for tid in tp:
                if tm_np[i, tid] == 1 and tech_years[tid] <= cur_yr + 1.5:
                    picked = tid
                    break
            t_tgt[i] = picked

        # 3. Decision target (Doctrines -> War/Partial Econ -> Advisors -> Agency -> Conscription)
        if dm_np[i].sum() >= 2:
            dp = [17, 18, 3, 2, 1, 14, 13, 16, 10, 9, 15, 4, 11]
            if not war and m_np[i, 54] > 0.5:
                dp = [17, 18, 6, 13, 15, 2, 3, 14, 16, 9, 10]
            picked = 0
            for did in dp:
                if dm_np[i, did] == 1:
                    picked = did
                    break
            d_tgt[i] = picked

    return f_tgt, t_tgt, d_tgt


def warmstart_layer3_full_system(
    env: me_sim_py.MeVecEnv,
    layer3: GrandStrategyMacroNet,
    device: torch.device,
    steps: int = 180,
) -> None:
    """
    Fast 2.5s Full-System BC warm-start teaching ALL 6 Layer 3 heads simultaneously on real env trajectories
    (Focuses + Techs + Laws/Advisors/Agency/Doctrines + 6-Build + 8-Prod + 3-Recruit + Intel Counter-Building)!
    """
    t0 = time.perf_counter()
    env.reset_all(0, 0)
    b = env.num_envs
    obs_list, fm_list, tm_list, dm_list = [], [], [], []
    arch0 = np.random.randint(0, 5, size=b, dtype=np.uint8)
    arch1 = np.random.randint(0, 5, size=b, dtype=np.uint8)
    for k in range(56):
        obs_list.append(env.get_macro_obs_both())
        ms = env.get_macro_masks_both()
        fm_list.append(ms["focus_mask"])
        tm_list.append(ms["tech_mask"])
        dm_list.append(ms["decision_mask"])
        env.apply_macro_archetype(0, arch0)
        env.apply_macro_archetype(1, arch1)
        wc = env.get_war_clock()
        if np.any(wc["war_active"] == 0):
            env.step_peace_days(28)
        else:
            env.step_both(env.get_bot_actions(0), env.get_bot_actions(1))

    m_np = np.concatenate(obs_list, axis=0)
    fm_np = np.concatenate(fm_list, axis=0)
    tm_np = np.concatenate(tm_list, axis=0)
    dm_np = np.concatenate(dm_list, axis=0)
    # Also include 64 fresh reset states where Focus/Tech/Decision slots are open for rich discrete BC!
    env.reset_all(0, 0)
    m_open = env.get_macro_obs_both()
    ms_open = env.get_macro_masks_both()
    m_np = np.concatenate([m_np, m_open], axis=0)
    fm_np = np.concatenate([fm_np, ms_open["focus_mask"]], axis=0)
    tm_np = np.concatenate([tm_np, ms_open["tech_mask"]], axis=0)
    dm_np = np.concatenate([dm_np, ms_open["decision_mask"]], axis=0)
    f_tgt_np, t_tgt_np, d_tgt_np = _teacher_discrete_targets(m_np, fm_np, tm_np, dm_np)

    m_t = torch.from_numpy(m_np).to(device)
    fm_t = torch.from_numpy(fm_np).to(device)
    tm_t = torch.from_numpy(tm_np).to(device)
    dm_t = torch.from_numpy(dm_np).to(device)
    f_tgt = torch.from_numpy(f_tgt_np).to(device)
    t_tgt = torch.from_numpy(t_tgt_np).to(device)
    d_tgt = torch.from_numpy(d_tgt_np).to(device)

    has_any_disc = (fm_t.sum(dim=-1) > 0) | (tm_t.sum(dim=-1) > 0) | (dm_t.sum(dim=-1) >= 2)
    disc_pool = torch.nonzero(has_any_disc, as_tuple=False).squeeze(-1)

    opt = torch.optim.AdamW(layer3.actor_parameters(), lr=2.5e-3, fused=(device.type == "cuda"))
    layer3.train()
    n_real = m_t.shape[0]
    last_mse = last_ce = 0.0
    for _ in range(steps):
        idx = torch.randint(0, n_real, (min(512, n_real),), device=device)
        mb_m = m_t[idx].clone()
        half = mb_m.shape[0] // 2
        q = half // 2
        # Synthesize rich Peace (1936-1939.8) AND War (1939.8-1943) opponent-intel sweeps so BOTH branches train thoroughly!
        mb_m[:half, 65:82] = torch.rand((half, 17), device=device) * 1.4
        mb_m[:half, 71] = torch.rand(half, device=device) * 0.45
        mb_m[:half, 75:77] = torch.rand((half, 2), device=device) * 0.85
        mb_m[:half, 10] = torch.rand(half, device=device) * 0.85 + 0.15
        mb_m[:half, 17] = torch.rand(half, device=device) * 1.2 - 0.6
        # Quarter 0: synthetic peace (war=0, yr_norm in 0.0..0.48)
        mb_m[:q, 84] = 0.0
        mb_m[:q, 86] = torch.rand(q, device=device) * 0.48
        # Quarter 1: synthetic war (war=1, yr_norm in 0.45..0.95)
        mb_m[q:half, 84] = 1.0
        mb_m[q:half, 86] = 0.45 + torch.rand(half - q, device=device) * 0.50
        mb_w = intel_counter_teacher_weights(mb_m)

        mu, _, _, _, _, _ = layer3.forward_all(mb_m)
        mse = F.mse_loss(layer3.raw_to_weights(mu), mb_w)

        ce = torch.zeros((), device=device)
        if disc_pool.numel() > 0:
            d_sel = disc_pool[torch.randint(0, disc_pool.numel(), (min(256, disc_pool.numel()),), device=device)]
            _, _, fl, tl, dl, _ = layer3.forward_all(m_t[d_sel])
            fm_s, tm_s, dm_s = fm_t[d_sel], tm_t[d_sel], dm_t[d_sel]
            has_f = fm_s.sum(dim=-1) > 0
            if has_f.any():
                ce = ce + _masked_ce_smooth(fl[has_f], fm_s[has_f], f_tgt[d_sel][has_f], eps=0.12)
            has_t = tm_s.sum(dim=-1) > 0
            if has_t.any():
                ce = ce + _masked_ce_smooth(tl[has_t], tm_s[has_t], t_tgt[d_sel][has_t], eps=0.12)
            has_d = dm_s.sum(dim=-1) >= 2
            if has_d.any():
                ce = ce + _masked_ce_smooth(dl[has_d], dm_s[has_d], d_tgt[d_sel][has_d], eps=0.12)

        loss = mse * 8.0 + ce * 0.25
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last_mse = float(mse.item())
        last_ce = float(ce.item())
    print(
        f"[L3 Full-System BC] Focus+Tech+Laws+6Build+8Prod+Intel warm-start done in "
        f"{time.perf_counter()-t0:.2f}s (w_mse={last_mse:.5f}, disc_ce={last_ce:.3f})",
        flush=True,
    )


def run_l1_bc_warmstart(
    env: me_sim_py.MeVecEnv,
    obs_b: GpuObsBuilder,
    layer1: GoalConditionedTacticalNet,
    ret_norm: RunningReturnNorm,
    device: torch.device,
    use_bf16: bool,
    rounds: int,
    steps_per_round: int,
    minibatch_size: int,
    gamma: float,
    eai_demos: dict[str, torch.Tensor] | None = None,
) -> None:
    if rounds <= 0:
        return
    t0 = time.perf_counter()
    B = env.num_envs
    U_s = obs_b.u_side if obs_b.compact_units else env.num_units
    D = env.max_degree
    A = D + 1
    Fp = env.prov_feat_dim
    Fu = env.unit_feat_dim
    H, W = obs_b.grid_h, obs_b.grid_w

    actor_opt = torch.optim.AdamW(layer1.actor_parameters(), lr=1.5e-3, eps=1e-5, fused=(device.type == "cuda"))
    critic_opt = torch.optim.AdamW(layer1.critic_parameters(), lr=2.2e-3, eps=1e-5, fused=(device.type == "cuda"))

    env.reset_all(0, 0)
    arch0 = np.zeros(B, dtype=np.uint8)
    for _ in range(120):
        wc = env.get_war_clock()
        if np.all(wc["war_active"] == 1):
            break
        env.apply_macro_archetype(0, arch0)
        env.apply_macro_archetype(1, arch0)
        env.step_peace_days(28)

    b_ag = torch.empty((steps_per_round, 2 * B, H, W, Fp + 1), dtype=torch.bfloat16, device=device)
    b_cg = torch.empty((steps_per_round, 2 * B, H, W, Fp + 1), dtype=torch.bfloat16, device=device)
    b_ur = torch.empty((steps_per_round, 2 * B, U_s, Fp), dtype=torch.bfloat16, device=device)
    b_nr = torch.empty((steps_per_round, 2 * B, U_s, D, Fp), dtype=torch.bfloat16, device=device)
    b_uc = torch.empty((steps_per_round, 2 * B, U_s), dtype=torch.int16, device=device)
    b_nc = torch.empty((steps_per_round, 2 * B, U_s, D), dtype=torch.int16, device=device)
    b_uf = torch.empty((steps_per_round, 2 * B, U_s, Fu), dtype=torch.bfloat16, device=device)
    b_up = torch.empty((steps_per_round, 2 * B, U_s), dtype=torch.int32, device=device)
    b_ut = torch.empty((steps_per_round, 2 * B, U_s), dtype=torch.uint8, device=device)
    b_ua = torch.empty((steps_per_round, 2 * B, U_s), dtype=torch.uint8, device=device)
    b_am = torch.empty((steps_per_round, 2 * B, U_s, A), dtype=torch.uint8, device=device)
    b_sid = torch.empty((steps_per_round, 2 * B), dtype=torch.float32, device=device)
    b_ctx = torch.empty((steps_per_round, 2 * B, 3), dtype=torch.float32, device=device)
    b_act = torch.empty((steps_per_round, 2 * B, U_s), dtype=torch.uint8, device=device)
    b_rew = torch.empty((steps_per_round, 2 * B), dtype=torch.float32, device=device)
    b_done = torch.empty((steps_per_round, 2 * B), dtype=torch.float32, device=device)

    neutral_dir = torch.full((minibatch_size, 2, 16, 24), 0.5, dtype=torch.float32, device=device)
    eai_dir = torch.full((512, 2, 16, 24), 0.5, dtype=torch.float32, device=device)
    eai_ctx = torch.tensor([[1.0, 1.0, 0.15]], dtype=torch.float32, device=device)

    for r in range(1, rounds + 1):
        for s in range(steps_per_round):
            ob = obs_b.build_v6(env.get_compact_state(), sides=(0, 1))
            mob = torch.from_numpy(env.get_macro_obs_both()).to(device, non_blocking=True)
            ag = env.get_bot_actions(0)
            ap = env.get_bot_actions(1)
            b_ag[s] = ob["actor_grid"]
            b_cg[s] = ob["critic_grid"]
            b_ur[s] = ob["u_raw"]
            b_nr[s] = ob["nb_raw"]
            b_uc[s] = ob["u_cell"]
            b_nc[s] = ob["nb_cell"]
            b_uf[s] = ob["unit_feats"]
            b_up[s] = ob["unit_provs"]
            b_ut[s] = ob["unit_target_slot"]
            b_ua[s] = ob["unit_alive"]
            b_am[s] = ob["action_mask"]
            b_sid[s] = ob["side_id"]
            b_ctx[s] = extract_ctx3(mob)
            b_act[s, :B] = obs_b.pack_actions(torch.from_numpy(ag).to(device, non_blocking=True), 0)
            b_act[s, B:] = obs_b.pack_actions(torch.from_numpy(ap).to(device, non_blocking=True), 1)
            res = env.step_both(ag, ap)
            b_rew[s, :B] = torch.from_numpy(res["reward_ger"]).to(device, non_blocking=True)
            b_rew[s, B:] = torch.from_numpy(res["reward_pol"]).to(device, non_blocking=True)
            dt_t = torch.from_numpy(res["done"].astype(np.float32)).to(device, non_blocking=True)
            b_done[s, :B] = dt_t
            b_done[s, B:] = dt_t

        rets = torch.zeros_like(b_rew)
        run_ret = torch.zeros(2 * B, device=device)
        for s in reversed(range(steps_per_round)):
            run_ret = b_rew[s] + gamma * (1.0 - b_done[s]) * run_ret
            rets[s] = run_ret
        ret_norm.update(rets)

        flat_n = steps_per_round * 2 * B
        f_ag = b_ag.reshape(flat_n, H, W, Fp + 1)
        f_cg = b_cg.reshape(flat_n, H, W, Fp + 1)
        f_ur = b_ur.reshape(flat_n, U_s, Fp)
        f_nr = b_nr.reshape(flat_n, U_s, D, Fp)
        f_uc = b_uc.reshape(flat_n, U_s)
        f_nc = b_nc.reshape(flat_n, U_s, D)
        f_uf = b_uf.reshape(flat_n, U_s, Fu)
        f_up = b_up.reshape(flat_n, U_s)
        f_ut = b_ut.reshape(flat_n, U_s)
        f_ua = b_ua.reshape(flat_n, U_s)
        f_am = b_am.reshape(flat_n, U_s, A)
        f_sid = b_sid.reshape(flat_n)
        f_ctx = b_ctx.reshape(flat_n, 3)
        f_act = b_act.reshape(flat_n, U_s).long()
        f_ret_n = ret_norm.normalize(rets.reshape(flat_n))

        layer1.train()
        ce_acc = torch.zeros((), device=device)
        acc_acc = torch.zeros((), device=device)
        eai_accs: list[float] = []
        n_mb = 0
        for _ in range(2):
            perm = torch.randperm(flat_n, device=device)
            for start in range(0, flat_n, minibatch_size):
                mb = perm[start : start + minibatch_size]
                mlen = mb.shape[0]
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits, _ = layer1.actor_logits_and_sr(
                        f_ag[mb], f_ur[mb], f_nr[mb], f_uc[mb], f_nc[mb],
                        f_uf[mb], f_up[mb], f_ut[mb], f_am[mb], f_sid[mb],
                        neutral_dir[:mlen], f_ctx[mb],
                    )
                    val = layer1.critic_value_fast(f_cg[mb], f_sid[mb])
                target_legal = f_am[mb].gather(-1, f_act[mb].unsqueeze(-1)).squeeze(-1) == 1
                alive = (f_ua[mb] == 1) & target_legal
                if not alive.any():
                    continue
                l_flat = logits[alive]
                y_flat = f_act[mb][alive]
                log_p = F.log_softmax(l_flat, dim=-1)
                ent_v = -(log_p.exp() * log_p.clamp_min(-50.0)).sum(dim=-1).mean()
                ce = F.nll_loss(log_p, y_flat)
                actor_loss = ce - 0.03 * ent_v
                critic_loss = 0.5 * ((val - f_ret_n[mb]) ** 2).mean()

                if eai_demos is not None:
                    n_e = eai_demos["actions"].shape[0]
                    eidx = torch.randint(0, n_e, (min(256, n_e),), device=device)
                    elen = eidx.shape[0]
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        el, _ = layer1.actor_logits_and_sr(
                            eai_demos["actor_grid"][eidx], eai_demos["u_raw"][eidx], eai_demos["nb_raw"][eidx],
                            eai_demos["u_cell"][eidx], eai_demos["nb_cell"][eidx], eai_demos["unit_feats"][eidx],
                            eai_demos["unit_provs"][eidx], eai_demos["unit_target_slot"][eidx],
                            eai_demos["action_mask"][eidx], eai_demos["side_id"][eidx],
                            eai_dir[:elen], eai_ctx.expand(elen, 3),
                        )
                    ea = eai_demos["unit_alive"][eidx] == 1
                    if ea.any():
                        el_f = el[ea]
                        ey_f = eai_demos["actions"][eidx][ea]
                        elp = F.log_softmax(el_f, dim=-1)
                        ece = F.nll_loss(elp, ey_f)
                        actor_loss = 0.55 * actor_loss + 0.45 * ece
                        eai_accs.append(float((el_f.argmax(dim=-1) == ey_f).float().mean().item()))

                actor_opt.zero_grad(set_to_none=True)
                critic_opt.zero_grad(set_to_none=True)
                (actor_loss + critic_loss).backward()
                nn.utils.clip_grad_norm_(layer1.actor_parameters(), 1.0)
                nn.utils.clip_grad_norm_(layer1.critic_parameters(), 1.0)
                actor_opt.step()
                critic_opt.step()
                ce_acc += ce.detach()
                acc_acc += (l_flat.argmax(dim=-1) == y_flat).float().mean().detach()
                n_mb += 1
        if r in (1, rounds):
            es = f" | eai_acc={np.mean(eai_accs)*100:.1f}%" if eai_accs else ""
            print(
                f"[L1 BC {r:02d}/{rounds:02d}] ce={(ce_acc/max(n_mb,1)).item():.3f} | "
                f"bot_acc={(acc_acc/max(n_mb,1)).item()*100:.1f}%{es} | elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )


def _step_pool(
    env: me_sim_py.MeVecEnv,
    mode: str,
    rl_country: int,
    a0: np.ndarray,
    sr0: np.ndarray,
    u0: np.ndarray,
    a1: np.ndarray | None,
    sr1: np.ndarray | None,
    u1: np.ndarray | None,
    bot_arch: np.ndarray,
) -> tuple[dict, dict, np.ndarray, dict]:
    if mode == "DUAL_SP":
        res = env.step_dual_mode(a0, sr0, u0, a1, sr1, u1)
    elif mode == "LEAGUE":
        res = (
            env.step_dual_mode(a0, sr0, u0, a1, sr1, u1)
            if rl_country == 0
            else env.step_dual_mode(a1, sr1, u1, a0, sr0, u0)
        )
    else:
        res = env.step_dual_mode_vs_bot(rl_country, a0, sr0, u0, bot_arch)
    return res, env.get_compact_state(), env.get_macro_obs_both(), env.get_macro_masks_both()


@torch.no_grad()
def run_fixed_benchmark_eval(
    eval_env: me_sim_py.MeVecEnv,
    obs_b: GpuObsBuilder,
    layer1: GoalConditionedTacticalNet,
    layer2: TheaterChiefOfStaffNet,
    layer3: GrandStrategyMacroNet,
    device: torch.device,
    use_bf16: bool,
    micro_budget: float,
    eval_war_days: int = 90,
) -> dict[str, float]:
    """
    Objective Fixed-Seed Deterministic Evaluation (Axis MEGA AI vs Full-System Balanced EAI Bot)
    across 8 parallel worlds -> tracks clean, apples-to-apples monotonic convergence curve!
    """
    layer1.eval(); layer2.eval(); layer3.eval()
    B = eval_env.num_envs
    eval_env.reset_all(0, 0)
    eval_env.set_micro_budget(np.full(B, micro_budget, dtype=np.float32), np.ones(B, dtype=np.float32))
    bot_arch = np.zeros(B, dtype=np.uint8)  # Fixed Balanced EAI benchmark opponent

    # Fast-forward peace buildup if 1936 grand scenario
    p37_civ_pct = 0.0
    for pk in range(120):
        wc = eval_env.get_war_clock()
        if np.all(wc["war_active"] == 1):
            break
        mob = torch.from_numpy(eval_env.get_macro_obs_both()[:B]).to(device)
        ms = eval_env.get_macro_masks_both()
        fm = torch.from_numpy(ms["focus_mask"][:B]).to(device)
        tm = torch.from_numpy(ms["tech_mask"][:B]).to(device)
        dm = torch.from_numpy(ms["decision_mask"][:B]).to(device)
        _, wm, fa, ta, da, _, _ = layer3.act(mob, fm, tm, dm, deterministic=True)
        w_np_e = np.ascontiguousarray(wm.cpu().numpy())
        if pk == 20:
            p37_civ_pct = float(w_np_e[:, 0].mean() * 100.0)
        eval_env.apply_full_macro_actions(
            0, w_np_e,
            np.ascontiguousarray(fa.cpu().numpy()),
            np.ascontiguousarray(ta.cpu().numpy()),
            np.ascontiguousarray(da.cpu().numpy()),
        )
        eval_env.apply_macro_archetype(1, bot_arch)
        eval_env.step_peace_days(14)

    n_steps = max(1, (eval_war_days * 24) // eval_env.step_hours)
    tot_rew = np.zeros(B, dtype=np.float64)
    dir_map = torch.full((B, 2, 16, 24), 0.5, dtype=torch.float32, device=device)
    wins = 0
    finished = 0
    enc0_l, enc1_l, caps_l = [], [], []

    for st in range(n_steps):
        if st % 72 == 0:  # Every 12 war days
            mob = torch.from_numpy(eval_env.get_macro_obs_both()[:B]).to(device)
            ms = eval_env.get_macro_masks_both()
            fm = torch.from_numpy(ms["focus_mask"][:B]).to(device)
            tm = torch.from_numpy(ms["tech_mask"][:B]).to(device)
            dm = torch.from_numpy(ms["decision_mask"][:B]).to(device)
            _, wm, fa, ta, da, _, _ = layer3.act(mob, fm, tm, dm, deterministic=True)
            eval_env.apply_full_macro_actions(
                0, np.ascontiguousarray(wm.cpu().numpy()),
                np.ascontiguousarray(fa.cpu().numpy()),
                np.ascontiguousarray(ta.cpu().numpy()),
                np.ascontiguousarray(da.cpu().numpy()),
            )
        ob = obs_b.build_v6(eval_env.get_compact_state(), sides=(0,))
        mob = torch.from_numpy(eval_env.get_macro_obs_both()[:B]).to(device)
        if st % 6 == 0:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, _, dir_map, ap, _, _ = layer2.act(ob["actor_grid"], None, mob, ob["side_id"], deterministic=True)
            dp_np = dir_map.cpu().numpy()
            eval_env.apply_theater_directives(
                0,
                np.ascontiguousarray(dp_np[:, 0].reshape(B, 384)),
                np.ascontiguousarray(dp_np[:, 1].reshape(B, 384)),
                np.ascontiguousarray(ap.cpu().numpy()),
            )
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
        dm_done = res["done"] == 1
        if np.any(dm_done):
            finished += int(np.sum(dm_done))
            wins += int(np.sum(res["winner"][dm_done] == 0))
            enc0_l.extend(res["ep_ger_enc_kills"][dm_done].tolist())
            enc1_l.extend(res["ep_pol_enc_kills"][dm_done].tolist())
            caps_l.extend(res["ep_ger_caps"][dm_done].tolist())

    tel = eval_env.get_grand_telemetry()
    return {
        "score": float(np.mean(tot_rew)),
        "p37_civ": p37_civ_pct,
        "civ": float(np.mean(tel["ger_civ"])),
        "mil": float(np.mean(tel["ger_mil"])),
        "eff": float(np.mean(tel["ger_avg_eff"])) * 100.0,
        "foc": float(np.mean(tel["ger_focuses"])),
        "tech": float(np.mean(tel["ger_techs"])),
        "enc0": float(np.mean(enc0_l)) if enc0_l else 0.0,
        "enc1": float(np.mean(enc1_l)) if enc1_l else 0.0,
        "wr": (wins / finished * 100.0) if finished > 0 else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Magna Europa Full-System 3-Layer MEGA AI RTX 5090 Trainer")
    ap.add_argument("--scenario", type=str, required=True)
    ap.add_argument("--run-name", type=str, default="")
    ap.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--init-v6", type=str, default="", help="Transfer-init Layer 1 ResUNet from a v6 checkpoint")
    ap.add_argument("--init-mega", type=str, default="", help="Transfer-init all 3 layers from another MEGA checkpoint")
    ap.add_argument("--init-l1-l2", type=str, default="", help="Transfer-init ONLY L1+L2 from MEGA ckpt & warmstart fresh L3 (best for 1941->1936 transfer!)")
    ap.add_argument("--eai-demos", type=str, default="")
    ap.add_argument("--eai-aux-coef", type=float, default=0.14)
    ap.add_argument("--eai-aux-until", type=int, default=180)
    ap.add_argument("--log-jsonl", type=str, default="")
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--step-hours", type=int, default=4)
    ap.add_argument("--rollout-steps", type=int, default=24, help="4h tactical steps per rollout (24 = 4 war days)")
    ap.add_argument("--op-interval", type=int, default=6, help="Tactical steps per Layer 2 daily decision (6*4h = 24h)")
    ap.add_argument("--macro-interval", type=int, default=3, help="Wartime updates per Layer 3 macro decision (3*4d = 12 war days)")
    ap.add_argument("--peace-step-days", type=int, default=14, help="Days per Layer 3 macro tick during 1936-1939 peace")
    ap.add_argument("--brain-frac", type=float, default=0.50, help="Fraction of envs running 大脑版 (Human-APM + Battleplan)")
    ap.add_argument("--updates", type=int, default=1200)
    ap.add_argument("--bc-rounds", type=int, default=4)
    ap.add_argument("--bc-steps", type=int, default=8)
    ap.add_argument("--selfplay-start", type=int, default=10)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--grid-h", type=int, default=48)
    ap.add_argument("--grid-w", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3.2e-4)
    ap.add_argument("--macro-lr", type=float, default=2.5e-4)
    ap.add_argument("--op-lr", type=float, default=3.2e-4)
    ap.add_argument("--l2-actor-start", type=int, default=20, help="Critic-warmup updates before unfreezing L2 actor")
    ap.add_argument("--l3-actor-start", type=int, default=80, help="Critic-warmup updates before unfreezing L3 actor")
    ap.add_argument("--eval-every", type=int, default=200, help="Run fixed-seed Brain+Micro eval benchmark every N updates")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch-size", type=int, default=512)
    ap.add_argument("--target-kl", type=float, default=0.035)
    ap.add_argument("--target-kl-l2", type=float, default=0.020)
    ap.add_argument("--target-kl-l3", type=float, default=0.020)
    ap.add_argument("--gamma", type=float, default=0.992)
    ap.add_argument("--gamma-op", type=float, default=0.99)
    ap.add_argument("--gamma-macro", type=float, default=0.9985)
    ap.add_argument("--l3-flush-war-steps", type=int, default=15, help="Wartime macro steps (x12d=180d) accumulated before L3 GAE update")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    assert args.num_envs % 2 == 0 and args.num_envs >= 2
    assert args.rollout_steps % args.op_interval == 0
    run_name = args.run_name.strip() or f"{Path(args.scenario).stem}_mega"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    b_half = args.num_envs // 2

    print(
        f"=== Magna Europa Full-System 3-Layer MEGA AI Trainer [{run_name}] ===\n"
        f"Device : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | bf16={use_bf16}",
        flush=True,
    )

    env0 = me_sim_py.MeVecEnv(args.scenario, num_envs=b_half, step_hours=args.step_hours, seed=args.seed, domain_randomize=True)
    env1 = me_sim_py.MeVecEnv(args.scenario, num_envs=b_half, step_hours=args.step_hours, seed=args.seed + 500_000, domain_randomize=True)
    eval_env = me_sim_py.MeVecEnv(args.scenario, num_envs=8, step_hours=args.step_hours, seed=999_999, domain_randomize=False) if args.eval_every > 0 else None
    envs = [env0, env1]
    graph = env0.get_graph_tensors()
    init_c = env0.get_compact_state()
    uc = init_c["unit_meta"][0, :, 0].copy()
    obs_b = GpuObsBuilder(
        graph, max_days=env0.max_days, max_degree=env0.max_degree,
        grid_h=args.grid_h, grid_w=args.grid_w, unit_countries=uc, device=device,
    )

    N = env0.num_provs
    U_tot = env0.num_units
    U_s = obs_b.u_side if obs_b.compact_units else U_tot
    D = env0.max_degree
    A = D + 1
    R = env0.num_regions
    Fp = env0.prov_feat_dim
    Fu = env0.unit_feat_dim
    Fm = env0.macro_feat_dim
    Fc = env0.macro_cont_dim
    Nf = env0.num_focuses
    Nt = env0.num_techs
    Nd = env0.num_decisions
    B = args.num_envs
    T = args.rollout_steps
    T_op = T // args.op_interval
    H, W = args.grid_h, args.grid_w

    assert Fm == MACRO_FEAT_DIM and Fc == MACRO_CONT_DIM and Nf == NUM_FOCUSES and Nt == NUM_TECHS and Nd == NUM_DECISIONS

    print(
        f"Theater: {N:,} provs ({H}x{W}) | {U_tot} unit slots -> {U_s}/side | {R} air regions | max_days={env0.max_days}\n"
        f"Systems: Macro={Fm}d | Focus={Nf} | Tech={Nt} | Laws/Adv/Doc={Nd} | Build=6 | ProdLines=8 | Recruit=3\n"
        f"Config : envs={B} (2x{b_half}) | peace_tick={args.peace_step_days}d | Brain={args.brain_frac*100:.0f}% / Micro={(1-args.brain_frac)*100:.0f}%",
        flush=True,
    )

    nb_table = torch.from_numpy(graph["neighbor_table"])
    nb_attr = torch.from_numpy(graph["neighbor_attr"])
    prov_xy = torch.from_numpy(graph["prov_xy"])

    layer3 = GrandStrategyMacroNet(macro_dim=Fm, hidden_dim=256, num_focuses=Nf, num_techs=Nt, num_decisions=Nd).to(device)
    layer2 = TheaterChiefOfStaffNet(prov_feat_dim=Fp, num_regions=R, macro_dim=Fm, base_ch=32).to(device)
    layer1 = GoalConditionedTacticalNet(
        prov_feat_dim=Fp, unit_feat_dim=Fu, neighbor_table=nb_table, neighbor_attr=nb_attr,
        prov_xy=prov_xy, hidden_dim=args.hidden_dim, grid_h=H, grid_w=W,
    ).to(device)

    p3 = sum(p.numel() for p in layer3.parameters())
    p2 = sum(p.numel() for p in layer2.parameters())
    p1 = sum(p.numel() for p in layer1.parameters())
    print(f"MEGA AI: L3_FullMacro={p3:,} | L2_Theater={p2:,} | L1_Tactical={p1:,} (total={p1+p2+p3:,} params)", flush=True)

    l1_a_opt = torch.optim.AdamW(layer1.actor_parameters(), lr=args.lr, eps=1e-5, fused=(device.type == "cuda"))
    l1_c_opt = torch.optim.AdamW(layer1.critic_parameters(), lr=args.lr * 2.0, eps=1e-5, fused=(device.type == "cuda"))
    l2_a_opt = torch.optim.AdamW(layer2.actor_parameters(), lr=args.op_lr, eps=1e-5, fused=(device.type == "cuda"))
    l2_c_opt = torch.optim.AdamW(layer2.critic_parameters(), lr=args.op_lr * 2.0, eps=1e-5, fused=(device.type == "cuda"))
    # Strictly isolated optimizers for `peace_branch` and `war_branch` (zero AdamW weight-decay drift during inactive phase!)
    l3_p_opt = torch.optim.AdamW(layer3.peace_branch.parameters(), lr=args.macro_lr, eps=1e-5, weight_decay=0.0, fused=(device.type == "cuda"))
    l3_w_opt = torch.optim.AdamW(layer3.war_branch.parameters(), lr=args.macro_lr, eps=1e-5, weight_decay=0.0, fused=(device.type == "cuda"))
    l3_c_opt = torch.optim.AdamW(layer3.critic_parameters(), lr=args.macro_lr * 2.0, eps=1e-5, fused=(device.type == "cuda"))

    l1_rn = RunningReturnNorm(init_std=5.0, momentum=0.08)
    l2_rn = RunningReturnNorm(init_std=8.0, momentum=0.08)
    l3_rn = RunningReturnNorm(init_std=15.0, momentum=0.08)

    start_update = 1
    resumed = False
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        if ck.get("arch") == "mega_fullsys_v3" and ck.get("grid_h") == H and ck.get("grid_w") == W and ck.get("num_regions") == R:
            layer1.load_state_dict(ck["layer1"])
            layer2.load_state_dict(ck["layer2"])
            layer3.load_state_dict(ck["layer3"])
            for k, opt in (
                ("l1_a_opt", l1_a_opt), ("l1_c_opt", l1_c_opt),
                ("l2_a_opt", l2_a_opt), ("l2_c_opt", l2_c_opt),
                ("l3_p_opt", l3_p_opt), ("l3_w_opt", l3_w_opt), ("l3_c_opt", l3_c_opt),
            ):
                if k in ck:
                    opt.load_state_dict(ck[k])
            start_update = ck.get("update", 0) + 1
            resumed = True
            print(f"Resumed Full-System MEGA checkpoint {args.resume} at update {start_update}", flush=True)
    elif args.init_mega and os.path.exists(args.init_mega):
        ck = torch.load(args.init_mega, map_location=device, weights_only=False)
        skip_b = {"grid_idx", "out_grid_idx", "grid_inv", "nb_idx", "nb_attr", "prov_op_cell"}
        copied_total = 0
        for mod, key in ((layer1, "layer1"), (layer2, "layer2"), (layer3, "layer3")):
            cur = mod.state_dict()
            src = ck.get(key, {})
            tr = {k: v for k, v in src.items() if k not in skip_b and k in cur and cur[k].shape == v.shape}
            cur.update(tr)
            mod.load_state_dict(cur)
            copied_total += len(tr)
        print(f"Transfer-initialized {copied_total} tensors across L1/L2/L3 from {args.init_mega} (upd={ck.get('update','?')})", flush=True)
    elif args.init_l1_l2 and os.path.exists(args.init_l1_l2):
        ck = torch.load(args.init_l1_l2, map_location=device, weights_only=False)
        skip_b = {"grid_idx", "out_grid_idx", "grid_inv", "nb_idx", "nb_attr", "prov_op_cell"}
        copied_total = 0
        for mod, key in ((layer1, "layer1"), (layer2, "layer2")):
            cur = mod.state_dict()
            src = ck.get(key, {})
            tr = {k: v for k, v in src.items() if k not in skip_b and k in cur and cur[k].shape == v.shape}
            cur.update(tr)
            mod.load_state_dict(cur)
            copied_total += len(tr)
        print(f"Transfer-initialized {copied_total} tensors across L1/L2 from {args.init_l1_l2} (fresh L3 for 1936->1943 CIV/MIL phasing!)", flush=True)
    elif args.init_v6 and os.path.exists(args.init_v6):
        copied = layer1.load_v6_backbone(args.init_v6, device)
        print(f"Transfer-initialized {copied} Layer-1 backbone tensors from v6 {args.init_v6}", flush=True)

    eai_demos = load_eai_demo_tensors(env0, obs_b, args.eai_demos, 4, 3, device)

    if not resumed:
        if not args.init_mega:
            warmstart_layer3_full_system(env0, layer3, device, steps=110)
        if args.bc_rounds > 0:
            run_l1_bc_warmstart(
                env0, obs_b, layer1, l1_rn, device, use_bf16,
                args.bc_rounds, args.bc_steps, args.minibatch_size, args.gamma, eai_demos=eai_demos,
            )

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_fp = open(args.log_jsonl, "a", encoding="utf-8") if args.log_jsonl else None

    opp_pool: list[tuple[dict, dict, dict]] = [
        (copy.deepcopy(layer1.state_dict()), copy.deepcopy(layer2.state_dict()), copy.deepcopy(layer3.state_dict()))
    ]
    opp_l1 = GoalConditionedTacticalNet(Fp, Fu, nb_table, nb_attr, prov_xy, args.hidden_dim, H, W).to(device).eval()
    opp_l2 = TheaterChiefOfStaffNet(Fp, R, Fm, base_ch=32).to(device).eval()
    opp_l3 = GrandStrategyMacroNet(Fm, 256, Nf, Nt, Nd).to(device).eval()

    # Rollout buffers for Layer 1 (4h Tactical)
    b_ag = torch.empty((2, T, B, H, W, Fp + 1), dtype=torch.bfloat16, device=device)
    b_cg = torch.empty((2, T, B, H, W, Fp + 1), dtype=torch.bfloat16, device=device)
    b_ur = torch.empty((2, T, B, U_s, Fp), dtype=torch.bfloat16, device=device)
    b_nr = torch.empty((2, T, B, U_s, D, Fp), dtype=torch.bfloat16, device=device)
    b_uc = torch.empty((2, T, B, U_s), dtype=torch.int16, device=device)
    b_nc = torch.empty((2, T, B, U_s, D), dtype=torch.int16, device=device)
    b_uf = torch.empty((2, T, B, U_s, Fu), dtype=torch.bfloat16, device=device)
    b_up = torch.empty((2, T, B, U_s), dtype=torch.int32, device=device)
    b_ut = torch.empty((2, T, B, U_s), dtype=torch.uint8, device=device)
    b_ua = torch.empty((2, T, B, U_s), dtype=torch.uint8, device=device)
    b_am = torch.empty((2, T, B, U_s, A), dtype=torch.uint8, device=device)
    b_sid = torch.empty((2, T, B), dtype=torch.float32, device=device)
    b_dir = torch.empty((2, T, B, 2, 16, 24), dtype=torch.float32, device=device)
    b_ctx = torch.empty((2, T, B, 3), dtype=torch.float32, device=device)
    b_act = torch.empty((2, T, B, U_s), dtype=torch.uint8, device=device)
    b_sr = torch.empty((2, T, B, U_s), dtype=torch.uint8, device=device)
    b_lp = torch.empty((2, T, B), dtype=torch.float32, device=device)
    b_val = torch.empty((2, T, B), dtype=torch.float32, device=device)
    b_rew = torch.empty((2, T, B), dtype=torch.float32, device=device)
    b_done = torch.empty((2, T, B), dtype=torch.float32, device=device)

    # Rollout buffers for Layer 2 (24h Operational Chief + Air)
    op_ag = torch.empty((2, T_op, B, H, W, Fp + 1), dtype=torch.bfloat16, device=device)
    op_cg = torch.empty((2, T_op, B, H, W, Fp + 1), dtype=torch.bfloat16, device=device)
    op_mob = torch.empty((2, T_op, B, Fm), dtype=torch.float32, device=device)
    op_sid = torch.empty((2, T_op, B), dtype=torch.float32, device=device)
    op_rdir = torch.empty((2, T_op, B, 2, 16, 24), dtype=torch.float32, device=device)
    op_rair = torch.empty((2, T_op, B, R), dtype=torch.float32, device=device)
    op_lp = torch.empty((2, T_op, B), dtype=torch.float32, device=device)
    op_val = torch.empty((2, T_op, B), dtype=torch.float32, device=device)
    op_rew = torch.empty((2, T_op, B), dtype=torch.float32, device=device)
    op_done = torch.empty((2, T_op, B), dtype=torch.float32, device=device)

    # Canonical `[2, B]` Layer 3 Full-System Macro Trajectory Buffer (Peace + War -> Reversed-Time GAE!)
    mac_obs_buf: list[torch.Tensor] = []
    mac_cont_buf: list[torch.Tensor] = []
    mac_f_buf: list[torch.Tensor] = []
    mac_t_buf: list[torch.Tensor] = []
    mac_d_buf: list[torch.Tensor] = []
    mac_fm_buf: list[torch.Tensor] = []
    mac_tm_buf: list[torch.Tensor] = []
    mac_dm_buf: list[torch.Tensor] = []
    mac_lp_buf: list[torch.Tensor] = []
    mac_val_buf: list[torch.Tensor] = []
    mac_rew_buf: list[torch.Tensor] = []
    mac_done_buf: list[torch.Tensor] = []
    mac_mask_buf: list[torch.Tensor] = []
    mac_step_buf: list[torch.Tensor] = []
    war_mac_since_update = 0

    bot_arch = [
        np.random.randint(0, 5, size=b_half, dtype=np.uint8),
        np.random.randint(0, 5, size=b_half, dtype=np.uint8),
    ]

    for e in envs:
        e.reset_all(0, 0)
        bg, bp = sample_dual_mode_budgets(b_half, args.brain_frac)
        e.set_micro_budget(bg, bp)

    cur_compact = [env0.get_compact_state(), env1.get_compact_state()]
    cur_macro_np = [env0.get_macro_obs_both(), env1.get_macro_obs_both()]
    cur_masks_np = [env0.get_macro_masks_both(), env1.get_macro_masks_both()]
    cur_dir_map = [
        torch.full((2 * b_half, 2, 16, 24), 0.5, dtype=torch.float32, device=device),
        torch.full((2 * b_half, 2, 16, 24), 0.5, dtype=torch.float32, device=device),
    ]
    eai_dir_512 = torch.full((512, 2, 16, 24), 0.5, dtype=torch.float32, device=device)
    eai_ctx_1 = torch.tensor([[1.0, 1.0, 0.15]], dtype=torch.float32, device=device)

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    t_global = time.perf_counter()
    total_agent_steps = 0
    total_sim_hours = 0
    best_score = -1e9
    win_ep_w0, win_ep_w1 = 0, 0
    win_ep_enc0: list[float] = []
    win_ep_enc1: list[float] = []
    win_ep_caps: list[float] = []
    pool_slices = [slice(0, b_half), slice(b_half, B)]

    # --- Accumulate wartime rewards across `macro_interval` rollout windows (default 12 war days) ---
    war_mac_pending_rew = torch.zeros((2, B), dtype=torch.float32, device=device)
    war_mac_pending_done = torch.zeros((2, B), dtype=torch.float32, device=device)
    has_pending_war_mac = False
    # Track early-peace (1936-1938.5) construction split separately so CIV boom is clearly visible in logs!
    last_peace_w_ger: np.ndarray | None = None
    last_w_ger, last_w_pol = None, None

    try:
        for update in range(start_update, args.updates + 1):
            t0 = time.perf_counter()
            frac = (update - 1) / max(args.updates - 1, 1)
            lr_mult = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * frac))
            for pg in l1_a_opt.param_groups: pg["lr"] = args.lr * lr_mult
            for pg in l1_c_opt.param_groups: pg["lr"] = args.lr * 2.0 * lr_mult
            for pg in l2_a_opt.param_groups: pg["lr"] = args.op_lr * lr_mult
            for pg in l2_c_opt.param_groups: pg["lr"] = args.op_lr * 2.0 * lr_mult
            for pg in l3_p_opt.param_groups: pg["lr"] = args.macro_lr * lr_mult
            for pg in l3_w_opt.param_groups: pg["lr"] = args.macro_lr * lr_mult
            for pg in l3_c_opt.param_groups: pg["lr"] = args.macro_lr * 2.0 * lr_mult

            if update % 10 == 1:
                for e in envs:
                    bg, bp = sample_dual_mode_budgets(b_half, args.brain_frac)
                    e.set_micro_budget(bg, bp)

            use_sp = update >= args.selfplay_start
            if not use_sp:
                mode, dual_side, rl_c = "VS_BOT", False, 0 if (update % 4 != 0) else 1
            elif update % 6 == 0:
                mode, dual_side, rl_c = "VS_BOT", False, 0 if ((update // 6) % 2 == 1) else 1
            elif update % 6 == 3:
                mode, dual_side, rl_c = "LEAGUE", False, 0 if ((update // 6) % 2 == 0) else 1
                s1, s2, s3 = random.choice(opp_pool)
                opp_l1.load_state_dict(s1); opp_l2.load_state_dict(s2); opp_l3.load_state_dict(s3)
            else:
                mode, dual_side, rl_c = "DUAL_SP", True, 0
            opp_c = 1 - rl_c

            layer1.eval(); layer2.eval(); layer3.eval()

            # --- PHASE 0: Fast-forward 1936->1939.8 Peace Buildup (Full Focus/Tech/Laws/Construction/ProdLines!) ---
            peace_steps_run = 0
            while peace_steps_run < 120:
                was_peace_np = [envs[p].get_war_clock()["war_active"] == 0 for p in (0, 1)]
                if not (np.any(was_peace_np[0]) or np.any(was_peace_np[1])):
                    break
                peace_steps_run += 1
                p_obs = torch.zeros((2, B, Fm), dtype=torch.float32, device=device)
                p_cont = torch.zeros((2, B, Fc), dtype=torch.float32, device=device)
                p_f = torch.zeros((2, B), dtype=torch.uint8, device=device)
                p_t = torch.zeros((2, B), dtype=torch.uint8, device=device)
                p_d = torch.zeros((2, B), dtype=torch.uint8, device=device)
                p_fm = torch.zeros((2, B, Nf), dtype=torch.uint8, device=device)
                p_tm = torch.zeros((2, B, Nt), dtype=torch.uint8, device=device)
                p_dm = torch.zeros((2, B, Nd), dtype=torch.uint8, device=device)
                p_lp = torch.zeros((2, B), dtype=torch.float32, device=device)
                p_val = torch.zeros((2, B), dtype=torch.float32, device=device)
                p_rew = torch.zeros((2, B), dtype=torch.float32, device=device)
                p_done = torch.zeros((2, B), dtype=torch.float32, device=device)
                p_mask = torch.zeros((2, B), dtype=torch.float32, device=device)
                p_step = torch.zeros((2, B), dtype=torch.float32, device=device)

                for p in (0, 1):
                    sl = pool_slices[p]
                    wp_t = torch.from_numpy(was_peace_np[p].astype(np.float32)).to(device)
                    mob_t = torch.from_numpy(envs[p].get_macro_obs_both()).to(device)
                    ms = envs[p].get_macro_masks_both()
                    fm_t = torch.from_numpy(ms["focus_mask"]).to(device)
                    tm_t = torch.from_numpy(ms["tech_mask"]).to(device)
                    dm_t = torch.from_numpy(ms["decision_mask"]).to(device)
                    p_obs[0, sl], p_obs[1, sl] = mob_t[:b_half], mob_t[b_half:]
                    p_fm[0, sl], p_fm[1, sl] = fm_t[:b_half], fm_t[b_half:]
                    p_tm[0, sl], p_tm[1, sl] = tm_t[:b_half], tm_t[b_half:]
                    p_dm[0, sl], p_dm[1, sl] = dm_t[:b_half], dm_t[b_half:]
                    p_step[0, sl] = wp_t
                    p_step[1, sl] = wp_t

                    if dual_side:
                        rc, wm, fa, ta, da, lpm, valm = layer3.act(mob_t, fm_t, tm_t, dm_t)
                        val_raw = l3_rn.denormalize(valm)
                        w_np = np.ascontiguousarray(wm.cpu().numpy())
                        fa_np = np.ascontiguousarray(fa.cpu().numpy())
                        ta_np = np.ascontiguousarray(ta.cpu().numpy())
                        da_np = np.ascontiguousarray(da.cpu().numpy())
                        envs[p].apply_full_macro_actions(0, np.ascontiguousarray(w_np[:b_half]), np.ascontiguousarray(fa_np[:b_half]), np.ascontiguousarray(ta_np[:b_half]), np.ascontiguousarray(da_np[:b_half]))
                        envs[p].apply_full_macro_actions(1, np.ascontiguousarray(w_np[b_half:]), np.ascontiguousarray(fa_np[b_half:]), np.ascontiguousarray(ta_np[b_half:]), np.ascontiguousarray(da_np[b_half:]))
                        if peace_steps_run == 20:
                            last_peace_w_ger = w_np[:b_half].mean(axis=0)
                        pres = envs[p].step_peace_days(args.peace_step_days)
                        p_cont[0, sl], p_cont[1, sl] = rc[:b_half], rc[b_half:]
                        p_f[0, sl], p_f[1, sl] = fa[:b_half], fa[b_half:]
                        p_t[0, sl], p_t[1, sl] = ta[:b_half], ta[b_half:]
                        p_d[0, sl], p_d[1, sl] = da[:b_half], da[b_half:]
                        p_lp[0, sl], p_lp[1, sl] = lpm[:b_half], lpm[b_half:]
                        p_val[0, sl], p_val[1, sl] = val_raw[:b_half], val_raw[b_half:]
                        p_rew[0, sl] = torch.from_numpy(pres["reward_ger"]).to(device)
                        p_rew[1, sl] = torch.from_numpy(pres["reward_pol"]).to(device)
                        p_mask[0, sl] = wp_t
                        p_mask[1, sl] = wp_t
                    else:
                        sl_m = slice(0, b_half) if rl_c == 0 else slice(b_half, 2 * b_half)
                        sl_o = slice(b_half, 2 * b_half) if rl_c == 0 else slice(0, b_half)
                        rc, wm, fa, ta, da, lpm, valm = layer3.act(mob_t[sl_m], fm_t[sl_m], tm_t[sl_m], dm_t[sl_m])
                        val_o = layer3.critic_value(mob_t[sl_o])
                        w_np_p = np.ascontiguousarray(wm.cpu().numpy())
                        envs[p].apply_full_macro_actions(
                            rl_c,
                            w_np_p,
                            np.ascontiguousarray(fa.cpu().numpy()),
                            np.ascontiguousarray(ta.cpu().numpy()),
                            np.ascontiguousarray(da.cpu().numpy()),
                        )
                        if rl_c == 0 and peace_steps_run == 20:
                            last_peace_w_ger = w_np_p.mean(axis=0)
                        if mode == "LEAGUE":
                            _, wo, ofa, ota, oda, _, _ = opp_l3.act(mob_t[sl_o], fm_t[sl_o], tm_t[sl_o], dm_t[sl_o])
                            envs[p].apply_full_macro_actions(
                                opp_c,
                                np.ascontiguousarray(wo.cpu().numpy()),
                                np.ascontiguousarray(ofa.cpu().numpy()),
                                np.ascontiguousarray(ota.cpu().numpy()),
                                np.ascontiguousarray(oda.cpu().numpy()),
                            )
                        else:
                            envs[p].apply_macro_archetype(opp_c, bot_arch[p])
                        pres = envs[p].step_peace_days(args.peace_step_days)
                        p_cont[rl_c, sl] = rc
                        p_f[rl_c, sl], p_t[rl_c, sl], p_d[rl_c, sl] = fa, ta, da
                        p_lp[rl_c, sl] = lpm
                        p_val[rl_c, sl] = l3_rn.denormalize(valm)
                        p_val[opp_c, sl] = l3_rn.denormalize(val_o)
                        p_rew[0, sl] = torch.from_numpy(pres["reward_ger"]).to(device)
                        p_rew[1, sl] = torch.from_numpy(pres["reward_pol"]).to(device)
                        p_mask[rl_c, sl] = wp_t
                    total_sim_hours += int(np.sum(was_peace_np[p])) * args.peace_step_days * 24

                mac_obs_buf.append(p_obs); mac_cont_buf.append(p_cont)
                mac_f_buf.append(p_f); mac_t_buf.append(p_t); mac_d_buf.append(p_d)
                mac_fm_buf.append(p_fm); mac_tm_buf.append(p_tm); mac_dm_buf.append(p_dm)
                mac_lp_buf.append(p_lp); mac_val_buf.append(p_val)
                mac_rew_buf.append(p_rew); mac_done_buf.append(p_done)
                mac_mask_buf.append(p_mask); mac_step_buf.append(p_step)

            if peace_steps_run > 0:
                cur_compact = [env0.get_compact_state(), env1.get_compact_state()]
                cur_macro_np = [env0.get_macro_obs_both(), env1.get_macro_obs_both()]
                cur_masks_np = [env0.get_macro_masks_both(), env1.get_macro_masks_both()]

            # --- PHASE 1: Layer 3 Full-System Wartime Macro Decision (every `macro_interval` updates = 12 war days!) ---
            # Prevents noisy 4-day MIL line churn so production efficiency climbs realistically to 70-95%!
            do_war_mac = (not has_pending_war_mac) or (update % args.macro_interval == 1) or (peace_steps_run > 0)
            if do_war_mac:
                if has_pending_war_mac:
                    # Close out the previous wartime macro decision with its accumulated 12-day war reward!
                    mac_rew_buf[-1] = war_mac_pending_rew.clone()
                    mac_done_buf[-1] = war_mac_pending_done.clone()
                    war_mac_pending_rew.zero_()
                    war_mac_pending_done.zero_()
                    war_mac_since_update += 1

                w_obs = torch.zeros((2, B, Fm), dtype=torch.float32, device=device)
                w_cont = torch.zeros((2, B, Fc), dtype=torch.float32, device=device)
                w_f = torch.zeros((2, B), dtype=torch.uint8, device=device)
                w_t = torch.zeros((2, B), dtype=torch.uint8, device=device)
                w_d = torch.zeros((2, B), dtype=torch.uint8, device=device)
                w_fm = torch.zeros((2, B, Nf), dtype=torch.uint8, device=device)
                w_tm = torch.zeros((2, B, Nt), dtype=torch.uint8, device=device)
                w_dm = torch.zeros((2, B, Nd), dtype=torch.uint8, device=device)
                w_lp = torch.zeros((2, B), dtype=torch.float32, device=device)
                w_val = torch.zeros((2, B), dtype=torch.float32, device=device)
                w_mask = torch.zeros((2, B), dtype=torch.float32, device=device)
                w_step = torch.ones((2, B), dtype=torch.float32, device=device)

                for p in (0, 1):
                    sl = pool_slices[p]
                    mob_t = torch.from_numpy(cur_macro_np[p]).to(device)
                    fm_t = torch.from_numpy(cur_masks_np[p]["focus_mask"]).to(device)
                    tm_t = torch.from_numpy(cur_masks_np[p]["tech_mask"]).to(device)
                    dm_t = torch.from_numpy(cur_masks_np[p]["decision_mask"]).to(device)
                    w_obs[0, sl], w_obs[1, sl] = mob_t[:b_half], mob_t[b_half:]
                    w_fm[0, sl], w_fm[1, sl] = fm_t[:b_half], fm_t[b_half:]
                    w_tm[0, sl], w_tm[1, sl] = tm_t[:b_half], tm_t[b_half:]
                    w_dm[0, sl], w_dm[1, sl] = dm_t[:b_half], dm_t[b_half:]

                    if dual_side:
                        rc, wm, fa, ta, da, lpm, valm = layer3.act(mob_t, fm_t, tm_t, dm_t)
                        val_raw = l3_rn.denormalize(valm)
                        w_np = np.ascontiguousarray(wm.cpu().numpy())
                        fa_np = np.ascontiguousarray(fa.cpu().numpy())
                        ta_np = np.ascontiguousarray(ta.cpu().numpy())
                        da_np = np.ascontiguousarray(da.cpu().numpy())
                        envs[p].apply_full_macro_actions(0, np.ascontiguousarray(w_np[:b_half]), np.ascontiguousarray(fa_np[:b_half]), np.ascontiguousarray(ta_np[:b_half]), np.ascontiguousarray(da_np[:b_half]))
                        envs[p].apply_full_macro_actions(1, np.ascontiguousarray(w_np[b_half:]), np.ascontiguousarray(fa_np[b_half:]), np.ascontiguousarray(ta_np[b_half:]), np.ascontiguousarray(da_np[b_half:]))
                        if peace_steps_run == 20:
                            last_peace_w_ger = w_np[:b_half].mean(axis=0)
                        last_w_ger = w_np[:b_half].mean(axis=0)
                        last_w_pol = w_np[b_half:].mean(axis=0)
                        w_cont[0, sl], w_cont[1, sl] = rc[:b_half], rc[b_half:]
                        w_f[0, sl], w_f[1, sl] = fa[:b_half], fa[b_half:]
                        w_t[0, sl], w_t[1, sl] = ta[:b_half], ta[b_half:]
                        w_d[0, sl], w_d[1, sl] = da[:b_half], da[b_half:]
                        w_lp[0, sl], w_lp[1, sl] = lpm[:b_half], lpm[b_half:]
                        w_val[0, sl], w_val[1, sl] = val_raw[:b_half], val_raw[b_half:]
                        w_mask[0, sl] = 1.0
                        w_mask[1, sl] = 1.0
                    else:
                        sl_m = slice(0, b_half) if rl_c == 0 else slice(b_half, 2 * b_half)
                        sl_o = slice(b_half, 2 * b_half) if rl_c == 0 else slice(0, b_half)
                        rc, wm, fa, ta, da, lpm, valm = layer3.act(mob_t[sl_m], fm_t[sl_m], tm_t[sl_m], dm_t[sl_m])
                        val_o = layer3.critic_value(mob_t[sl_o])
                        w_np = np.ascontiguousarray(wm.cpu().numpy())
                        envs[p].apply_full_macro_actions(
                            rl_c, w_np,
                            np.ascontiguousarray(fa.cpu().numpy()),
                            np.ascontiguousarray(ta.cpu().numpy()),
                            np.ascontiguousarray(da.cpu().numpy()),
                        )
                        if rl_c == 0: last_w_ger = w_np.mean(axis=0)
                        else: last_w_pol = w_np.mean(axis=0)
                        if mode == "LEAGUE":
                            _, wo, ofa, ota, oda, _, _ = opp_l3.act(mob_t[sl_o], fm_t[sl_o], tm_t[sl_o], dm_t[sl_o])
                            envs[p].apply_full_macro_actions(
                                opp_c,
                                np.ascontiguousarray(wo.cpu().numpy()),
                                np.ascontiguousarray(ofa.cpu().numpy()),
                                np.ascontiguousarray(ota.cpu().numpy()),
                                np.ascontiguousarray(oda.cpu().numpy()),
                            )
                        else:
                            envs[p].apply_macro_archetype(opp_c, bot_arch[p])
                        w_cont[rl_c, sl] = rc
                        w_f[rl_c, sl], w_t[rl_c, sl], w_d[rl_c, sl] = fa, ta, da
                        w_lp[rl_c, sl] = lpm
                        w_val[rl_c, sl] = l3_rn.denormalize(valm)
                        w_val[opp_c, sl] = l3_rn.denormalize(val_o)
                        w_mask[rl_c, sl] = 1.0

                mac_obs_buf.append(w_obs); mac_cont_buf.append(w_cont)
                mac_f_buf.append(w_f); mac_t_buf.append(w_t); mac_d_buf.append(w_d)
                mac_fm_buf.append(w_fm); mac_tm_buf.append(w_tm); mac_dm_buf.append(w_dm)
                mac_lp_buf.append(w_lp); mac_val_buf.append(w_val)
                mac_rew_buf.append(torch.zeros((2, B), dtype=torch.float32, device=device))
                mac_done_buf.append(torch.zeros((2, B), dtype=torch.float32, device=device))
                mac_mask_buf.append(w_mask); mac_step_buf.append(w_step)
                has_pending_war_mac = True

            # --- PHASE 2 + 3: Coupled Daily Layer 2 + 4h Dual-Mode Layer 1 Rollout ---
            ep_w0, ep_w1 = 0, 0
            ep_enc0, ep_enc1, ep_days_l, ep_gmil, ep_pmil, ep_gcaps = [], [], [], [], [], []
            op_rew.zero_()
            op_done.zero_()
            war_rew_both = torch.zeros((2, B), dtype=torch.float32, device=device)
            war_done_both = torch.zeros((2, B), dtype=torch.float32, device=device)
            n_slots = 2 if dual_side else 1

            def record_res(res: dict, step_idx: int, sl: slice, p_idx: int) -> None:
                nonlocal ep_w0, ep_w1, win_ep_w0, win_ep_w1
                oi = step_idx // args.op_interval
                dt_t = torch.from_numpy(res["done"].astype(np.float32)).to(device, non_blocking=True)
                rg = torch.from_numpy(res["reward_ger"]).to(device, non_blocking=True)
                rp = torch.from_numpy(res["reward_pol"]).to(device, non_blocking=True)
                war_rew_both[0, sl] += rg
                war_rew_both[1, sl] += rp
                war_done_both[0, sl] = torch.maximum(war_done_both[0, sl], dt_t)
                war_done_both[1, sl] = torch.maximum(war_done_both[1, sl], dt_t)
                if dual_side:
                    b_rew[0, step_idx, sl] = rg
                    b_rew[1, step_idx, sl] = rp
                    b_done[0, step_idx, sl] = dt_t
                    b_done[1, step_idx, sl] = dt_t
                    op_rew[0, oi, sl] += rg
                    op_rew[1, oi, sl] += rp
                    op_done[0, oi, sl] = torch.maximum(op_done[0, oi, sl], dt_t)
                    op_done[1, oi, sl] = torch.maximum(op_done[1, oi, sl], dt_t)
                else:
                    rt = rg if rl_c == 0 else rp
                    b_rew[0, step_idx, sl] = rt
                    b_done[0, step_idx, sl] = dt_t
                    op_rew[0, oi, sl] += rt
                    op_done[0, oi, sl] = torch.maximum(op_done[0, oi, sl], dt_t)
                dm = res["done"] == 1
                if np.any(dm):
                    n_fin = int(np.sum(dm))
                    bot_arch[p_idx][dm] = np.random.randint(0, 5, size=n_fin, dtype=np.uint8)
                    w = res["winner"][dm]
                    c0 = int(np.sum(w == 0))
                    c1 = int(np.sum(w == 1))
                    ep_w0 += c0; ep_w1 += c1
                    win_ep_w0 += c0; win_ep_w1 += c1
                    e0_l = res["ep_ger_enc_kills"][dm].tolist()
                    e1_l = res["ep_pol_enc_kills"][dm].tolist()
                    gc_l = res["ep_ger_caps"][dm].tolist()
                    ep_enc0.extend(e0_l); win_ep_enc0.extend(e0_l)
                    ep_enc1.extend(e1_l); win_ep_enc1.extend(e1_l)
                    ep_days_l.extend(res["ep_days"][dm].tolist())
                    ep_gmil.extend(res["ep_ger_mil"][dm].tolist())
                    ep_pmil.extend(res["ep_pol_mil"][dm].tolist())
                    ep_gcaps.extend(gc_l); win_ep_caps.extend(gc_l)

            pending: list[concurrent.futures.Future | None] = [None, None]
            for step in range(T):
                is_op_step = (step % args.op_interval) == 0
                oi = step // args.op_interval

                for p in (0, 1):
                    sl = pool_slices[p]
                    if pending[p] is not None:
                        res_prev, cur_compact[p], cur_macro_np[p], cur_masks_np[p] = pending[p].result()
                        record_res(res_prev, step - 1, sl, p)

                    mob_both = torch.from_numpy(cur_macro_np[p]).to(device, non_blocking=True)

                    if dual_side:
                        ob = obs_b.build_v6(cur_compact[p], sides=(0, 1))
                        if is_op_step:
                            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                rd, ra, dp, ap_p, olp, oval_n = layer2.act(
                                    ob["actor_grid"], ob["critic_grid"], mob_both, ob["side_id"]
                                )
                            cur_dir_map[p] = dp
                            oval_raw = l2_rn.denormalize(oval_n)
                            dp_np = dp.cpu().numpy()
                            ap_np = ap_p.cpu().numpy()
                            envs[p].apply_theater_directives(
                                0,
                                np.ascontiguousarray(dp_np[:b_half, 0].reshape(b_half, 384)),
                                np.ascontiguousarray(dp_np[:b_half, 1].reshape(b_half, 384)),
                                np.ascontiguousarray(ap_np[:b_half]),
                            )
                            envs[p].apply_theater_directives(
                                1,
                                np.ascontiguousarray(dp_np[b_half:, 0].reshape(b_half, 384)),
                                np.ascontiguousarray(dp_np[b_half:, 1].reshape(b_half, 384)),
                                np.ascontiguousarray(ap_np[b_half:]),
                            )
                            for s_idx, b_sl in ((0, slice(0, b_half)), (1, slice(b_half, 2 * b_half))):
                                op_ag[s_idx, oi, sl] = ob["actor_grid"][b_sl]
                                op_cg[s_idx, oi, sl] = ob["critic_grid"][b_sl]
                                op_mob[s_idx, oi, sl] = mob_both[b_sl]
                                op_sid[s_idx, oi, sl] = ob["side_id"][b_sl]
                                op_rdir[s_idx, oi, sl] = rd[b_sl]
                                op_rair[s_idx, oi, sl] = ra[b_sl]
                                op_lp[s_idx, oi, sl] = olp[b_sl]
                                op_val[s_idx, oi, sl] = oval_raw[b_sl]

                        ctx3 = extract_ctx3(mob_both)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            acts_c, sr_c, urg_c, em_c, lp_c, val_n_c = layer1.act_fast(
                                ob["actor_grid"], ob["u_raw"], ob["nb_raw"], ob["u_cell"], ob["nb_cell"],
                                ob["unit_feats"], ob["unit_provs"], ob["unit_target_slot"], ob["unit_alive"],
                                ob["action_mask"], ob["side_id"], cur_dir_map[p], ctx3, critic_grid=ob["critic_grid"],
                            )
                        val_raw_c = l1_rn.denormalize(val_n_c)
                        for s_idx, b_sl in ((0, slice(0, b_half)), (1, slice(b_half, 2 * b_half))):
                            b_ag[s_idx, step, sl] = ob["actor_grid"][b_sl]
                            b_cg[s_idx, step, sl] = ob["critic_grid"][b_sl]
                            b_ur[s_idx, step, sl] = ob["u_raw"][b_sl]
                            b_nr[s_idx, step, sl] = ob["nb_raw"][b_sl]
                            b_uc[s_idx, step, sl] = ob["u_cell"][b_sl]
                            b_nc[s_idx, step, sl] = ob["nb_cell"][b_sl]
                            b_uf[s_idx, step, sl] = ob["unit_feats"][b_sl]
                            b_up[s_idx, step, sl] = ob["unit_provs"][b_sl]
                            b_ut[s_idx, step, sl] = ob["unit_target_slot"][b_sl]
                            b_ua[s_idx, step, sl] = em_c[b_sl]
                            b_am[s_idx, step, sl] = ob["action_mask"][b_sl]
                            b_sid[s_idx, step, sl] = ob["side_id"][b_sl]
                            b_dir[s_idx, step, sl] = cur_dir_map[p][b_sl]
                            b_ctx[s_idx, step, sl] = ctx3[b_sl]
                            b_act[s_idx, step, sl] = acts_c[b_sl]
                            b_sr[s_idx, step, sl] = sr_c[b_sl]
                            b_lp[s_idx, step, sl] = lp_c[b_sl]
                            b_val[s_idx, step, sl] = val_raw_c[b_sl]

                        a_full = unpack_dual_u8(obs_b, acts_c, b_half).cpu().numpy()
                        sr_full = unpack_dual_u8(obs_b, sr_c, b_half).cpu().numpy()
                        u_full = unpack_dual_f32(obs_b, urg_c, b_half).cpu().numpy()
                        pending[p] = executor.submit(
                            _step_pool, envs[p], mode, rl_c,
                            np.ascontiguousarray(a_full[0]), np.ascontiguousarray(sr_full[0]), np.ascontiguousarray(u_full[0]),
                            np.ascontiguousarray(a_full[1]), np.ascontiguousarray(sr_full[1]), np.ascontiguousarray(u_full[1]),
                            bot_arch[p],
                        )
                        total_agent_steps += 2 * b_half
                        total_sim_hours += b_half * args.step_hours
                    else:
                        ob = obs_b.build_v6(cur_compact[p], sides=(rl_c,))
                        sl_m = slice(0, b_half) if rl_c == 0 else slice(b_half, 2 * b_half)
                        mob_rl = mob_both[sl_m]
                        if is_op_step:
                            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                rd, ra, dp, ap_p, olp, oval_n = layer2.act(
                                    ob["actor_grid"], ob["critic_grid"], mob_rl, ob["side_id"]
                                )
                            cur_dir_map[p][sl_m] = dp
                            dp_np = dp.cpu().numpy()
                            envs[p].apply_theater_directives(
                                rl_c,
                                np.ascontiguousarray(dp_np[:, 0].reshape(b_half, 384)),
                                np.ascontiguousarray(dp_np[:, 1].reshape(b_half, 384)),
                                np.ascontiguousarray(ap_p.cpu().numpy()),
                            )
                            op_ag[0, oi, sl] = ob["actor_grid"]
                            op_cg[0, oi, sl] = ob["critic_grid"]
                            op_mob[0, oi, sl] = mob_rl
                            op_sid[0, oi, sl] = ob["side_id"]
                            op_rdir[0, oi, sl] = rd
                            op_rair[0, oi, sl] = ra
                            op_lp[0, oi, sl] = olp
                            op_val[0, oi, sl] = l2_rn.denormalize(oval_n)

                        ctx3 = extract_ctx3(mob_rl)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            acts, sr_f, urg, em_s, lp, val_n = layer1.act_fast(
                                ob["actor_grid"], ob["u_raw"], ob["nb_raw"], ob["u_cell"], ob["nb_cell"],
                                ob["unit_feats"], ob["unit_provs"], ob["unit_target_slot"], ob["unit_alive"],
                                ob["action_mask"], ob["side_id"], cur_dir_map[p][sl_m], ctx3, critic_grid=ob["critic_grid"],
                            )
                        b_ag[0, step, sl] = ob["actor_grid"]
                        b_cg[0, step, sl] = ob["critic_grid"]
                        b_ur[0, step, sl] = ob["u_raw"]
                        b_nr[0, step, sl] = ob["nb_raw"]
                        b_uc[0, step, sl] = ob["u_cell"]
                        b_nc[0, step, sl] = ob["nb_cell"]
                        b_uf[0, step, sl] = ob["unit_feats"]
                        b_up[0, step, sl] = ob["unit_provs"]
                        b_ut[0, step, sl] = ob["unit_target_slot"]
                        b_ua[0, step, sl] = em_s
                        b_am[0, step, sl] = ob["action_mask"]
                        b_sid[0, step, sl] = ob["side_id"]
                        b_dir[0, step, sl] = cur_dir_map[p][sl_m]
                        b_ctx[0, step, sl] = ctx3
                        b_act[0, step, sl] = acts
                        b_sr[0, step, sl] = sr_f
                        b_lp[0, step, sl] = lp
                        b_val[0, step, sl] = l1_rn.denormalize(val_n)

                        a0_np = np.ascontiguousarray(obs_b.unpack_actions(acts, rl_c).cpu().numpy())
                        sr0_np = np.ascontiguousarray(obs_b.unpack_actions(sr_f, rl_c).cpu().numpy())
                        u0_np = np.ascontiguousarray(unpack_single_f32(obs_b, urg, rl_c).cpu().numpy())
                        a1_np = sr1_np = u1_np = None
                        if mode == "LEAGUE":
                            oob = obs_b.build_v6(cur_compact[p], sides=(opp_c,))
                            sl_o = slice(b_half, 2 * b_half) if rl_c == 0 else slice(0, b_half)
                            mob_o = mob_both[sl_o]
                            if is_op_step:
                                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                    _, _, odp, oap, _, _ = opp_l2.act(oob["actor_grid"], None, mob_o, oob["side_id"])
                                cur_dir_map[p][sl_o] = odp
                                odp_np = odp.cpu().numpy()
                                envs[p].apply_theater_directives(
                                    opp_c,
                                    np.ascontiguousarray(odp_np[:, 0].reshape(b_half, 384)),
                                    np.ascontiguousarray(odp_np[:, 1].reshape(b_half, 384)),
                                    np.ascontiguousarray(oap.cpu().numpy()),
                                )
                            octx = extract_ctx3(mob_o)
                            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                oa, osr, ourg, _, _, _ = opp_l1.act_fast(
                                    oob["actor_grid"], oob["u_raw"], oob["nb_raw"], oob["u_cell"], oob["nb_cell"],
                                    oob["unit_feats"], oob["unit_provs"], oob["unit_target_slot"], oob["unit_alive"],
                                    oob["action_mask"], oob["side_id"], cur_dir_map[p][sl_o], octx,
                                )
                            a1_np = np.ascontiguousarray(obs_b.unpack_actions(oa, opp_c).cpu().numpy())
                            sr1_np = np.ascontiguousarray(obs_b.unpack_actions(osr, opp_c).cpu().numpy())
                            u1_np = np.ascontiguousarray(unpack_single_f32(obs_b, ourg, opp_c).cpu().numpy())

                        pending[p] = executor.submit(
                            _step_pool, envs[p], mode, rl_c, a0_np, sr0_np, u0_np, a1_np, sr1_np, u1_np, bot_arch[p]
                        )
                        total_agent_steps += b_half
                        total_sim_hours += b_half * args.step_hours

            for p in (0, 1):
                res_last, cur_compact[p], cur_macro_np[p], cur_masks_np[p] = pending[p].result()
                record_res(res_last, T - 1, pool_slices[p], p)

            # Accumulate wartime reward into the currently open 12-day Layer 3 macro decision!
            war_mac_pending_rew += war_rew_both
            war_mac_pending_done = torch.maximum(war_mac_pending_done, war_done_both)

            # --- Bootstrap next values for Layer 1 & Layer 2 ---
            nvs1 = [torch.empty(B, dtype=torch.float32, device=device) for _ in range(n_slots)]
            nvs2 = [torch.empty(B, dtype=torch.float32, device=device) for _ in range(n_slots)]
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                for p in (0, 1):
                    sl = pool_slices[p]
                    sides = (0, 1) if dual_side else (rl_c,)
                    nob = obs_b.build_v6(cur_compact[p], sides=sides)
                    mob_n = torch.from_numpy(cur_macro_np[p]).to(device)
                    if not dual_side:
                        mob_n = mob_n[:b_half] if rl_c == 0 else mob_n[b_half:]
                    nv1 = l1_rn.denormalize(layer1.critic_value_fast(nob["critic_grid"], nob["side_id"]))
                    nv2 = l2_rn.denormalize(layer2.critic_value(nob["critic_grid"], mob_n, nob["side_id"]))
                    if dual_side:
                        nvs1[0][sl], nvs1[1][sl] = nv1[:b_half], nv1[b_half:]
                        nvs2[0][sl], nvs2[1][sl] = nv2[:b_half], nv2[b_half:]
                    else:
                        nvs1[0][sl] = nv1
                        nvs2[0][sl] = nv2

            # ==================== PPO UPDATE 1: LAYER 1 (4h Dual-Mode Micro) ====================
            adv1_l, ret1_l = [], []
            for s_idx in range(n_slots):
                a1, r1 = compute_gae(b_rew[s_idx], b_val[s_idx], b_done[s_idx], nvs1[s_idx], args.gamma, 0.95)
                adv1_l.append(a1); ret1_l.append(r1)
            flat_n = n_slots * T * B
            f_ag = b_ag[:n_slots].reshape(flat_n, H, W, Fp + 1)
            f_cg = b_cg[:n_slots].reshape(flat_n, H, W, Fp + 1)
            f_ur = b_ur[:n_slots].reshape(flat_n, U_s, Fp)
            f_nr = b_nr[:n_slots].reshape(flat_n, U_s, D, Fp)
            f_uc = b_uc[:n_slots].reshape(flat_n, U_s)
            f_nc = b_nc[:n_slots].reshape(flat_n, U_s, D)
            f_uf = b_uf[:n_slots].reshape(flat_n, U_s, Fu)
            f_up = b_up[:n_slots].reshape(flat_n, U_s)
            f_ut = b_ut[:n_slots].reshape(flat_n, U_s)
            f_ua = b_ua[:n_slots].reshape(flat_n, U_s)
            f_am = b_am[:n_slots].reshape(flat_n, U_s, A)
            f_sid = b_sid[:n_slots].reshape(flat_n)
            f_dir = b_dir[:n_slots].reshape(flat_n, 2, 16, 24)
            f_ctx = b_ctx[:n_slots].reshape(flat_n, 3)
            f_act = b_act[:n_slots].reshape(flat_n, U_s)
            f_sr = b_sr[:n_slots].reshape(flat_n, U_s)
            f_lp = b_lp[:n_slots].reshape(flat_n)
            f_adv = torch.stack(adv1_l, dim=0).reshape(flat_n)
            f_ret_raw = torch.stack(ret1_l, dim=0).reshape(flat_n)
            l1_rn.update(f_ret_raw)
            f_ret_n = l1_rn.normalize(f_ret_raw)
            if dual_side:
                hf = flat_n // 2
                f_adv[:hf] = (f_adv[:hf] - f_adv[:hf].mean()) / (f_adv[:hf].std() + 1e-8)
                f_adv[hf:] = (f_adv[hf:] - f_adv[hf:].mean()) / (f_adv[hf:].std() + 1e-8)
            else:
                f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

            layer1.train()
            vf1_acc = torch.zeros((), device=device)
            ent1_acc = torch.zeros((), device=device)
            kl1_acc = torch.zeros((), device=device)
            n_mb1 = 0
            kl_stop = False
            for _ in range(args.epochs):
                perm = torch.randperm(flat_n, device=device)
                for start in range(0, flat_n, args.minibatch_size):
                    mb = perm[start : start + args.minibatch_size]
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        nlp, ent, nval = layer1.evaluate_actions_fast(
                            f_ag[mb], f_cg[mb], f_ur[mb], f_nr[mb], f_uc[mb], f_nc[mb],
                            f_uf[mb], f_up[mb], f_ut[mb], f_ua[mb], f_am[mb], f_act[mb],
                            f_sr[mb], f_sid[mb], f_dir[mb], f_ctx[mb],
                        )
                    lr_t = nlp - f_lp[mb]
                    rat = lr_t.exp()
                    with torch.no_grad():
                        kl_t = ((rat - 1.0) - lr_t).mean()
                    pg = torch.max(-f_adv[mb] * rat, -f_adv[mb] * rat.clamp(0.8, 1.2)).mean()
                    ent_l = ent.mean()
                    al = pg - 0.004 * ent_l
                    cl = 0.5 * ((nval - f_ret_n[mb]) ** 2).mean()
                    l1_a_opt.zero_grad(set_to_none=True)
                    l1_c_opt.zero_grad(set_to_none=True)
                    tot1 = al + cl
                    if not torch.isfinite(tot1):
                        continue
                    tot1.backward()
                    nn.utils.clip_grad_norm_(layer1.actor_parameters(), 0.5)
                    nn.utils.clip_grad_norm_(layer1.critic_parameters(), 1.0)
                    l1_a_opt.step()
                    l1_c_opt.step()
                    vf1_acc += cl.detach(); ent1_acc += ent_l.detach(); kl1_acc += kl_t; n_mb1 += 1
                    if args.target_kl > 0 and float(kl_t.item()) > args.target_kl:
                        kl_stop = True
                        break
                if kl_stop:
                    break

            eai_acc_v = -1.0
            if eai_demos is not None and args.eai_aux_coef > 0 and update <= args.eai_aux_until:
                ew = args.eai_aux_coef * 0.5 * (1.0 + math.cos(math.pi * (update - 1) / max(args.eai_aux_until, 1)))
                if ew > 1e-4:
                    n_e = eai_demos["actions"].shape[0]
                    eidx = torch.randint(0, n_e, (min(512, n_e),), device=device)
                    elen = eidx.shape[0]
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        el, _ = layer1.actor_logits_and_sr(
                            eai_demos["actor_grid"][eidx], eai_demos["u_raw"][eidx], eai_demos["nb_raw"][eidx],
                            eai_demos["u_cell"][eidx], eai_demos["nb_cell"][eidx], eai_demos["unit_feats"][eidx],
                            eai_demos["unit_provs"][eidx], eai_demos["unit_target_slot"][eidx],
                            eai_demos["action_mask"][eidx], eai_demos["side_id"][eidx],
                            eai_dir_512[:elen], eai_ctx_1.expand(elen, 3),
                        )
                    ea = eai_demos["unit_alive"][eidx] == 1
                    if ea.any():
                        el_f, ey_f = el[ea], eai_demos["actions"][eidx][ea]
                        ece = F.nll_loss(F.log_softmax(el_f, dim=-1), ey_f)
                        l1_a_opt.zero_grad(set_to_none=True)
                        (ew * ece).backward()
                        nn.utils.clip_grad_norm_(layer1.actor_parameters(), 0.5)
                        l1_a_opt.step()
                        eai_acc_v = float((el_f.argmax(dim=-1) == ey_f).float().mean().item())

            # ==================== PPO UPDATE 2: LAYER 2 (Daily Theater Chief + Air) ====================
            adv2_l, ret2_l = [], []
            for s_idx in range(n_slots):
                a2, r2 = compute_gae(op_rew[s_idx], op_val[s_idx], op_done[s_idx], nvs2[s_idx], args.gamma_op, 0.95)
                adv2_l.append(a2); ret2_l.append(r2)
            fn2 = n_slots * T_op * B
            o_ag = op_ag[:n_slots].reshape(fn2, H, W, Fp + 1)
            o_cg = op_cg[:n_slots].reshape(fn2, H, W, Fp + 1)
            o_mb = op_mob[:n_slots].reshape(fn2, Fm)
            o_sd = op_sid[:n_slots].reshape(fn2)
            o_rd = op_rdir[:n_slots].reshape(fn2, 2, 16, 24)
            o_ra = op_rair[:n_slots].reshape(fn2, R)
            o_lp = op_lp[:n_slots].reshape(fn2)
            o_adv = torch.stack(adv2_l, dim=0).reshape(fn2)
            o_ret = torch.stack(ret2_l, dim=0).reshape(fn2)
            l2_rn.update(o_ret)
            o_ret_n = l2_rn.normalize(o_ret)
            o_adv = (o_adv - o_adv.mean()) / (o_adv.std() + 1e-8)

            layer2.train()
            vf2_acc, kl2_acc, n_mb2 = 0.0, 0.0, 0
            mb2 = min(args.minibatch_size, fn2)
            l2_actor_live = update >= args.l2_actor_start or bool(args.init_mega) or resumed
            kl2_stop = False
            for _ in range(2):
                p2_idx = torch.randperm(fn2, device=device)
                for st in range(0, fn2, mb2):
                    ix = p2_idx[st : st + mb2]
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        nlp2, ent2, nv2 = layer2.evaluate(o_ag[ix], o_cg[ix], o_mb[ix], o_sd[ix], o_rd[ix], o_ra[ix])
                    lr2 = (nlp2 - o_lp[ix]).clamp(-8.0, 8.0)
                    rat2 = lr2.exp()
                    kl2 = float(((rat2 - 1.0) - lr2).mean().item())
                    pg2 = torch.max(-o_adv[ix] * rat2, -o_adv[ix] * rat2.clamp(0.8, 1.2)).mean()
                    al2 = pg2 - 0.005 * ent2.mean()
                    cl2 = 0.5 * ((nv2 - o_ret_n[ix]) ** 2).mean()
                    tot2 = (al2 + cl2) if l2_actor_live else cl2
                    if not torch.isfinite(tot2):
                        continue
                    l2_a_opt.zero_grad(set_to_none=True)
                    l2_c_opt.zero_grad(set_to_none=True)
                    tot2.backward()
                    nn.utils.clip_grad_norm_(layer2.critic_parameters(), 1.0)
                    l2_c_opt.step()
                    if l2_actor_live:
                        nn.utils.clip_grad_norm_(layer2.actor_parameters(), 0.5)
                        l2_a_opt.step()
                    vf2_acc += float(cl2.item()); kl2_acc += (kl2 if l2_actor_live else 0.0); n_mb2 += 1
                    if l2_actor_live and args.target_kl_l2 > 0 and kl2 > args.target_kl_l2:
                        kl2_stop = True
                        break
                if kl2_stop:
                    break

            # ==================== PPO UPDATE 3: LAYER 3 (ALL 6 HOI4 GLOBAL SYSTEMS!) ====================
            vf3_m, kl3_m = 0.0, 0.0
            if war_mac_since_update >= args.l3_flush_war_steps or len(mac_obs_buf) >= 200 or update == args.updates:
                if has_pending_war_mac and len(mac_rew_buf) > 0:
                    mac_rew_buf[-1] = war_mac_pending_rew.clone()
                    mac_done_buf[-1] = war_mac_pending_done.clone()
                    war_mac_pending_rew.zero_()
                    war_mac_pending_done.zero_()
                    has_pending_war_mac = False
                Tm = len(mac_obs_buf)
                m_obs_t = torch.stack(mac_obs_buf, dim=0)
                m_cont_t = torch.stack(mac_cont_buf, dim=0)
                m_f_t = torch.stack(mac_f_buf, dim=0)
                m_t_t = torch.stack(mac_t_buf, dim=0)
                m_d_t = torch.stack(mac_d_buf, dim=0)
                m_fm_t = torch.stack(mac_fm_buf, dim=0)
                m_tm_t = torch.stack(mac_tm_buf, dim=0)
                m_dm_t = torch.stack(mac_dm_buf, dim=0)
                m_lp_t = torch.stack(mac_lp_buf, dim=0)
                m_val_t = torch.stack(mac_val_buf, dim=0)
                m_rew_t = torch.stack(mac_rew_buf, dim=0)
                m_done_t = torch.stack(mac_done_buf, dim=0)
                m_mask_t = torch.stack(mac_mask_buf, dim=0)
                m_step_t = torch.stack(mac_step_buf, dim=0)
                for lst in (
                    mac_obs_buf, mac_cont_buf, mac_f_buf, mac_t_buf, mac_d_buf,
                    mac_fm_buf, mac_tm_buf, mac_dm_buf, mac_lp_buf, mac_val_buf,
                    mac_rew_buf, mac_done_buf, mac_mask_buf, mac_step_buf,
                ):
                    lst.clear()
                war_mac_since_update = 0

                with torch.no_grad():
                    cur_mob_2b = torch.empty((2, B, Fm), dtype=torch.float32, device=device)
                    for p in (0, 1):
                        sl = pool_slices[p]
                        mt = torch.from_numpy(cur_macro_np[p]).to(device)
                        cur_mob_2b[0, sl] = mt[:b_half]
                        cur_mob_2b[1, sl] = mt[b_half:]
                    nv3_n = layer3.critic_value(cur_mob_2b.reshape(2 * B, Fm))
                    next_v = l3_rn.denormalize(nv3_n).reshape(2, B)

                    m_adv_t = torch.zeros_like(m_rew_t)
                    m_ret_t = torch.zeros_like(m_rew_t)
                    last_gae = torch.zeros((2, B), dtype=torch.float32, device=device)
                    gm = args.gamma_macro
                    for t in reversed(range(Tm)):
                        adv_step = m_step_t[t] > 0.5
                        on_pol = m_mask_t[t] > 0.5
                        not_done = 1.0 - m_done_t[t]
                        delta = m_rew_t[t] + gm * not_done * next_v - m_val_t[t]
                        gae = delta + gm * 0.95 * not_done * last_gae
                        m_adv_t[t] = gae
                        m_ret_t[t] = gae + m_val_t[t]
                        new_gae = torch.where(on_pol, gae, torch.zeros_like(gae))
                        last_gae = torch.where(adv_step, new_gae, last_gae)
                        next_v = torch.where(adv_step, m_val_t[t], next_v)

                valid_m = m_mask_t > 0.5
                if valid_m.any():
                    m_obs = m_obs_t[valid_m]
                    m_cont = m_cont_t[valid_m]
                    m_f = m_f_t[valid_m]
                    m_t = m_t_t[valid_m]
                    m_d = m_d_t[valid_m]
                    m_fm = m_fm_t[valid_m]
                    m_tm = m_tm_t[valid_m]
                    m_dm = m_dm_t[valid_m]
                    m_lp = m_lp_t[valid_m]
                    m_adv = m_adv_t[valid_m]
                    m_ret = m_ret_t[valid_m]
                    m_adv = (m_adv - m_adv.mean()) / (m_adv.std() + 1e-8)
                    l3_rn.update(m_ret)
                    m_ret_n = l3_rn.normalize(m_ret)

                    layer3.train()
                    # Staged Critic-Warmup: calibrate L3 Critic first (`update < l3_actor_start`), then gently unfreeze L3 Actor!
                    l3_actor_live = update >= args.l3_actor_start or bool(args.init_mega) or resumed
                    # Smooth annealing prior anchor (`0.14 -> 0.008` floor) prevents degenerate corner collapse while allowing full RL discovery!
                    hist_w = 0.008 + (0.132 * 0.5 * (1.0 + math.cos(math.pi * min(update - 1, 600) / 600.0)))
                    mn = m_obs.shape[0]
                    mb3 = min(512, mn)
                    vf3_s, kl3_s, c3 = 0.0, 0.0, 0
                    kl3_stop = False
                    for _ in range(2):
                        p3_i = torch.randperm(mn, device=device)
                        for st in range(0, mn, mb3):
                            ix = p3_i[st : st + mb3]
                            nlp3, ent3, nv3 = layer3.evaluate(
                                m_obs[ix], m_cont[ix], m_f[ix], m_t[ix], m_d[ix],
                                m_fm[ix], m_tm[ix], m_dm[ix],
                            )
                            lr3 = (nlp3 - m_lp[ix]).clamp(-6.0, 6.0)
                            rat3 = lr3.exp()
                            kl3 = float(((rat3 - 1.0) - lr3).mean().item())
                            pg3 = torch.max(-m_adv[ix] * rat3, -m_adv[ix] * rat3.clamp(0.85, 1.15)).mean()
                            al3 = pg3 - 0.005 * ent3.mean()
                            if l3_actor_live and hist_w > 1e-4:
                                mu3, _, _, _, _, _ = layer3.forward_all(m_obs[ix])
                                tw3 = intel_counter_teacher_weights(m_obs[ix])
                                al3 = al3 + hist_w * F.mse_loss(layer3.raw_to_weights(mu3), tw3)
                            cl3 = 0.5 * ((nv3 - m_ret_n[ix]) ** 2).mean()
                            tot3 = (al3 + cl3) if l3_actor_live else cl3
                            if not torch.isfinite(tot3):
                                continue
                            has_p_mb = bool((m_obs[ix, 84] < 0.5).any().item())
                            has_w_mb = bool((m_obs[ix, 84] >= 0.5).any().item())
                            l3_p_opt.zero_grad(set_to_none=True)
                            l3_w_opt.zero_grad(set_to_none=True)
                            l3_c_opt.zero_grad(set_to_none=True)
                            tot3.backward()
                            nn.utils.clip_grad_norm_(layer3.critic_parameters(), 1.0)
                            l3_c_opt.step()
                            if l3_actor_live:
                                if has_p_mb:
                                    nn.utils.clip_grad_norm_(layer3.peace_branch.parameters(), 0.4)
                                    l3_p_opt.step()
                                if has_w_mb:
                                    nn.utils.clip_grad_norm_(layer3.war_branch.parameters(), 0.4)
                                    l3_w_opt.step()
                            vf3_s += float(cl3.item()); kl3_s += (kl3 if l3_actor_live else 0.0); c3 += 1
                            if l3_actor_live and args.target_kl_l3 > 0 and kl3 > args.target_kl_l3:
                                kl3_stop = True
                                break
                        if kl3_stop:
                            break
                    vf3_m = vf3_s / max(c3, 1); kl3_m = kl3_s / max(c3, 1)

            dt = time.perf_counter() - t0
            agent_sps = flat_n / max(dt, 1e-6)
            sim_h_s = (T * B * args.step_hours + peace_steps_run * B * args.peace_step_days * 24) / max(dt, 1e-6)
            ep_tot = ep_w0 + ep_w1
            wr0 = (ep_w0 / ep_tot * 100.0) if ep_tot > 0 else float("nan")
            avg_e0 = float(np.mean(ep_enc0)) if ep_enc0 else 0.0
            avg_e1 = float(np.mean(ep_enc1)) if ep_enc1 else 0.0
            avg_d = float(np.mean(ep_days_l)) if ep_days_l else 0.0
            avg_gmil = float(np.mean(ep_gmil)) if ep_gmil else 0.0
            avg_caps = float(np.mean(ep_gcaps)) if ep_gcaps else 0.0
            peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            vf1_m = (vf1_acc / max(n_mb1, 1)).item()
            ent1_m = (ent1_acc / max(n_mb1, 1)).item()
            kl1_m = (kl1_acc / max(n_mb1, 1)).item()
            side_s = "ALL" if dual_side else ("AXIS" if rl_c == 0 else "SOV")
            eai_s = f" eai={eai_acc_v*100:4.1f}%" if eai_acc_v >= 0 else ""

            tel = env0.get_grand_telemetry()
            gfoc = float(np.mean(tel["ger_focuses"]))
            gtec = float(np.mean(tel["ger_techs"]))
            gdoc = float(np.mean(tel["ger_doctrines"]))
            geff = float(np.mean(tel["ger_avg_eff"])) * 100.0
            gt_s = f" | SYS[F={gfoc:4.1f} T={gtec:4.1f} D={gdoc:3.1f} Eff={geff:2.0f}%]"

            mac_s = ""
            if last_peace_w_ger is not None:
                mac_s += f" P37[C{last_peace_w_ger[0]*100:2.0f}/M{last_peace_w_ger[1]*100:2.0f}]"
            if last_w_ger is not None:
                mac_s += (
                    f" W[C{last_w_ger[0]*100:2.0f}/M{last_w_ger[1]*100:2.0f}/S{last_w_ger[2]*100:2.0f} "
                    f"Inf{last_w_ger[6]*100:2.0f}/Art{last_w_ger[7]*100:2.0f}/AT{(last_w_ger[8]+last_w_ger[9])*100:2.0f}/Arm{last_w_ger[11]*100:2.0f}/Air{(last_w_ger[12]+last_w_ger[13])*100:2.0f}]"
                )

            print(
                f"[Upd {update:04d}/{args.updates:04d}] {mode:7s}({side_s:4s}) | "
                f"SPS={agent_sps:5.0f} ({sim_h_s:7.0f}h/s) VRAM={peak_gb:4.1f}G | "
                f"eps={ep_tot:3d} enc={avg_e0:5.1f}/{avg_e1:4.1f} cap={avg_caps:.1f} d={avg_d:5.1f} | "
                f"L1(vf={vf1_m:.3f} k={kl1_m:.4f}) L2(k={kl2_acc/max(n_mb2,1):.4f}) L3(k={kl3_m:.3f}){eai_s}{gt_s}{mac_s}",
                flush=True,
            )

            if log_fp is not None:
                rec = {
                    "update": update, "mode": mode, "side": side_s, "peace_steps": peace_steps_run,
                    "agent_sps": round(agent_sps, 1), "sim_h_s": round(sim_h_s, 1), "vram_gb": round(peak_gb, 2),
                    "eps": ep_tot, "wr0": None if math.isnan(wr0) else round(wr0, 2),
                    "enc0": round(avg_e0, 2), "enc1": round(avg_e1, 2), "days": round(avg_d, 1),
                    "gmil": round(avg_gmil, 1), "gcaps": round(avg_caps, 2),
                    "vf1": round(vf1_m, 4), "ent1": round(ent1_m, 3), "kl1": round(kl1_m, 5),
                    "vf2": round(vf2_acc / max(n_mb2, 1), 4), "kl2": round(kl2_acc / max(n_mb2, 1), 5),
                    "vf3": round(vf3_m, 4), "kl3": round(kl3_m, 4),
                    "eai_acc": None if eai_acc_v < 0 else round(eai_acc_v * 100.0, 2),
                    "ger_focuses": round(gfoc, 1), "ger_techs": round(gtec, 1),
                    "ger_doctrines": round(gdoc, 1), "ger_avg_eff": round(geff, 1),
                    "pol_focuses": round(float(np.mean(tel["pol_focuses"])), 1),
                    "pol_techs": round(float(np.mean(tel["pol_techs"])), 1),
                    "pol_purge": round(float(np.mean(tel["pol_purge"])), 2),
                    "l3_peace_ax": [round(float(x), 3) for x in last_peace_w_ger] if last_peace_w_ger is not None else None,
                    "l3_ax": [round(float(x), 3) for x in last_w_ger] if last_w_ger is not None else None,
                    "l3_sov": [round(float(x), 3) for x in last_w_pol] if last_w_pol is not None else None,
                }
                log_fp.write(json.dumps(rec) + "\n")
                log_fp.flush()

            if update % 20 == 0:
                opp_pool.append((
                    copy.deepcopy(layer1.state_dict()),
                    copy.deepcopy(layer2.state_dict()),
                    copy.deepcopy(layer3.state_dict()),
                ))
                if len(opp_pool) > 10:
                    opp_pool.pop(0)

            if update % 50 == 0 or update == args.updates:
                payload = {
                    "arch": "mega_fullsys_v3",
                    "run_name": run_name,
                    "update": update,
                    "hidden_dim": args.hidden_dim,
                    "grid_h": H,
                    "grid_w": W,
                    "prov_feat_dim": Fp,
                    "unit_feat_dim": Fu,
                    "macro_feat_dim": Fm,
                    "macro_cont_dim": Fc,
                    "num_focuses": Nf,
                    "num_techs": Nt,
                    "num_decisions": Nd,
                    "num_regions": R,
                    "layer1": layer1.state_dict(),
                    "layer2": layer2.state_dict(),
                    "layer3": layer3.state_dict(),
                    "l1_a_opt": l1_a_opt.state_dict(),
                    "l1_c_opt": l1_c_opt.state_dict(),
                    "l2_a_opt": l2_a_opt.state_dict(),
                    "l2_c_opt": l2_c_opt.state_dict(),
                    "l3_p_opt": l3_p_opt.state_dict(),
                    "l3_w_opt": l3_w_opt.state_dict(),
                    "l3_c_opt": l3_c_opt.state_dict(),
                }
                torch.save(payload, ckpt_dir / f"{run_name}_latest.pt")
                if update % 250 == 0:
                    torch.save(payload, ckpt_dir / f"{run_name}_upd{update}.pt")

                # Objective Fixed-Seed Dual-Mode Benchmark Evaluation -> monotonic best.pt preservation!
                if eval_env is not None and (update % args.eval_every == 0 or update == args.updates):
                    ev_brain = run_fixed_benchmark_eval(eval_env, obs_b, layer1, layer2, layer3, device, use_bf16, micro_budget=0.15, eval_war_days=90)
                    ev_micro = run_fixed_benchmark_eval(eval_env, obs_b, layer1, layer2, layer3, device, use_bf16, micro_budget=1.00, eval_war_days=90)
                    ev_comb = 0.5 * (ev_brain["score"] + ev_micro["score"])
                    is_best = ev_comb >= best_score
                    if is_best:
                        best_score = ev_comb
                        torch.save(payload, ckpt_dir / f"{run_name}_best.pt")
                    print(
                        f"  >>> [EVAL @ Upd {update:04d}] p37C={ev_brain['p37_civ']:.0f}% | "
                        f"BRAIN(15%): score={ev_brain['score']:+6.1f} civ={ev_brain['civ']:.0f} mil={ev_brain['mil']:.0f} eff={ev_brain['eff']:.0f}% F={ev_brain['foc']:.0f} T={ev_brain['tech']:.0f} | "
                        f"MICRO(100%): score={ev_micro['score']:+6.1f} civ={ev_micro['civ']:.0f} mil={ev_micro['mil']:.0f} eff={ev_micro['eff']:.0f}% | "
                        f"comb={ev_comb:+6.1f} {'*NEW BEST*' if is_best else ''}",
                        flush=True,
                    )
                    if log_fp is not None:
                        log_fp.write(json.dumps({
                            "event": "eval", "update": update, "combined_score": round(ev_comb, 2),
                            "is_best": is_best, "brain": ev_brain, "micro": ev_micro,
                        }) + "\n")
                        log_fp.flush()
                elif eval_env is None:
                    win_tot = win_ep_w0 + win_ep_w1
                    if win_tot >= 4:
                        w_e0 = float(np.mean(win_ep_enc0)) if win_ep_enc0 else 0.0
                        w_e1 = float(np.mean(win_ep_enc1)) if win_ep_enc1 else 0.0
                        w_cp = float(np.mean(win_ep_caps)) if win_ep_caps else 0.0
                        w_wr = win_ep_w0 / win_tot * 100.0
                        score = (w_e0 - w_e1) * 0.5 + w_cp * 30.0 + w_wr
                        if score >= best_score:
                            best_score = score
                            torch.save(payload, ckpt_dir / f"{run_name}_best.pt")
                        win_ep_w0, win_ep_w1 = 0, 0
                        win_ep_enc0.clear(); win_ep_enc1.clear(); win_ep_caps.clear()
    finally:
        executor.shutdown(wait=False)
        if log_fp is not None:
            log_fp.close()

    total_dt = time.perf_counter() - t_global
    print(
        f"\nFull-System MEGA AI [{run_name}] complete in {total_dt:.1f}s ({total_agent_steps:,} agent-steps, "
        f"{total_sim_hours:,} simulated hours, avg {total_agent_steps/max(total_dt,1e-6):.0f} agent-SPS, "
        f"{total_sim_hours/max(total_dt,1e-6):.0f} sim-h/s).",
        flush=True,
    )


if __name__ == "__main__":
    main()
