"""
Magna Europa: Reforged — `MEGA v4.5` AlphaStar Population League 10-Year Trainer.

Upgrades over M4 v4 (`train_mega_v4_league.py`) fixing EVERY bottleneck diagnosed in the 2-hour audit
while boosting simulation + GPU training throughput ~2.2-3.0x:
  1. Unified Single `MeVecEnv(B)` with `reset_range()` staggered Fast/Deep horizons (zero Rayon pool
     contention across 28 cores, 2x fewer `get_compact_state` + `obs_b.build_v6` calls!).
  2. `MEGA v4.5` (`17.01M` params): Dual-Scale true `96x128` U-Net + Sparse Compacted True 2-Hop Ego-GNN
     + O(U) Unit-to-Unit Cooperation + Frontline-Masked Layer 2 (`~21%` active cells) + Dual-Faction FiLM
     Layer 3 with Dedicated Axis/Allies Naval Heads & Event-Head Cooldown State!
  3. Asymmetric Omniscient L3 Critic (`[own_cur, own_hist_mean, opp_cur]`) + Budget-Aware L1/L2 Critics.
  4. 4-Group Independent PPO Clip (`econ / sys / mil / strat`) on Layer 3 — eliminates free-rider pollution!
  5. Exact Time-Limit Bootstrap vs Terminal Done on Layer 3 GAE — restores 1936->1945 long-horizon credit!
  6. Full-Stack Exploiter (`L1 + L2 + L3`), Full-Stack Cosine LR Decay, & Polyak EMA Evaluation Weights!
  7. Strict 100% ZERO Economic/Building Shaping (`peace_reward == 0.0`, `gamma_peace = 1.0`, `gamma_war = 0.999`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import me_sim_py
from me_rl.mega_v45_model import (
    MegaV45TacticalGNNNet,
    TemporalMacroTransformerV45,
    TheaterTransformerV45,
)
from me_rl.obs_gpu import GpuObsBuilder
from me_rl.train_mega import (
    _masked_ce_smooth,
    _teacher_discrete_targets,
    extract_ctx3,
    intel_counter_teacher_weights,
    sample_dual_mode_budgets,
    unpack_dual_f32,
    unpack_dual_u8,
    unpack_single_f32,
)
from me_rl.train_mega_v4 import MacroHistoryRing
from me_rl.train_mega_v4_league import AlphaStarLeaguePool, LeagueSnapshot, _apply_l2_side, _apply_l3_side
from me_rl.train_ppo import RunningReturnNorm, compute_gae


class OpCooldownTracker:
    """Tracks normalized ticks-since-last-op (`0.0 = just fired -> 1.0 = >=6 ticks idle`) for L3's 8 event heads."""

    def __init__(self, batch_2b: int, device: torch.device, cooldown_ticks: float = 6.0) -> None:
        self.cd_ticks = cooldown_ticks
        self.buf = torch.ones((batch_2b, 8), dtype=torch.float32, device=device)

    def reset_mask(self, mask: torch.Tensor) -> None:
        if bool(mask.any().item()):
            self.buf[mask] = 1.0

    def get(self) -> torch.Tensor:
        return self.buf.clone()

    def step_after_ops(
        self,
        soa: torch.Tensor,
        dsa: torch.Tensor,
        m2a: torch.Tensor,
        m3a: torch.Tensor,
        active_slice: slice | None = None,
    ) -> None:
        fired = torch.stack(
            [soa > 0, dsa > 0, m2a[:, 0] > 0, m2a[:, 1] > 0, m2a[:, 2] > 0, m2a[:, 3] > 0, m3a[:, 0] > 0, m3a[:, 1] > 0],
            dim=-1,
        )
        step_inc = 1.0 / self.cd_ticks
        if active_slice is None:
            self.buf = torch.where(fired, torch.zeros_like(self.buf), (self.buf + step_inc).clamp_max(1.0))
        else:
            cur = self.buf[active_slice]
            self.buf[active_slice] = torch.where(fired, torch.zeros_like(cur), (cur + step_inc).clamp_max(1.0))


@torch.no_grad()
def update_ema(ema_mod: nn.Module, src_mod: nn.Module, tau: float) -> None:
    for pe, ps in zip(ema_mod.parameters(), src_mod.parameters()):
        pe.data.mul_(tau).add_(ps.data, alpha=1.0 - tau)
    for be, bs in zip(ema_mod.buffers(), src_mod.buffers()):
        if be.dtype.is_floating_point:
            be.data.mul_(tau).add_(bs.data, alpha=1.0 - tau)
        else:
            be.data.copy_(bs.data)


def warmstart_l3_v45(
    env: me_sim_py.MeVecEnv,
    layer3: TemporalMacroTransformerV45,
    device: torch.device,
    steps: int = 180,
) -> dict[str, torch.Tensor]:
    """Full-system BC warm-start for Temporal Macro Transformer V4.5 + returns frozen prior state_dict."""
    t0 = time.perf_counter()
    env.reset_all(0, 0)
    b = env.num_envs
    obs_list, fm_list, tm_list, dm_list = [], [], [], []
    arch0 = np.random.randint(0, 5, size=b, dtype=np.uint8)
    arch1 = np.random.randint(0, 5, size=b, dtype=np.uint8)
    for _ in range(48):
        obs_list.append(env.get_macro_obs_both())
        ms = env.get_macro_masks_both()
        fm_list.append(ms["focus_mask"]); tm_list.append(ms["tech_mask"]); dm_list.append(ms["decision_mask"])
        env.apply_macro_archetype(0, arch0); env.apply_macro_archetype(1, arch1)
        wc = env.get_war_clock()
        if np.any(wc["war_active"] == 0):
            env.step_peace_days(28)
        else:
            env.step_both(env.get_bot_actions(0), env.get_bot_actions(1))

    m_np = np.concatenate(obs_list, axis=0)
    fm_np = np.concatenate(fm_list, axis=0)
    tm_np = np.concatenate(tm_list, axis=0)
    dm_np = np.concatenate(dm_list, axis=0)
    env.reset_all(0, 0)
    m_open = env.get_macro_obs_both(); ms_open = env.get_macro_masks_both()
    m_np = np.concatenate([m_np, m_open], axis=0)
    fm_np = np.concatenate([fm_np, ms_open["focus_mask"]], axis=0)
    tm_np = np.concatenate([tm_np, ms_open["tech_mask"]], axis=0)
    dm_np = np.concatenate([dm_np, ms_open["decision_mask"]], axis=0)
    f_tgt_np, t_tgt_np, d_tgt_np = _teacher_discrete_targets(m_np, fm_np, tm_np, dm_np)

    m_t = torch.from_numpy(m_np).to(device)
    fm_t = torch.from_numpy(fm_np).to(device); tm_t = torch.from_numpy(tm_np).to(device); dm_t = torch.from_numpy(dm_np).to(device)
    f_tgt = torch.from_numpy(f_tgt_np).to(device); t_tgt = torch.from_numpy(t_tgt_np).to(device); d_tgt = torch.from_numpy(d_tgt_np).to(device)
    disc_pool = torch.nonzero((fm_t.sum(-1) > 0) | (tm_t.sum(-1) > 0) | (dm_t.sum(-1) >= 2), as_tuple=False).squeeze(-1)

    opt = torch.optim.AdamW(layer3.actor_parameters(), lr=1.2e-3, weight_decay=0.0, fused=(device.type == "cuda"))
    layer3.train()
    n_real = m_t.shape[0]
    last_mse = last_ce = 0.0
    for _ in range(steps):
        idx = torch.randint(0, n_real, (min(384, n_real),), device=device)
        mb_m = m_t[idx].clone()
        mb_fm, mb_tm, mb_dm = fm_t[idx], tm_t[idx], dm_t[idx]
        mb_ft, mb_tt, mb_dt = f_tgt[idx], t_tgt[idx], d_tgt[idx]
        if disc_pool.numel() > 0:
            d_idx = disc_pool[torch.randint(0, disc_pool.numel(), (min(128, n_real // 2),), device=device)]
            mb_m = torch.cat([mb_m, m_t[d_idx]], dim=0)
            mb_fm = torch.cat([mb_fm, fm_t[d_idx]], dim=0)
            mb_tm = torch.cat([mb_tm, tm_t[d_idx]], dim=0)
            mb_dm = torch.cat([mb_dm, dm_t[d_idx]], dim=0)
            mb_ft = torch.cat([mb_ft, f_tgt[d_idx]], dim=0)
            mb_tt = torch.cat([mb_tt, t_tgt[d_idx]], dim=0)
            mb_dt = torch.cat([mb_dt, d_tgt[d_idx]], dim=0)
        # Augment synthetic peace/war year mix
        n_s = 192
        syn_m = m_t[torch.randint(0, n_real, (n_s,), device=device)].clone()
        syn_m[:, 84] = (torch.rand(n_s, device=device) > 0.55).float()
        syn_m[:, 86] = torch.where(syn_m[:, 84] > 0.5, 0.45 + 0.35 * torch.rand(n_s, device=device), 0.45 * torch.rand(n_s, device=device))
        all_m = torch.cat([mb_m, syn_m], dim=0)
        w_tgt = intel_counter_teacher_weights(all_m)
        hist_in = all_m.unsqueeze(1).expand(-1, 4, -1)
        mu, _, fl, tl, dl, el, *_ = layer3.forward_all(hist_in)
        loss_w = F.mse_loss(layer3.raw_to_weights(mu), w_tgt)
        dom_p = w_tgt[:, 6:14].argmax(dim=-1)
        map_l = torch.tensor([0, 2, 3, 4, 5, 7, 8, 9], device=device)
        exp_ce = F.cross_entropy(el, map_l[dom_p], label_smoothing=0.10)
        nr = mb_m.shape[0]
        loss_d = torch.zeros((), device=device)
        has_f = mb_fm.sum(-1) > 0
        if has_f.any():
            loss_d = loss_d + _masked_ce_smooth(fl[:nr][has_f], mb_fm[has_f], mb_ft[has_f], eps=0.12)
        has_t = mb_tm.sum(-1) > 0
        if has_t.any():
            loss_d = loss_d + _masked_ce_smooth(tl[:nr][has_t], mb_tm[has_t], mb_tt[has_t], eps=0.12)
        has_d = mb_dm.sum(-1) >= 2
        if has_d.any():
            loss_d = loss_d + _masked_ce_smooth(dl[:nr][has_d], mb_dm[has_d], mb_dt[has_d], eps=0.12)
        loss = loss_w * 8.0 + loss_d * 0.25 + exp_ce * 0.15
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(layer3.actor_parameters(), 1.0); opt.step()
        last_mse = float(loss_w.item()); last_ce = float(loss_d.item())

    print(f"[L3 v4.5 Temporal BC] Done in {time.perf_counter()-t0:.2f}s (w_mse={last_mse:.5f}, disc_ce={last_ce:.3f})", flush=True)
    return copy.deepcopy(layer3.state_dict())


def warmstart_l2_v45(
    env: me_sim_py.MeVecEnv,
    obs_b: GpuObsBuilder,
    layer2: TheaterTransformerV45,
    device: torch.device,
    use_bf16: bool,
    steps: int = 80,
) -> None:
    """Fast 3-second Spatial Schwerpunkt warm-start for TheaterTransformerV45."""
    t0 = time.perf_counter()
    env.reset_all(0, 0)
    B = env.num_envs
    arch0 = np.zeros(B, dtype=np.uint8)
    for _ in range(110):
        if np.all(env.get_war_clock()["war_active"] == 1):
            break
        env.apply_macro_archetype(0, arch0); env.apply_macro_archetype(1, arch0)
        env.step_peace_days(28)

    ag_list, mob_list, tgt_list = [], [], []
    for _ in range(6):
        ob = obs_b.build_v6(env.get_compact_state(), sides=(0, 1))
        mob = torch.from_numpy(env.get_macro_obs_both()).to(device)
        ag_nchw = ob["actor_grid"].float().permute(0, 3, 1, 2)
        ds = F.interpolate(ag_nchw, size=(24, 36), mode="area")
        owned, is_enemy, vp, hub, on_front = ds[:, 0], ds[:, 1], ds[:, 3], ds[:, 4], ds[:, 15]
        off_inf = (0.25 + 0.50 * is_enemy + 0.35 * (is_enemy * (vp + hub)) + 0.25 * on_front).clamp(0.12, 0.92)
        def_hold = (0.20 + 0.55 * owned * on_front + 0.25 * owned * vp).clamp(0.10, 0.88)
        off_arm = (0.20 + 0.55 * is_enemy * (0.5 + vp + hub) + 0.20 * on_front).clamp(0.10, 0.95)
        off_spec = (0.22 + 0.45 * is_enemy + 0.30 * on_front).clamp(0.12, 0.90)
        ag_list.append(ob["actor_grid"]); mob_list.append(mob)
        tgt_list.append(torch.stack([off_inf, def_hold, off_arm, off_spec], dim=1))
        env.step_both(env.get_bot_actions(0), env.get_bot_actions(1))

    ag_all = torch.cat(ag_list, dim=0); mob_all = torch.cat(mob_list, dim=0); tgt_all = torch.cat(tgt_list, dim=0)
    N = ag_all.shape[0]
    opt = torch.optim.AdamW(layer2.actor_parameters(), lr=6e-4, weight_decay=0.0, fused=(device.type == "cuda"))
    layer2.train()
    last_loss = 0.0
    for _ in range(steps):
        idx = torch.randint(0, N, (min(32, N),), device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            dir_mu, _, _, _ = layer2._encode(ag_all[idx], mob_all[idx])
        loss = F.mse_loss(torch.sigmoid(dir_mu.float()), tgt_all[idx])
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(layer2.actor_parameters(), 1.0); opt.step()
        last_loss = float(loss.item())
    print(f"[L2 v4.5 Theater Warm-Start] 24x36 Schwerpunkt done in {time.perf_counter()-t0:.2f}s (mse={last_loss:.5f})", flush=True)


def run_l1_v45_bc(
    env: me_sim_py.MeVecEnv,
    obs_b: GpuObsBuilder,
    layer1: MegaV45TacticalGNNNet,
    ret_norm: RunningReturnNorm,
    device: torch.device,
    use_bf16: bool,
    bc_rounds: int,
    bc_steps: int,
    minibatch_size: int,
    gamma: float = 0.995,
) -> float:
    """Fast GPU Behavioral Cloning warm-start for MegaV45TacticalGNNNet (True 2-Hop + 96x128 + Cooperation)."""
    if bc_rounds <= 0:
        return 0.0
    t0 = time.perf_counter()
    B = env.num_envs
    opt = torch.optim.AdamW(layer1.parameters(), lr=6e-4, eps=1e-5, fused=(device.type == "cuda"))
    last_acc = 0.0
    for rnd in range(1, bc_rounds + 1):
        env.reset_all(0, 0)
        arch = np.zeros(B, dtype=np.uint8)
        for _ in range(110):
            if np.all(env.get_war_clock()["war_active"] == 1):
                break
            env.apply_macro_archetype(0, arch); env.apply_macro_archetype(1, arch)
            env.step_peace_days(28)

        ags, cgs, urs, nrs, nh2s, ucs, ncs, uchs, nchs, ufs, ups, uts, uas, ams, sis, c3s, t_acts, rews, dns = (
            [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], []
        )
        for _ in range(bc_steps):
            ob = obs_b.build_v6(env.get_compact_state(), sides=(0, 1))
            mob = torch.from_numpy(env.get_macro_obs_both()).to(device)
            ag_b = env.get_bot_actions(0); ap_b = env.get_bot_actions(1)
            ta0 = obs_b.pack_actions(torch.from_numpy(ag_b).to(device), 0)
            ta1 = obs_b.pack_actions(torch.from_numpy(ap_b).to(device), 1)
            res = env.step_both(ag_b, ap_b)
            ags.append(ob["actor_grid"]); cgs.append(ob["critic_grid"])
            urs.append(ob["u_raw"]); nrs.append(ob["nb_raw"]); nh2s.append(ob["nb_hop2"])
            ucs.append(ob["u_cell"]); ncs.append(ob["nb_cell"])
            uchs.append(ob["u_cell_hi"]); nchs.append(ob["nb_cell_hi"])
            ufs.append(ob["unit_feats"]); ups.append(ob["unit_provs"])
            uts.append(ob["unit_target_slot"]); uas.append(ob["unit_alive"])
            ams.append(ob["action_mask"]); sis.append(ob["side_id"]); c3s.append(extract_ctx3(mob))
            t_acts.append(torch.cat([ta0, ta1], dim=0))
            rews.append(torch.from_numpy(np.concatenate([res["reward_ger"], res["reward_pol"]])).to(device))
            dns.append(torch.from_numpy(np.concatenate([res["done"], res["done"]]).astype(np.float32)).to(device))

        rew_t = torch.stack(rews, dim=0); dn_t = torch.stack(dns, dim=0)
        ret = torch.zeros_like(rew_t)
        acc_r = torch.zeros_like(rew_t[0])
        for k in range(bc_steps - 1, -1, -1):
            acc_r = rew_t[k] + gamma * (1.0 - dn_t[k]) * acc_r
            ret[k] = acc_r
        ret_norm.update(ret.flatten())
        ret_n = ret_norm.normalize(ret).flatten()

        N = bc_steps * 2 * B
        f_ag = torch.cat(ags, 0); f_cg = torch.cat(cgs, 0); f_ur = torch.cat(urs, 0); f_nr = torch.cat(nrs, 0)
        f_nh2 = torch.cat(nh2s, 0); f_uc = torch.cat(ucs, 0); f_nc = torch.cat(ncs, 0)
        f_uch = torch.cat(uchs, 0); f_nch = torch.cat(nchs, 0)
        f_uf = torch.cat(ufs, 0); f_up = torch.cat(ups, 0); f_ut = torch.cat(uts, 0)
        f_ua = torch.cat(uas, 0); f_am = torch.cat(ams, 0); f_si = torch.cat(sis, 0)
        f_c3 = torch.cat(c3s, 0); f_ta = torch.cat(t_acts, 0)
        f_dir = torch.full((N, 4, 24, 36), 0.5, dtype=torch.bfloat16, device=device)

        layer1.train()
        perm = torch.randperm(N, device=device)
        ub = min(64, minibatch_size)
        ce_sum = acc_sum = cnt = 0.0
        for s in range(0, N, ub):
            mb = perm[s : s + ub]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = layer1.actor_logits_and_sr(
                    f_ag[mb], f_ur[mb], f_nr[mb], f_uc[mb], f_nc[mb],
                    f_uf[mb], f_up[mb], f_ut[mb], f_am[mb], f_si[mb], f_dir[mb], f_c3[mb],
                    nb_hop2=f_nh2[mb], u_cell_hi=f_uch[mb], nb_cell_hi=f_nch[mb],
                )
                vp = layer1.critic_value_fast(f_cg[mb], f_si[mb], f_c3[mb])
            ua_m = f_ua[mb] > 0
            if ua_m.any():
                ce = F.cross_entropy(logits[ua_m].float(), f_ta[mb][ua_m].long())
                acc = (logits[ua_m].argmax(-1) == f_ta[mb][ua_m].long()).float().mean().item() * 100.0
            else:
                ce = torch.zeros((), device=device); acc = 0.0
            vf = 0.5 * F.mse_loss(vp.float(), ret_n[mb])
            opt.zero_grad(set_to_none=True); (ce + 0.5 * vf).backward()
            nn.utils.clip_grad_norm_(layer1.parameters(), 1.0); opt.step()
            ce_sum += float(ce.item()); acc_sum += acc; cnt += 1.0
        last_acc = acc_sum / max(cnt, 1.0)
        if rnd == 1 or rnd % 2 == 0 or rnd == bc_rounds:
            print(f"[L1 v4.5 True-2Hop+96x128 BC {rnd:02d}/{bc_rounds:02d}] ce={ce_sum/max(cnt,1):.3f} | bot_acc={last_acc:.1f}% | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return last_acc


@torch.no_grad()
def eval_m45_comprehensive(
    eval_env: me_sim_py.MeVecEnv,
    obs_b: GpuObsBuilder,
    layer1: MegaV45TacticalGNNNet,
    layer2: TheaterTransformerV45,
    layer3: TemporalMacroTransformerV45,
    device: torch.device,
    use_bf16: bool,
    micro_budget: float,
    eval_war_days: int = 120,
    eval_side: int = 0,
) -> dict:
    """Fixed-seed deterministic M4.5 evaluation with Cooldown-Guarded Event Heads & True 2-Hop GNN."""
    B = eval_env.num_envs
    layer1.eval(); layer2.eval(); layer3.eval()
    eval_env.reset_all(0, 0)
    if eval_side == 0:
        eval_env.set_micro_budget(np.full(B, micro_budget, dtype=np.float32), np.ones(B, dtype=np.float32))
    else:
        eval_env.set_micro_budget(np.ones(B, dtype=np.float32), np.full(B, micro_budget, dtype=np.float32))
    bot_arch = np.array([i % 5 for i in range(B)], dtype=np.uint8)
    hist_ring = MacroHistoryRing(B, layer3.max_hist, layer3.macro_dim, device)
    cd_trk = OpCooldownTracker(B, device)
    sl_s = slice(0, B) if eval_side == 0 else slice(B, 2 * B)

    yr_civ = {"36": [], "37": [], "38": [], "39": []}
    yr_mil = {"36": [], "37": [], "38": [], "39": []}
    for _ in range(120):
        wc = eval_env.get_war_clock()
        if np.all(wc["war_active"] == 1):
            break
        mob = torch.from_numpy(eval_env.get_macro_obs_both()[sl_s]).to(device)
        ms = eval_env.get_macro_masks_both()
        h_obs = hist_ring.push_and_get(mob)
        _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, _, _ = layer3.act(
            h_obs,
            torch.from_numpy(ms["focus_mask"][sl_s]).to(device),
            torch.from_numpy(ms["tech_mask"][sl_s]).to(device),
            torch.from_numpy(ms["decision_mask"][sl_s]).to(device),
            deterministic=True,
            op_cooldowns=cd_trk.get(),
        )
        cd_trk.step_after_ops(soa, dsa, m2a, m3a)
        yr = 1936.0 + float(mob[:, 86].mean().item()) * 8.0
        c_pct = float(wm[:, 0].mean().item()) * 100.0
        m_pct = float(wm[:, 1].mean().item()) * 100.0
        k_yr = "36" if yr < 1937.0 else ("37" if yr < 1938.0 else ("38" if yr < 1939.0 else "39"))
        yr_civ[k_yr].append(c_pct); yr_mil[k_yr].append(m_pct)

        _apply_l3_side(
            eval_env, eval_side,
            wm.cpu().numpy(), fa.cpu().numpy(), ta.cpu().numpy(), da.cpu().numpy(),
            exa.cpu().numpy(), soa.cpu().numpy(), dsa.cpu().numpy(),
            m2a.cpu().numpy(), m3a.cpu().numpy(),
        )
        eval_env.apply_macro_archetype(1 - eval_side, bot_arch)
        eval_env.step_peace_days(14)

    n_steps = max(1, (eval_war_days * 24) // 4)
    tot_rew = np.zeros(B, dtype=np.float64)
    dir_map = torch.full((B, 4, 24, 36), 0.5, dtype=torch.float32, device=device)
    for st in range(n_steps):
        if st % 72 == 0:
            mob = torch.from_numpy(eval_env.get_macro_obs_both()[sl_s]).to(device)
            ms = eval_env.get_macro_masks_both()
            h_obs = hist_ring.push_and_get(mob)
            _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, _, _ = layer3.act(
                h_obs,
                torch.from_numpy(ms["focus_mask"][sl_s]).to(device),
                torch.from_numpy(ms["tech_mask"][sl_s]).to(device),
                torch.from_numpy(ms["decision_mask"][sl_s]).to(device),
                deterministic=True,
                op_cooldowns=cd_trk.get(),
            )
            cd_trk.step_after_ops(soa, dsa, m2a, m3a)
            _apply_l3_side(
                eval_env, eval_side,
                wm.cpu().numpy(), fa.cpu().numpy(), ta.cpu().numpy(), da.cpu().numpy(),
                exa.cpu().numpy(), soa.cpu().numpy(), dsa.cpu().numpy(),
                m2a.cpu().numpy(), m3a.cpu().numpy(),
            )
        ob = obs_b.build_v6(eval_env.get_compact_state(), sides=(eval_side,))
        mob = torch.from_numpy(eval_env.get_macro_obs_both()[sl_s]).to(device)
        if st % 6 == 0:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, _, dir_map, ap, cp_a, _, _ = layer2.act(
                    ob["actor_grid"], None, mob, ob["side_id"], deterministic=True, front_mask=ob["front_mask_24x36"],
                )
            _apply_l2_side(eval_env, eval_side, dir_map.float().cpu().numpy(), ap.float().cpu().numpy(), cp_a.cpu().numpy())
        ctx3 = extract_ctx3(mob)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            acts, sr_f, urg, _, _, _ = layer1.act_fast(
                ob["actor_grid"], ob["u_raw"], ob["nb_raw"], ob["u_cell"], ob["nb_cell"],
                ob["unit_feats"], ob["unit_provs"], ob["unit_target_slot"], ob["unit_alive"],
                ob["action_mask"], ob["side_id"], dir_map, ctx3, deterministic=True,
                nb_hop2=ob["nb_hop2"], u_cell_hi=ob["u_cell_hi"], nb_cell_hi=ob["nb_cell_hi"],
            )
        res = eval_env.step_dual_mode_vs_bot(
            eval_side,
            np.ascontiguousarray(obs_b.unpack_actions(acts, eval_side).cpu().numpy()),
            np.ascontiguousarray(obs_b.unpack_actions(sr_f, eval_side).cpu().numpy()),
            np.ascontiguousarray(unpack_single_f32(obs_b, urg, eval_side).cpu().numpy()),
            bot_arch,
        )
        tot_rew += res["reward_ger"] if eval_side == 0 else res["reward_pol"]

    tel = eval_env.get_grand_telemetry()
    m1 = eval_env.get_m1_telemetry()
    m2 = eval_env.get_m2_telemetry()
    m3 = eval_env.get_m3_telemetry()
    def _avg(xs):
        return round(float(np.mean(xs)), 1) if xs else 0.0
    return {
        "score": round(float(np.mean(tot_rew)), 2),
        "p36_civ": _avg(yr_civ["36"]), "p37_civ": _avg(yr_civ["37"]),
        "p38_civ": _avg(yr_civ["38"]), "p39_civ": _avg(yr_civ["39"]),
        "p38_mil": _avg(yr_mil["38"]), "p39_mil": _avg(yr_mil["39"]),
        "civ": round(float(np.mean(tel["ger_civ"])), 1),
        "mil": round(float(np.mean(tel["ger_mil"])), 1),
        "sticky_eff": round(float(np.mean(m1["ger_sticky_eff"])) * 100.0, 1),
        "spec_ic": round(float(np.mean(m1["ger_specialty_ic"])), 0),
        "eq_fill": round(float(np.mean(m1["ger_div_eq_fill"])) * 100.0, 1),
        "muts": round(float(np.mean(m1["ger_template_mutations"])), 1),
        "cp_ab": round(float(np.mean(m1["ger_cp_abilities"])), 1),
        "tank_d": round(float(np.mean(m2["ger_tank_designs"])), 1),
        "plane_d": round(float(np.mean(m2["ger_plane_designs"])), 1),
        "mio_t": round(float(np.mean(m2["ger_mio_traits"])), 1),
        "rail_hits": round(float(np.mean(m2["ger_rail_hits"])), 1),
        "intel_ops": round(float(np.mean(m2["ger_intel_ops"])), 1),
        "uk_conv": round(float(np.mean(m3["allies_convoy_eff"])) * 100.0, 1),
        "ger_ships": round(float(np.mean(m3["ger_ships"])), 0),
        "ger_subs": round(float(np.mean(m3["ger_subs"])), 0),
        "ger_proj": round(float(np.mean(m3["ger_projects"])), 1),
        "ger_inv": round(float(np.mean(m3["ger_invasions"])), 1),
        "maj_dec": round(float(np.mean(m3["ger_major_decisions"])), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Magna Europa MEGA v4.5 — Upgraded AlphaStar League Trainer")
    parser.add_argument("--scenario", type=str, default="data/europe_1936_m3_3faction.bin")
    parser.add_argument("--run-name", type=str, default="europe_10y_m45_league")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--rollout-steps", type=int, default=20)
    parser.add_argument("--op-interval", type=int, default=6)
    parser.add_argument("--macro-interval", type=int, default=3)
    parser.add_argument("--peace-tick-days", type=int, default=14)
    parser.add_argument("--updates", type=int, default=2400)
    parser.add_argument("--max-minutes", type=float, default=112.0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--micro-batch", type=int, default=128)
    parser.add_argument("--grid-h", type=int, default=96)
    parser.add_argument("--grid-w", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--brain-frac", type=float, default=0.50)
    parser.add_argument("--bc-rounds", type=int, default=8)
    parser.add_argument("--bc-steps", type=int, default=8)
    parser.add_argument("--l2-warm-steps", type=int, default=80)
    parser.add_argument("--l2-actor-start", type=int, default=6)
    parser.add_argument("--l3-actor-start", type=int, default=10)
    parser.add_argument("--snapshot-every", type=int, default=80)
    parser.add_argument("--exploiter-reset-every", type=int, default=240)
    parser.add_argument("--kl-prior-coef", type=float, default=0.04)
    parser.add_argument("--kl-zero-frac", type=float, default=0.35)
    parser.add_argument("--gamma-war", type=float, default=0.999)
    parser.add_argument("--l3-flush-war-steps", type=int, default=8)
    parser.add_argument("--fast-cycle-updates", type=int, default=30)
    parser.add_argument("--deep-cycle-updates", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=80)
    parser.add_argument("--eval-war-days", type=int, default=120)
    parser.add_argument("--ema-tau", type=float, default=0.992)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--log-jsonl", type=str, default="data/train_europe_10y_m45_league.jsonl")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    B_tot = max(8, (args.num_envs // 2) * 2)
    B_half = B_tot // 2

    # Single unified MeVecEnv(B_tot) eliminates Rayon contention & doubles GPU obs batch efficiency!
    env = me_sim_py.MeVecEnv(args.scenario, num_envs=B_tot, step_hours=4, seed=args.seed, domain_randomize=True)
    eval_env = me_sim_py.MeVecEnv(args.scenario, num_envs=4, step_hours=4, seed=args.seed + 999999, domain_randomize=False)

    graph = env.get_graph_tensors()
    nb_table = torch.from_numpy(graph["neighbor_table"])
    nb_attr = torch.from_numpy(graph["neighbor_attr"])
    prov_xy = torch.from_numpy(graph["prov_xy"])
    uc = env.get_compact_state()["unit_meta"][0, :, 0].copy()

    H, W = args.grid_h, args.grid_w
    obs_b = GpuObsBuilder(graph, max_days=env.max_days, max_degree=env.max_degree, grid_h=H, grid_w=W, unit_countries=uc, device=device)
    Fp, Fu, R = env.prov_feat_dim, env.unit_feat_dim, env.num_regions
    D, A = env.max_degree, env.max_degree + 1
    U_s = obs_b.u_side if obs_b.compact_units else env.num_units
    Fm, Nf, Nt, Nd = env.macro_feat_dim, env.num_focuses, env.num_techs, env.num_decisions

    def _build_triplet():
        l3 = TemporalMacroTransformerV45(Fm, 320, 3, 8, 16, Nf, Nt, Nd).to(device)
        l2 = TheaterTransformerV45(Fp, R, Fm, 256, 3, 8).to(device)
        l1 = MegaV45TacticalGNNNet(Fp, Fu, nb_table, nb_attr, prov_xy, args.hidden_dim, H, W).to(device)
        return l1, l2, l3

    layer1, layer2, layer3 = _build_triplet()
    ema_l1, ema_l2, ema_l3 = _build_triplet()
    opp_l1, opp_l2, opp_l3 = _build_triplet()
    exp_l1, exp_l2, exp_l3 = _build_triplet()
    for m in (ema_l1, ema_l2, ema_l3, opp_l1, opp_l2, opp_l3):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    p1 = sum(p.numel() for p in layer1.parameters())
    p2 = sum(p.numel() for p in layer2.parameters())
    p3 = sum(p.numel() for p in layer3.parameters())
    print(
        f"=== Magna Europa MEGA v4.5 AlphaStar League [{args.run_name}] ===\n"
        f"Device : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | bf16={use_bf16}\n"
        f"Theater: {env.num_provs:,} provs (True 96x128 + Sparse 2-Hop GNN + Coop) | {B_tot} unified envs | ub={args.micro_batch}\n"
        f"Params : L3={p3:,} | L2={p2:,} | L1={p1:,} (TOTAL={p1+p2+p3:,} | Fm={Fm})\n"
        f"Upgrades: 4-Group L3 PPO | Omniscient L3 Critic | Time-Limit Bootstrap | Frontline-Masked L2 | Full-Stack Exploiter | EMA Eval",
        flush=True,
    )

    ret_norm1 = RunningReturnNorm(); ret_norm2 = RunningReturnNorm(); ret_norm3 = RunningReturnNorm()
    exp_rn1 = RunningReturnNorm(); exp_rn2 = RunningReturnNorm(); exp_rn3 = RunningReturnNorm()

    prior_l3_sd = warmstart_l3_v45(env, layer3, device, steps=180)
    layer3_prior = TemporalMacroTransformerV45(Fm, 320, 3, 8, 16, Nf, Nt, Nd).to(device).eval()
    layer3_prior.load_state_dict(prior_l3_sd)
    for p in layer3_prior.parameters():
        p.requires_grad_(False)

    if args.l2_warm_steps > 0:
        warmstart_l2_v45(env, obs_b, layer2, device, use_bf16, steps=args.l2_warm_steps)

    bc_acc = run_l1_v45_bc(env, obs_b, layer1, ret_norm1, device, use_bf16, args.bc_rounds, args.bc_steps, args.minibatch_size, 0.995)

    for dst, src in [(ema_l1, layer1), (ema_l2, layer2), (ema_l3, layer3), (exp_l1, layer1), (exp_l2, layer2), (exp_l3, layer3)]:
        dst.load_state_dict(src.state_dict())

    league = AlphaStarLeaguePool(max_snapshots=16)
    league.add_snapshot(0, "seed_bc", layer1, layer2, layer3)

    # Full-stack optimizers for BOTH Main and Exploiter (all with cosine LR decay!)
    base_lrs = {"l1a": 1.0e-4, "l1c": 4.5e-4, "l2a": 1.4e-4, "l2c": 4.0e-4, "l3p": 3.5e-5, "l3w": 3.5e-5, "l3c": 4.5e-4}
    l1_a_opt = torch.optim.AdamW(layer1.actor_parameters(), lr=base_lrs["l1a"], eps=1e-5, fused=(device.type == "cuda"))
    l1_c_opt = torch.optim.AdamW(layer1.critic_parameters(), lr=base_lrs["l1c"], eps=1e-5, fused=(device.type == "cuda"))
    l2_a_opt = torch.optim.AdamW(layer2.actor_parameters(), lr=base_lrs["l2a"], eps=1e-5, fused=(device.type == "cuda"))
    l2_c_opt = torch.optim.AdamW(layer2.critic_parameters(), lr=base_lrs["l2c"], eps=1e-5, fused=(device.type == "cuda"))
    l3_p_opt = torch.optim.AdamW(layer3.peace_actor_parameters(), lr=base_lrs["l3p"], weight_decay=0.0, eps=1e-5, fused=(device.type == "cuda"))
    l3_w_opt = torch.optim.AdamW(layer3.war_actor_parameters(), lr=base_lrs["l3w"], weight_decay=0.0, eps=1e-5, fused=(device.type == "cuda"))
    l3_c_opt = torch.optim.AdamW(layer3.critic_parameters(), lr=base_lrs["l3c"], eps=1e-5, fused=(device.type == "cuda"))

    exp_l1_a_opt = torch.optim.AdamW(exp_l1.actor_parameters(), lr=1.1e-4, eps=1e-5, fused=(device.type == "cuda"))
    exp_l1_c_opt = torch.optim.AdamW(exp_l1.critic_parameters(), lr=4.5e-4, eps=1e-5, fused=(device.type == "cuda"))
    exp_l2_a_opt = torch.optim.AdamW(exp_l2.actor_parameters(), lr=1.4e-4, eps=1e-5, fused=(device.type == "cuda"))
    exp_l2_c_opt = torch.optim.AdamW(exp_l2.critic_parameters(), lr=4.0e-4, eps=1e-5, fused=(device.type == "cuda"))
    exp_l3_p_opt = torch.optim.AdamW(exp_l3.peace_actor_parameters(), lr=3.5e-5, weight_decay=0.0, eps=1e-5, fused=(device.type == "cuda"))
    exp_l3_w_opt = torch.optim.AdamW(exp_l3.war_actor_parameters(), lr=3.5e-5, weight_decay=0.0, eps=1e-5, fused=(device.type == "cuda"))
    exp_l3_c_opt = torch.optim.AdamW(exp_l3.critic_parameters(), lr=4.5e-4, eps=1e-5, fused=(device.type == "cuda"))

    ckpt_dir = Path("checkpoints"); snap_dir = ckpt_dir / "league_snapshots"
    ckpt_dir.mkdir(parents=True, exist_ok=True); snap_dir.mkdir(parents=True, exist_ok=True)
    log_fp = open(args.log_jsonl, "w", encoding="utf-8") if args.log_jsonl else None

    env.reset_all(0, 0)
    bg, bp = sample_dual_mode_budgets(B_tot, args.brain_frac)
    env.set_micro_budget(bg, bp)

    T = args.rollout_steps
    T_op = max(1, (T + args.op_interval - 1) // args.op_interval)
    hist_ring = MacroHistoryRing(2 * B_tot, layer3.max_hist, Fm, device)
    cd_ring = OpCooldownTracker(2 * B_tot, device)
    dir_state = torch.full((2 * B_tot, 4, 24, 36), 0.5, dtype=torch.float32, device=device)

    # Pre-allocated unified rollout buffers (`[T, 2*B_tot, ...]`)
    b1_ag = torch.empty((T, 2 * B_tot, H, W, Fp + 1), dtype=torch.bfloat16, device=device)
    b1_cg = torch.empty((T, 2 * B_tot, H, W, Fp + 1), dtype=torch.bfloat16, device=device)
    b1_ur = torch.empty((T, 2 * B_tot, U_s, Fp), dtype=torch.bfloat16, device=device)
    b1_nr = torch.empty((T, 2 * B_tot, U_s, D, Fp), dtype=torch.bfloat16, device=device)
    b1_nh2 = torch.empty((T, 2 * B_tot, U_s, D, 6), dtype=torch.bfloat16, device=device)
    b1_uc = torch.empty((T, 2 * B_tot, U_s), dtype=torch.int16, device=device)
    b1_nc = torch.empty((T, 2 * B_tot, U_s, D), dtype=torch.int16, device=device)
    b1_uch = torch.empty((T, 2 * B_tot, U_s), dtype=torch.int16, device=device)
    b1_nch = torch.empty((T, 2 * B_tot, U_s, D), dtype=torch.int16, device=device)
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
    b2_fm = torch.empty((T_op, 2 * B_tot, 24, 36), dtype=torch.float32, device=device)
    b2_rdir = torch.empty((T_op, 2 * B_tot, 4, 24, 36), dtype=torch.float32, device=device)
    b2_rair = torch.empty((T_op, 2 * B_tot, R), dtype=torch.float32, device=device)
    b2_cp = torch.empty((T_op, 2 * B_tot, 6), dtype=torch.uint8, device=device)
    b2_lp = torch.empty((T_op, 2 * B_tot), dtype=torch.float32, device=device)
    b2_val = torch.empty((T_op, 2 * B_tot), dtype=torch.float32, device=device)
    b2_rew = torch.empty((T_op, 2 * B_tot), dtype=torch.float32, device=device)
    b2_done = torch.empty((T_op, 2 * B_tot), dtype=torch.float32, device=device)

    def _new_l3_buf():
        return {k: [] for k in (
            "hobs", "opp", "cd", "rc", "fa", "ta", "da", "exa", "soa", "dsa", "m2a", "m3a",
            "fm", "tm", "dm", "lpg", "val", "rew", "term", "trunc", "actm", "iswar",
        )}

    l3_buf_main = _new_l3_buf()
    l3_buf_exp = _new_l3_buf()
    l3_war_ticks_main = 0
    l3_war_ticks_exp = 0
    war_u_a = war_u_b = gens_a = gens_b = 0
    last_kl3 = 0.0
    l3_flushes = 0
    main_steps_done = 0
    league_counts = {"DUAL_SP": 0, "PFSP_HIST": 0, "EXP_HARD": 0, "EXP_TRN": 0, "VS_BOT": 0}
    best_score = -1e9
    total_agent_steps = 0
    total_sim_hours = 0
    t_global = time.perf_counter()
    max_secs = args.max_minutes * 60.0 if args.max_minutes > 0 else 1e18
    last_update_done = 0
    last_eval_upd = 0

    def _save_ckpt(path: Path, upd: int, comb_val: float, m1, m2, m3) -> None:
        torch.save(
            {
                "arch": "mega_v4_5",
                "run_name": args.run_name,
                "update": upd,
                "combined_score": round(comb_val, 2),
                "hidden_dim": args.hidden_dim,
                "grid_h": H, "grid_w": W,
                "prov_feat_dim": Fp, "unit_feat_dim": Fu, "macro_feat_dim": Fm,
                "num_focuses": Nf, "num_techs": Nt, "num_decisions": Nd, "num_regions": R,
                "bc_acc": round(bc_acc, 2),
                "layer1": m1.state_dict(), "layer2": m2.state_dict(), "layer3": m3.state_dict(),
            },
            path,
        )

    def _flush_l3(
        buf: dict,
        mod_l3: TemporalMacroTransformerV45,
        p_opt, w_opt, c_opt,
        rn3: RunningReturnNorm,
        h_next_all: torch.Tensor,
        opp_next_all: torch.Tensor,
        do_actor: bool,
        kl_prior_cur: float,
    ) -> tuple[float, int]:
        if not buf["hobs"]:
            return 0.0, 0
        Tm = len(buf["hobs"])
        t_ho = torch.stack(buf["hobs"], 0); t_opp = torch.stack(buf["opp"], 0); t_cd = torch.stack(buf["cd"], 0)
        t_rc = torch.stack(buf["rc"], 0); t_fa = torch.stack(buf["fa"], 0); t_ta = torch.stack(buf["ta"], 0); t_da = torch.stack(buf["da"], 0)
        t_ex = torch.stack(buf["exa"], 0); t_so = torch.stack(buf["soa"], 0); t_ds = torch.stack(buf["dsa"], 0)
        t_m2 = torch.stack(buf["m2a"], 0); t_m3 = torch.stack(buf["m3a"], 0)
        t_fm = torch.stack(buf["fm"], 0); t_tm = torch.stack(buf["tm"], 0); t_dm = torch.stack(buf["dm"], 0)
        t_olpg = torch.stack(buf["lpg"], 0); t_val = torch.stack(buf["val"], 0)
        t_rew = torch.stack(buf["rew"], 0); t_term = torch.stack(buf["term"], 0); t_trunc = torch.stack(buf["trunc"], 0)
        t_am = torch.stack(buf["actm"], 0); t_iw = torch.stack(buf["iswar"], 0)

        with torch.no_grad():
            lv3 = mod_l3.critic_value(h_next_all, opp_next_all).view(2, B_tot)

        # EXACT Time-Limit Bootstrap vs Terminal Done GAE (`gamma_peace = 1.0`, `gamma_war = 0.999`)!
        # True win/loss (`term=1`) zeroes future value; horizon truncation (`trunc=1`) BOOTSTRAPS `next_v` & resets `last_gae`!
        adv3 = torch.zeros_like(t_rew)
        last_gae = torch.zeros((2, B_tot), dtype=torch.float32, device=device)
        next_v = lv3
        for k in range(Tm - 1, -1, -1):
            active = t_am[k] > 0.5
            g_k = torch.where(t_iw[k], torch.full_like(t_rew[k], args.gamma_war), torch.ones_like(t_rew[k]))
            nonterm = 1.0 - t_term[k]
            cont_gae = (1.0 - t_term[k]) * (1.0 - t_trunc[k])
            delta = t_rew[k] + g_k * next_v * nonterm - t_val[k]
            new_gae = delta + g_k * 0.96 * cont_gae * last_gae
            adv3[k] = torch.where(active, new_gae, torch.zeros_like(new_gae))
            last_gae = torch.where(active, new_gae, last_gae)
            next_v = torch.where(active, t_val[k], next_v)
        ret3 = adv3 + t_val

        valid = t_am > 0.5
        kl_sum = 0.0; cnt = 0
        if valid.any():
            rn3.update(ret3[valid])
            v_ret_n = rn3.normalize(ret3[valid])
            v_adv = adv3[valid]
            v_adv = (v_adv - v_adv.mean()) / (v_adv.std() + 1e-8)
            v_ho = t_ho[valid]; v_opp = t_opp[valid]; v_cd = t_cd[valid]
            v_rc = t_rc[valid]; v_fa = t_fa[valid]; v_ta = t_ta[valid]; v_da = t_da[valid]
            v_ex = t_ex[valid]; v_so = t_so[valid]; v_ds = t_ds[valid]; v_m2 = t_m2[valid]; v_m3 = t_m3[valid]
            v_fm = t_fm[valid]; v_tm = t_tm[valid]; v_dm = t_dm[valid]; v_olpg = t_olpg[valid]; v_iw = t_iw[valid]
            N3 = v_ho.shape[0]
            mod_l3.train()
            stop3 = False
            grp_w = torch.tensor([1.0, 0.9, 0.7, 0.7], device=device)
            for _ in range(2):
                if stop3:
                    break
                perm = torch.randperm(N3, device=device)
                for s in range(0, N3, min(256, N3)):
                    mb = perm[s : s + min(256, N3)]
                    nlpg, ent, vp = mod_l3.evaluate_grouped(
                        v_ho[mb], v_rc[mb], v_fa[mb], v_ta[mb], v_da[mb],
                        v_ex[mb], v_so[mb], v_ds[mb], v_m2[mb], v_m3[mb],
                        v_fm[mb], v_tm[mb], v_dm[mb], v_opp[mb], v_cd[mb],
                    )
                    vf = 0.5 * F.mse_loss(vp.float(), v_ret_n[mb])
                    c_opt.zero_grad(set_to_none=True)
                    if do_actor:
                        # 4-Group Independent PPO Clip (`econ / sys / mil / strat`) — ZERO free-rider pollution!
                        lr_dg = (nlpg.float() - v_olpg[mb]).clamp(-5.0, 5.0)  # [MB, 4]
                        ratio_g = lr_dg.exp()
                        kl_g = ((ratio_g - 1.0) - lr_dg).mean(dim=0)          # [4]
                        kl_mean = float(kl_g.mean().item())
                        if not math.isfinite(kl_mean):
                            continue
                        if float(kl_g.max().item()) > 0.045 or kl_mean > 0.028:
                            stop3 = True
                            break
                        adv_u = v_adv[mb].unsqueeze(-1)
                        pg_g = -torch.min(adv_u * ratio_g, adv_u * ratio_g.clamp(0.88, 1.12)).mean(dim=0)
                        pg = (pg_g * grp_w).sum() / grp_w.sum()
                        kl_anc = torch.zeros((), device=device)
                        if kl_prior_cur > 1e-5:
                            with torch.no_grad():
                                p_mu, *_ = layer3_prior.forward_all(v_ho[mb], None, v_cd[mb])
                            c_mu, *_ = mod_l3.forward_all(v_ho[mb], None, v_cd[mb])
                            kl_anc = kl_prior_cur * F.mse_loss(mod_l3.raw_to_weights(c_mu), mod_l3.raw_to_weights(p_mu))
                        has_p = bool((~v_iw[mb]).any().item())
                        has_w = bool(v_iw[mb].any().item())
                        if has_p: p_opt.zero_grad(set_to_none=True)
                        if has_w: w_opt.zero_grad(set_to_none=True)
                        (pg - 0.010 * ent.float().mean() + kl_anc + vf).backward()
                        if has_p:
                            nn.utils.clip_grad_norm_(mod_l3.peace_actor_parameters(), 0.5); p_opt.step()
                        if has_w:
                            nn.utils.clip_grad_norm_(mod_l3.war_actor_parameters(), 0.5); w_opt.step()
                        nn.utils.clip_grad_norm_(mod_l3.critic_parameters(), 0.5); c_opt.step()
                        kl_sum += kl_mean; cnt += 1
                    else:
                        vf.backward()
                        nn.utils.clip_grad_norm_(mod_l3.critic_parameters(), 0.5); c_opt.step()
        for lst in buf.values():
            lst.clear()
        return (kl_sum / max(cnt, 1)), cnt

    LEAGUE_CYCLE = (
        "DUAL_SP", "PFSP_HIST", "DUAL_SP", "VS_BOT", "PFSP_HIST",
        "EXP_TRN", "DUAL_SP", "EXP_HARD", "PFSP_HIST", "DUAL_SP",
        "VS_BOT", "PFSP_HIST", "DUAL_SP", "EXP_TRN", "PFSP_HIST",
        "EXP_HARD", "DUAL_SP", "VS_BOT", "PFSP_HIST", "DUAL_SP",
    )

    try:
        for update in range(1, args.updates + 1):
            elapsed_s = time.perf_counter() - t_global
            if elapsed_s >= max_secs:
                print(f"[M4.5 League] Reached wall-clock budget ({elapsed_s/60.0:.1f}m >= {args.max_minutes:.0f}m) at update {update-1}.", flush=True)
                break
            last_update_done = update
            t_u0 = time.perf_counter()
            layer1.eval(); layer2.eval(); layer3.eval()
            exp_l1.eval(); exp_l2.eval(); exp_l3.eval()

            prog_t = min(1.0, elapsed_s / max_secs) if args.max_minutes > 0 else (update / max(args.updates, 1))
            prog = max(prog_t, update / max(args.updates, 1))
            kl_prior_cur = args.kl_prior_coef * max(0.0, 1.0 - prog / max(args.kl_zero_frac, 0.05))
            # Full-stack Cosine LR Decay (`1.0x -> 0.25x`) across L1, L2, L3, & Critics!
            lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for opt_i, k_lr in [(l1_a_opt, "l1a"), (l1_c_opt, "l1c"), (l2_a_opt, "l2a"), (l2_c_opt, "l2c"), (l3_p_opt, "l3p"), (l3_w_opt, "l3w"), (l3_c_opt, "l3c")]:
                for pg in opt_i.param_groups:
                    pg["lr"] = base_lrs[k_lr] * lr_mult

            rl_side = 0 if (update % 2 == 1) else 1
            active_snap: LeagueSnapshot | None = None
            if update <= 3:
                mode = "VS_BOT"
            else:
                mode = LEAGUE_CYCLE[(update - 4) % len(LEAGUE_CYCLE)]
                if mode == "PFSP_HIST":
                    active_snap = league.sample_pfsp()
                    if active_snap is not None:
                        opp_l1.load_state_dict(active_snap.l1); opp_l2.load_state_dict(active_snap.l2); opp_l3.load_state_dict(active_snap.l3)
                    else:
                        mode = "DUAL_SP"
                elif mode == "EXP_HARD":
                    opp_l1.load_state_dict(exp_l1.state_dict()); opp_l2.load_state_dict(exp_l2.state_dict()); opp_l3.load_state_dict(exp_l3.state_dict())
                elif mode == "EXP_TRN":
                    opp_l1.load_state_dict(layer1.state_dict()); opp_l2.load_state_dict(layer2.state_dict()); opp_l3.load_state_dict(layer3.state_dict())
            league_counts[mode] += 1

            is_exp = mode == "EXP_TRN"
            trn_l1 = exp_l1 if is_exp else layer1
            trn_l2 = exp_l2 if is_exp else layer2
            trn_l3 = exp_l3 if is_exp else layer3
            use_nn_opp = mode in ("PFSP_HIST", "EXP_HARD", "EXP_TRN")
            l3_buf = l3_buf_exp if is_exp else l3_buf_main
            bot_arch = np.random.randint(0, 5, size=B_tot, dtype=np.uint8)

            # 1. Fast-forward Peace Buildup envs (1936 -> 1939.9, STRICT 0.0 economic shaping!)
            for _ in range(110):
                wc = env.get_war_clock()["war_active"]
                if np.all(wc == 1):
                    break
                m_both = torch.from_numpy(env.get_macro_obs_both()).to(device)  # [2*B_tot, Fm]
                opp_cur = torch.cat([m_both[B_tot:], m_both[:B_tot]], dim=0)    # Exact opponent macro for Omniscient Critic!
                h_all = hist_ring.push_and_get(m_both)
                cd_cur = cd_ring.get()
                ms = env.get_macro_masks_both()
                fm_all = torch.from_numpy(ms["focus_mask"]).to(device)
                tm_all = torch.from_numpy(ms["tech_mask"]).to(device)
                dm_all = torch.from_numpy(ms["decision_mask"]).to(device)

                with torch.no_grad():
                    rc, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, lpg, v3 = trn_l3.act_grouped(
                        h_all, fm_all, tm_all, dm_all, opp_obs=opp_cur, op_cooldowns=cd_cur
                    )
                w_np = wm.cpu().numpy(); fa_np = fa.cpu().numpy(); ta_np = ta.cpu().numpy(); da_np = da.cpu().numpy()
                ex_np = exa.cpu().numpy(); so_np = soa.cpu().numpy(); ds_np = dsa.cpu().numpy()
                m2_np = m2a.cpu().numpy(); m3_np = m3a.cpu().numpy()

                if use_nn_opp:
                    opp_s = 1 - rl_side
                    opp_sl = slice(opp_s * B_tot, (opp_s + 1) * B_tot)
                    with torch.no_grad():
                        _, owm, ofa, ota, oda, oex, oso, ods, om2, om3, _, _ = opp_l3.act_grouped(
                            h_all[opp_sl], fm_all[opp_sl], tm_all[opp_sl], dm_all[opp_sl], op_cooldowns=cd_cur[opp_sl]
                        )
                    w_np[opp_sl] = owm.cpu().numpy(); fa_np[opp_sl] = ofa.cpu().numpy(); ta_np[opp_sl] = ota.cpu().numpy()
                    da_np[opp_sl] = oda.cpu().numpy(); ex_np[opp_sl] = oex.cpu().numpy(); so_np[opp_sl] = oso.cpu().numpy()
                    ds_np[opp_sl] = ods.cpu().numpy(); m2_np[opp_sl] = om2.cpu().numpy(); m3_np[opp_sl] = om3.cpu().numpy()
                    soa_eff = soa.clone(); dsa_eff = dsa.clone(); m2_eff = m2a.clone(); m3_eff = m3a.clone()
                    soa_eff[opp_sl] = oso; dsa_eff[opp_sl] = ods; m2_eff[opp_sl] = om2; m3_eff[opp_sl] = om3
                    cd_ring.step_after_ops(soa_eff, dsa_eff, m2_eff, m3_eff)
                else:
                    cd_ring.step_after_ops(soa, dsa, m2a, m3a)

                _apply_l3_side(env, 0, w_np[:B_tot], fa_np[:B_tot], ta_np[:B_tot], da_np[:B_tot], ex_np[:B_tot], so_np[:B_tot], ds_np[:B_tot], m2_np[:B_tot], m3_np[:B_tot])
                _apply_l3_side(env, 1, w_np[B_tot:], fa_np[B_tot:], ta_np[B_tot:], da_np[B_tot:], ex_np[B_tot:], so_np[B_tot:], ds_np[B_tot:], m2_np[B_tot:], m3_np[B_tot:])
                rp = env.step_peace_days(args.peace_tick_days)
                total_sim_hours += int(np.sum(wc == 0)) * args.peace_tick_days * 24

                p_mask = torch.from_numpy((wc == 0).astype(np.float32)).to(device)
                act_m = torch.stack([p_mask, p_mask], dim=0)
                if mode != "DUAL_SP":
                    act_m[1 - rl_side].zero_()
                r0 = torch.from_numpy(rp["reward_ger"]).to(device)
                r1 = torch.from_numpy(rp["reward_pol"]).to(device)

                l3_buf["hobs"].append(h_all.view(2, B_tot, layer3.max_hist, Fm))
                l3_buf["opp"].append(opp_cur.view(2, B_tot, Fm))
                l3_buf["cd"].append(cd_cur.view(2, B_tot, 8))
                l3_buf["rc"].append(rc.view(2, B_tot, 17)); l3_buf["fa"].append(fa.view(2, B_tot))
                l3_buf["ta"].append(ta.view(2, B_tot)); l3_buf["da"].append(da.view(2, B_tot))
                l3_buf["exa"].append(exa.view(2, B_tot)); l3_buf["soa"].append(soa.view(2, B_tot)); l3_buf["dsa"].append(dsa.view(2, B_tot))
                l3_buf["m2a"].append(m2a.view(2, B_tot, 4)); l3_buf["m3a"].append(m3a.view(2, B_tot, 2))
                l3_buf["fm"].append(fm_all.view(2, B_tot, Nf)); l3_buf["tm"].append(tm_all.view(2, B_tot, Nt)); l3_buf["dm"].append(dm_all.view(2, B_tot, Nd))
                l3_buf["lpg"].append(lpg.view(2, B_tot, 4)); l3_buf["val"].append(v3.view(2, B_tot))
                l3_buf["rew"].append(torch.stack([r0, r1], dim=0))
                l3_buf["term"].append(torch.zeros((2, B_tot), dtype=torch.float32, device=device))
                l3_buf["trunc"].append(torch.zeros((2, B_tot), dtype=torch.float32, device=device))
                l3_buf["actm"].append(act_m)
                l3_buf["iswar"].append(torch.zeros((2, B_tot), dtype=torch.bool, device=device))

            # 2. Wartime L3 Macro Decision every `macro_interval` updates (for BOTH Main and Exploiter!)
            if update == 1 or update % args.macro_interval == 0 or is_exp:
                m_both = torch.from_numpy(env.get_macro_obs_both()).to(device)
                opp_cur = torch.cat([m_both[B_tot:], m_both[:B_tot]], dim=0)
                h_all = hist_ring.push_and_get(m_both)
                cd_cur = cd_ring.get()
                ms = env.get_macro_masks_both()
                fm_all = torch.from_numpy(ms["focus_mask"]).to(device)
                tm_all = torch.from_numpy(ms["tech_mask"]).to(device)
                dm_all = torch.from_numpy(ms["decision_mask"]).to(device)
                with torch.no_grad():
                    rc, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, lpg, v3 = trn_l3.act_grouped(
                        h_all, fm_all, tm_all, dm_all, opp_obs=opp_cur, op_cooldowns=cd_cur
                    )
                w_np = wm.cpu().numpy(); fa_np = fa.cpu().numpy(); ta_np = ta.cpu().numpy(); da_np = da.cpu().numpy()
                ex_np = exa.cpu().numpy(); so_np = soa.cpu().numpy(); ds_np = dsa.cpu().numpy()
                m2_np = m2a.cpu().numpy(); m3_np = m3a.cpu().numpy()
                if use_nn_opp:
                    opp_s = 1 - rl_side
                    opp_sl = slice(opp_s * B_tot, (opp_s + 1) * B_tot)
                    with torch.no_grad():
                        _, owm, ofa, ota, oda, oex, oso, ods, om2, om3, _, _ = opp_l3.act_grouped(
                            h_all[opp_sl], fm_all[opp_sl], tm_all[opp_sl], dm_all[opp_sl], op_cooldowns=cd_cur[opp_sl]
                        )
                    w_np[opp_sl] = owm.cpu().numpy(); fa_np[opp_sl] = ofa.cpu().numpy(); ta_np[opp_sl] = ota.cpu().numpy()
                    da_np[opp_sl] = oda.cpu().numpy(); ex_np[opp_sl] = oex.cpu().numpy(); so_np[opp_sl] = oso.cpu().numpy()
                    ds_np[opp_sl] = ods.cpu().numpy(); m2_np[opp_sl] = om2.cpu().numpy(); m3_np[opp_sl] = om3.cpu().numpy()
                    soa_eff = soa.clone(); dsa_eff = dsa.clone(); m2_eff = m2a.clone(); m3_eff = m3a.clone()
                    soa_eff[opp_sl] = oso; dsa_eff[opp_sl] = ods; m2_eff[opp_sl] = om2; m3_eff[opp_sl] = om3
                    cd_ring.step_after_ops(soa_eff, dsa_eff, m2_eff, m3_eff)
                else:
                    cd_ring.step_after_ops(soa, dsa, m2a, m3a)

                _apply_l3_side(env, 0, w_np[:B_tot], fa_np[:B_tot], ta_np[:B_tot], da_np[:B_tot], ex_np[:B_tot], so_np[:B_tot], ds_np[:B_tot], m2_np[:B_tot], m3_np[:B_tot])
                _apply_l3_side(env, 1, w_np[B_tot:], fa_np[B_tot:], ta_np[B_tot:], da_np[B_tot:], ex_np[B_tot:], so_np[B_tot:], ds_np[B_tot:], m2_np[B_tot:], m3_np[B_tot:])
                act_m_w = torch.ones((2, B_tot), dtype=torch.float32, device=device)
                if mode != "DUAL_SP":
                    act_m_w[1 - rl_side].zero_()
                l3_buf["hobs"].append(h_all.view(2, B_tot, layer3.max_hist, Fm))
                l3_buf["opp"].append(opp_cur.view(2, B_tot, Fm))
                l3_buf["cd"].append(cd_cur.view(2, B_tot, 8))
                l3_buf["rc"].append(rc.view(2, B_tot, 17)); l3_buf["fa"].append(fa.view(2, B_tot))
                l3_buf["ta"].append(ta.view(2, B_tot)); l3_buf["da"].append(da.view(2, B_tot))
                l3_buf["exa"].append(exa.view(2, B_tot)); l3_buf["soa"].append(soa.view(2, B_tot)); l3_buf["dsa"].append(dsa.view(2, B_tot))
                l3_buf["m2a"].append(m2a.view(2, B_tot, 4)); l3_buf["m3a"].append(m3a.view(2, B_tot, 2))
                l3_buf["fm"].append(fm_all.view(2, B_tot, Nf)); l3_buf["tm"].append(tm_all.view(2, B_tot, Nt)); l3_buf["dm"].append(dm_all.view(2, B_tot, Nd))
                l3_buf["lpg"].append(lpg.view(2, B_tot, 4)); l3_buf["val"].append(v3.view(2, B_tot))
                l3_buf["rew"].append(torch.zeros((2, B_tot), dtype=torch.float32, device=device))
                l3_buf["term"].append(torch.zeros((2, B_tot), dtype=torch.float32, device=device))
                l3_buf["trunc"].append(torch.zeros((2, B_tot), dtype=torch.float32, device=device))
                l3_buf["actm"].append(act_m_w)
                l3_buf["iswar"].append(torch.ones((2, B_tot), dtype=torch.bool, device=device))
                if is_exp:
                    l3_war_ticks_exp += 1
                else:
                    l3_war_ticks_main += 1

            # 3. Unified Single-MeVecEnv Wartime Rollout (`T` 4-hour steps across `B_tot` worlds)
            op_idx = 0
            active_batch = 2 * B_tot if mode == "DUAL_SP" else B_tot
            b2_rew.zero_(); b2_done.zero_()
            pfsp_score_acc = 0.0

            for t in range(T):
                sides_t = (0, 1) if (mode == "DUAL_SP" or use_nn_opp) else (rl_side,)
                ob = obs_b.build_v6(env.get_compact_state(), sides=sides_t)
                m_both = torch.from_numpy(env.get_macro_obs_both()).to(device)

                if mode == "DUAL_SP":
                    ag, cg, ur, nr, nh2 = ob["actor_grid"], ob["critic_grid"], ob["u_raw"], ob["nb_raw"], ob["nb_hop2"]
                    uc_t, nc_t, uch_t, nch_t = ob["u_cell"], ob["nb_cell"], ob["u_cell_hi"], ob["nb_cell_hi"]
                    fm24, uf, up, ut, ua, am, si = ob["front_mask_24x36"], ob["unit_feats"], ob["unit_provs"], ob["unit_target_slot"], ob["unit_alive"], ob["action_mask"], ob["side_id"]
                    mob = m_both
                    opp_sl = None
                else:
                    sl_r = slice(0, B_tot) if (len(sides_t) == 1 or rl_side == 0) else slice(B_tot, 2 * B_tot)
                    sl_mr = slice(0, B_tot) if rl_side == 0 else slice(B_tot, 2 * B_tot)
                    ag, cg, ur, nr, nh2 = ob["actor_grid"][sl_r], ob["critic_grid"][sl_r], ob["u_raw"][sl_r], ob["nb_raw"][sl_r], ob["nb_hop2"][sl_r]
                    uc_t, nc_t, uch_t, nch_t = ob["u_cell"][sl_r], ob["nb_cell"][sl_r], ob["u_cell_hi"][sl_r], ob["nb_cell_hi"][sl_r]
                    fm24, uf, up, ut, ua, am, si = ob["front_mask_24x36"][sl_r], ob["unit_feats"][sl_r], ob["unit_provs"][sl_r], ob["unit_target_slot"][sl_r], ob["unit_alive"][sl_r], ob["action_mask"][sl_r], ob["side_id"][sl_r]
                    mob = m_both[sl_mr]
                    opp_sl = (slice(B_tot, 2 * B_tot) if rl_side == 0 else slice(0, B_tot)) if use_nn_opp else None

                if t % args.op_interval == 0:
                    op_idx = t // args.op_interval
                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        rdir, rair, dm_sig, air_p, cp_a, lp2, v2 = trn_l2.act(ag, cg, mob, si, front_mask=fm24)
                    b2_ag[op_idx, :active_batch].copy_(ag); b2_cg[op_idx, :active_batch].copy_(cg)
                    b2_mob[op_idx, :active_batch].copy_(mob); b2_si[op_idx, :active_batch].copy_(si)
                    b2_fm[op_idx, :active_batch].copy_(fm24)
                    b2_rdir[op_idx, :active_batch].copy_(rdir.float()); b2_rair[op_idx, :active_batch].copy_(rair.float())
                    b2_cp[op_idx, :active_batch].copy_(cp_a); b2_lp[op_idx, :active_batch].copy_(lp2.float()); b2_val[op_idx, :active_batch].copy_(v2.float())
                    dp_np = dm_sig.float().cpu().numpy(); ap_np = air_p.float().cpu().numpy(); cp_np = cp_a.cpu().numpy()

                    if mode == "DUAL_SP":
                        dir_state.copy_(dm_sig)
                        _apply_l2_side(env, 0, dp_np[:B_tot], ap_np[:B_tot], cp_np[:B_tot])
                        _apply_l2_side(env, 1, dp_np[B_tot:], ap_np[B_tot:], cp_np[B_tot:])
                    else:
                        sl_d = slice(0, B_tot) if rl_side == 0 else slice(B_tot, 2 * B_tot)
                        dir_state[sl_d].copy_(dm_sig)
                        _apply_l2_side(env, rl_side, dp_np, ap_np, cp_np)
                        if opp_sl is not None:
                            opp_s = 1 - rl_side
                            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                _, _, odm_sig, oair_p, ocp_a, _, _ = opp_l2.act(
                                    ob["actor_grid"][opp_sl], None, m_both[opp_sl], ob["side_id"][opp_sl],
                                    front_mask=ob["front_mask_24x36"][opp_sl],
                                )
                            dir_state[opp_sl].copy_(odm_sig)
                            _apply_l2_side(env, opp_s, odm_sig.float().cpu().numpy(), oair_p.float().cpu().numpy(), ocp_a.cpu().numpy())

                cur_dir = dir_state if mode == "DUAL_SP" else dir_state[slice(0, B_tot) if rl_side == 0 else slice(B_tot, 2 * B_tot)]
                ctx3 = extract_ctx3(mob)

                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    acts, sr_f, urg, lp1, v1, exm = trn_l1.act_fast(
                        ag, ur, nr, uc_t, nc_t, uf, up, ut, ua, am, si, cur_dir, ctx3, cg,
                        nb_hop2=nh2, u_cell_hi=uch_t, nb_cell_hi=nch_t,
                    )

                b1_ag[t, :active_batch].copy_(ag); b1_cg[t, :active_batch].copy_(cg)
                b1_ur[t, :active_batch].copy_(ur); b1_nr[t, :active_batch].copy_(nr); b1_nh2[t, :active_batch].copy_(nh2)
                b1_uc[t, :active_batch].copy_(uc_t); b1_nc[t, :active_batch].copy_(nc_t)
                b1_uch[t, :active_batch].copy_(uch_t); b1_nch[t, :active_batch].copy_(nch_t)
                b1_uf[t, :active_batch].copy_(uf); b1_up[t, :active_batch].copy_(up)
                b1_ut[t, :active_batch].copy_(ut); b1_ua[t, :active_batch].copy_(ua)
                b1_am[t, :active_batch].copy_(am); b1_si[t, :active_batch].copy_(si)
                b1_dir[t, :active_batch].copy_(cur_dir.to(torch.bfloat16)); b1_ctx[t, :active_batch].copy_(ctx3)
                b1_act[t, :active_batch].copy_(acts); b1_sr[t, :active_batch].copy_(sr_f)
                b1_exm[t, :active_batch].copy_(exm.to(torch.uint8))
                b1_lp[t, :active_batch].copy_(lp1.float()); b1_val[t, :active_batch].copy_(v1.float())

                if mode == "DUAL_SP":
                    act_d = unpack_dual_u8(obs_b, acts, B_tot).cpu().numpy()
                    sr_d = unpack_dual_u8(obs_b, sr_f, B_tot).cpu().numpy()
                    urg_d = unpack_dual_f32(obs_b, urg, B_tot).cpu().numpy()
                    res = env.step_dual_mode(
                        np.ascontiguousarray(act_d[0]), np.ascontiguousarray(sr_d[0]), np.ascontiguousarray(urg_d[0]),
                        np.ascontiguousarray(act_d[1]), np.ascontiguousarray(sr_d[1]), np.ascontiguousarray(urg_d[1]),
                    )
                elif use_nn_opp and opp_sl is not None:
                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        o_acts, o_sr, o_urg, _, _, _ = opp_l1.act_fast(
                            ob["actor_grid"][opp_sl], ob["u_raw"][opp_sl], ob["nb_raw"][opp_sl],
                            ob["u_cell"][opp_sl], ob["nb_cell"][opp_sl], ob["unit_feats"][opp_sl],
                            ob["unit_provs"][opp_sl], ob["unit_target_slot"][opp_sl], ob["unit_alive"][opp_sl],
                            ob["action_mask"][opp_sl], ob["side_id"][opp_sl], dir_state[opp_sl],
                            extract_ctx3(m_both[opp_sl]),
                            nb_hop2=ob["nb_hop2"][opp_sl], u_cell_hi=ob["u_cell_hi"][opp_sl], nb_cell_hi=ob["nb_cell_hi"][opp_sl],
                        )
                    pair_a = torch.cat([acts, o_acts], 0) if rl_side == 0 else torch.cat([o_acts, acts], 0)
                    pair_s = torch.cat([sr_f, o_sr], 0) if rl_side == 0 else torch.cat([o_sr, sr_f], 0)
                    pair_u = torch.cat([urg, o_urg], 0) if rl_side == 0 else torch.cat([o_urg, urg], 0)
                    act_d = unpack_dual_u8(obs_b, pair_a, B_tot).cpu().numpy()
                    sr_d = unpack_dual_u8(obs_b, pair_s, B_tot).cpu().numpy()
                    urg_d = unpack_dual_f32(obs_b, pair_u, B_tot).cpu().numpy()
                    res = env.step_dual_mode(
                        np.ascontiguousarray(act_d[0]), np.ascontiguousarray(sr_d[0]), np.ascontiguousarray(urg_d[0]),
                        np.ascontiguousarray(act_d[1]), np.ascontiguousarray(sr_d[1]), np.ascontiguousarray(urg_d[1]),
                    )
                else:
                    res = env.step_dual_mode_vs_bot(
                        rl_side,
                        np.ascontiguousarray(obs_b.unpack_actions(acts, rl_side).cpu().numpy()),
                        np.ascontiguousarray(obs_b.unpack_actions(sr_f, rl_side).cpu().numpy()),
                        np.ascontiguousarray(unpack_single_f32(obs_b, urg, rl_side).cpu().numpy()),
                        bot_arch,
                    )

                total_agent_steps += active_batch
                total_sim_hours += B_tot * 4
                r0 = torch.from_numpy(res["reward_ger"]).to(device)
                r1 = torch.from_numpy(res["reward_pol"]).to(device)
                dn = torch.from_numpy(res["done"].astype(np.float32)).to(device)
                if mode == "DUAL_SP":
                    r_cat = torch.cat([r0, r1], dim=0); d_cat = torch.cat([dn, dn], dim=0)
                else:
                    r_cat = r0 if rl_side == 0 else r1; d_cat = dn
                    if active_snap is not None:
                        pfsp_score_acc += float(r_cat.mean().item())
                b1_rew[t, :active_batch].copy_(r_cat); b1_done[t, :active_batch].copy_(d_cat)
                b2_rew[op_idx, :active_batch] += r_cat
                b2_done[op_idx, :active_batch] = torch.maximum(b2_done[op_idx, :active_batch], d_cat)
                if l3_buf["rew"]:
                    l3_buf["rew"][-1][0] += r0; l3_buf["rew"][-1][1] += r1
                    l3_buf["term"][-1][0] = torch.maximum(l3_buf["term"][-1][0], dn)
                    l3_buf["term"][-1][1] = torch.maximum(l3_buf["term"][-1][1], dn)
                dm_np = res["done"] == 1
                if np.any(dm_np):
                    rm = torch.from_numpy(np.concatenate([dm_np, dm_np])).to(device)
                    hist_ring.initialized[rm] = False
                    cd_ring.reset_mask(rm)

            if active_snap is not None:
                league.record_outcome(active_snap, pfsp_score_acc)

            # 4. PPO Update Layer 1 (Main or Exploiter, ub=128 on RTX 5090!)
            sides_f = (0, 1) if mode == "DUAL_SP" else (rl_side,)
            ob_f = obs_b.build_v6(env.get_compact_state(), sides=sides_f)
            m_f_both = torch.from_numpy(env.get_macro_obs_both()).to(device)
            m_f = m_f_both if mode == "DUAL_SP" else m_f_both[slice(0, B_tot) if rl_side == 0 else slice(B_tot, 2 * B_tot)]
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                lv1 = trn_l1.critic_value_fast(ob_f["critic_grid"], ob_f["side_id"], extract_ctx3(m_f)).float()
                lv2 = trn_l2.critic_value(ob_f["critic_grid"], ob_f["side_id"], m_f).float()

            rn1 = exp_rn1 if is_exp else ret_norm1
            a1_opt = exp_l1_a_opt if is_exp else l1_a_opt
            c1_opt = exp_l1_c_opt if is_exp else l1_c_opt
            adv1, ret1 = compute_gae(b1_rew[:, :active_batch], b1_val[:, :active_batch], b1_done[:, :active_batch], lv1, 0.995, 0.95)
            rn1.update(ret1.flatten())
            ret1_n = rn1.normalize(ret1).flatten()
            adv1_f = ((adv1 - adv1.mean()) / (adv1.std() + 1e-8)).flatten()

            N1 = T * active_batch
            f_ag = b1_ag[:, :active_batch].reshape(N1, H, W, Fp + 1); f_cg = b1_cg[:, :active_batch].reshape(N1, H, W, Fp + 1)
            f_ur = b1_ur[:, :active_batch].reshape(N1, U_s, Fp); f_nr = b1_nr[:, :active_batch].reshape(N1, U_s, D, Fp)
            f_nh2 = b1_nh2[:, :active_batch].reshape(N1, U_s, D, 6)
            f_uc = b1_uc[:, :active_batch].reshape(N1, U_s); f_nc = b1_nc[:, :active_batch].reshape(N1, U_s, D)
            f_uch = b1_uch[:, :active_batch].reshape(N1, U_s); f_nch = b1_nch[:, :active_batch].reshape(N1, U_s, D)
            f_uf = b1_uf[:, :active_batch].reshape(N1, U_s, Fu); f_up = b1_up[:, :active_batch].reshape(N1, U_s)
            f_ut = b1_ut[:, :active_batch].reshape(N1, U_s); f_ua = b1_ua[:, :active_batch].reshape(N1, U_s)
            f_am = b1_am[:, :active_batch].reshape(N1, U_s, A); f_si = b1_si[:, :active_batch].reshape(N1)
            f_dir = b1_dir[:, :active_batch].reshape(N1, 4, 24, 36); f_ctx = b1_ctx[:, :active_batch].reshape(N1, 3)
            f_act = b1_act[:, :active_batch].reshape(N1, U_s); f_sr = b1_sr[:, :active_batch].reshape(N1, U_s)
            f_exm = b1_exm[:, :active_batch].reshape(N1, U_s); f_olp = b1_lp[:, :active_batch].reshape(N1)

            trn_l1.train()
            kl1_m = ent1_m = cnt1 = 0.0
            stop1 = False
            ub1 = max(32, min(args.micro_batch, args.minibatch_size))
            for _ in range(args.epochs):
                if stop1:
                    break
                perm = torch.randperm(N1, device=device)
                for s in range(0, N1, args.minibatch_size):
                    mb_full = perm[s : s + args.minibatch_size]
                    m_full = mb_full.shape[0]
                    a1_opt.zero_grad(set_to_none=True); c1_opt.zero_grad(set_to_none=True)
                    mb_kl = mb_ent = 0.0
                    bad_mb = False
                    for ms0 in range(0, m_full, ub1):
                        mb = mb_full[ms0 : ms0 + ub1]
                        w_frac = float(mb.shape[0]) / float(m_full)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            nlp, ent, vp = trn_l1.evaluate_fast(
                                f_ag[mb], f_cg[mb], f_ur[mb], f_nr[mb], f_uc[mb], f_nc[mb],
                                f_uf[mb], f_up[mb], f_ut[mb], f_ua[mb], f_am[mb], f_si[mb],
                                f_dir[mb], f_ctx[mb], f_act[mb], f_sr[mb], f_exm[mb],
                                nb_hop2=f_nh2[mb], u_cell_hi=f_uch[mb], nb_cell_hi=f_nch[mb],
                            )
                        lr_d = (nlp.float() - f_olp[mb]).clamp(-8.0, 8.0)
                        ratio = lr_d.exp()
                        kl = float(((ratio - 1.0) - lr_d).mean().item())
                        if not math.isfinite(kl):
                            bad_mb = True; break
                        ent_mean = ent.float().mean()
                        ent_coef = 0.055 if float(ent_mean.item()) < 0.45 else 0.020
                        pg = -torch.min(adv1_f[mb] * ratio, adv1_f[mb] * ratio.clamp(0.85, 1.15)).mean()
                        vf = 0.5 * F.mse_loss(vp.float(), ret1_n[mb])
                        ((pg - ent_coef * ent_mean + vf) * w_frac).backward()
                        mb_kl += kl * w_frac; mb_ent += float(ent_mean.item()) * w_frac
                    if bad_mb:
                        a1_opt.zero_grad(set_to_none=True); c1_opt.zero_grad(set_to_none=True); continue
                    if mb_kl > 0.028:
                        a1_opt.zero_grad(set_to_none=True); c1_opt.zero_grad(set_to_none=True)
                        stop1 = True; break
                    nn.utils.clip_grad_norm_(trn_l1.actor_parameters(), 0.5)
                    nn.utils.clip_grad_norm_(trn_l1.critic_parameters(), 0.5)
                    a1_opt.step(); c1_opt.step()
                    kl1_m += mb_kl; ent1_m += mb_ent; cnt1 += 1.0

            # 5. PPO Update Layer 2 (BOTH Main AND Exploiter — Frontline-Masked + Role-Weighted!)
            rn2 = exp_rn2 if is_exp else ret_norm2
            a2_opt = exp_l2_a_opt if is_exp else l2_a_opt
            c2_opt = exp_l2_c_opt if is_exp else l2_c_opt
            adv2, ret2 = compute_gae(b2_rew[:, :active_batch], b2_val[:, :active_batch], b2_done[:, :active_batch], lv2, 0.995, 0.95)
            rn2.update(ret2.flatten())
            ret2_n = rn2.normalize(ret2).flatten()
            adv2_f = ((adv2 - adv2.mean()) / (adv2.std() + 1e-8)).flatten()
            N2 = T_op * active_batch
            f2_ag = b2_ag[:, :active_batch].reshape(N2, H, W, Fp + 1); f2_cg = b2_cg[:, :active_batch].reshape(N2, H, W, Fp + 1)
            f2_mob = b2_mob[:, :active_batch].reshape(N2, Fm); f2_si = b2_si[:, :active_batch].reshape(N2)
            f2_fm = b2_fm[:, :active_batch].reshape(N2, 24, 36)
            f2_rdir = b2_rdir[:, :active_batch].reshape(N2, 4, 24, 36); f2_rair = b2_rair[:, :active_batch].reshape(N2, R)
            f2_cp = b2_cp[:, :active_batch].reshape(N2, 6); f2_olp = b2_lp[:, :active_batch].reshape(N2)

            trn_l2.train()
            kl2_m = cnt2 = 0.0
            stop2 = False
            mb2_sz = min(256, N2); ub2 = max(32, min(args.micro_batch, mb2_sz))
            for _ in range(args.epochs):
                if stop2:
                    break
                perm = torch.randperm(N2, device=device)
                for s in range(0, N2, mb2_sz):
                    mb_full = perm[s : s + mb2_sz]; m_full = mb_full.shape[0]
                    c2_opt.zero_grad(set_to_none=True)
                    if update >= args.l2_actor_start:
                        a2_opt.zero_grad(set_to_none=True)
                    mb_kl2 = 0.0; bad2 = False
                    for ms0 in range(0, m_full, ub2):
                        mb = mb_full[ms0 : ms0 + ub2]
                        wf = float(mb.shape[0]) / float(m_full)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            nlp, ent, vp = trn_l2.evaluate(
                                f2_ag[mb], f2_cg[mb], f2_mob[mb], f2_si[mb],
                                f2_rdir[mb], f2_rair[mb], f2_cp[mb], front_mask=f2_fm[mb],
                            )
                        vf = 0.5 * F.mse_loss(vp.float(), ret2_n[mb])
                        if update >= args.l2_actor_start:
                            lr_d = (nlp.float() - f2_olp[mb]).clamp(-6.0, 6.0)
                            ratio = lr_d.exp()
                            kl = float(((ratio - 1.0) - lr_d).mean().item())
                            if not math.isfinite(kl):
                                bad2 = True; break
                            pg = -torch.min(adv2_f[mb] * ratio, adv2_f[mb] * ratio.clamp(0.85, 1.15)).mean()
                            ((pg - 0.008 * ent.float().mean() + vf) * wf).backward()
                            mb_kl2 += kl * wf
                        else:
                            (vf * wf).backward()
                    if bad2:
                        c2_opt.zero_grad(set_to_none=True)
                        if update >= args.l2_actor_start: a2_opt.zero_grad(set_to_none=True)
                        continue
                    if update >= args.l2_actor_start:
                        if mb_kl2 > 0.030:
                            a2_opt.zero_grad(set_to_none=True); c2_opt.zero_grad(set_to_none=True)
                            stop2 = True; break
                        nn.utils.clip_grad_norm_(trn_l2.actor_parameters(), 0.5)
                        nn.utils.clip_grad_norm_(trn_l2.critic_parameters(), 0.5)
                        a2_opt.step(); c2_opt.step()
                        kl2_m += mb_kl2; cnt2 += 1.0
                    else:
                        nn.utils.clip_grad_norm_(trn_l2.critic_parameters(), 0.5); c2_opt.step()

            # 6. Staggered Multi-Era Horizon Cycling with EXACT Time-Limit Bootstrap & Full-Stack L3 Flush!
            war_u_a += 1; war_u_b += 1
            hit_a = args.fast_cycle_updates > 0 and war_u_a >= args.fast_cycle_updates
            hit_b = args.deep_cycle_updates > 0 and war_u_b >= args.deep_cycle_updates
            # Mark ONLY `trunc` (NOT `term`!) so GAE bootstraps `next_v` instead of chopping off 1941-1945 value!
            for buf_i in (l3_buf_main, l3_buf_exp):
                if buf_i["trunc"]:
                    if hit_a: buf_i["trunc"][-1][:, :B_half] = 1.0
                    if hit_b: buf_i["trunc"][-1][:, B_half:] = 1.0

            m_next = torch.from_numpy(env.get_macro_obs_both()).to(device)
            opp_next = torch.cat([m_next[B_tot:], m_next[:B_tot]], dim=0)
            if (hit_a or hit_b or l3_war_ticks_main >= args.l3_flush_war_steps) and l3_buf_main["hobs"]:
                kl3_v, c3_v = _flush_l3(
                    l3_buf_main, layer3, l3_p_opt, l3_w_opt, l3_c_opt, ret_norm3,
                    hist_ring.buf, opp_next, update >= args.l3_actor_start, kl_prior_cur,
                )
                if c3_v > 0:
                    last_kl3 = kl3_v; l3_flushes += 1
                l3_war_ticks_main = 0
            if (hit_a or hit_b or l3_war_ticks_exp >= 4) and l3_buf_exp["hobs"]:
                _flush_l3(
                    l3_buf_exp, exp_l3, exp_l3_p_opt, exp_l3_w_opt, exp_l3_c_opt, exp_rn3,
                    hist_ring.buf, opp_next, update >= args.l3_actor_start, 0.0,
                )
                l3_war_ticks_exp = 0

            # Update Polyak EMA evaluation triplet on every Main update (smooths PFSP/Exploiter oscillations!)
            if not is_exp:
                main_steps_done += 1
                tau_cur = min(args.ema_tau, 1.0 - 1.0 / (main_steps_done + 10.0))
                update_ema(ema_l1, layer1, tau_cur)
                update_ema(ema_l2, layer2, tau_cur)
                update_ema(ema_l3, layer3, tau_cur)

            if hit_a:
                war_u_a = 0; gens_a += 1
                env.reset_range(0, B_half, 0, 0)
                bg_a, bp_a = sample_dual_mode_budgets(B_half, args.brain_frac)
                bg[:B_half] = bg_a; bp[:B_half] = bp_a
                env.set_micro_budget(bg, bp)
                rm = torch.zeros(2 * B_tot, dtype=torch.bool, device=device)
                rm[:B_half] = True; rm[B_tot : B_tot + B_half] = True
                hist_ring.initialized[rm] = False; cd_ring.reset_mask(rm)
            if hit_b:
                war_u_b = 0; gens_b += 1
                env.reset_range(B_half, B_tot, 0, 0)
                bg_b, bp_b = sample_dual_mode_budgets(B_tot - B_half, args.brain_frac)
                bg[B_half:] = bg_b; bp[B_half:] = bp_b
                env.set_micro_budget(bg, bp)
                rm = torch.zeros(2 * B_tot, dtype=torch.bool, device=device)
                rm[B_half:B_tot] = True; rm[B_tot + B_half :] = True
                hist_ring.initialized[rm] = False; cd_ring.reset_mask(rm)

            if update % args.snapshot_every == 0:
                sn = league.add_snapshot(update, f"main_u{update}", ema_l1, ema_l2, ema_l3)
                _save_ckpt(snap_dir / f"{args.run_name}_u{update:04d}.pt", update, best_score, ema_l1, ema_l2, ema_l3)
                print(f"  [League] Added EMA Snapshot #{sn.snap_id} ({sn.tag}) | pool={len(league.snapshots)} | modes={league_counts}", flush=True)
            if update % args.exploiter_reset_every == 0:
                exp_l1.load_state_dict(ema_l1.state_dict()); exp_l2.load_state_dict(ema_l2.state_dict()); exp_l3.load_state_dict(ema_l3.state_dict())
                print(f"  [League] Re-forked Full-Stack Exploiter from EMA Main @ update {update}", flush=True)

            dt_u = time.perf_counter() - t_u0
            sps = (T * active_batch) / max(dt_u, 1e-6)
            vram = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            if update == 1 or update % 10 == 0 or update == args.updates:
                m1 = env.get_m1_telemetry(); m2 = env.get_m2_telemetry(); m3 = env.get_m3_telemetry()
                el_min = (time.perf_counter() - t_global) / 60.0
                print(
                    f"[Upd {update:04d} {el_min:5.1f}m] {mode:9s} | SPS={sps:4.0f} VRAM={vram:4.1f}G klP={kl_prior_cur:.3f} lr={lr_mult:.2f} | "
                    f"L1(k={kl1_m/max(cnt1,1):.4f} e={ent1_m/max(cnt1,1):.2f}) L2(k={kl2_m/max(cnt2,1):.4f}) L3(k={last_kl3:.4f} f={l3_flushes}) | "
                    f"M1[Eff={np.mean(m1['ger_sticky_eff'])*100:4.1f}% Eq={np.mean(m1['ger_div_eq_fill'])*100:4.1f}%] "
                    f"M3[Sh={np.mean(m3['ger_ships']):.0f} UKc={np.mean(m3['allies_convoy_eff'])*100:.0f}% gA/B={gens_a}/{gens_b}]",
                    flush=True,
                )

            if update % args.eval_every == 0 or update == args.updates:
                last_eval_upd = update
                # Evaluate smoothed EMA policy on Axis BRAIN(15%), Axis MICRO(100%), AND Allies MICRO(100%)!
                ev_b = eval_m45_comprehensive(eval_env, obs_b, ema_l1, ema_l2, ema_l3, device, use_bf16, 0.15, args.eval_war_days, eval_side=0)
                ev_m = eval_m45_comprehensive(eval_env, obs_b, ema_l1, ema_l2, ema_l3, device, use_bf16, 1.00, args.eval_war_days, eval_side=0)
                ev_al = eval_m45_comprehensive(eval_env, obs_b, ema_l1, ema_l2, ema_l3, device, use_bf16, 1.00, min(60, args.eval_war_days), eval_side=1)
                comb = 0.5 * (ev_b["score"] + ev_m["score"])
                is_best = comb >= best_score
                _save_ckpt(ckpt_dir / f"{args.run_name}_latest.pt", update, comb, ema_l1, ema_l2, ema_l3)
                if is_best:
                    best_score = comb
                    _save_ckpt(ckpt_dir / f"{args.run_name}_best.pt", update, comb, ema_l1, ema_l2, ema_l3)
                el_min = (time.perf_counter() - t_global) / 60.0
                print(
                    f"  >>> [M4.5 EMA EVAL @ Upd {update:04d} | {el_min:.1f}m | simH={total_sim_hours/1e6:.2f}M] "
                    f"CIV(36/37/38/39)={ev_b['p36_civ']:.0f}/{ev_b['p37_civ']:.0f}/{ev_b['p38_civ']:.0f}/{ev_b['p39_civ']:.0f}% | "
                    f"BRAIN(15%): {ev_b['score']:+6.1f} Eq={ev_b['eq_fill']:.0f}% | "
                    f"MICRO(100%): {ev_m['score']:+6.1f} Mut={ev_m['muts']:.1f} Tk/Pl={ev_m['tank_d']:.0f}/{ev_m['plane_d']:.0f} MIO={ev_m['mio_t']:.0f} Proj={ev_m['ger_proj']:.1f} Sh={ev_m['ger_ships']:.0f}({ev_m['ger_subs']:.0f}s) | "
                    f"Allies60d={ev_al['score']:+6.1f} | comb={comb:+6.1f} {'*NEW BEST*' if is_best else ''}",
                    flush=True,
                )
                if log_fp is not None:
                    log_fp.write(json.dumps({
                        "event": "eval", "update": update, "elapsed_min": round(el_min, 2),
                        "total_sim_hours": total_sim_hours, "total_agent_steps": total_agent_steps,
                        "kl_prior": round(kl_prior_cur, 5), "gens_a": gens_a, "gens_b": gens_b,
                        "combined_score": round(comb, 2), "is_best": is_best,
                        "brain": ev_b, "micro": ev_m, "allies_60d": ev_al["score"],
                    }) + "\n")
                    log_fp.flush()

        if last_update_done > 0 and last_eval_upd != last_update_done:
            ev_b = eval_m45_comprehensive(eval_env, obs_b, ema_l1, ema_l2, ema_l3, device, use_bf16, 0.15, args.eval_war_days, eval_side=0)
            ev_m = eval_m45_comprehensive(eval_env, obs_b, ema_l1, ema_l2, ema_l3, device, use_bf16, 1.00, args.eval_war_days, eval_side=0)
            comb = 0.5 * (ev_b["score"] + ev_m["score"])
            _save_ckpt(ckpt_dir / f"{args.run_name}_latest.pt", last_update_done, comb, ema_l1, ema_l2, ema_l3)
            if comb >= best_score:
                best_score = comb
                _save_ckpt(ckpt_dir / f"{args.run_name}_best.pt", last_update_done, comb, ema_l1, ema_l2, ema_l3)
            print(f"  >>> [M4.5 FINAL EMA EVAL @ Upd {last_update_done:04d}] BRAIN={ev_b['score']:+6.1f} | MICRO={ev_m['score']:+6.1f} | comb={comb:+6.1f}", flush=True)
    finally:
        _save_ckpt(ckpt_dir / f"{args.run_name}_exploiter.pt", last_update_done, best_score, exp_l1, exp_l2, exp_l3)
        if log_fp is not None:
            log_fp.close()

    print(
        f"\nM4.5 AlphaStar League [{args.run_name}] finished in {(time.perf_counter()-t_global)/60.0:.1f}m "
        f"(updates={last_update_done}, agent_steps={total_agent_steps:,}, sim_hours={total_sim_hours:,}, best_comb={best_score:+.1f}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
