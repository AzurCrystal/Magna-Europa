"""
Magna Europa: Reforged — `MEGA v4` (~16.8M Params) Zero-Economic-Shaping Hierarchical RL Trainer.

Key M1 / v4 Breakthroughs over v3:
  1. `96x128` Multi-Scale Spatial U-Net + 2-Hop Exact Province Ego-GNN (`6.47M` params) eliminating
     `48x64` All-Europe spatial aliasing (`6.3 -> 1.57 provs/cell` + exact river/rail border edges).
  2. `24x36` 4-Channel Role-Specialized Theater Transformer (`3.83M` params) + 6-Army Command Power abilities.
  3. Temporal Macro Transformer (`6.51M` params, causal `T_hist=16` multi-year history) with strict
     Peace/War zero-forgetting experts (`l3_p_opt` & `l3_w_opt`, `weight_decay=0.0`), Sticky Production
     Expansion/Transfer/Upgrade heads, and Event-Triggered 5x5+5 Division Designer (`army_xp >= 10`).
  4. ZERO Economic/Building Shaping (`peace_reward == 0.0` in Rust!) with undiscounted peace credit
     assignment (`gamma_peace = 1.0`, `gamma_war = 0.999`) + Decaying KL Imitation Anchor (`-> 0.0`)
     so superhuman sticky efficiency, specialty equipment, and terrain-specialized divisions emerge
     purely from battlefield outcomes!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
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
    intel_counter_teacher_weights,
)
from me_rl.obs_gpu import GpuObsBuilder
from me_rl.train_mega import (
    _masked_ce_smooth,
    _teacher_discrete_targets,
    extract_ctx3,
    sample_dual_mode_budgets,
    unpack_dual_f32,
    unpack_dual_u8,
    unpack_single_f32,
)
from me_rl.train_ppo import RunningReturnNorm, compute_gae, load_eai_demo_tensors


class MacroHistoryRing:
    """Per-env causal rolling window `[2*B, T_hist, 96]` for Layer 3 Temporal Macro Transformer."""

    def __init__(self, batch_2b: int, t_hist: int, feat_dim: int, device: torch.device) -> None:
        self.t_hist = t_hist
        self.buf = torch.zeros((batch_2b, t_hist, feat_dim), dtype=torch.float32, device=device)
        self.initialized = torch.zeros(batch_2b, dtype=torch.bool, device=device)

    def push_and_get(self, cur_obs: torch.Tensor, reset_mask: torch.Tensor | None = None) -> torch.Tensor:
        if reset_mask is not None and bool(reset_mask.any().item()):
            self.initialized[reset_mask] = False
        need_init = ~self.initialized
        if bool(need_init.any().item()):
            self.buf[need_init] = cur_obs[need_init].unsqueeze(1).expand(-1, self.t_hist, -1)
            self.initialized[need_init] = True
        keep = ~need_init
        if bool(keep.any().item()):
            self.buf[keep] = torch.roll(self.buf[keep], shifts=-1, dims=1)
            self.buf[keep, -1, :] = cur_obs[keep]
        return self.buf.clone()


def warmstart_l3_v4(
    env: me_sim_py.MeVecEnv,
    layer3: TemporalMacroTransformerV4,
    device: torch.device,
    steps: int = 200,
) -> dict[str, torch.Tensor]:
    """Full-system BC warm-start for Temporal Macro Transformer + returns anchor snapshot for decaying KL prior."""
    t0 = time.perf_counter()
    env.reset_all(0, 0)
    b = env.num_envs
    obs_list, fm_list, tm_list, dm_list = [], [], [], []
    arch0 = np.random.randint(0, 5, size=b, dtype=np.uint8)
    arch1 = np.random.randint(0, 5, size=b, dtype=np.uint8)
    for _ in range(48):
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
    disc_pool = torch.nonzero((fm_t.sum(-1) > 0) | (tm_t.sum(-1) > 0) | (dm_t.sum(-1) >= 2), as_tuple=False).squeeze(-1)

    opt = torch.optim.AdamW(layer3.actor_parameters(), lr=1.2e-3, weight_decay=0.0, fused=(device.type == "cuda"))
    layer3.train()
    n_real = m_t.shape[0]
    last_mse = last_ce = 0.0
    for _ in range(steps):
        idx = torch.randint(0, n_real, (min(384, n_real),), device=device)
        mb_m = m_t[idx].clone()
        half = mb_m.shape[0] // 2
        q = half // 2
        mb_m[:half, 65:82] = torch.rand((half, 17), device=device) * 1.4
        mb_m[:half, 71] = torch.rand(half, device=device) * 0.45
        mb_m[:half, 75:77] = torch.rand((half, 2), device=device) * 0.85
        mb_m[:half, 10] = torch.rand(half, device=device) * 0.85 + 0.15
        mb_m[:half, 17] = torch.rand(half, device=device) * 1.2 - 0.6
        mb_m[:q, 84] = 0.0
        mb_m[:q, 86] = torch.rand(q, device=device) * 0.48
        mb_m[q:half, 84] = 1.0
        mb_m[q:half, 86] = 0.45 + torch.rand(half - q, device=device) * 0.50
        mb_w = intel_counter_teacher_weights(mb_m)

        # Feed pseudo-sequence length 4 with subtle time progression so temporal positional encodings warm cleanly
        seq_m = mb_m.unsqueeze(1).repeat(1, 4, 1)
        mu, _, _, _, _, el, *_ = layer3.forward_all(seq_m)
        mse = F.mse_loss(layer3.raw_to_weights(mu), mb_w)
        # Align sticky expansion_line target to dominant equipment priority (`Inf=0, Art=2, AT=3, AA=4, Truck=5, MTank=7, Fighter=8, CAS=9`)
        prod_w = mb_w[:, 6:14]
        dom_p = prod_w.argmax(dim=-1)
        map_l = torch.tensor([0, 2, 3, 4, 5, 7, 8, 9], device=device)
        exp_tgt = map_l[dom_p]
        exp_ce = F.cross_entropy(el, exp_tgt, label_smoothing=0.10)

        ce = torch.zeros((), device=device)
        if disc_pool.numel() > 0:
            d_sel = disc_pool[torch.randint(0, disc_pool.numel(), (min(256, disc_pool.numel()),), device=device)]
            _, _, fl, tl, dl, *_ = layer3.forward_all(m_t[d_sel].unsqueeze(1))
            fm_s, tm_s, dm_s = fm_t[d_sel], tm_t[d_sel], dm_t[d_sel]
            has_f = fm_s.sum(-1) > 0
            if has_f.any():
                ce = ce + _masked_ce_smooth(fl[has_f], fm_s[has_f], f_tgt[d_sel][has_f], eps=0.12)
            has_t = tm_s.sum(-1) > 0
            if has_t.any():
                ce = ce + _masked_ce_smooth(tl[has_t], tm_s[has_t], t_tgt[d_sel][has_t], eps=0.12)
            has_d = dm_s.sum(-1) >= 2
            if has_d.any():
                ce = ce + _masked_ce_smooth(dl[has_d], dm_s[has_d], d_tgt[d_sel][has_d], eps=0.12)

        loss = mse * 8.0 + ce * 0.25 + exp_ce * 0.15
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(layer3.actor_parameters(), 1.0)
        opt.step()
        last_mse = float(mse.item())
        last_ce = float(ce.item())

    print(
        f"[L3 v4 Temporal BC] 6.5M Transformer + Sticky/Focus/Tech/Laws warm-start done in "
        f"{time.perf_counter()-t0:.2f}s (w_mse={last_mse:.5f}, disc_ce={last_ce:.3f})",
        flush=True,
    )
    return copy.deepcopy(layer3.state_dict())


def run_l1_v4_bc(
    env: me_sim_py.MeVecEnv,
    obs_b: GpuObsBuilder,
    layer1: MegaV4TacticalGNNNet,
    ret_norm: RunningReturnNorm,
    device: torch.device,
    use_bf16: bool,
    rounds: int,
    steps_per_round: int,
    minibatch_size: int,
    gamma: float,
    eai_demos: dict[str, torch.Tensor] | None = None,
) -> float:
    if rounds <= 0:
        return 0.0
    t0 = time.perf_counter()
    B = env.num_envs
    U_s = obs_b.u_side if obs_b.compact_units else env.num_units
    D = env.max_degree
    A = D + 1
    Fp, Fu = env.prov_feat_dim, env.unit_feat_dim
    H, W = obs_b.grid_h, obs_b.grid_w

    actor_opt = torch.optim.AdamW(layer1.actor_parameters(), lr=1.0e-3, eps=1e-5, fused=(device.type == "cuda"))
    critic_opt = torch.optim.AdamW(layer1.critic_parameters(), lr=1.5e-3, eps=1e-5, fused=(device.type == "cuda"))

    env.reset_all(0, 0)
    arch0 = np.zeros(B, dtype=np.uint8)
    for _ in range(120):
        if np.all(env.get_war_clock()["war_active"] == 1):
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
    b_si = torch.empty((steps_per_round, 2 * B), dtype=torch.float32, device=device)
    b_act = torch.empty((steps_per_round, 2 * B, U_s), dtype=torch.uint8, device=device)
    b_rew = torch.empty((steps_per_round, 2 * B), dtype=torch.float32, device=device)
    b_done = torch.empty((steps_per_round, 2 * B), dtype=torch.float32, device=device)
    b_val = torch.empty((steps_per_round, 2 * B), dtype=torch.float32, device=device)

    neutral_dir_1 = torch.full((1, 4, 24, 36), 0.5, dtype=torch.float32, device=device)
    neutral_ctx_1 = torch.tensor([[1.0, 1.0, 0.25]], dtype=torch.float32, device=device)

    last_acc = 0.0
    for rd in range(1, rounds + 1):
        layer1.eval()
        for t in range(steps_per_round):
            ob = obs_b.build_v6(env.get_compact_state(), sides=(0, 1))
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                val = layer1.critic_value_fast(ob["critic_grid"], ob["side_id"])
            ag_bot = env.get_bot_actions(0)
            ap_bot = env.get_bot_actions(1)
            res = env.step_both(ag_bot, ap_bot)
            b_ag[t].copy_(ob["actor_grid"]); b_cg[t].copy_(ob["critic_grid"])
            b_ur[t].copy_(ob["u_raw"]); b_nr[t].copy_(ob["nb_raw"])
            b_uc[t].copy_(ob["u_cell"]); b_nc[t].copy_(ob["nb_cell"])
            b_uf[t].copy_(ob["unit_feats"]); b_up[t].copy_(ob["unit_provs"])
            b_ut[t].copy_(ob["unit_target_slot"]); b_ua[t].copy_(ob["unit_alive"])
            b_am[t].copy_(ob["action_mask"]); b_si[t].copy_(ob["side_id"])
            b_val[t].copy_(val.float())
            ag_t = obs_b.pack_actions(torch.from_numpy(ag_bot).to(device), 0)
            ap_t = obs_b.pack_actions(torch.from_numpy(ap_bot).to(device), 1)
            b_act[t, :B].copy_(ag_t); b_act[t, B:].copy_(ap_t)
            b_rew[t, :B].copy_(torch.from_numpy(res["reward_ger"]).to(device))
            b_rew[t, B:].copy_(torch.from_numpy(res["reward_pol"]).to(device))
            d_t = torch.from_numpy(res["done"].astype(np.float32)).to(device)
            b_done[t, :B].copy_(d_t); b_done[t, B:].copy_(d_t)

        ob_last = obs_b.build_v6(env.get_compact_state(), sides=(0, 1))
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            lv = layer1.critic_value_fast(ob_last["critic_grid"], ob_last["side_id"]).float()
        _, rets = compute_gae(b_rew, b_val, b_done, lv, gamma, 0.95)
        ret_norm.update(rets.flatten())
        rets_n = ret_norm.normalize(rets).flatten()

        N = steps_per_round * 2 * B
        f_ag = b_ag.reshape(N, H, W, Fp + 1); f_cg = b_cg.reshape(N, H, W, Fp + 1)
        f_ur = b_ur.reshape(N, U_s, Fp); f_nr = b_nr.reshape(N, U_s, D, Fp)
        f_uc = b_uc.reshape(N, U_s); f_nc = b_nc.reshape(N, U_s, D)
        f_uf = b_uf.reshape(N, U_s, Fu); f_up = b_up.reshape(N, U_s)
        f_ut = b_ut.reshape(N, U_s); f_ua = b_ua.reshape(N, U_s)
        f_am = b_am.reshape(N, U_s, A); f_si = b_si.reshape(N); f_act = b_act.reshape(N, U_s)

        layer1.train()
        perm = torch.randperm(N, device=device)
        ce_sum = acc_sum = cnt = 0.0
        mb_bc = min(64, minibatch_size)
        for s in range(0, N, mb_bc):
            mb = perm[s : s + mb_bc]
            m = mb.shape[0]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = layer1.actor_logits_and_sr(
                    f_ag[mb], f_ur[mb], f_nr[mb], f_uc[mb], f_nc[mb],
                    f_uf[mb], f_up[mb], f_ut[mb], f_am[mb], f_si[mb],
                    neutral_dir_1.expand(m, -1, -1, -1), neutral_ctx_1.expand(m, -1),
                )
                val_p = layer1.critic_value_fast(f_cg[mb], f_si[mb]).float()
            targets = f_act[mb].long()
            target_legal = f_am[mb].gather(-1, targets.unsqueeze(-1)).squeeze(-1) > 0
            mask = (f_ua[mb] > 0) & target_legal
            if mask.any():
                ce = F.cross_entropy(logits[mask], targets[mask])
                acc = (logits[mask].argmax(dim=-1) == targets[mask]).float().mean().item()
            else:
                ce = torch.zeros((), device=device)
                acc = 0.0
            vf = 0.5 * F.mse_loss(val_p, rets_n[mb])
            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)
            (ce + vf).backward()
            nn.utils.clip_grad_norm_(layer1.actor_parameters(), 1.0)
            nn.utils.clip_grad_norm_(layer1.critic_parameters(), 1.0)
            actor_opt.step(); critic_opt.step()
            ce_sum += float(ce.item()); acc_sum += acc; cnt += 1.0

        last_acc = acc_sum / max(cnt, 1.0) * 100.0
        if rd == 1 or rd == rounds or rd % 2 == 0:
            print(
                f"[L1 v4 96x128+2HopGNN BC {rd:02d}/{rounds:02d}] ce={ce_sum/max(cnt,1):.3f} | "
                f"bot_acc={last_acc:.1f}% | elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
    if device.type == "cuda":
        del b_ag, b_cg, b_ur, b_nr, b_uc, b_nc, b_uf, b_up, b_ut, b_ua, b_am, b_si, b_act, b_rew, b_done, b_val
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return last_acc


@torch.no_grad()
def eval_v4_dual_mode(
    eval_env: me_sim_py.MeVecEnv,
    obs_b: GpuObsBuilder,
    layer1: MegaV4TacticalGNNNet,
    layer2: TheaterTransformerV4,
    layer3: TemporalMacroTransformerV4,
    device: torch.device,
    use_bf16: bool,
    micro_budget: float,
    eval_war_days: int = 90,
) -> dict:
    """Fixed-seed deterministic Dual-Mode evaluation (`大脑版 15%` & `精细版 100%`) with full M1 telemetry!"""
    B = eval_env.num_envs
    layer1.eval(); layer2.eval(); layer3.eval()
    eval_env.reset_all(0, 0)
    eval_env.set_micro_budget(np.full(B, micro_budget, dtype=np.float32), np.ones(B, dtype=np.float32))
    bot_arch = np.array([i % 5 for i in range(B)], dtype=np.uint8)
    hist_ring = MacroHistoryRing(B, layer3.max_hist, layer3.macro_dim, device)

    p37_civ_samples = []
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
        if 1937.0 <= yr <= 1938.2:
            p37_civ_samples.append(float(wm[:, 0].mean().item()) * 100.0)
        eval_env.apply_full_macro_actions(0, np.ascontiguousarray(wm.cpu().numpy()), np.ascontiguousarray(fa.cpu().numpy()), np.ascontiguousarray(ta.cpu().numpy()), np.ascontiguousarray(da.cpu().numpy()))
        eval_env.apply_m1_sticky_and_designer(0, np.ascontiguousarray(exa.cpu().numpy()), np.ascontiguousarray(soa.cpu().numpy()), np.ascontiguousarray(dsa.cpu().numpy()))
        m2_np = m2a.cpu().numpy(); m3_np = m3a.cpu().numpy()
        eval_env.apply_m2_actions(0, np.ascontiguousarray(m2_np[:, 0]), np.ascontiguousarray(m2_np[:, 1]), np.ascontiguousarray(m2_np[:, 2]), np.ascontiguousarray(m2_np[:, 3]))
        eval_env.apply_m3_actions(0, np.ascontiguousarray(m3_np[:, 0]), np.ascontiguousarray(m3_np[:, 1]))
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
            eval_env.apply_full_macro_actions(0, np.ascontiguousarray(wm.cpu().numpy()), np.ascontiguousarray(fa.cpu().numpy()), np.ascontiguousarray(ta.cpu().numpy()), np.ascontiguousarray(da.cpu().numpy()))
            eval_env.apply_m1_sticky_and_designer(0, np.ascontiguousarray(exa.cpu().numpy()), np.ascontiguousarray(soa.cpu().numpy()), np.ascontiguousarray(dsa.cpu().numpy()))
            m2_np = m2a.cpu().numpy(); m3_np = m3a.cpu().numpy()
            eval_env.apply_m2_actions(0, np.ascontiguousarray(m2_np[:, 0]), np.ascontiguousarray(m2_np[:, 1]), np.ascontiguousarray(m2_np[:, 2]), np.ascontiguousarray(m2_np[:, 3]))
            eval_env.apply_m3_actions(0, np.ascontiguousarray(m3_np[:, 0]), np.ascontiguousarray(m3_np[:, 1]))
        ob = obs_b.build_v6(eval_env.get_compact_state(), sides=(0,))
        mob = torch.from_numpy(eval_env.get_macro_obs_both()[:B]).to(device)
        if st % 6 == 0:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, _, dir_map, ap, cp_a, _, _ = layer2.act(ob["actor_grid"], None, mob, ob["side_id"], deterministic=True)
            dp_np = dir_map.float().cpu().numpy()
            eval_env.apply_theater_directives_v4(
                0,
                np.ascontiguousarray(dp_np[:, 0].reshape(B, 864)),
                np.ascontiguousarray(dp_np[:, 1].reshape(B, 864)),
                np.ascontiguousarray(dp_np[:, 2].reshape(B, 864)),
                np.ascontiguousarray(dp_np[:, 3].reshape(B, 864)),
                np.ascontiguousarray(ap.float().cpu().numpy()),
                np.ascontiguousarray(cp_a.cpu().numpy()),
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
    return {
        "score": round(float(np.mean(tot_rew)), 2),
        "p37_civ": round(float(np.mean(p37_civ_samples)), 1) if p37_civ_samples else 0.0,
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
        "barb": int(np.mean(m3["barbarossa_active"]) > 0.5),
        "enc0": round(float(np.mean(enc0_l)), 1) if enc0_l else 0.0,
        "enc1": round(float(np.mean(enc1_l)), 1) if enc1_l else 0.0,
        "wr": round(wins / fin * 100.0, 1) if fin > 0 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Magna Europa MEGA v4 (16.8M Zero-Shaping Spatio-Temporal Trainer)")
    parser.add_argument("--scenario", type=str, default="data/europe_1936_10y.bin")
    parser.add_argument("--run-name", type=str, default="europe_10y_mega_v4")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--rollout-steps", type=int, default=20)
    parser.add_argument("--op-interval", type=int, default=6)
    parser.add_argument("--macro-interval", type=int, default=3)
    parser.add_argument("--peace-tick-days", type=int, default=14)
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--micro-batch", type=int, default=64)
    parser.add_argument("--grid-h", type=int, default=96)
    parser.add_argument("--grid-w", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--brain-frac", type=float, default=0.50)
    parser.add_argument("--bc-rounds", type=int, default=6)
    parser.add_argument("--bc-steps", type=int, default=8)
    parser.add_argument("--l2-actor-start", type=int, default=15)
    parser.add_argument("--l3-actor-start", type=int, default=40)
    parser.add_argument("--selfplay-start", type=int, default=15)
    parser.add_argument("--kl-prior-coef", type=float, default=0.04, help="Decaying KL anchor coef on L3 (->0 over run)")
    parser.add_argument("--gamma-war", type=float, default=0.999)
    parser.add_argument("--l3-flush-war-steps", type=int, default=10)
    parser.add_argument("--probe-war-cap-updates", type=int, default=0, help="If >0, finish & flush full 1936->war cycle every N war updates")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-war-days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=202612)
    parser.add_argument("--log-jsonl", type=str, default="")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    B_half = max(4, args.num_envs // 2)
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

    layer3 = TemporalMacroTransformerV4(Fm, 320, 3, 8, 16, Nf, Nt, Nd).to(device)
    layer2 = TheaterTransformerV4(Fp, R, Fm, 256, 3, 8).to(device)
    layer1 = MegaV4TacticalGNNNet(Fp, Fu, nb_table, nb_attr, prov_xy, args.hidden_dim, H, W).to(device)

    p1 = sum(p.numel() for p in layer1.parameters())
    p2 = sum(p.numel() for p in layer2.parameters())
    p3 = sum(p.numel() for p in layer3.parameters())
    print(
        f"=== Magna Europa MEGA v4 Zero-Shaping Spatio-Temporal Trainer [{args.run_name}] ===\n"
        f"Device : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}) | bf16={use_bf16}\n"
        f"Theater: {env_a.num_provs:,} provs ({H}x{W} + 2-Hop GNN) | {env_a.num_units} unit slots -> {U_s}/side | {R} air | max_days={env_a.max_days}\n"
        f"MEGA v4: L3_TempTrans={p3:,} | L2_TheaterTrans={p2:,} | L1_UNet96x128_GNN={p1:,} (TOTAL={p1+p2+p3:,} params)\n"
        f"Reward : ZERO Economic/Building Shaping (peace=0.0, gamma_peace=1.0, gamma_war={args.gamma_war})",
        flush=True,
    )

    l3_prior_sd = warmstart_l3_v4(env_a, layer3, device, steps=200)
    layer3_prior = TemporalMacroTransformerV4(Fm, 320, 3, 8, 16, Nf, Nt, Nd).to(device).eval()
    layer3_prior.load_state_dict(l3_prior_sd)
    for p in layer3_prior.parameters():
        p.requires_grad_(False)

    ret_norm1 = RunningReturnNorm()
    ret_norm2 = RunningReturnNorm()
    ret_norm3 = RunningReturnNorm()

    bc_acc = run_l1_v4_bc(env_a, obs_b, layer1, ret_norm1, device, use_bf16, args.bc_rounds, args.bc_steps, args.minibatch_size, 0.995)

    # Disjoint optimizers (`weight_decay=0.0` on L3 peace/war branches -> 0% cross-era forgetting!)
    fused_ok = device.type == "cuda"
    l1_a_opt = torch.optim.AdamW(layer1.actor_parameters(), lr=1.2e-4, eps=1e-5, fused=fused_ok)
    l1_c_opt = torch.optim.AdamW(layer1.critic_parameters(), lr=2.5e-4, eps=1e-5, fused=fused_ok)
    l2_a_opt = torch.optim.AdamW(layer2.actor_parameters(), lr=4.5e-5, eps=1e-5, fused=fused_ok)
    l2_c_opt = torch.optim.AdamW(layer2.critic_parameters(), lr=2.5e-4, eps=1e-5, fused=fused_ok)
    l3_p_opt = torch.optim.AdamW(layer3.peace_actor_parameters(), lr=6.0e-5, eps=1e-5, weight_decay=0.0, fused=fused_ok)
    l3_w_opt = torch.optim.AdamW(layer3.war_actor_parameters(), lr=6.0e-5, eps=1e-5, weight_decay=0.0, fused=fused_ok)
    l3_c_opt = torch.optim.AdamW(layer3.critic_parameters(), lr=2.5e-4, eps=1e-5, fused=fused_ok)

    ckpt_dir = Path("checkpoints"); ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_fp = open(args.log_jsonl, "a", encoding="utf-8") if args.log_jsonl else None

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

    # Pre-allocated L1 & L2 rollout buffers (for `2 * B_half` active batch per update!)
    B_tot = 2 * B_half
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

    # Layer 3 Cross-Era Zero-Economic-Shaping Trajectory Buffer (canonical `[2, B_tot]`)
    l3_hobs, l3_rc, l3_fa, l3_ta, l3_da, l3_exa, l3_soa, l3_dsa, l3_m2a, l3_m3a = [], [], [], [], [], [], [], [], [], []
    l3_fm, l3_tm, l3_dm, l3_lp, l3_val, l3_rew, l3_done, l3_actm, l3_iswar = [], [], [], [], [], [], [], [], []
    l3_war_ticks = 0
    war_updates_in_cycle = 0
    last_kl3 = 0.0
    l3_flushes = 0

    best_score = -1e9
    total_agent_steps = total_sim_hours = 0
    t_global = time.perf_counter()
    executor = ThreadPoolExecutor(max_workers=2)

    try:
        for update in range(1, args.updates + 1):
            t_u0 = time.perf_counter()
            layer1.eval(); layer2.eval(); layer3.eval()
            frac_rem = max(0.0, 1.0 - (update - 1) / max(args.updates, 1))
            kl_prior_cur = args.kl_prior_coef * frac_rem

            # Mode: Dual-Mode Self-Play (`DUAL_SP`) vs Multi-Archetype Bot (`VS_BOT`)
            mode = "VS_BOT" if (update < args.selfplay_start or update % 3 == 0) else "DUAL_SP"
            bot_arch_a = np.random.randint(0, 5, size=B_half, dtype=np.uint8)
            bot_arch_b = np.random.randint(0, 5, size=B_half, dtype=np.uint8)
            rl_side = 0 if (update % 2 == 1) else 1

            # 1. Fast-forward any Peace Buildup envs (1936->1939.8) with EXACT 0.0 economic shaping!
            peace_ticks_this_upd = 0
            for _ in range(110):
                wc_a = env_a.get_war_clock()["war_active"]
                wc_b = env_b.get_war_clock()["war_active"]
                if np.all(wc_a == 1) and np.all(wc_b == 1):
                    break
                peace_ticks_this_upd += 1
                ma = torch.from_numpy(env_a.get_macro_obs_both()).to(device)
                mb = torch.from_numpy(env_b.get_macro_obs_both()).to(device)
                ha = hist_a.push_and_get(ma); hb = hist_b.push_and_get(mb)
                msa = env_a.get_macro_masks_both(); msb = env_b.get_macro_masks_both()
                # Merge `[2, B_tot]`
                h_all = torch.cat([ha[:B_half], hb[:B_half], ha[B_half:], hb[B_half:]], dim=0)
                fm_all = torch.from_numpy(np.concatenate([msa["focus_mask"][:B_half], msb["focus_mask"][:B_half], msa["focus_mask"][B_half:], msb["focus_mask"][B_half:]], axis=0)).to(device)
                tm_all = torch.from_numpy(np.concatenate([msa["tech_mask"][:B_half], msb["tech_mask"][:B_half], msa["tech_mask"][B_half:], msb["tech_mask"][B_half:]], axis=0)).to(device)
                dm_all = torch.from_numpy(np.concatenate([msa["decision_mask"][:B_half], msb["decision_mask"][:B_half], msa["decision_mask"][B_half:], msb["decision_mask"][B_half:]], axis=0)).to(device)

                with torch.no_grad():
                    rc, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, lp3, v3 = layer3.act(h_all, fm_all, tm_all, dm_all)
                w_np = wm.cpu().numpy(); fa_np = fa.cpu().numpy(); ta_np = ta.cpu().numpy(); da_np = da.cpu().numpy()
                ex_np = exa.cpu().numpy(); so_np = soa.cpu().numpy(); ds_np = dsa.cpu().numpy(); m2_np = m2a.cpu().numpy(); m3_np = m3a.cpu().numpy()

                for s_i, (e_obj, sl) in enumerate([(env_a, slice(0, B_half)), (env_b, slice(B_half, B_tot))]):
                    e_obj.apply_full_macro_actions(0, np.ascontiguousarray(w_np[sl]), np.ascontiguousarray(fa_np[sl]), np.ascontiguousarray(ta_np[sl]), np.ascontiguousarray(da_np[sl]))
                    e_obj.apply_m1_sticky_and_designer(0, np.ascontiguousarray(ex_np[sl]), np.ascontiguousarray(so_np[sl]), np.ascontiguousarray(ds_np[sl]))
                    e_obj.apply_m2_actions(0, np.ascontiguousarray(m2_np[sl, 0]), np.ascontiguousarray(m2_np[sl, 1]), np.ascontiguousarray(m2_np[sl, 2]), np.ascontiguousarray(m2_np[sl, 3]))
                    e_obj.apply_m3_actions(0, np.ascontiguousarray(m3_np[sl, 0]), np.ascontiguousarray(m3_np[sl, 1]))
                    sl1 = slice(B_tot + sl.start, B_tot + sl.stop)
                    e_obj.apply_full_macro_actions(1, np.ascontiguousarray(w_np[sl1]), np.ascontiguousarray(fa_np[sl1]), np.ascontiguousarray(ta_np[sl1]), np.ascontiguousarray(da_np[sl1]))
                    e_obj.apply_m1_sticky_and_designer(1, np.ascontiguousarray(ex_np[sl1]), np.ascontiguousarray(so_np[sl1]), np.ascontiguousarray(ds_np[sl1]))
                    e_obj.apply_m2_actions(1, np.ascontiguousarray(m2_np[sl1, 0]), np.ascontiguousarray(m2_np[sl1, 1]), np.ascontiguousarray(m2_np[sl1, 2]), np.ascontiguousarray(m2_np[sl1, 3]))
                    e_obj.apply_m3_actions(1, np.ascontiguousarray(m3_np[sl1, 0]), np.ascontiguousarray(m3_np[sl1, 1]))

                fa_p = executor.submit(env_a.step_peace_days, args.peace_tick_days)
                fb_p = executor.submit(env_b.step_peace_days, args.peace_tick_days)
                ra_p, rb_p = fa_p.result(), fb_p.result()
                total_sim_hours += int((np.sum(wc_a == 0) + np.sum(wc_b == 0))) * args.peace_tick_days * 24

                p_mask = torch.from_numpy(np.concatenate([wc_a == 0, wc_b == 0]).astype(np.float32)).to(device)
                act_m = torch.stack([p_mask, p_mask], dim=0)
                r0 = torch.from_numpy(np.concatenate([ra_p["reward_ger"], rb_p["reward_ger"]])).to(device)
                r1 = torch.from_numpy(np.concatenate([ra_p["reward_pol"], rb_p["reward_pol"]])).to(device)

                l3_hobs.append(h_all.view(2, B_tot, layer3.max_hist, Fm))
                l3_rc.append(rc.view(2, B_tot, 17)); l3_fa.append(fa.view(2, B_tot)); l3_ta.append(ta.view(2, B_tot)); l3_da.append(da.view(2, B_tot))
                l3_exa.append(exa.view(2, B_tot)); l3_soa.append(soa.view(2, B_tot)); l3_dsa.append(dsa.view(2, B_tot)); l3_m2a.append(m2a.view(2, B_tot, 4)); l3_m3a.append(m3a.view(2, B_tot, 2))
                l3_fm.append(fm_all.view(2, B_tot, Nf)); l3_tm.append(tm_all.view(2, B_tot, Nt)); l3_dm.append(dm_all.view(2, B_tot, Nd))
                l3_lp.append(lp3.view(2, B_tot)); l3_val.append(v3.view(2, B_tot))
                l3_rew.append(torch.stack([r0, r1], dim=0))
                l3_done.append(torch.zeros((2, B_tot), dtype=torch.float32, device=device))
                l3_actm.append(act_m)
                l3_iswar.append(torch.zeros((2, B_tot), dtype=torch.bool, device=device))

            # 2. Wartime L3 Macro Decision every `macro_interval` updates
            if update == 1 or update % args.macro_interval == 0:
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
                for e_obj, sl in [(env_a, slice(0, B_half)), (env_b, slice(B_half, B_tot))]:
                    e_obj.apply_full_macro_actions(0, np.ascontiguousarray(w_np[sl]), np.ascontiguousarray(fa_np[sl]), np.ascontiguousarray(ta_np[sl]), np.ascontiguousarray(da_np[sl]))
                    e_obj.apply_m1_sticky_and_designer(0, np.ascontiguousarray(ex_np[sl]), np.ascontiguousarray(so_np[sl]), np.ascontiguousarray(ds_np[sl]))
                    e_obj.apply_m2_actions(0, np.ascontiguousarray(m2_np[sl, 0]), np.ascontiguousarray(m2_np[sl, 1]), np.ascontiguousarray(m2_np[sl, 2]), np.ascontiguousarray(m2_np[sl, 3]))
                    e_obj.apply_m3_actions(0, np.ascontiguousarray(m3_np[sl, 0]), np.ascontiguousarray(m3_np[sl, 1]))
                    sl1 = slice(B_tot + sl.start, B_tot + sl.stop)
                    e_obj.apply_full_macro_actions(1, np.ascontiguousarray(w_np[sl1]), np.ascontiguousarray(fa_np[sl1]), np.ascontiguousarray(ta_np[sl1]), np.ascontiguousarray(da_np[sl1]))
                    e_obj.apply_m1_sticky_and_designer(1, np.ascontiguousarray(ex_np[sl1]), np.ascontiguousarray(so_np[sl1]), np.ascontiguousarray(ds_np[sl1]))
                    e_obj.apply_m2_actions(1, np.ascontiguousarray(m2_np[sl1, 0]), np.ascontiguousarray(m2_np[sl1, 1]), np.ascontiguousarray(m2_np[sl1, 2]), np.ascontiguousarray(m2_np[sl1, 3]))
                    e_obj.apply_m3_actions(1, np.ascontiguousarray(m3_np[sl1, 0]), np.ascontiguousarray(m3_np[sl1, 1]))
                l3_hobs.append(h_all.view(2, B_tot, layer3.max_hist, Fm))
                l3_rc.append(rc.view(2, B_tot, 17)); l3_fa.append(fa.view(2, B_tot)); l3_ta.append(ta.view(2, B_tot)); l3_da.append(da.view(2, B_tot))
                l3_exa.append(exa.view(2, B_tot)); l3_soa.append(soa.view(2, B_tot)); l3_dsa.append(dsa.view(2, B_tot)); l3_m2a.append(m2a.view(2, B_tot, 4)); l3_m3a.append(m3a.view(2, B_tot, 2))
                l3_fm.append(fm_all.view(2, B_tot, Nf)); l3_tm.append(tm_all.view(2, B_tot, Nt)); l3_dm.append(dm_all.view(2, B_tot, Nd))
                l3_lp.append(lp3.view(2, B_tot)); l3_val.append(v3.view(2, B_tot))
                l3_rew.append(torch.zeros((2, B_tot), dtype=torch.float32, device=device))
                l3_done.append(torch.zeros((2, B_tot), dtype=torch.float32, device=device))
                l3_actm.append(torch.ones((2, B_tot), dtype=torch.float32, device=device))
                l3_iswar.append(torch.ones((2, B_tot), dtype=torch.bool, device=device))
                l3_war_ticks += 1

            # 3. Pipelined L2 + L1 Wartime Rollout (`T` 4-hour steps across `B_tot` worlds)
            ep_cnt = 0; enc0_sum = enc1_sum = days_sum = 0.0
            op_idx = 0
            active_batch = 2 * B_tot if mode == "DUAL_SP" else B_tot
            b2_rew.zero_(); b2_done.zero_()

            for t in range(T):
                sides_t = (0, 1) if mode == "DUAL_SP" else (rl_side,)
                ob_a = obs_b.build_v6(env_a.get_compact_state(), sides=sides_t)
                ob_b = obs_b.build_v6(env_b.get_compact_state(), sides=sides_t)
                ma = torch.from_numpy(env_a.get_macro_obs_both()).to(device)
                mb = torch.from_numpy(env_b.get_macro_obs_both()).to(device)

                if mode == "DUAL_SP":
                    ag = torch.cat([ob_a["actor_grid"][:B_half], ob_b["actor_grid"][:B_half], ob_a["actor_grid"][B_half:], ob_b["actor_grid"][B_half:]], dim=0)
                    cg = torch.cat([ob_a["critic_grid"][:B_half], ob_b["critic_grid"][:B_half], ob_a["critic_grid"][B_half:], ob_b["critic_grid"][B_half:]], dim=0)
                    ur = torch.cat([ob_a["u_raw"][:B_half], ob_b["u_raw"][:B_half], ob_a["u_raw"][B_half:], ob_b["u_raw"][B_half:]], dim=0)
                    nr = torch.cat([ob_a["nb_raw"][:B_half], ob_b["nb_raw"][:B_half], ob_a["nb_raw"][B_half:], ob_b["nb_raw"][B_half:]], dim=0)
                    uc_t = torch.cat([ob_a["u_cell"][:B_half], ob_b["u_cell"][:B_half], ob_a["u_cell"][B_half:], ob_b["u_cell"][B_half:]], dim=0)
                    nc_t = torch.cat([ob_a["nb_cell"][:B_half], ob_b["nb_cell"][:B_half], ob_a["nb_cell"][B_half:], ob_b["nb_cell"][B_half:]], dim=0)
                    uf = torch.cat([ob_a["unit_feats"][:B_half], ob_b["unit_feats"][:B_half], ob_a["unit_feats"][B_half:], ob_b["unit_feats"][B_half:]], dim=0)
                    up = torch.cat([ob_a["unit_provs"][:B_half], ob_b["unit_provs"][:B_half], ob_a["unit_provs"][B_half:], ob_b["unit_provs"][B_half:]], dim=0)
                    ut = torch.cat([ob_a["unit_target_slot"][:B_half], ob_b["unit_target_slot"][:B_half], ob_a["unit_target_slot"][B_half:], ob_b["unit_target_slot"][B_half:]], dim=0)
                    ua = torch.cat([ob_a["unit_alive"][:B_half], ob_b["unit_alive"][:B_half], ob_a["unit_alive"][B_half:], ob_b["unit_alive"][B_half:]], dim=0)
                    am = torch.cat([ob_a["action_mask"][:B_half], ob_b["action_mask"][:B_half], ob_a["action_mask"][B_half:], ob_b["action_mask"][B_half:]], dim=0)
                    si = torch.cat([ob_a["side_id"][:B_half], ob_b["side_id"][:B_half], ob_a["side_id"][B_half:], ob_b["side_id"][B_half:]], dim=0)
                    mob = torch.cat([ma[:B_half], mb[:B_half], ma[B_half:], mb[B_half:]], dim=0)
                else:
                    ag = torch.cat([ob_a["actor_grid"], ob_b["actor_grid"]], dim=0)
                    cg = torch.cat([ob_a["critic_grid"], ob_b["critic_grid"]], dim=0)
                    ur = torch.cat([ob_a["u_raw"], ob_b["u_raw"]], dim=0)
                    nr = torch.cat([ob_a["nb_raw"], ob_b["nb_raw"]], dim=0)
                    uc_t = torch.cat([ob_a["u_cell"], ob_b["u_cell"]], dim=0)
                    nc_t = torch.cat([ob_a["nb_cell"], ob_b["nb_cell"]], dim=0)
                    uf = torch.cat([ob_a["unit_feats"], ob_b["unit_feats"]], dim=0)
                    up = torch.cat([ob_a["unit_provs"], ob_b["unit_provs"]], dim=0)
                    ut = torch.cat([ob_a["unit_target_slot"], ob_b["unit_target_slot"]], dim=0)
                    ua = torch.cat([ob_a["unit_alive"], ob_b["unit_alive"]], dim=0)
                    am = torch.cat([ob_a["action_mask"], ob_b["action_mask"]], dim=0)
                    si = torch.cat([ob_a["side_id"], ob_b["side_id"]], dim=0)
                    sl_m = slice(0, B_half) if rl_side == 0 else slice(B_half, 2 * B_half)
                    mob = torch.cat([ma[sl_m], mb[sl_m]], dim=0)

                if t % args.op_interval == 0:
                    op_idx = t // args.op_interval
                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        rdir, rair, dm_sig, air_p, cp_a, lp2, v2 = layer2.act(ag, cg, mob, si)
                    b2_ag[op_idx, :active_batch].copy_(ag); b2_cg[op_idx, :active_batch].copy_(cg)
                    b2_mob[op_idx, :active_batch].copy_(mob); b2_si[op_idx, :active_batch].copy_(si)
                    b2_rdir[op_idx, :active_batch].copy_(rdir.float()); b2_rair[op_idx, :active_batch].copy_(rair.float())
                    b2_cp[op_idx, :active_batch].copy_(cp_a); b2_lp[op_idx, :active_batch].copy_(lp2.float()); b2_val[op_idx, :active_batch].copy_(v2.float())
                    dp_np = dm_sig.float().cpu().numpy(); ap_np = air_p.float().cpu().numpy(); cp_np = cp_a.cpu().numpy()
                    if mode == "DUAL_SP":
                        dir_a[:B_half].copy_(dm_sig[:B_half]); dir_b[:B_half].copy_(dm_sig[B_half:B_tot])
                        dir_a[B_half:].copy_(dm_sig[B_tot : B_tot + B_half]); dir_b[B_half:].copy_(dm_sig[B_tot + B_half :])
                        for e_obj, s0, s1 in [(env_a, slice(0, B_half), slice(B_tot, B_tot + B_half)), (env_b, slice(B_half, B_tot), slice(B_tot + B_half, 2 * B_tot))]:
                            for cid, sl in [(0, s0), (1, s1)]:
                                e_obj.apply_theater_directives_v4(
                                    cid,
                                    np.ascontiguousarray(dp_np[sl, 0].reshape(B_half, 864)),
                                    np.ascontiguousarray(dp_np[sl, 1].reshape(B_half, 864)),
                                    np.ascontiguousarray(dp_np[sl, 2].reshape(B_half, 864)),
                                    np.ascontiguousarray(dp_np[sl, 3].reshape(B_half, 864)),
                                    np.ascontiguousarray(ap_np[sl]),
                                    np.ascontiguousarray(cp_np[sl]),
                                )
                    else:
                        sl_s = slice(0, B_half) if rl_side == 0 else slice(B_half, 2 * B_half)
                        dir_a[sl_s].copy_(dm_sig[:B_half]); dir_b[sl_s].copy_(dm_sig[B_half:])
                        for e_obj, sl in [(env_a, slice(0, B_half)), (env_b, slice(B_half, B_tot))]:
                            e_obj.apply_theater_directives_v4(
                                rl_side,
                                np.ascontiguousarray(dp_np[sl, 0].reshape(B_half, 864)),
                                np.ascontiguousarray(dp_np[sl, 1].reshape(B_half, 864)),
                                np.ascontiguousarray(dp_np[sl, 2].reshape(B_half, 864)),
                                np.ascontiguousarray(dp_np[sl, 3].reshape(B_half, 864)),
                                np.ascontiguousarray(ap_np[sl]),
                                np.ascontiguousarray(cp_np[sl]),
                            )

                if mode == "DUAL_SP":
                    cur_dir = torch.cat([dir_a[:B_half], dir_b[:B_half], dir_a[B_half:], dir_b[B_half:]], dim=0)
                else:
                    sl_s = slice(0, B_half) if rl_side == 0 else slice(B_half, 2 * B_half)
                    cur_dir = torch.cat([dir_a[sl_s], dir_b[sl_s]], dim=0)
                ctx3 = extract_ctx3(mob)

                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    acts, sr_f, urg, lp1, v1, exm = layer1.act_fast(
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
                b1_rew[t, :active_batch].copy_(r_cat); b1_done[t, :active_batch].copy_(d_cat)
                b2_rew[op_idx, :active_batch] += r_cat
                b2_done[op_idx, :active_batch] = torch.maximum(b2_done[op_idx, :active_batch], d_cat)
                if l3_rew:
                    l3_rew[-1][0] += r0; l3_rew[-1][1] += r1
                    l3_done[-1][0] = torch.maximum(l3_done[-1][0], dn)
                    l3_done[-1][1] = torch.maximum(l3_done[-1][1], dn)
                for res_x, h_ring in [(ra, hist_a), (rb, hist_b)]:
                    dm = res_x["done"] == 1
                    if np.any(dm):
                        ep_cnt += int(np.sum(dm))
                        enc0_sum += float(np.sum(res_x["ep_ger_enc_kills"][dm]))
                        enc1_sum += float(np.sum(res_x["ep_pol_enc_kills"][dm]))
                        days_sum += float(np.sum(res_x["ep_days"][dm]))
                        rm = torch.from_numpy(np.concatenate([dm, dm])).to(device)
                        h_ring.initialized[rm] = False

            # 4. PPO Update Layer 1 (96x128 U-Net + 2-Hop GNN)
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
                lv1 = layer1.critic_value_fast(cg_f, si_f).float()
                lv2 = layer2.critic_value(cg_f, si_f).float()

            adv1, ret1 = compute_gae(b1_rew[:, :active_batch], b1_val[:, :active_batch], b1_done[:, :active_batch], lv1, 0.995, 0.95)
            ret_norm1.update(ret1.flatten())
            ret1_n = ret_norm1.normalize(ret1).flatten()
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

            layer1.train()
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
                    l1_a_opt.zero_grad(set_to_none=True); l1_c_opt.zero_grad(set_to_none=True)
                    mb_kl = mb_vf = mb_ent = 0.0
                    bad_mb = False
                    for ms0 in range(0, m_full, ub1):
                        mb = mb_full[ms0 : ms0 + ub1]
                        w_frac = float(mb.shape[0]) / float(m_full)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            nlp, ent, vp = layer1.evaluate_fast(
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
                        pg = -torch.min(adv1_f[mb] * ratio, adv1_f[mb] * ratio.clamp(0.85, 1.15)).mean()
                        vf = 0.5 * F.mse_loss(vp.float(), ret1_n[mb])
                        loss_a = pg - 0.010 * ent.float().mean()
                        ((loss_a + vf) * w_frac).backward()
                        mb_kl += kl * w_frac; mb_vf += float(vf.item()) * w_frac; mb_ent += float(ent.mean().item()) * w_frac
                    if bad_mb:
                        l1_a_opt.zero_grad(set_to_none=True); l1_c_opt.zero_grad(set_to_none=True)
                        continue
                    if mb_kl > 0.035:
                        l1_a_opt.zero_grad(set_to_none=True); l1_c_opt.zero_grad(set_to_none=True)
                        stop1 = True
                        break
                    nn.utils.clip_grad_norm_(layer1.actor_parameters(), 0.5)
                    nn.utils.clip_grad_norm_(layer1.critic_parameters(), 0.5)
                    l1_a_opt.step(); l1_c_opt.step()
                    kl1_m += mb_kl; vf1_m += mb_vf; ent1_m += mb_ent; cnt1 += 1.0

            # 5. PPO Update Layer 2 (`24x36` Theater Transformer, micro-batched gradient accumulation)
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
            kl2_m = cnt2 = 0.0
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
                            ((pg - 0.005 * ent.float().mean() + vf) * wf).backward()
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

            # 6. Layer 3 Temporal Macro Transformer Zero-Shaping Undiscounted-Peace GAE Update!
            war_updates_in_cycle += 1
            hit_probe_cap = (args.probe_war_cap_updates > 0 and war_updates_in_cycle >= args.probe_war_cap_updates)
            if hit_probe_cap and len(l3_done) > 0:
                l3_done[-1].fill_(1.0)
            kl3_m = cnt3 = 0.0
            if hit_probe_cap or l3_war_ticks >= args.l3_flush_war_steps or (update == args.updates and len(l3_hobs) > 0):
                Tm = len(l3_hobs)
                t_ho = torch.stack(l3_hobs, dim=0); t_rc = torch.stack(l3_rc, dim=0)
                t_fa = torch.stack(l3_fa, dim=0); t_ta = torch.stack(l3_ta, dim=0); t_da = torch.stack(l3_da, dim=0)
                t_ex = torch.stack(l3_exa, dim=0); t_so = torch.stack(l3_soa, dim=0); t_ds = torch.stack(l3_dsa, dim=0); t_m2 = torch.stack(l3_m2a, dim=0); t_m3 = torch.stack(l3_m3a, dim=0)
                t_fm = torch.stack(l3_fm, dim=0); t_tm = torch.stack(l3_tm, dim=0); t_dm = torch.stack(l3_dm, dim=0)
                t_olp = torch.stack(l3_lp, dim=0); t_val = torch.stack(l3_val, dim=0)
                t_rew = torch.stack(l3_rew, dim=0); t_don = torch.stack(l3_done, dim=0)
                t_am = torch.stack(l3_actm, dim=0); t_iw = torch.stack(l3_iswar, dim=0)

                ma_n = torch.from_numpy(env_a.get_macro_obs_both()).to(device)
                mb_n = torch.from_numpy(env_b.get_macro_obs_both()).to(device)
                h_next = torch.cat([hist_a.buf[:B_half], hist_b.buf[:B_half], hist_a.buf[B_half:], hist_b.buf[B_half:]], dim=0)
                with torch.no_grad():
                    lv3 = layer3.critic_value(h_next).view(2, B_tot)

                # Undiscounted Peace (`gamma=1.0`) + Long-Horizon War (`gamma=0.999`) exact reversed-time GAE!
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
                                if kl > 0.020:
                                    stop3 = True
                                    break
                                pg = -torch.min(v_adv[mb] * ratio, v_adv[mb] * ratio.clamp(0.88, 1.12)).mean()
                                # Decaying Imitation KL Prior anchor (`-> 0.0` so late RL freely invents superhuman play!)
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
                                (pg - 0.008 * ent.float().mean() + kl_anc + vf).backward()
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

            dt_u = time.perf_counter() - t_u0
            sps = (T * active_batch) / max(dt_u, 1e-6)
            vram = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            if update == 1 or update % 5 == 0 or update == args.updates:
                tel = env_a.get_grand_telemetry()
                m1 = env_a.get_m1_telemetry()
                m2 = env_a.get_m2_telemetry()
                m3 = env_a.get_m3_telemetry()
                print(
                    f"[Upd {update:04d}/{args.updates:04d}] {mode:7s} | SPS={sps:5.0f} VRAM={vram:4.1f}G | "
                    f"L1(vf={vf1_m/max(cnt1,1):.3f} k={kl1_m/max(cnt1,1):.4f} e={ent1_m/max(cnt1,1):.2f}) "
                    f"L2(k={kl2_m/max(cnt2,1):.4f} s={int(cnt2)}) L3(k={last_kl3:.4f} f={l3_flushes}) | "
                    f"M1[Eff={np.mean(m1['ger_sticky_eff'])*100:4.1f}% Eq={np.mean(m1['ger_div_eq_fill'])*100:4.1f}%] "
                    f"M2[MIO=L{np.mean(m2['ger_mio_lvl']):.1f} RailH={np.mean(m2['ger_rail_hits']):.0f} Spy={np.mean(m2['ger_spy_net'])*100:.0f}%] "
                    f"M3[Sh={np.mean(m3['ger_ships']):.0f}(Sub{np.mean(m3['ger_subs']):.0f}) UKc={np.mean(m3['allies_convoy_eff'])*100:.0f}% "
                    f"Prj={np.mean(m3['ger_projects']):.1f} Inv={np.mean(m3['ger_invasions']):.1f} MEFO={np.mean(m3['ger_mefo_cg'])*100:.0f}%]",
                    flush=True,
                )
            if hit_probe_cap:
                war_updates_in_cycle = 0
                for env in (env_a, env_b):
                    env.reset_all(0, 0)
                    bg, bp = sample_dual_mode_budgets(B_half, args.brain_frac)
                    env.set_micro_budget(bg, bp)
                hist_a.initialized.zero_()
                hist_b.initialized.zero_()

            if update % args.eval_every == 0 or update == args.updates:
                ev_b = eval_v4_dual_mode(eval_env, obs_b, layer1, layer2, layer3, device, use_bf16, 0.15, args.eval_war_days)
                ev_m = eval_v4_dual_mode(eval_env, obs_b, layer1, layer2, layer3, device, use_bf16, 1.00, args.eval_war_days)
                comb = 0.5 * (ev_b["score"] + ev_m["score"])
                is_best = comb >= best_score
                payload = {
                    "arch": "mega_v4",
                    "run_name": args.run_name,
                    "update": update,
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
                }
                torch.save(payload, ckpt_dir / f"{args.run_name}_latest.pt")
                if is_best:
                    best_score = comb
                    torch.save(payload, ckpt_dir / f"{args.run_name}_best.pt")
                print(
                    f"  >>> [M3 v4 EVAL @ Upd {update:04d}] p37C={ev_b['p37_civ']:.0f}% | "
                    f"BRAIN(15%): score={ev_b['score']:+6.1f} C={ev_b['civ']:.0f} M={ev_b['mil']:.0f} sEff={ev_b['sticky_eff']:.0f}% Eq={ev_b['eq_fill']:.0f}% | "
                    f"MICRO(100%): score={ev_m['score']:+6.1f} "
                    f"M2[MIO={ev_m['mio_t']:.1f} RailH={ev_m['rail_hits']:.0f} Spy={ev_m['spy_net']:.0f}%] "
                    f"M3[Sh={ev_m['ger_ships']:.0f} UKc={ev_m['uk_conv']:.0f}% Prj={ev_m['ger_proj']:.1f} Inv={ev_m['ger_inv']:.1f} MEFO={ev_m['mefo_cg']:.0f}%] | "
                    f"comb={comb:+6.1f} {'*NEW BEST*' if is_best else ''}",
                    flush=True,
                )
                if log_fp is not None:
                    log_fp.write(json.dumps({"event": "eval", "update": update, "bc_acc": round(bc_acc, 2), "combined_score": round(comb, 2), "is_best": is_best, "brain": ev_b, "micro": ev_m}) + "\n")
                    log_fp.flush()
    finally:
        executor.shutdown(wait=False)
        if log_fp is not None:
            log_fp.close()

    dt = time.perf_counter() - t_global
    print(f"\nMEGA v4 [{args.run_name}] complete in {dt:.1f}s ({total_agent_steps:,} agent-steps, {total_sim_hours:,} sim-h, BC_acc={bc_acc:.1f}%).", flush=True)


if __name__ == "__main__":
    main()
