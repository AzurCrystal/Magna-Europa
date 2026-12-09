#!/usr/bin/env python3
"""
M5 End-to-End Smoke Verification Suite for Native Clausewitz-IR Pointer RL (`me_sim_py` + `MEGA v5`).

Verifies all 5 M5 acceptance invariants without launching multi-hour training:
  1. Native `MeVecEnv` compiled DB integrity & Mode 1 vs Mode 2 strict DAG pruning.
  2. PyTorch forward + backward pass through ALL 6 `CrossAttentionPointerHead`s + L2 + Critic + `GpuObsBuilder`.
  3. 200-day multi-step rollout executing real compiled pointer selections + strict peacetime `0.0` reward invariant
     + Mode 2 interactive event resolution via `event_ptr`.
  4. `OrganicSnapshotPool` bit-exact 0-desync capture / restore checksum verification.
  5. Static grep audit confirming `FOCUS_PRIO_V5` and `TECH_YEARS` are completely deleted.
"""

from __future__ import annotations

import math
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ENGINE_DIR = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE_DIR / "python"))

import me_sim_py
from me_rl.mega_v5_model import (
    NUM_NATIONS_V5,
    POINTER_HEADS,
    GlobalSpatialCriticV5,
    TemporalMacroTransformerV5,
    TheaterTransformerV5,
)
from me_rl.obs_gpu import GpuObsBuilder
from me_rl.train_mega_v5_league import (
    OrganicSnapshotPool,
    apply_l3_pointer_from_nation_major,
    cands_to_nation_major,
    extract_compiled_pointer_teachers,
    m5_pointer_teacher_bc_loss,
)


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scenario = str(ENGINE_DIR / "data" / "europe_1936_native.bin")
    print(f"[M5 Smoke] Starting on device={device}, scenario={scenario}", flush=True)

    # =========================================================================
    # TEST 1: Native MeVecEnv Compiled DB & Mode 1 vs Mode 2 Strict DAG Pruning
    # =========================================================================
    env_m1 = me_sim_py.MeVecEnv(scenario, num_envs=4, step_hours=6, seed=42, domain_randomize=False, historical_mode=1)
    env_m2 = me_sim_py.MeVecEnv(scenario, num_envs=4, step_hours=6, seed=42, domain_randomize=False, historical_mode=2)

    assert env_m1.rl_tag_names == ["GER", "ITA", "ENG", "FRA", "USA", "SOV"], f"Unexpected rl_tags: {env_m1.rl_tag_names}"
    assert env_m1.num_rl_tags == NUM_NATIONS_V5 == 6
    assert env_m1.total_compiled_focuses >= 6000, f"Low focus count: {env_m1.total_compiled_focuses}"
    assert env_m1.total_compiled_techs >= 500, f"Low tech count: {env_m1.total_compiled_techs}"
    assert env_m1.total_compiled_doctrines >= 100, f"Low doctrine count: {env_m1.total_compiled_doctrines}"
    assert env_m1.total_compiled_decisions >= 2500, f"Low decision count: {env_m1.total_compiled_decisions}"
    assert env_m1.total_compiled_ideas >= 8000, f"Low idea count: {env_m1.total_compiled_ideas}"
    assert env_m1.total_compiled_events >= 4500, f"Low event count: {env_m1.total_compiled_events}"

    c1 = env_m1.get_l3_candidates()
    c2 = env_m2.get_l3_candidates()

    def _focus_names(cands: dict, env_obj, env_i: int, tag_i: int) -> list[str]:
        ids = cands["focus_ids"][env_i, tag_i]
        msk = cands["focus_mask"][env_i, tag_i]
        return [env_obj.get_focus_name(int(ids[k])) for k in range(len(ids)) if msk[k] > 0 and ids[k] >= 0]

    ger_m1 = _focus_names(c1, env_m1, 0, 0)
    ger_m2 = _focus_names(c2, env_m2, 0, 0)
    assert len(ger_m1) > 0, "Mode 1 GER must have legal Day-0 focuses!"
    assert len(ger_m2) > len(ger_m1), f"Mode 2 must expose more GER focuses than Mode 1 ({len(ger_m2)} vs {len(ger_m1)})!"
    assert "GER_oppose_hitler_ww" not in ger_m1, f"Ahistorical root leaked into Mode 1 GER: {ger_m1}"
    assert "GER_oppose_hitler_ww" in ger_m2, f"Ahistorical root missing in Mode 2 GER: {ger_m2}"
    print(
        f"[PASS Test 1] Compiled DB: {env_m1.total_compiled_focuses} focuses, {env_m1.total_compiled_decisions} decisions, "
        f"{env_m1.total_compiled_ideas} ideas, {env_m1.total_compiled_techs} techs, {env_m1.total_compiled_doctrines} doctrines, "
        f"{env_m1.total_compiled_events} events | GER Day-0 focuses: Mode1={len(ger_m1)} vs Mode2={len(ger_m2)} "
        f"(GER_oppose_hitler_ww pruned in Mode 1, open in Mode 2)",
        flush=True,
    )

    # =========================================================================
    # TEST 2: PyTorch Forward + Backward Pass (All 6 Pointer Heads + L2 + Critic + GpuObsBuilder)
    # =========================================================================
    b = env_m1.num_envs
    n_rl = env_m1.num_rl_tags
    layer3 = TemporalMacroTransformerV5(macro_dim=env_m1.macro_feat_dim_v5, num_nations=n_rl).to(device)
    layer3.train()

    m_obs = torch.from_numpy(env_m1.get_macro_obs_all()).to(device)        # [N_rl * B, 160]
    nid_all = torch.arange(n_rl, device=device).repeat_interleave(b)       # [N_rl * B]
    all_bn = m_obs.view(n_rl, b, -1).transpose(0, 1)                       # [B, N_rl, 160]
    all_exp = all_bn.unsqueeze(0).expand(n_rl, b, n_rl, -1).reshape(n_rl * b, n_rl, -1)
    cf, cm, ct = cands_to_nation_major(c1, device)
    ct_check = extract_compiled_pointer_teachers(c1, device)
    for k in POINTER_HEADS:
        assert torch.equal(ct[k], ct_check[k])

    # Ensure every single head has >=1 active row in grad test (Day-0 has 0 pending events; inject 1 synthetic event slot for grad check only)
    cm_grad = {k: v.clone() for k, v in cm.items()}
    cf_grad = {k: v.clone() for k, v in cf.items()}
    ct_grad = {k: v.clone() for k, v in ct.items()}
    for k in POINTER_HEADS:
        if int(cm_grad[k].sum().item()) == 0:
            cm_grad[k][0, :2] = 1
            cf_grad[k][0, :2] = torch.randn((2, cf_grad[k].shape[-1]), device=device) * 0.25
            ct_grad[k][0] = 1

    # Also flip 1 row's war flag in a copy so BOTH peace_branch and war_branch pointer heads receive live gradients!
    m_mix = m_obs.clone()
    m_mix[-1, 84] = 1.0
    for k in POINTER_HEADS:
        if int(cm_grad[k][-1].sum().item()) == 0:
            cm_grad[k][-1, :2] = 1
            cf_grad[k][-1, :2] = torch.randn((2, cf_grad[k].shape[-1]), device=device) * 0.25
            ct_grad[k][-1] = 1

    hist_in = m_mix.unsqueeze(1).expand(-1, 4, -1)
    rc, wm, ptr_a, exa, soa, dsa, m2a, m3a, lla, lpg, v3 = layer3.act_pointer(
        hist_in, nid_all, cf_grad, cm_grad, all_nations_obs=all_exp
    )
    assert lpg.shape == (n_rl * b, 5)
    assert v3.shape == (n_rl * b,)
    assert torch.isfinite(lpg).all() and torch.isfinite(v3).all()

    nlpg, ent, val, ptr_logits, (mu, ls) = layer3.evaluate_pointer(
        hist_in, nid_all, rc, ptr_a, exa, soa, dsa, m2a, m3a, lla,
        cf_grad, cm_grad, all_nations_obs=all_exp, return_ptr_logits=True,
    )
    expected_k = {"focus": 32, "decision": 48, "idea": 32, "tech": 32, "doctrine": 16, "event": 6}
    for k, k_dim in expected_k.items():
        assert ptr_logits[k].shape == (n_rl * b, 1 + k_dim), f"{k} shape mismatch: {ptr_logits[k].shape}"
        assert torch.isfinite(ptr_logits[k]).all(), f"Non-finite logits on {k}!"

    bc_loss = m5_pointer_teacher_bc_loss(ptr_logits, cm_grad, ct_grad)
    assert math.isfinite(bc_loss.item()) and bc_loss.item() < 50.0, f"Unexpected masked BC loss scale: {bc_loss.item()}"
    ppo_loss = -(nlpg.mean()) - 0.01 * ent.mean() + 0.5 * val.pow(2).mean() + bc_loss
    assert torch.isfinite(ppo_loss), f"Non-finite L3 loss: {ppo_loss}"
    layer3.zero_grad(set_to_none=True)
    ppo_loss.backward()

    for br_name, br in (("peace_branch", layer3.peace_branch), ("war_branch", layer3.war_branch)):
        for k in POINTER_HEADS:
            head = getattr(br, f"{k}_ptr")
            gnorm = sum(p.grad.detach().float().norm().item() for p in head.parameters() if p.grad is not None)
            assert math.isfinite(gnorm) and gnorm > 0.0, f"Zero/invalid grad on {br_name}.{k}_ptr: {gnorm}"
    c_gnorm = layer3.critic_out.weight.grad.detach().float().norm().item()
    assert math.isfinite(c_gnorm) and c_gnorm > 0.0

    # Test GpuObsBuilder + TheaterTransformerV5 + GlobalSpatialCriticV5 on live native compact state!
    graph = env_m1.get_graph_tensors()
    compact0 = env_m1.get_compact_state_native()
    obs_b = GpuObsBuilder(
        graph, max_days=env_m1.max_days, max_degree=env_m1.max_degree,
        grid_h=96, grid_w=128, unit_countries=compact0["unit_meta"][0, :, 0],
        device=device, num_nations=n_rl,
    )
    pinned = obs_b.alloc_pinned_compact_v5(env_m1)
    obs_b.fill_pinned_compact_v5(env_m1, pinned)
    assert pinned["nation_flags"].shape == (b, n_rl)
    ob = obs_b.build_v5_8nation_pinned(pinned)
    assert ob["actor_grid"].shape[0] == 3 * b
    assert ob["global_critic_grid"].shape == (b, 96, 128, 24)

    layer2 = TheaterTransformerV5(
        prov_feat_dim=env_m1.prov_feat_dim, num_regions=env_m1.num_regions,
        macro_dim=env_m1.macro_feat_dim_v5, num_nations=n_rl,
    ).to(device)
    layer2.train()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        rdir, rair, dp, ap, cp_a, lp2, val2 = layer2.act_all_nations(
            ob["actor_grid"], all_bn, front_mask_3b=ob["front_mask_24x36"], global_critic_grid=ob["global_critic_grid"]
        )
    assert dp.shape == (b, n_rl, 4, 24, 36) and ap.shape == (b, n_rl, env_m1.num_regions) and val2.shape == (b, n_rl)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        lp2_e, ent2_e, val2_e = layer2.evaluate_all_nations(
            ob["actor_grid"], ob["global_critic_grid"], all_bn, rdir, rair, cp_a, front_mask_3b=ob["front_mask_24x36"]
        )
    l2_loss = -lp2_e.float().mean() + 0.5 * val2_e.float().pow(2).mean()
    layer2.zero_grad(set_to_none=True)
    l2_loss.backward()
    assert torch.isfinite(l2_loss) and torch.isfinite(layer2.critic_net.head[-1].weight.grad).all()
    print(
        f"[PASS Test 2] All 12 Peace/War CrossAttentionPointerHeads + L3 Critic + GpuObsBuilder + L2 Theater "
        f"fwd+bwd verified (0 NaNs, all grads > 0, bc_loss={bc_loss.item():.3f})",
        flush=True,
    )

    # =========================================================================
    # TEST 3: 200-Day Rollout + Real Pointer Execution + Strict Peacetime 0.0 Reward + Mode 2 Events
    # =========================================================================
    layer3.eval()
    totals = {"focus_ok": 0, "decision_ok": 0, "idea_ok": 0, "tech_ok": 0, "doctrine_ok": 0, "event_ok": 0}
    peacetime_checked = 0
    for step_i in range(20):
        m_obs = torch.from_numpy(env_m1.get_macro_obs_all()).to(device)
        cands = env_m1.get_l3_candidates()
        cf_s, cm_s, _ = cands_to_nation_major(cands, device)
        with torch.no_grad():
            _, wm_s, ptr_s, *_ = layer3.act_pointer(m_obs, nid_all, cf_s, cm_s, deterministic=False)
        res_apply = apply_l3_pointer_from_nation_major(
            env_m1,
            wm_s.float().cpu().numpy(),
            {k: ptr_s[k].cpu().numpy() for k in POINTER_HEADS},
            cands,
            b,
            n_rl,
        )
        for k in totals:
            totals[k] += int(res_apply[k])
        step_res = env_m1.step_macro_days(10)
        at_war = step_res["at_war"]
        rews = step_res["rl_rewards"]
        peace_mask = (at_war == 0)
        if np.any(peace_mask):
            peacetime_checked += int(np.sum(peace_mask))
            max_peace_rew = float(np.max(np.abs(rews[peace_mask])))
            assert max_peace_rew == 0.0, f"Peacetime reward violation! max|r|={max_peace_rew} at step {step_i}"

    assert totals["focus_ok"] > 0, f"Expected live focus selections, got {totals}"
    assert totals["tech_ok"] > 0, f"Expected live tech selections, got {totals}"

    # Verify tactical step_multi_tag also upholds peacetime 0.0 reward invariant
    tact_res = env_m1.step_multi_tag(None, None, False)
    peace_t = tact_res["at_war"] == 0
    if np.any(peace_t):
        assert float(np.max(np.abs(tact_res["rl_rewards"][peace_t]))) == 0.0

    # Verify Mode 2 interactive pending_events appear and resolve cleanly via event_ptr!
    ev_seen = 0
    ev_answered = 0
    for _ in range(36):  # 180 days in 5-day increments
        c2_s = env_m2.get_l3_candidates()
        n_ev = int((c2_s["event_mask"].sum(axis=-1) > 0).sum())
        if n_ev > 0:
            ev_seen += n_ev
            m2_obs = torch.from_numpy(env_m2.get_macro_obs_all()).to(device)
            cf2, cm2, _ = cands_to_nation_major(c2_s, device)
            with torch.no_grad():
                _, wm2, ptr2, *_ = layer3.act_pointer(m2_obs, nid_all, cf2, cm2, deterministic=True)
            res2 = apply_l3_pointer_from_nation_major(
                env_m2,
                wm2.float().cpu().numpy(),
                {k: ptr2[k].cpu().numpy() for k in POINTER_HEADS},
                c2_s,
                b,
                n_rl,
            )
            ev_answered += int(res2["event_ok"])
        env_m2.step_macro_days(5)

    assert ev_seen > 0 and ev_answered > 0, f"Mode 2 interactive events did not fire/answer: seen={ev_seen}, answered={ev_answered}"
    print(
        f"[PASS Test 3] 200d Mode 1 rollout ops={totals} | peacetime_checks={peacetime_checked} (ALL 0.0!) | "
        f"Mode 2 interactive events seen={ev_seen}, answered={ev_answered}",
        flush=True,
    )

    # =========================================================================
    # TEST 4: OrganicSnapshotPool Bit-Exact 0-Desync Verification
    # =========================================================================
    pool = OrganicSnapshotPool(max_per_era=16)
    day_before = int(env_m1.step_macro_days(0)["cur_days"][0])
    era = pool.capture_from_env(env_m1, 0, day_before)
    h0 = int(env_m1.get_lockstep_checksum(0))
    assert pool.counts()[era] == 1

    env_m1.step_macro_days(30)
    h1 = int(env_m1.get_lockstep_checksum(0))
    assert h1 != h0, "Lockstep checksum must advance after 30 days!"

    ok_rest = pool.restore_to_env(env_m1, 0, era=era)
    assert ok_rest
    h0_restored = int(env_m1.get_lockstep_checksum(0))
    assert h0_restored == h0, f"Snapshot restore hash mismatch: {h0_restored:#x} != {h0:#x}"

    env_m1.step_macro_days(30)
    h2 = int(env_m1.get_lockstep_checksum(0))
    assert h2 == h1, f"Post-restore 30-day rollout desync! {h2:#x} != {h1:#x}"
    print(
        f"[PASS Test 4] OrganicSnapshotPool bit-exact 0-desync: era={era}, "
        f"h0={h0:#018x} == h0_restored, h1={h1:#018x} == h2 (30d post-restore)",
        flush=True,
    )

    # =========================================================================
    # TEST 5: Static Audit — Zero FOCUS_PRIO_V5 / TECH_YEARS anywhere in me_rl/
    # =========================================================================
    for p in sorted((ENGINE_DIR / "python" / "me_rl").rglob("*.py")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert "FOCUS_PRIO_V5" not in txt, f"Found stale FOCUS_PRIO_V5 in {p}"
        assert "TECH_YEARS" not in txt, f"Found stale TECH_YEARS in {p}"
    print(f"[PASS Test 5] Static grep audit: 0 occurrences of FOCUS_PRIO_V5 / TECH_YEARS across engine/python/me_rl/", flush=True)

    # =========================================================================
    # TEST 6: Human-Identical Construction & Auto-Repair Queue Controls
    # =========================================================================
    q0 = env_m1.get_construction_queue(0, 0)
    assert q0["repair_priority_top"] is True and abs(q0["repair_civ_ratio"] - 1.0) < 1e-6
    assert env_m1.queue_construction(0, 0, 0, 0, False) is True   # CIV below repairs
    assert env_m1.queue_construction(0, 0, 1, 0, False) is True   # MIL below repairs
    assert env_m1.queue_construction(0, 0, 6, 0, False) is True   # Airbase below repairs
    assert env_m1.reorder_construction_queue(0, 0, 2, 0) is True  # Drag Airbase to index 0
    assert env_m1.promote_construction_order(0, 0, 2, True) is True  # Promote MIL above repairs
    q1 = env_m1.get_construction_queue(0, 0)
    assert [o[0] for o in q1["orders"]] == [1, 6, 0], f"Unexpected queue order: {q1['orders']}"
    assert q1["orders"][0][4] is True and q1["orders"][1][4] is False
    assert env_m1.cancel_construction_order(0, 0, 1) is True
    env_m1.set_repair_queue_policy(0, 0, False, 0.5)
    q2 = env_m1.get_construction_queue(0, 0)
    assert len(q2["orders"]) == 2 and q2["repair_priority_top"] is False and abs(q2["repair_civ_ratio"] - 0.5) < 1e-6
    # Verify macro observation exposes repair policy & queue telemetry
    m_after_q = env_m1.get_macro_obs_all()
    assert abs(float(m_after_q[0, 114]) - 0.0) < 1e-6 and abs(float(m_after_q[0, 115]) - 0.5) < 1e-6
    print(
        f"[PASS Test 6] Construction/Repair Queue controls verified: queue/reorder/promote-above-repairs/cancel/policy + macro obs",
        flush=True,
    )

    print(f"\n=== ALL 6 M5 POINTER RL E2E SMOKE TESTS PASSED in {time.perf_counter() - t0:.2f}s! ===", flush=True)


if __name__ == "__main__":
    main()
