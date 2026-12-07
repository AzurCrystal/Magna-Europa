"""Quantitative Head-to-Head Evaluation Suite for Magna Europa v6 Checkpoints (Poland, Barbarossa, Full Europe)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import me_sim_py
from me_rl.model import SpatialPointerPolicy
from me_rl.obs_gpu import GpuObsBuilder
from me_rl.train_ppo import eai_imitation_loss, load_eai_demo_tensors


def load_eval(sc_path: str, ckpt_path: str, n_envs: int, device: torch.device):
    env = me_sim_py.MeVecEnv(sc_path, num_envs=n_envs, step_hours=4, seed=77777, domain_randomize=False)
    g = env.get_graph_tensors()
    uc = env.get_compact_state()["unit_meta"][0, :, 0].copy()
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    gh, gw = ck["grid_h"], ck["grid_w"]
    ob = GpuObsBuilder(
        g,
        max_days=env.max_days,
        max_degree=env.max_degree,
        grid_h=gh,
        grid_w=gw,
        unit_countries=uc,
        device=device,
    )
    pol = SpatialPointerPolicy(
        ck["prov_feat_dim"],
        ck["unit_feat_dim"],
        torch.from_numpy(g["neighbor_table"]),
        torch.from_numpy(g["neighbor_attr"]),
        torch.from_numpy(g["prov_xy"]),
        hidden_dim=ck["hidden_dim"],
        grid_h=gh,
        grid_w=gw,
    ).to(device)
    pol.load_state_dict(ck["model"])
    pol.eval()
    return env, ob, pol, ck


def run_match(env, ob, pol, mode: str, max_steps: int) -> None:
    env.reset_all(0, 0)
    B = env.num_envs
    done_mask = np.zeros(B, dtype=bool)
    winners, enc0, enc1, days, vp1 = [], [], [], [], []
    init_ctrl = env.get_compact_state()["controllers"].copy()
    neu_mask = init_ctrl == 255
    neu_violations = 0

    for _ in range(max_steps):
        if done_mask.all():
            break
        c = env.get_compact_state()
        if neu_mask.any():
            neu_violations += int(np.sum(c["controllers"][neu_mask] != 255))
        if mode == "BOT_VS_BOT":
            res = env.step_both(env.get_bot_actions(0), env.get_bot_actions(1))
        elif mode == "RL_VS_BOT":
            x = ob.build_v6(c, sides=(0,))
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                a, _, _ = pol.act_fast(
                    x["actor_grid"], x["u_raw"], x["nb_raw"], x["u_cell"], x["nb_cell"],
                    x["unit_feats"], x["unit_provs"], x["unit_target_slot"], x["unit_alive"],
                    x["action_mask"], x["side_id"], deterministic=False,
                )
            res = env.step_vs_bot(0, ob.unpack_actions(a, 0).cpu().numpy())
        elif mode == "BOT_VS_RL":
            x = ob.build_v6(c, sides=(1,))
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                a, _, _ = pol.act_fast(
                    x["actor_grid"], x["u_raw"], x["nb_raw"], x["u_cell"], x["nb_cell"],
                    x["unit_feats"], x["unit_provs"], x["unit_target_slot"], x["unit_alive"],
                    x["action_mask"], x["side_id"], deterministic=False,
                )
            res = env.step_vs_bot(1, ob.unpack_actions(a, 1).cpu().numpy())
        else:
            x = ob.build_v6(c, sides=(0, 1))
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                a, _, _ = pol.act_fast(
                    x["actor_grid"], x["u_raw"], x["nb_raw"], x["u_cell"], x["nb_cell"],
                    x["unit_feats"], x["unit_provs"], x["unit_target_slot"], x["unit_alive"],
                    x["action_mask"], x["side_id"], deterministic=False,
                )
            af = ob.unpack_actions_dual(a, B).cpu().numpy()
            res = env.step_both(af[0], af[1])

        newly = (res["done"] == 1) & (~done_mask)
        if np.any(newly):
            done_mask |= newly
            winners.extend(res["winner"][newly].tolist())
            enc0.extend(res["ep_ger_enc_kills"][newly].tolist())
            enc1.extend(res["ep_pol_enc_kills"][newly].tolist())
            days.extend(res["ep_days"][newly].tolist())
            vp1.extend(res["ep_pol_vp_ratio"][newly].tolist())

    n = max(len(winners), 1)
    wr0 = sum(w == 0 for w in winners) / n * 100.0
    print(
        f"  {mode:11s} | eps={len(winners):2d} | S0_WR={wr0:5.1f}% | "
        f"enc={np.mean(enc0) if enc0 else 0:5.1f}/{np.mean(enc1) if enc1 else 0:4.1f} | "
        f"days={np.mean(days) if days else 0:5.1f} | "
        f"S1_VP={np.mean(vp1)*100 if vp1 else 0:4.1f}% | neu_viol={neu_violations}",
        flush=True,
    )


def main() -> None:
    erows = [json.loads(l) for l in open("data/train_europe_v6.jsonl")]
    eep = [r for r in erows if r["eps"] > 0]
    tot_eep = sum(r["eps"] for r in eep)
    pk_sps = max(r["agent_sps"] for r in erows)
    pk_shs = max(r["sim_h_s"] for r in erows)
    print(
        f"=== EUROPE 160-UPD LOG SUMMARY: waves={len(eep)} total_eps={tot_eep} "
        f"peak_sps={pk_sps:.0f} peak_shs={pk_shs:.0f} ===",
        flush=True,
    )
    for r in eep:
        print(
            f"  EUR Upd {r['update']:03d} {r['mode']}({r['side']}) | eps={r['eps']} "
            f"WR={r['s0_wr']} enc={r['enc_s0']:.1f}/{r['enc_s1']:.1f} days={r['days']:.1f}",
            flush=True,
        )

    device = torch.device("cuda")

    print("\n=== EVAL 1: POLAND 1939 (v6 600-upd, 32 envs, 4h step) ===", flush=True)
    env_p, ob_p, pol_p, _ = load_eval("data/poland_1939.bin", "checkpoints/poland_1939_latest.pt", 32, device)
    for m in ("BOT_VS_BOT", "RL_VS_BOT", "BOT_VS_RL", "RL_VS_RL"):
        run_match(env_p, ob_p, pol_p, m, 365)

    print("\n=== EVAL 2: BARBAROSSA 1941 EAI (v6 650-upd, 11562 provs, 1080 divs, 8 envs, 180d) ===", flush=True)
    env_b, ob_b, pol_b, _ = load_eval(
        "data/barbarossa_1941_eai.bin", "checkpoints/barbarossa_1941_eai_latest.pt", 8, device
    )
    for m in ("BOT_VS_BOT", "RL_VS_BOT", "BOT_VS_RL", "RL_VS_RL"):
        run_match(env_b, ob_b, pol_b, m, 1085)

    eai_demos = load_eai_demo_tensors(env_b, ob_b, "data/eai_demos_barbarossa.json", 4, 2, device)
    if eai_demos is not None:
        with torch.no_grad():
            _, acc = eai_imitation_loss(pol_b, eai_demos, 512, device, True)
        print(f"  Post-SelfPlay 650-upd EAI Battle-of-Moscow Top-1 Alignment: {acc*100:.1f}%", flush=True)

    print("\n=== EVAL 3: FULL EUROPE 1941 EAI (v6 160-upd, 19340 provs, 1509 divs, 4 envs, 90d check) ===", flush=True)
    env_e, ob_e, pol_e, _ = load_eval(
        "data/europe_1941_eai.bin", "checkpoints/europe_1941_eai_latest.pt", 4, device
    )
    env_e.reset_all(0, 0)
    init_c = env_e.get_compact_state()["controllers"].copy()
    neu_m = init_c == 255
    nv = 0
    for _ in range(540):
        c = env_e.get_compact_state()
        nv += int(np.sum(c["controllers"][neu_m] != 255))
        x = ob_e.build_v6(c, sides=(0, 1))
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            a, _, _ = pol_e.act_fast(
                x["actor_grid"], x["u_raw"], x["nb_raw"], x["u_cell"], x["nb_cell"],
                x["unit_feats"], x["unit_provs"], x["unit_target_slot"], x["unit_alive"],
                x["action_mask"], x["side_id"],
            )
        af = ob_e.unpack_actions_dual(a, 4).cpu().numpy()
        env_e.step_both(af[0], af[1])
    fin_c = env_e.get_compact_state()["controllers"]
    s0_delta = float(np.mean(np.sum(fin_c == 0, axis=1) - np.sum(init_c == 0, axis=1)))
    s1_delta = float(np.mean(np.sum(fin_c == 1, axis=1) - np.sum(init_c == 1, axis=1)))
    print(
        f"  EUROPE 90d Dual-NN (19,340 provs, 3,995 neutral): Axis net tiles={s0_delta:+.1f} | "
        f"Allies+SOV net tiles={s1_delta:+.1f} | Neutral violations={nv} (MUST BE 0)",
        flush=True,
    )


if __name__ == "__main__":
    main()
