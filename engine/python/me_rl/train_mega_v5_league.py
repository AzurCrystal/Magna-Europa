"""
Magna Europa: Reforged — `MEGA v5` True 3-Faction, 8 Core Major-Nation AlphaStar League Trainer.

Implements the full V5 1936-1945 Grand-Strategy + Operational + Tactical MARL pipeline:
  1. Single-Model CTDE (`MEGA v5`, ~22M params) controlling ALL 8 WWII nation entities:
       Axis:      `0=GER`, `1=ITA`, `2=AXM` (ROM/HUN/BUL/FIN/SLO)
       Allies:    `3=ENG`, `4=FRA`, `5=ALM` (POL/CZE/HOL/BEL/NOR/DEN/YUG/GRE/ALB), `6=USA`
       Comintern: `7=SOV` (USSR + Baltics + Tannu Tuva/Mongolia)
  2. 3-Faction Shared `96x128` U-Net & Spatial Transformer (`3*B`, 2.67x faster) + 8-Nation FiLM/routing
     + 1xB Global Omniscient 3-Faction Spatial Critic (`GlobalSpatialCriticV5`, 6x faster Critic CNN).
  3. 3-Era 32-Env Training Pool (ZERO synthetic states, ZERO GAE teleportation):
       - Pool A (`37.5%`, 12 envs): Full uninterrupted 1936 -> 1944+ campaign (recorded 1936->1939.9 peace + total war)
       - Pool B (`37.5%`, 12 envs): Self-played live-L3 1936->1939.9 + Rust `fast_forward_war_days -> 1941.65` Barbarossa & Late War
       - Pool C (`25.0%`,  8 envs): Rapid 1936->1939.9 -> 1941.5 Early-War & Opening Blitz cycle
  4. 5-Mode 8-Nation & 3-Faction AlphaStar League Matchmaking:
       - `FULL_SP` (35%), `PFSP_FACTION` (25%), `PFSP_TEAM_MIX` (15%),
         `EXPLOITER` (15%, 3-faction rotating full-stack Exploiter), `VS_BOT` (10%).
  5. Attribution-accurate non-zero-sum 3-faction rewards, strict 0.0 economic/building shaping,
     per-nation `gamma_peace=1.0 / gamma_war=0.999` with Exact Time-Limit Bootstrap vs Terminal Done,
     5-group independent PPO clip on Layer 3 (`econ / sys / mil / strat / lend_lease`),
     and Polyak EMA evaluation weights.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import os
import random
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import me_sim_py
from me_rl.mega_v5_model import (
    NATION_FACTION_8,
    NUM_FACTIONS_V5,
    NUM_NATIONS_V5,
    MegaV5TacticalGNNNet,
    TemporalMacroTransformerV5,
    TheaterTransformerV5,
)
from me_rl.obs_gpu import GpuObsBuilder
from me_rl.train_mega import _masked_ce_smooth, intel_counter_teacher_weights
from me_rl.train_mega_v4 import MacroHistoryRing
from me_rl.train_mega_v45_league import update_ema
from me_rl.train_ppo import RunningReturnNorm

NATION_NAMES = ("GER", "ITA", "AXM", "ENG", "FRA", "ALM", "USA", "SOV")
FACTION_NAMES = ("Axis", "Allies", "Comintern")
FACTION_NATIONS = ((0, 1, 2), (3, 4, 5, 6), (7,))
YIELD_EXIT_CODE = 75


def _current_host_os() -> str:
    if os.name == "nt":
        return "windows"
    try:
        rel = os.uname().release.lower()
        if "microsoft" in rel or "wsl" in rel:
            return "wsl"
    except Exception:
        pass
    return "linux"


def _pid_is_alive_local(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not h:
                return False
            try:
                code = ctypes.c_ulong(0)
                if ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
                    return int(code.value) == STILL_ACTIVE
                return True
            finally:
                ctypes.windll.kernel32.CloseHandle(h)
        except Exception:
            return True
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return True


def _arbiter_yield_reason(arbiter_dir: str) -> str:
    """Return non-empty reason string if any live high-priority lease exists in `arbiter_dir/leases`."""
    if not arbiter_dir:
        return ""
    leases_dir = Path(arbiter_dir) / "leases"
    if not leases_dir.is_dir():
        return ""
    now = time.time()
    my_os = _current_host_os()
    try:
        entries = list(leases_dir.glob("*.json"))
    except Exception:
        return ""
    for lp in entries:
        try:
            data = json.loads(lp.read_text(encoding="utf-8"))
        except Exception:
            continue
        ttl = float(data.get("ttl_sec", 90.0))
        hb = float(data.get("heartbeat_at", data.get("created_at", 0.0)))
        if ttl > 0.0 and (now - hb) > ttl:
            continue
        pid = int(data.get("pid", 0) or 0)
        if pid > 0 and data.get("host_os") == my_os and not _pid_is_alive_local(pid):
            continue
        return f"lease:{data.get('owner', lp.stem)}"
    return ""


def _torch_save_atomic(obj: dict, path: Path) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _export_ret_norm(rn: RunningReturnNorm) -> dict[str, float]:
    return {"mean": float(rn.mean), "var": float(rn.var), "momentum": float(rn.momentum)}


def _restore_ret_norm(rn: RunningReturnNorm, state: dict | None) -> None:
    if not state:
        return
    rn.mean = float(state.get("mean", rn.mean))
    rn.var = float(state.get("var", rn.var))
    rn.momentum = float(state.get("momentum", rn.momentum))


def _popart_update(rn: RunningReturnNorm, returns: torch.Tensor, head_linear: nn.Linear) -> None:
    """DeepMind PopArt: update RunningReturnNorm and rescale critic output layer in-place so V_raw(s) is strictly invariant."""
    old_mean = float(rn.mean)
    old_std = float(rn.std)
    rn.update(returns)
    new_mean = float(rn.mean)
    new_std = float(rn.std)
    scale = old_std / max(new_std, 1e-6)
    shift = (old_mean - new_mean) / max(new_std, 1e-6)
    with torch.no_grad():
        head_linear.weight.mul_(scale)
        if head_linear.bias is not None:
            head_linear.bias.mul_(scale).add_(shift)

# Per-nation focus priorities mirroring `grand_systems.rs` (all 8 nations!)
FOCUS_PRIO_V5: dict[int, list[int]] = {
    0: [0, 1, 3, 4, 11, 16, 7, 8, 14, 17, 18, 5, 10, 12, 21, 22, 23, 27, 28, 29, 15, 20, 6, 24, 30, 31],
    1: [0, 1, 2, 3, 8, 16, 17, 18, 7, 11, 13, 21, 22, 27, 28, 10, 24, 29, 20, 15],
    2: [0, 1, 2, 3, 4, 8, 11, 12, 13, 21, 22, 23, 7, 9, 15, 16, 17, 27, 28],
    3: [0, 1, 6, 27, 28, 29, 16, 17, 18, 3, 4, 11, 12, 13, 8, 31, 21, 22, 14, 15],
    4: [0, 11, 12, 1, 21, 22, 4, 6, 16, 18, 25, 26, 7, 27, 28, 9, 13, 15, 10],
    5: [0, 1, 2, 3, 4, 8, 11, 12, 13, 21, 22, 23, 7, 9, 15, 16, 17, 27, 28],
    6: [0, 1, 2, 5, 11, 3, 4, 12, 8, 14, 13, 15, 7, 9, 21, 22, 23, 27, 28, 29, 17, 19, 20, 26],
    7: [0, 11, 12, 13, 1, 3, 8, 5, 4, 7, 6, 9, 15, 21, 25, 26, 10, 20, 16, 18, 22, 24, 27, 28, 29, 31],
}

# Exact 1:1 parity with Rust `grand_systems.rs::TECH_TREE[40]` years!
TECH_YEARS = [
    1936, 1937, 1939, 1941, 1936, 1937, 1939, 1936, 1937, 1939,
    1936, 1937, 1939, 1936, 1939, 1937, 1940, 1936, 1936, 1938,
    1940, 1936, 1937, 1940, 1936, 1939, 1942, 1940, 1936, 1939,
    1942, 1936, 1940, 1936, 1940, 1939, 1941, 1942, 1940, 1940,
]


class OpCooldownTrackerV5:
    """Tracks normalized ticks-since-last-op (`0.0 -> 1.0`) for all 9 V5 Layer 3 event heads."""

    def __init__(self, batch_nb: int, device: torch.device, cooldown_ticks: float = 6.0) -> None:
        self.cd_ticks = cooldown_ticks
        self.buf = torch.ones((batch_nb, 9), dtype=torch.float32, device=device)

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
        lla: torch.Tensor,
    ) -> None:
        fired = torch.stack(
            [
                soa > 0, dsa > 0,
                m2a[:, 0] > 0, m2a[:, 1] > 0, m2a[:, 2] > 0, m2a[:, 3] > 0,
                m3a[:, 0] > 0, m3a[:, 1] > 0,
                lla > 0,
            ],
            dim=-1,
        )
        step_inc = 1.0 / self.cd_ticks
        self.buf = torch.where(fired, torch.zeros_like(self.buf), (self.buf + step_inc).clamp_max(1.0))


@dataclass
class LeagueSnapshotV5:
    snap_id: int
    update: int
    tag: str
    l1: dict[str, torch.Tensor]
    l2: dict[str, torch.Tensor]
    l3: dict[str, torch.Tensor]
    ckpt_path: str = ""
    games: list[int] = field(default_factory=lambda: [0, 0, 0])
    win_ema: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])


class AlphaStarLeaguePoolV5:
    """3-Faction PFSP Snapshot Pool tracking Main's historical performance against Axis, Allies, & Comintern."""

    def __init__(self, max_snapshots: int = 18) -> None:
        self.max_snapshots = max_snapshots
        self.snapshots: list[LeagueSnapshotV5] = []
        self._next_id = 1

    @staticmethod
    def _cpu_sd(mod: nn.Module) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

    def add_snapshot(
        self,
        update: int,
        tag: str,
        l1: nn.Module,
        l2: nn.Module,
        l3: nn.Module,
        ckpt_path: str = "",
    ) -> LeagueSnapshotV5:
        snap = LeagueSnapshotV5(
            snap_id=self._next_id,
            update=update,
            tag=tag,
            l1=self._cpu_sd(l1),
            l2=self._cpu_sd(l2),
            l3=self._cpu_sd(l3),
            ckpt_path=ckpt_path,
        )
        self._next_id += 1
        self.snapshots.append(snap)
        if len(self.snapshots) > self.max_snapshots:
            # Always preserve snapshot #0 (initial anchor) and drop oldest middle entry
            self.snapshots.pop(1)
        return snap

    def export_meta(self) -> dict:
        return {
            "next_id": int(self._next_id),
            "snapshots": [
                {
                    "snap_id": int(s.snap_id),
                    "update": int(s.update),
                    "tag": str(s.tag),
                    "ckpt_path": str(s.ckpt_path),
                    "games": [int(x) for x in s.games],
                    "win_ema": [float(x) for x in s.win_ema],
                }
                for s in self.snapshots
            ],
        }

    def restore_from_meta(self, meta: dict | None) -> int:
        if not meta:
            return 0
        self.snapshots.clear()
        self._next_id = int(meta.get("next_id", 1))
        loaded = 0
        for item in meta.get("snapshots", []):
            p = Path(item.get("ckpt_path", ""))
            if not p.is_file():
                continue
            try:
                ck = torch.load(p, map_location="cpu", weights_only=False)
                self.snapshots.append(
                    LeagueSnapshotV5(
                        snap_id=int(item["snap_id"]),
                        update=int(item["update"]),
                        tag=str(item["tag"]),
                        l1={k: v.detach().cpu().clone() for k, v in ck["layer1"].items()},
                        l2={k: v.detach().cpu().clone() for k, v in ck["layer2"].items()},
                        l3={k: v.detach().cpu().clone() for k, v in ck["layer3"].items()},
                        ckpt_path=str(p),
                        games=[int(x) for x in item.get("games", [0, 0, 0])],
                        win_ema=[float(x) for x in item.get("win_ema", [0.5, 0.5, 0.5])],
                    )
                )
                loaded += 1
            except Exception as exc:
                print(f"  [Resume] Warning: skipped league snapshot {p}: {exc}", flush=True)
        return loaded

    def sample_pfsp(self, opp_fac: int) -> LeagueSnapshotV5 | None:
        if not self.snapshots:
            return None
        f = opp_fac % 3
        weights = []
        for s in self.snapshots:
            # Higher sampling weight for snapshots that beat Main when playing `opp_fac`
            w = max(0.08, (1.0 - s.win_ema[f]) ** 2 + 0.12)
            if s.games[f] == 0:
                w += 0.35
            weights.append(w)
        tot = sum(weights)
        r = random.random() * tot
        acc = 0.0
        for s, w in zip(self.snapshots, weights):
            acc += w
            if r <= acc:
                return s
        return self.snapshots[-1]

    def record_outcome(self, snap: LeagueSnapshotV5, opp_fac: int, main_mean_rew: float) -> None:
        f = opp_fac % 3
        score = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, main_mean_rew * 0.25))))
        snap.games[f] += 1
        snap.win_ema[f] = 0.85 * snap.win_ema[f] + 0.15 * score


def sample_v5_budgets(b: int, num_nations: int = NUM_NATIONS_V5, brain_frac: float = 0.50) -> np.ndarray:
    """Sample co-existing 大脑版 (`0.08..0.25`) and 精细版 (`1.0`) budgets independently for all `[B, 8]` nations."""
    choices = (0.08, 0.15, 0.25)
    out = np.ones((b, num_nations), dtype=np.float32)
    for i in range(b):
        for c in range(num_nations):
            if random.random() < brain_frac:
                out[i, c] = random.choice(choices)
    return out


def extract_ctx3_bn(macro_obs_bn: torch.Tensor) -> torch.Tensor:
    """Extract `[B, N, 3]` (`[micro_budget, fuel_ratio, at_aa_sat]`) from `[B, N, 160]` macro_obs."""
    at_aa = 0.5 * (macro_obs_bn[..., 41] + macro_obs_bn[..., 42])
    return torch.stack([macro_obs_bn[..., 94], macro_obs_bn[..., 10], at_aa], dim=-1)


def _apply_l3_nation(
    env: me_sim_py.MeVecEnv,
    c: int,
    w_np: np.ndarray,
    fa_np: np.ndarray,
    ta_np: np.ndarray,
    da_np: np.ndarray,
    ex_np: np.ndarray,
    so_np: np.ndarray,
    ds_np: np.ndarray,
    m2_np: np.ndarray,
    m3_np: np.ndarray,
    ll_np: np.ndarray,
) -> None:
    env.apply_full_macro_actions(
        c,
        np.ascontiguousarray(w_np, dtype=np.float32),
        np.ascontiguousarray(fa_np, dtype=np.uint8),
        np.ascontiguousarray(ta_np, dtype=np.uint8),
        np.ascontiguousarray(da_np, dtype=np.uint8),
    )
    env.apply_m1_sticky_and_designer(
        c,
        np.ascontiguousarray(ex_np, dtype=np.uint8),
        np.ascontiguousarray(so_np, dtype=np.uint8),
        np.ascontiguousarray(ds_np, dtype=np.uint8),
    )
    env.apply_m2_actions(
        c,
        np.ascontiguousarray(m2_np[:, 0], dtype=np.uint8),
        np.ascontiguousarray(m2_np[:, 1], dtype=np.uint8),
        np.ascontiguousarray(m2_np[:, 2], dtype=np.uint8),
        np.ascontiguousarray(m2_np[:, 3], dtype=np.uint8),
    )
    env.apply_m3_actions(
        c,
        np.ascontiguousarray(m3_np[:, 0], dtype=np.uint8),
        np.ascontiguousarray(m3_np[:, 1], dtype=np.uint8),
    )
    env.apply_lend_lease_actions(c, np.ascontiguousarray(ll_np, dtype=np.uint8))


def _apply_l3_all(
    env: me_sim_py.MeVecEnv,
    w_np: np.ndarray,
    fa_np: np.ndarray,
    ta_np: np.ndarray,
    da_np: np.ndarray,
    ex_np: np.ndarray,
    so_np: np.ndarray,
    ds_np: np.ndarray,
    m2_np: np.ndarray,
    m3_np: np.ndarray,
    ll_np: np.ndarray,
    skip_mask: int = 0,
    only_peace: bool = False,
) -> None:
    """Single-call batched Rayon FFI for ALL 8 nations' L3 actions (1 call instead of 40!)."""
    env.apply_l3_all_nations(
        np.ascontiguousarray(w_np, dtype=np.float32),
        np.ascontiguousarray(fa_np, dtype=np.uint8),
        np.ascontiguousarray(ta_np, dtype=np.uint8),
        np.ascontiguousarray(da_np, dtype=np.uint8),
        np.ascontiguousarray(ex_np, dtype=np.uint8),
        np.ascontiguousarray(so_np, dtype=np.uint8),
        np.ascontiguousarray(ds_np, dtype=np.uint8),
        np.ascontiguousarray(m2_np, dtype=np.uint8),
        np.ascontiguousarray(m3_np, dtype=np.uint8),
        np.ascontiguousarray(ll_np, dtype=np.uint8),
        int(skip_mask) & 0xFF,
        bool(only_peace),
    )


def _apply_l2_all(
    env: me_sim_py.MeVecEnv,
    dp_np: np.ndarray,
    ap_np: np.ndarray,
    cp_np: np.ndarray,
    skip_mask: int = 0,
) -> None:
    """Single-call batched Rayon FFI for ALL 8 nations' L2 directives (1 call instead of 8!)."""
    b, nn_cnt = dp_np.shape[0], dp_np.shape[1]
    env.apply_l2_all_nations(
        np.ascontiguousarray(dp_np.reshape(b, nn_cnt, 3456), dtype=np.float32),
        np.ascontiguousarray(ap_np, dtype=np.float32),
        np.ascontiguousarray(cp_np, dtype=np.uint8),
        int(skip_mask) & 0xFF,
    )


class AsyncDoubleVecEnv:
    """
    Zero-lock Double-Buffered `2 x (B/2)` MeVecEnv wrapper for 100% CPU/GPU overlap during wartime rollouts!
    During rollout, slot 0 (`0..B/2`) steps on all CPU cores in a background thread while the GPU runs
    CUDAGraph obs + L2 + L1 inference for slot 1 (`B/2..B`) — hiding 100% of Rust simulation behind GPU!
    Exposes the exact same API as `MeVecEnv` for peace buildup, Pool B fast-forward, telemetry, and resets.
    """

    def __init__(self, scenario: str, num_envs: int, step_hours: int, seed: int, domain_randomize: bool) -> None:
        assert num_envs >= 2 and num_envs % 2 == 0, "AsyncDoubleVecEnv requires even num_envs >= 2"
        self.num_envs = num_envs
        self.bh = num_envs // 2
        self.halves = [
            me_sim_py.MeVecEnv(scenario, num_envs=self.bh, step_hours=step_hours, seed=seed, domain_randomize=domain_randomize),
            me_sim_py.MeVecEnv(scenario, num_envs=self.bh, step_hours=step_hours, seed=seed + 10007, domain_randomize=domain_randomize),
        ]
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        h0 = self.halves[0]
        self.is_8nation = h0.is_8nation
        self.num_nations = h0.num_nations
        self.num_provs = h0.num_provs
        self.num_units = h0.num_units
        self.num_regions = h0.num_regions
        self.prov_feat_dim = h0.prov_feat_dim
        self.unit_feat_dim = h0.unit_feat_dim
        self.macro_feat_dim_v5 = h0.macro_feat_dim_v5
        self.max_days = h0.max_days
        self.max_degree = h0.max_degree
        self.num_focuses = h0.num_focuses
        self.num_techs = h0.num_techs
        self.num_decisions = h0.num_decisions

    def close(self) -> None:
        self.pool.shutdown(wait=False)

    def get_graph_tensors(self):
        return self.halves[0].get_graph_tensors()

    def set_rl_controlled_mask(self, mask: int) -> None:
        for h in self.halves:
            h.set_rl_controlled_mask(mask)

    def reset_all(self, *args) -> None:
        for h in self.halves:
            h.reset_all(*args)

    def reset_range(self, start: int, end: int, *args) -> None:
        bh = self.bh
        if start < bh and end > 0:
            self.halves[0].reset_range(max(0, start), min(bh, end), *args)
        if end > bh and start < self.num_envs:
            self.halves[1].reset_range(max(0, start - bh), min(bh, end - bh), *args)

    def step_peace_days(self, days: int, env_indices: list[int] | None = None) -> None:
        if env_indices is None:
            for h in self.halves:
                h.step_peace_days(days)
        else:
            bh = self.bh
            i0 = [i for i in env_indices if i < bh]
            i1 = [i - bh for i in env_indices if i >= bh]
            if i0:
                self.halves[0].step_peace_days(days, i0)
            if i1:
                self.halves[1].step_peace_days(days, i1)

    def set_micro_budget_all(self, mb_bn: np.ndarray) -> None:
        bh = self.bh
        self.halves[0].set_micro_budget_all(np.ascontiguousarray(mb_bn[:bh], dtype=np.float32))
        self.halves[1].set_micro_budget_all(np.ascontiguousarray(mb_bn[bh:], dtype=np.float32))

    def get_war_clock(self) -> dict:
        d0, d1 = self.halves[0].get_war_clock(), self.halves[1].get_war_clock()
        return {k: np.concatenate([d0[k], d1[k]], axis=0) for k in d0}

    def get_v5_telemetry(self) -> dict:
        d0, d1 = self.halves[0].get_v5_telemetry(), self.halves[1].get_v5_telemetry()
        return {k: np.concatenate([d0[k], d1[k]], axis=0) for k in d0}

    def get_compact_state_v5(self) -> dict:
        d0, d1 = self.halves[0].get_compact_state_v5(), self.halves[1].get_compact_state_v5()
        return {k: np.concatenate([d0[k], d1[k]], axis=0) for k in d0}

    def get_bot_actions(self, country: int) -> np.ndarray:
        return np.concatenate([self.halves[0].get_bot_actions(country), self.halves[1].get_bot_actions(country)], axis=0)

    def get_macro_obs_all(self) -> np.ndarray:
        nn, bh, fm = self.num_nations, self.bh, self.macro_feat_dim_v5
        m0 = self.halves[0].get_macro_obs_all().reshape(nn, bh, fm)
        m1 = self.halves[1].get_macro_obs_all().reshape(nn, bh, fm)
        return np.concatenate([m0, m1], axis=1).reshape(nn * self.num_envs, fm)

    def get_macro_masks_all(self) -> dict:
        nn, bh = self.num_nations, self.bh
        d0, d1 = self.halves[0].get_macro_masks_all(), self.halves[1].get_macro_masks_all()
        out = {}
        for k in d0:
            if d0[k].shape[0] == nn * bh:
                a0 = d0[k].reshape(nn, bh, *d0[k].shape[1:])
                a1 = d1[k].reshape(nn, bh, *d1[k].shape[1:])
                out[k] = np.concatenate([a0, a1], axis=1).reshape(nn * self.num_envs, *d0[k].shape[1:])
            else:
                out[k] = np.concatenate([d0[k], d1[k]], axis=0)
        return out

    def apply_l3_all_nations(self, w, fa, ta, da, exa, soa, dsa, m2a, m3a, lla, skip_mask: int, only_peace: bool = False) -> None:
        nn, b, bh = self.num_nations, self.num_envs, self.bh
        arrs = (w, fa, ta, da, exa, soa, dsa, m2a, m3a, lla)
        for s_idx, h in enumerate(self.halves):
            sl = slice(0, bh) if s_idx == 0 else slice(bh, b)
            s_arrs = [
                np.ascontiguousarray(a.reshape(nn, b, *a.shape[1:])[:, sl].reshape(nn * bh, *a.shape[1:]))
                for a in arrs
            ]
            h.apply_l3_all_nations(*s_arrs, int(skip_mask), bool(only_peace))

    def apply_l2_all_nations(self, dm, ap, cp, skip_mask: int) -> None:
        bh = self.bh
        self.halves[0].apply_l2_all_nations(np.ascontiguousarray(dm[:bh]), np.ascontiguousarray(ap[:bh]), np.ascontiguousarray(cp[:bh]), int(skip_mask))
        self.halves[1].apply_l2_all_nations(np.ascontiguousarray(dm[bh:]), np.ascontiguousarray(ap[bh:]), np.ascontiguousarray(cp[bh:]), int(skip_mask))

    def apply_macro_archetype(self, c: int, arch_b: np.ndarray, only_peace: bool = False) -> None:
        bh = self.bh
        self.halves[0].apply_macro_archetype(c, np.ascontiguousarray(arch_b[:bh]), bool(only_peace))
        self.halves[1].apply_macro_archetype(c, np.ascontiguousarray(arch_b[bh:]), bool(only_peace))

    def fast_forward_war_days(self, env_indices: list[int], days: int = 660, target_hour: int = 47232, use_battleplan: bool = True) -> dict:
        bh = self.bh
        i0 = [i for i in env_indices if i < bh]
        i1 = [i - bh for i in env_indices if i >= bh]
        d0 = self.halves[0].fast_forward_war_days(i0, days=days, target_hour=target_hour, use_battleplan=use_battleplan)
        d1 = self.halves[1].fast_forward_war_days(i1, days=days, target_hour=target_hour, use_battleplan=use_battleplan)
        return {k: np.concatenate([d0[k], d1[k]], axis=0) for k in d0}

    def step_multi_nation(self, af, sf, uf, bm, ba, auto_reset: bool) -> dict:
        bh = self.bh
        r0 = self.halves[0].step_multi_nation(np.ascontiguousarray(af[:bh]), np.ascontiguousarray(sf[:bh]), np.ascontiguousarray(uf[:bh]), np.ascontiguousarray(bm[:bh]), np.ascontiguousarray(ba[:bh]), auto_reset)
        r1 = self.halves[1].step_multi_nation(np.ascontiguousarray(af[bh:]), np.ascontiguousarray(sf[bh:]), np.ascontiguousarray(uf[bh:]), np.ascontiguousarray(bm[bh:]), np.ascontiguousarray(ba[bh:]), auto_reset)
        return {k: np.concatenate([r0[k], r1[k]], axis=0) for k in r0}


def _apply_l2_nation(
    env: me_sim_py.MeVecEnv,
    c: int,
    dp_np: np.ndarray,
    ap_np: np.ndarray,
    cp_np: np.ndarray,
) -> None:
    b = dp_np.shape[0]
    env.apply_theater_directives_v4(
        c,
        np.ascontiguousarray(dp_np[:, 0].reshape(b, 864), dtype=np.float32),
        np.ascontiguousarray(dp_np[:, 1].reshape(b, 864), dtype=np.float32),
        np.ascontiguousarray(dp_np[:, 2].reshape(b, 864), dtype=np.float32),
        np.ascontiguousarray(dp_np[:, 3].reshape(b, 864), dtype=np.float32),
        np.ascontiguousarray(ap_np, dtype=np.float32),
        np.ascontiguousarray(cp_np, dtype=np.uint8),
    )


def _teacher_discrete_targets_v5(
    m_np: np.ndarray,
    nid_np: np.ndarray,
    fm_np: np.ndarray,
    tm_np: np.ndarray,
    dm_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Historically grounded + Intel-Counter-Build Focus / Tech / Decision targets for ALL 8 nations."""
    n = m_np.shape[0]
    f_tgt = np.zeros(n, dtype=np.int64)
    t_tgt = np.zeros(n, dtype=np.int64)
    d_tgt = np.zeros(n, dtype=np.int64)
    base_tech_prio = [17, 18, 0, 10, 21, 1, 11, 19, 22, 2, 12, 13, 15, 20, 23, 3]

    for i in range(n):
        c = int(nid_np[i]) % NUM_NATIONS_V5
        yr = 1936.0 + float(m_np[i, 86]) * 8.0
        enemy_arm = float(m_np[i, 71])
        enemy_air = float(m_np[i, 72])
        is_war = float(m_np[i, 84]) > 0.5

        f_prio = FOCUS_PRIO_V5.get(c, FOCUS_PRIO_V5[0])
        picked_f = 0
        for fid in f_prio:
            if fm_np[i, fid] == 1:
                picked_f = fid
                break
        else:
            nz = np.flatnonzero(fm_np[i])
            if nz.size > 0:
                picked_f = int(nz[0])
        f_tgt[i] = picked_f

        ind_branch = [4, 5, 6] if c in (0, 6) else [7, 8, 9]
        extra = [31, 32, 33, 34, 25, 29, 35, 38, 39, 36, 26, 30, 16, 14, 27, 37] if (enemy_arm > 0.25 or enemy_air > 0.35) else [25, 29, 35, 38, 39, 31, 33, 36, 32, 34, 16, 14, 27, 26, 30, 37]
        t_prio = base_tech_prio + ind_branch + extra
        picked_t = 0
        for tid in t_prio:
            if tm_np[i, tid] == 1 and TECH_YEARS[tid] <= yr + 1.5:
                picked_t = tid
                break
        else:
            nz = np.flatnonzero(tm_np[i])
            if nz.size > 0:
                picked_t = int(nz[0])
        t_tgt[i] = picked_t

        # Guard trade law decisions (5=Free, 6=Export, 7=Limited, 8=Closed) against war/peace flip-flopping!
        cur_tl = int(round(float(m_np[i, 54]) * 3.0))
        d_prio = [17, 18, 3, 2, 1, 14, 13, 10, 9, 16, 7, 15, 4, 11] if is_war else [17, 18, 13, 15, 2, 3, 6, 14, 16, 9, 10, 1]
        picked_d = 0
        for did in d_prio:
            if dm_np[i, did] == 1:
                if did == 7 and cur_tl >= 2:
                    continue
                if did == 6 and cur_tl <= 1:
                    continue
                picked_d = did
                break
        d_tgt[i] = picked_d

    return f_tgt, t_tgt, d_tgt


@torch.no_grad()
def intel_counter_teacher_weights_v5(all_m: torch.Tensor, all_nid: torch.Tensor) -> torch.Tensor:
    """V5 8-Nation teacher weights with authentic per-nation CIV->MIL pivot years (`GER/ITA/AXM 1938.5, ENG/FRA/ALM 1938.6, USA 1940.6, SOV 1939.5`)."""
    w = intel_counter_teacher_weights(all_m[:, :128]).clone()
    dev = all_m.device
    cut_tbl = torch.tensor([0.31, 0.31, 0.31, 0.33, 0.33, 0.33, 0.575, 0.44], dtype=torch.float32, device=dev)
    civ_cutoff = cut_tbl[all_nid.long().clamp(0, 7)]
    war = all_m[:, 84]
    yr_norm = all_m[:, 86]
    own_mil = all_m[:, 1]
    opp_mil = all_m[:, 66]
    slot_util = all_m[:, 8]
    is_civ_boom = (war < 0.5) & (yr_norm < civ_cutoff)
    is_late_peace = (war < 0.5) & (yr_norm >= civ_cutoff)
    enemy_early_mil = (opp_mil > own_mil * 1.35) & (war < 0.5) & (yr_norm > 0.20) & (all_nid != 6)
    is_early_war = (war >= 0.5) & (yr_norm < 0.62) & (slot_util < 0.85)

    civ_w = torch.where(
        is_civ_boom & (~enemy_early_mil),
        0.80,
        torch.where(is_late_peace, 0.22, torch.where(is_early_war, 0.18, 0.10)),
    )
    mil_w = torch.where(
        is_civ_boom & (~enemy_early_mil),
        0.05,
        torch.where(is_late_peace, 0.50, torch.where(is_early_war, 0.52, 0.58)),
    )
    build = w[:, 0:6].clone()
    build[:, 0] = civ_w
    build[:, 1] = mil_w
    w[:, 0:6] = build / build.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return w


def compute_gae_3d(
    rew: torch.Tensor,
    val: torch.Tensor,
    done: torch.Tensor,
    last_val: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GAE for `[T, B, N]` per-nation tensors."""
    t_len = rew.shape[0]
    adv = torch.zeros_like(rew)
    last_gae = torch.zeros_like(last_val)
    for t in range(t_len - 1, -1, -1):
        nxt_v = last_val if t == t_len - 1 else val[t + 1]
        non_term = 1.0 - done[t]
        delta = rew[t] + gamma * nxt_v * non_term - val[t]
        last_gae = delta + gamma * lam * non_term * last_gae
        adv[t] = last_gae
    return adv, adv + val


def warmstart_l3_v5(
    env: me_sim_py.MeVecEnv,
    layer3: TemporalMacroTransformerV5,
    device: torch.device,
    steps: int = 160,
) -> dict[str, torch.Tensor]:
    """8-Nation Full-System BC Warm-Start for `TemporalMacroTransformerV5` + returns frozen prior state_dict."""
    if steps <= 0:
        return copy.deepcopy(layer3.state_dict())
    t0 = time.perf_counter()
    env.reset_all(0, 0)
    b = env.num_envs
    nn_cnt = env.num_nations
    obs_list, fm_list, tm_list, dm_list, nid_list = [], [], [], [], []
    archs = [np.random.randint(0, 5, size=b, dtype=np.uint8) for _ in range(nn_cnt)]
    base_nid = np.repeat(np.arange(nn_cnt, dtype=np.int64), b)

    n_collect = 32
    for _ in range(n_collect):
        obs_list.append(env.get_macro_obs_all())
        ms = env.get_macro_masks_all()
        fm_list.append(ms["focus_mask"]); tm_list.append(ms["tech_mask"]); dm_list.append(ms["decision_mask"])
        nid_list.append(base_nid)
        for c in range(nn_cnt):
            env.apply_macro_archetype(c, archs[c])
        wc = env.get_war_clock()
        if np.any(wc["war_active"] == 0):
            env.step_peace_days(28)
        else:
            zeros_u = np.zeros((b, env.num_units), dtype=np.uint8)
            zeros_f = np.zeros((b, env.num_units), dtype=np.float32)
            bm = np.full(b, 0xFF, dtype=np.uint8)
            ba = np.stack(archs, axis=1)
            env.step_multi_nation(zeros_u, zeros_u, zeros_f, bm, ba, True)

    env.reset_all(0, 0)
    obs_list.append(env.get_macro_obs_all())
    ms0 = env.get_macro_masks_all()
    fm_list.append(ms0["focus_mask"]); tm_list.append(ms0["tech_mask"]); dm_list.append(ms0["decision_mask"])
    nid_list.append(base_nid)

    m_np = np.concatenate(obs_list, axis=0)
    fm_np = np.concatenate(fm_list, axis=0)
    tm_np = np.concatenate(tm_list, axis=0)
    dm_np = np.concatenate(dm_list, axis=0)
    nid_np = np.concatenate(nid_list, axis=0)
    f_tgt_np, t_tgt_np, d_tgt_np = _teacher_discrete_targets_v5(m_np, nid_np, fm_np, tm_np, dm_np)

    m_t = torch.from_numpy(m_np).to(device)
    nid_t = torch.from_numpy(nid_np).to(device)
    fm_t = torch.from_numpy(fm_np).to(device); tm_t = torch.from_numpy(tm_np).to(device); dm_t = torch.from_numpy(dm_np).to(device)
    f_tgt = torch.from_numpy(f_tgt_np).to(device); t_tgt = torch.from_numpy(t_tgt_np).to(device); d_tgt = torch.from_numpy(d_tgt_np).to(device)
    disc_pool = torch.nonzero((fm_t.sum(-1) > 0) | (tm_t.sum(-1) > 0) | (dm_t.sum(-1) >= 2), as_tuple=False).squeeze(-1)

    opt = torch.optim.AdamW(layer3.actor_parameters(), lr=1.1e-3, weight_decay=0.0, fused=(device.type == "cuda"))
    layer3.train()
    n_real = m_t.shape[0]
    last_mse = last_ce = 0.0
    map_l = torch.tensor([0, 2, 3, 4, 5, 7, 8, 9], device=device)

    for _ in range(steps):
        idx = torch.randint(0, n_real, (min(384, n_real),), device=device)
        mb_m, mb_nid = m_t[idx].clone(), nid_t[idx]
        mb_fm, mb_tm, mb_dm = fm_t[idx], tm_t[idx], dm_t[idx]
        mb_ft, mb_tt, mb_dt = f_tgt[idx], t_tgt[idx], d_tgt[idx]
        if disc_pool.numel() > 0:
            d_idx = disc_pool[torch.randint(0, disc_pool.numel(), (min(128, n_real // 2),), device=device)]
            mb_m = torch.cat([mb_m, m_t[d_idx]], dim=0)
            mb_nid = torch.cat([mb_nid, nid_t[d_idx]], dim=0)
            mb_fm = torch.cat([mb_fm, fm_t[d_idx]], dim=0)
            mb_tm = torch.cat([mb_tm, tm_t[d_idx]], dim=0)
            mb_dm = torch.cat([mb_dm, dm_t[d_idx]], dim=0)
            mb_ft = torch.cat([mb_ft, f_tgt[d_idx]], dim=0)
            mb_tt = torch.cat([mb_tt, t_tgt[d_idx]], dim=0)
            mb_dt = torch.cat([mb_dt, d_tgt[d_idx]], dim=0)

        n_s = 192
        s_idx = torch.randint(0, n_real, (n_s,), device=device)
        syn_m = m_t[s_idx].clone()
        syn_nid = nid_t[s_idx]
        syn_m[:, 84] = (torch.rand(n_s, device=device) > 0.50).float()
        syn_m[:, 86] = torch.where(syn_m[:, 84] > 0.5, 0.45 + 0.45 * torch.rand(n_s, device=device), 0.45 * torch.rand(n_s, device=device))

        all_m = torch.cat([mb_m, syn_m], dim=0)
        all_nid = torch.cat([mb_nid, syn_nid], dim=0)
        w_tgt = intel_counter_teacher_weights_v5(all_m, all_nid)
        hist_in = all_m.unsqueeze(1).expand(-1, 4, -1)
        mu, _, fl, tl, dl, el, *_ = layer3.forward_all(hist_in, all_nid)

        loss_w = F.mse_loss(layer3.raw_to_weights(mu), w_tgt)
        dom_p = w_tgt[:, 6:14].argmax(dim=-1)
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

    print(f"[L3 v5 8-Nation Temporal BC] Done in {time.perf_counter()-t0:.2f}s (w_mse={last_mse:.5f}, disc_ce={last_ce:.3f})", flush=True)
    return copy.deepcopy(layer3.state_dict())


def warmstart_l2_v5(
    env: me_sim_py.MeVecEnv,
    obs_b: GpuObsBuilder,
    layer2: TheaterTransformerV5,
    device: torch.device,
    use_bf16: bool,
    steps: int = 60,
) -> None:
    """Fast 8-Nation `24x36` Schwerpunkt warm-start for `TheaterTransformerV5`."""
    if steps <= 0:
        return
    t0 = time.perf_counter()
    env.reset_all(0, 0)
    b = env.num_envs
    nn_cnt = env.num_nations
    arch0 = np.zeros(b, dtype=np.uint8)
    for _ in range(110):
        if np.all(env.get_war_clock()["war_active"] == 1):
            break
        for c in range(nn_cnt):
            env.apply_macro_archetype(c, arch0)
        env.step_peace_days(28)

    ag_list, mob_list, tgt_list = [], [], []
    nat_to_fac = torch.tensor(NATION_FACTION_8[:nn_cnt], dtype=torch.long, device=device)
    zeros_u = np.zeros((b, env.num_units), dtype=np.uint8)
    zeros_f = np.zeros((b, env.num_units), dtype=np.float32)
    bm_all = np.full(b, 0xFF, dtype=np.uint8)
    ba_zero = np.zeros((b, nn_cnt), dtype=np.uint8)

    for _ in range(4):
        ob = obs_b.build_v5_8nation(env.get_compact_state_v5())
        mob_bn = torch.from_numpy(env.get_macro_obs_all()).to(device).view(nn_cnt, b, -1).transpose(0, 1)  # [B, 8, 160]
        ag_3b = ob["actor_grid"]  # [3*B, H, W, 19]
        ds_3b = F.interpolate(ag_3b.float().permute(0, 3, 1, 2), size=(24, 36), mode="area")
        owned, is_enemy, vp, hub, on_front = ds_3b[:, 0], ds_3b[:, 1], ds_3b[:, 3], ds_3b[:, 4], ds_3b[:, 15]
        off_inf = (0.25 + 0.50 * is_enemy + 0.35 * (is_enemy * (vp + hub)) + 0.25 * on_front).clamp(0.12, 0.92)
        def_hold = (0.20 + 0.55 * owned * on_front + 0.25 * owned * vp).clamp(0.10, 0.88)
        off_arm = (0.20 + 0.55 * is_enemy * (0.5 + vp + hub) + 0.20 * on_front).clamp(0.10, 0.95)
        off_spec = (0.22 + 0.45 * is_enemy + 0.30 * on_front).clamp(0.12, 0.90)
        tgt_3b = torch.stack([off_inf, def_hold, off_arm, off_spec], dim=1).view(3, b, 4, 24, 36).permute(1, 0, 2, 3, 4)
        tgt_bn = tgt_3b[:, nat_to_fac]  # [B, 8, 4, 24, 36]
        ag_list.append(ag_3b.view(3, b, obs_b.grid_h, obs_b.grid_w, -1).transpose(0, 1))
        mob_list.append(mob_bn)
        tgt_list.append(tgt_bn)
        env.step_multi_nation(zeros_u, zeros_u, zeros_f, bm_all, ba_zero, True)

    ag_all = torch.cat(ag_list, dim=0)    # [N_env, 3, H, W, 19]
    mob_all = torch.cat(mob_list, dim=0)  # [N_env, 8, 160]
    tgt_all = torch.cat(tgt_list, dim=0)  # [N_env, 8, 4, 24, 36]
    n_env = ag_all.shape[0]
    opt = torch.optim.AdamW(layer2.actor_parameters(), lr=6e-4, weight_decay=0.0, fused=(device.type == "cuda"))
    layer2.train()
    last_loss = 0.0
    for _ in range(steps):
        idx = torch.randint(0, n_env, (min(12, n_env),), device=device)
        mb = idx.shape[0]
        ag_in = ag_all[idx].transpose(0, 1).reshape(3 * mb, obs_b.grid_h, obs_b.grid_w, -1)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            fm_f, pl_f = layer2._encode_factions(ag_in)
            dir_mu, _, _, _ = layer2._decode_nations(fm_f, pl_f, mob_all[idx], mb)
        loss = F.mse_loss(torch.sigmoid(dir_mu.float()), tgt_all[idx])
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(layer2.actor_parameters(), 1.0); opt.step()
        last_loss = float(loss.item())
    print(f"[L2 v5 8-Nation Theater Warm-Start] Done in {time.perf_counter()-t0:.2f}s (mse={last_loss:.5f})", flush=True)


def run_l1_v5_bc(
    env: me_sim_py.MeVecEnv,
    obs_b: GpuObsBuilder,
    layer1: MegaV5TacticalGNNNet,
    ret_norm: RunningReturnNorm,
    device: torch.device,
    use_bf16: bool,
    bc_rounds: int,
    bc_steps: int,
    micro_batch_env: int,
    gamma: float = 0.995,
    should_stop: Callable[[], str] | None = None,
) -> float:
    """8-Nation GPU Behavioral Cloning warm-start for `MegaV5TacticalGNNNet` (3-Faction U-Net + 1xB Global Critic)."""
    if bc_rounds <= 0:
        return 0.0
    t0 = time.perf_counter()
    b = env.num_envs
    nn_cnt = env.num_nations
    opt = torch.optim.AdamW(layer1.parameters(), lr=6e-4, eps=1e-5, fused=(device.type == "cuda"))
    last_acc = 0.0
    zeros_u = np.zeros((b, env.num_units), dtype=np.uint8)
    zeros_f = np.zeros((b, env.num_units), dtype=np.float32)
    bm_zero = np.zeros(b, dtype=np.uint8)
    ba_zero = np.zeros((b, nn_cnt), dtype=np.uint8)

    for rnd in range(1, bc_rounds + 1):
        if should_stop is not None and should_stop():
            return last_acc
        env.reset_all(0, 0)
        arch = np.zeros(b, dtype=np.uint8)
        for _ in range(110):
            if np.all(env.get_war_clock()["war_active"] == 1):
                break
            for c in range(nn_cnt):
                env.apply_macro_archetype(c, arch)
            env.step_peace_days(28)
        # Fast-forward half the envs to Barbarossa on even rounds so SOV/USA/ITA/ENG ALL get BC!
        if rnd % 2 == 0 and b >= 2:
            env.fast_forward_war_days(list(range(b // 2, b)), days=660, target_hour=47232, use_battleplan=True)

        ags, cgs, urs, nrs, nh2s, ucs, ncs, uchs, nchs, ufs, ups, uts, uas, unats, ams, sis, c3s, t_acts, rews, dns, wars = (
            [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], []
        )
        for _ in range(bc_steps):
            ob = obs_b.build_v5_8nation(env.get_compact_state_v5())
            mob_bn = torch.from_numpy(env.get_macro_obs_all()).to(device).view(nn_cnt, b, -1).transpose(0, 1)
            # Merge all 8 nations' heuristic bot actions into single `[B, U_total]` dense array!
            merged_np = np.zeros((b, env.num_units), dtype=np.uint8)
            for c in range(nn_cnt):
                merged_np = np.maximum(merged_np, env.get_bot_actions(c))
            ta_3b = obs_b.pack_actions_v5(torch.from_numpy(merged_np).to(device))
            res = env.step_multi_nation(merged_np, zeros_u, zeros_f, bm_zero, ba_zero, True)

            def _to_b3(t: torch.Tensor) -> torch.Tensor:
                return t.view(3, b, *t.shape[1:]).transpose(0, 1)

            ags.append(_to_b3(ob["actor_grid"]))
            cgs.append(ob["global_critic_grid"])
            urs.append(_to_b3(ob["u_raw"])); nrs.append(_to_b3(ob["nb_raw"])); nh2s.append(_to_b3(ob["nb_hop2"]))
            ucs.append(_to_b3(ob["u_cell"])); ncs.append(_to_b3(ob["nb_cell"]))
            uchs.append(_to_b3(ob["u_cell_hi"])); nchs.append(_to_b3(ob["nb_cell_hi"]))
            ufs.append(_to_b3(ob["unit_feats"])); ups.append(_to_b3(ob["unit_provs"]))
            uts.append(_to_b3(ob["unit_target_slot"])); uas.append(_to_b3(ob["unit_alive"]))
            unats.append(_to_b3(ob["unit_nation"])); ams.append(_to_b3(ob["action_mask"]))
            sis.append(_to_b3(ob["side_id"]))
            c3s.append(extract_ctx3_bn(mob_bn))
            wars.append(((ob["nation_flags"] & 4) != 0).float())
            t_acts.append(_to_b3(ta_3b))
            rews.append(torch.from_numpy(res["nation_rewards"][:, :nn_cnt]).to(device))
            dns.append(torch.from_numpy(res["done"].astype(np.float32)).to(device).unsqueeze(-1).expand(b, nn_cnt))

        rew_t = torch.stack(rews, dim=0)  # [T, B, 8]
        dn_t = torch.stack(dns, dim=0)    # [T, B, 8]
        ret = torch.zeros_like(rew_t)
        acc_r = torch.zeros_like(rew_t[0])
        for k in range(bc_steps - 1, -1, -1):
            acc_r = rew_t[k] + gamma * (1.0 - dn_t[k]) * acc_r
            ret[k] = acc_r
        _popart_update(ret_norm, ret.flatten(), layer1.critic_net.head[-1])
        ret_n = ret_norm.normalize(ret).reshape(bc_steps * b, nn_cnt)

        n_env = bc_steps * b
        f_ag = torch.cat(ags, 0); f_cg = torch.cat(cgs, 0)
        f_ur = torch.cat(urs, 0); f_nr = torch.cat(nrs, 0); f_nh2 = torch.cat(nh2s, 0)
        f_uc = torch.cat(ucs, 0); f_nc = torch.cat(ncs, 0)
        f_uch = torch.cat(uchs, 0); f_nch = torch.cat(nchs, 0)
        f_uf = torch.cat(ufs, 0); f_up = torch.cat(ups, 0); f_ut = torch.cat(uts, 0)
        f_ua = torch.cat(uas, 0); f_un = torch.cat(unats, 0); f_am = torch.cat(ams, 0)
        f_si = torch.cat(sis, 0); f_c3 = torch.cat(c3s, 0); f_ta = torch.cat(t_acts, 0)
        f_war = torch.cat(wars, 0)
        del ags, cgs, urs, nrs, nh2s, ucs, ncs, uchs, nchs, ufs, ups, uts, uas, unats, ams, sis, c3s, t_acts, wars, rews, dns

        layer1.train()
        perm = torch.randperm(n_env, device=device)
        ub = max(2, min(micro_batch_env, n_env))
        ce_sum = acc_sum = cnt = 0.0
        for s in range(0, n_env, ub):
            mb = perm[s : s + ub]
            m_b = mb.shape[0]
            def _f3(x: torch.Tensor) -> torch.Tensor:
                return x[mb].transpose(0, 1).reshape(3 * m_b, *x.shape[2:])
            d_half = torch.full((m_b, nn_cnt, 4, 24, 36), 0.5, dtype=torch.bfloat16, device=device)
            am_f = _f3(f_am)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = layer1.actor_logits_and_sr(
                    _f3(f_ag), _f3(f_ur), _f3(f_nr), _f3(f_uc), _f3(f_nc),
                    _f3(f_uf), _f3(f_up), _f3(f_ut), _f3(f_un), am_f, _f3(f_si),
                    d_half, f_c3[mb], nb_hop2=_f3(f_nh2), u_cell_hi=_f3(f_uch), nb_cell_hi=_f3(f_nch),
                )
                vp = layer1.critic_value_all_nations(f_cg[mb], f_c3[mb], f_war[mb])
            ta_f = _f3(f_ta).long().clamp(0, logits.shape[-1] - 1)
            # Only supervise alive units whose bot target action is legal under `action_mask` (prevents -1e9 CE spikes!)
            valid_bc = (_f3(f_ua) > 0) & (am_f.gather(-1, ta_f.unsqueeze(-1)).squeeze(-1) > 0)
            if valid_bc.any():
                ce = F.cross_entropy(logits[valid_bc].float(), ta_f[valid_bc])
                acc = (logits[valid_bc].argmax(-1) == ta_f[valid_bc]).float().mean().item() * 100.0
            else:
                ce = torch.zeros((), device=device); acc = 0.0
            vf = 0.5 * F.mse_loss(vp.float(), ret_n[mb])
            opt.zero_grad(set_to_none=True); (ce + 0.5 * vf).backward()
            nn.utils.clip_grad_norm_(layer1.parameters(), 1.0); opt.step()
            ce_sum += float(ce.item()); acc_sum += acc; cnt += 1.0
        del f_ag, f_cg, f_ur, f_nr, f_nh2, f_uc, f_nc, f_uch, f_nch, f_uf, f_up, f_ut, f_ua, f_un, f_am, f_si, f_c3, f_ta, f_war
        if device.type == "cuda":
            torch.cuda.empty_cache()
        last_acc = acc_sum / max(cnt, 1.0)
        if rnd == 1 or rnd % 2 == 0 or rnd == bc_rounds:
            print(f"[L1 v5 8-Nation BC {rnd:02d}/{bc_rounds:02d}] ce={ce_sum/max(cnt,1):.3f} | bot_acc={last_acc:.1f}% | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return last_acc


@torch.no_grad()
def prepare_pool_b_barbarossa(
    env: me_sim_py.MeVecEnv,
    pool_b_start: int,
    pool_b_end: int,
    l3_mod: TemporalMacroTransformerV5,
    hist_ring: MacroHistoryRing,
    cd_ring: OpCooldownTrackerV5,
    device: torch.device,
    peace_tick_days: int = 14,
    target_hour: int = 47232,
) -> tuple[int, int]:
    """
    Self-Played Pool B (`1936 -> 1939.9` via live L3 -> Rust `fast_forward_war_days -> 1941.65` Barbarossa)!
    Prerequisite: all non-Pool-B envs are ALREADY at war (or `reset_range` is called on Pool A/C AFTER this),
    so `step_peace_days` exclusively advances Pool B through genuine 1936->1939.9 NN buildup with zero
    synthetic state injection and zero GAE teleportation!
    """
    if pool_b_end <= pool_b_start:
        return 0, 0
    b = env.num_envs
    nn_cnt = env.num_nations
    nid_all = torch.arange(nn_cnt, device=device).repeat_interleave(b)
    env.reset_range(pool_b_start, pool_b_end, 0, 0)
    # Reset ring history for Pool B across all 8 nations
    rm = torch.zeros((nn_cnt, b), dtype=torch.bool, device=device)
    rm[:, pool_b_start:pool_b_end] = True
    rm_flat = rm.reshape(-1)
    hist_ring.initialized[rm_flat] = False
    cd_ring.reset_mask(rm_flat)

    l3_mod.eval()
    for _ in range(110):
        wc = env.get_war_clock()["war_active"]
        if np.all(wc[pool_b_start:pool_b_end] == 1):
            break
        m_all = torch.from_numpy(env.get_macro_obs_all()).to(device)
        not_pb = np.ones(b, dtype=bool)
        not_pb[pool_b_start:pool_b_end] = False
        not_pb |= (wc == 1)
        not_pb_all = np.tile(not_pb, nn_cnt)
        h_prev = hist_ring.buf.clone()
        hi_prev = hist_ring.initialized.clone()
        cd_prev = cd_ring.buf.clone()
        h_all = hist_ring.push_and_get(m_all)
        if np.any(not_pb):
            not_pb_t = torch.from_numpy(not_pb_all).to(device)
            hist_ring.buf[not_pb_t] = h_prev[not_pb_t]
            hist_ring.initialized[not_pb_t] = hi_prev[not_pb_t]
        cd_cur = cd_ring.get()
        ms = env.get_macro_masks_all()
        fm_all = torch.from_numpy(ms["focus_mask"]).to(device)
        tm_all = torch.from_numpy(ms["tech_mask"]).to(device)
        dm_all = torch.from_numpy(ms["decision_mask"]).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda" and torch.cuda.is_bf16_supported())):
            _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, lla, _, _ = l3_mod.act_grouped(
                h_all, nid_all, fm_all, tm_all, dm_all, op_cooldowns=cd_cur
            )
        cd_ring.step_after_ops(soa, dsa, m2a, m3a, lla)
        if np.any(not_pb):
            cd_ring.buf[not_pb_t] = cd_prev[not_pb_t]
        w_np = wm.float().cpu().numpy(); fa_np = fa.cpu().numpy(); ta_np = ta.cpu().numpy(); da_np = da.cpu().numpy()
        ex_np = exa.cpu().numpy(); so_np = soa.cpu().numpy(); ds_np = dsa.cpu().numpy()
        m2_np = m2a.cpu().numpy(); m3_np = m3a.cpu().numpy(); ll_np = lla.cpu().numpy()
        # Isolate non-peace envs (Pool A / Pool C already at war) via Rust `only_peace=True` & `env_indices`!
        da_np[not_pb_all] = 0; so_np[not_pb_all] = 0; ds_np[not_pb_all] = 0
        m2_np[not_pb_all] = 0; m3_np[not_pb_all] = 0; ll_np[not_pb_all] = 0
        _apply_l3_all(env, w_np, fa_np, ta_np, da_np, ex_np, so_np, ds_np, m2_np, m3_np, ll_np, skip_mask=0, only_peace=True)
        env.step_peace_days(peace_tick_days, env_indices=list(range(pool_b_start, pool_b_end)))

    indices = list(range(pool_b_start, pool_b_end))
    ff = env.fast_forward_war_days(indices, days=660, target_hour=target_hour, use_battleplan=True)
    # If any env terminated early during fast-forward, reset it cleanly so no stale done env enters rollout
    premature = 0
    barb_on = 0
    for idx in indices:
        if ff["done"][idx] == 1:
            env.reset_range(idx, idx + 1, 0, 0)
            premature += 1
        elif ff["barbarossa_active"][idx] == 1:
            barb_on += 1

    # Clear Pool B ring history AFTER fast-forward so post-1941.65 rollout begins cleanly!
    hist_ring.initialized[rm_flat] = False
    cd_ring.reset_mask(rm_flat)
    return barb_on, premature


@torch.no_grad()
def eval_v5_comprehensive(
    eval_env: me_sim_py.MeVecEnv,
    obs_b: GpuObsBuilder,
    layer1: MegaV5TacticalGNNNet,
    layer2: TheaterTransformerV5,
    layer3: TemporalMacroTransformerV5,
    device: torch.device,
    use_bf16: bool,
    micro_budget: float = 1.0,
    eval_war_days: int = 90,
    fast_forward_barbarossa: bool = False,
    bot_faction: int | None = None,
) -> dict:
    """
    Deterministic V5 8-Nation & 3-Faction Evaluation!
      - `bot_faction=None`: All 8 nations run EMA policy (true 3-faction balance & emergence check).
      - `bot_faction=1`: Axis+Comintern run EMA, Allies run strict-FoW Bot (or vice versa) as absolute benchmark!
      - `fast_forward_barbarossa=True`: Self-played 1936->1939.9 + fast-forward -> 1941.65 Barbarossa + USA + Lend-Lease eval!
    """
    b = eval_env.num_envs
    nn_cnt = eval_env.num_nations
    step_h = eval_env.step_hours
    layer1.eval(); layer2.eval(); layer3.eval()
    eval_env.reset_all(0, 0)
    eval_env.set_rl_controlled_mask(0xFF)
    eval_env.set_micro_budget_all(np.full((b, nn_cnt), micro_budget, dtype=np.float32))

    nid_all = torch.arange(nn_cnt, device=device).repeat_interleave(b)
    hist_ring = MacroHistoryRing(nn_cnt * b, layer3.max_hist, layer3.macro_dim, device)
    cd_ring = OpCooldownTrackerV5(nn_cnt * b, device)

    bot_mask_val = 0
    if bot_faction is not None:
        for c in FACTION_NATIONS[bot_faction % 3]:
            bot_mask_val |= 1 << c
    bot_mask_np = np.full(b, bot_mask_val, dtype=np.uint8)
    bot_arch_np = np.tile(np.arange(b, dtype=np.uint8)[:, None] % 5, (1, nn_cnt))

    # 1. Self-played 1936 -> 1939.9 Peace Buildup
    yr_civ = {"36": [], "37": [], "38": [], "39": []}
    for _ in range(110):
        wc = eval_env.get_war_clock()
        if np.all(wc["war_active"] == 1):
            break
        m_all = torch.from_numpy(eval_env.get_macro_obs_all()).to(device)
        h_all = hist_ring.push_and_get(m_all)
        ms = eval_env.get_macro_masks_all()
        _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, lla, _, _ = layer3.act_grouped(
            h_all, nid_all,
            torch.from_numpy(ms["focus_mask"]).to(device),
            torch.from_numpy(ms["tech_mask"]).to(device),
            torch.from_numpy(ms["decision_mask"]).to(device),
            op_cooldowns=cd_ring.get(),
            deterministic=True,
        )
        cd_ring.step_after_ops(soa, dsa, m2a, m3a, lla)
        yr = 1936.0 + float(m_all[:b, 86].mean().item()) * 8.0
        k_yr = "36" if yr < 1937.0 else ("37" if yr < 1938.0 else ("38" if yr < 1939.0 else "39"))
        yr_civ[k_yr].append(float(wm[:b, 0].mean().item()) * 100.0)

        w_np = wm.cpu().numpy(); fa_np = fa.cpu().numpy(); ta_np = ta.cpu().numpy(); da_np = da.cpu().numpy()
        ex_np = exa.cpu().numpy(); so_np = soa.cpu().numpy(); ds_np = dsa.cpu().numpy()
        m2_np = m2a.cpu().numpy(); m3_np = m3a.cpu().numpy(); ll_np = lla.cpu().numpy()
        for c in range(nn_cnt):
            if (bot_mask_val & (1 << c)) != 0:
                eval_env.apply_macro_archetype(c, np.ascontiguousarray(bot_arch_np[:, c]))
            else:
                sl = slice(c * b, (c + 1) * b)
                _apply_l3_nation(
                    eval_env, c, w_np[sl], fa_np[sl], ta_np[sl], da_np[sl],
                    ex_np[sl], so_np[sl], ds_np[sl], m2_np[sl], m3_np[sl], ll_np[sl],
                )
        eval_env.step_peace_days(14)

    if fast_forward_barbarossa:
        eval_env.fast_forward_war_days(list(range(b)), days=660, target_hour=47232, use_battleplan=True)
        hist_ring.initialized.zero_()
        cd_ring.buf.fill_(1.0)

    # 2. Wartime Rollout (`eval_war_days` days)
    n_steps = max(1, (eval_war_days * 24) // max(step_h, 1))
    op_every = max(1, 24 // max(step_h, 1))
    macro_every = max(1, (4 * 24) // max(step_h, 1))
    fac_rew_tot = np.zeros((b, 3), dtype=np.float64)
    nat_rew_tot = np.zeros((b, nn_cnt), dtype=np.float64)
    dir_state = torch.full((b, nn_cnt, 4, 24, 36), 0.5, dtype=torch.float32, device=device)
    win_counts = [0, 0, 0]
    counted_win = [False] * b

    for s in range(n_steps):
        if s % macro_every == 0:
            m_all = torch.from_numpy(eval_env.get_macro_obs_all()).to(device)
            h_all = hist_ring.push_and_get(m_all)
            ms = eval_env.get_macro_masks_all()
            _, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, lla, _, _ = layer3.act_grouped(
                h_all, nid_all,
                torch.from_numpy(ms["focus_mask"]).to(device),
                torch.from_numpy(ms["tech_mask"]).to(device),
                torch.from_numpy(ms["decision_mask"]).to(device),
                op_cooldowns=cd_ring.get(),
                deterministic=True,
            )
            cd_ring.step_after_ops(soa, dsa, m2a, m3a, lla)
            w_np = wm.cpu().numpy(); fa_np = fa.cpu().numpy(); ta_np = ta.cpu().numpy(); da_np = da.cpu().numpy()
            ex_np = exa.cpu().numpy(); so_np = soa.cpu().numpy(); ds_np = dsa.cpu().numpy()
            m2_np = m2a.cpu().numpy(); m3_np = m3a.cpu().numpy(); ll_np = lla.cpu().numpy()
            for c in range(nn_cnt):
                if (bot_mask_val & (1 << c)) == 0:
                    sl = slice(c * b, (c + 1) * b)
                    _apply_l3_nation(
                        eval_env, c, w_np[sl], fa_np[sl], ta_np[sl], da_np[sl],
                        ex_np[sl], so_np[sl], ds_np[sl], m2_np[sl], m3_np[sl], ll_np[sl],
                    )

        ob = obs_b.build_v5_8nation(eval_env.get_compact_state_v5())
        mob_bn = torch.from_numpy(eval_env.get_macro_obs_all()).to(device).view(nn_cnt, b, -1).transpose(0, 1)

        if s % op_every == 0:
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, _, dp, ap, cp_a, _, _ = layer2.act_all_nations(
                    ob["actor_grid"], mob_bn, front_mask_3b=ob["front_mask_24x36"], deterministic=True
                )
            dir_state.copy_(dp.float())
            dp_np = dp.float().cpu().numpy(); ap_np = ap.float().cpu().numpy(); cp_np = cp_a.cpu().numpy()
            for c in range(nn_cnt):
                if (bot_mask_val & (1 << c)) == 0:
                    _apply_l2_nation(eval_env, c, dp_np[:, c], ap_np[:, c], cp_np[:, c])

        ctx3_bn = extract_ctx3_bn(mob_bn)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            acts, sr_f, urg, _, _, _, _ = layer1.act_all_nations(
                ob["actor_grid"], ob["u_raw"], ob["nb_raw"], ob["u_cell"], ob["nb_cell"],
                ob["unit_feats"], ob["unit_provs"], ob["unit_target_slot"], ob["unit_alive"],
                ob["unit_nation"], ob["action_mask"], ob["side_id"], dir_state, ctx3_bn,
                deterministic=True, nb_hop2=ob["nb_hop2"], u_cell_hi=ob["u_cell_hi"], nb_cell_hi=ob["nb_cell_hi"],
            )
        act_full = obs_b.unpack_actions_v5(acts, b).cpu().numpy()
        sr_full = obs_b.unpack_actions_v5(sr_f, b).cpu().numpy()
        urg_full = obs_b.unpack_f32_v5(urg, b).cpu().numpy()
        res = eval_env.step_multi_nation(act_full, sr_full, urg_full, bot_mask_np, bot_arch_np, False)
        fac_rew_tot += res["faction_rewards"]
        nat_rew_tot += res["nation_rewards"][:, :nn_cnt]
        for i in range(b):
            if not counted_win[i]:
                wf = int(res["winner_faction"][i])
                if 0 <= wf <= 2:
                    win_counts[wf] += 1
                    counted_win[i] = True
        if np.all(res["done"] == 1):
            break

    tel = eval_env.get_v5_telemetry()
    def _m(lst: list[float]) -> float:
        return float(np.mean(lst)) if lst else 0.0

    return {
        "axis_rew": float(fac_rew_tot[:, 0].mean()),
        "allies_rew": float(fac_rew_tot[:, 1].mean()),
        "comintern_rew": float(fac_rew_tot[:, 2].mean()),
        "nat_rew": [round(float(nat_rew_tot[:, c].mean()), 2) for c in range(nn_cnt)],
        "fac_vp": [round(float(tel["fac_vp_ratio"][:, f].mean()) * 100.0, 1) for f in range(3)],
        "fac_enc": [round(float(tel["fac_enc_kills"][:, f].mean()), 1) for f in range(3)],
        "mil_8": [round(float(tel["mil"][:, c].mean()), 1) for c in range(nn_cnt)],
        "civ_8": [round(float(tel["civ"][:, c].mean()), 1) for c in range(nn_cnt)],
        "divs_8": [round(float(tel["divs"][:, c].mean()), 1) for c in range(nn_cnt)],
        "dockyards_8": [round(float(tel["dockyards"][:, c].mean()), 1) for c in range(nn_cnt)],
        "ships_8": [round(float(tel["ships"][:, c].mean()), 1) for c in range(nn_cnt)],
        "ll_sent_8": [round(float(tel["lend_lease_sent"][:, c].mean()), 0) for c in range(nn_cnt)],
        "ll_recv_8": [round(float(tel["lend_lease_recv"][:, c].mean()), 0) for c in range(nn_cnt)],
        "barb_pct": float(tel["barbarossa_active"].mean()) * 100.0,
        "usa_pct": float(tel["entered_war"][:, 6].mean()) * 100.0 if nn_cnt > 6 else 0.0,
        "fra_cap_pct": float(tel["capitulated"][:, 4].mean()) * 100.0 if nn_cnt > 4 else 0.0,
        "fra_lib_pct": float(tel["liberated"][:, 4].mean()) * 100.0 if nn_cnt > 4 else 0.0,
        "ll_ic": float(tel["lend_lease_recv"].sum(axis=1).mean()),
        "year": float(tel["cur_year"].mean()),
        "wins": win_counts,
        "p36_civ": _m(yr_civ["36"]), "p37_civ": _m(yr_civ["37"]),
        "p38_civ": _m(yr_civ["38"]), "p39_civ": _m(yr_civ["39"]),
    }


def _select_matchmaking_mode(
    update: int,
    league: AlphaStarLeaguePoolV5,
    exp_fac: int,
) -> tuple[str, list[bool], list[bool], list[bool], LeagueSnapshotV5 | None, int]:
    """
    Returns `(mode, train_nations[8], opp_nations[8], bot_nations[8], active_snap, focus_fac)`:
      - `35% FULL_SP`, `25% PFSP_FACTION`, `15% PFSP_TEAM_MIX`, `15% EXPLOITER`, `10% VS_BOT`.
    """
    cycle = (
        "FULL_SP", "PFSP_FACTION", "FULL_SP", "PFSP_TEAM_MIX", "VS_BOT",
        "FULL_SP", "EXP_TRN", "PFSP_FACTION", "FULL_SP", "PFSP_TEAM_MIX",
        "PFSP_FACTION", "FULL_SP", "EXP_HARD", "PFSP_FACTION", "VS_BOT",
        "FULL_SP", "PFSP_TEAM_MIX", "EXP_TRN", "PFSP_FACTION", "FULL_SP",
    )
    train_n = [True] * NUM_NATIONS_V5
    opp_n = [False] * NUM_NATIONS_V5
    bot_n = [False] * NUM_NATIONS_V5
    active_snap: LeagueSnapshotV5 | None = None
    focus_fac = exp_fac

    if update <= 2:
        mode = "VS_BOT"
        bot_fac = update % 3
        focus_fac = bot_fac
        for c in FACTION_NATIONS[bot_fac]:
            train_n[c] = False; bot_n[c] = True
        return mode, train_n, opp_n, bot_n, None, focus_fac

    mode = cycle[(update - 3) % len(cycle)]
    if mode == "FULL_SP":
        return mode, train_n, opp_n, bot_n, None, -1

    if mode == "VS_BOT":
        bot_fac = (update // 2) % 3
        focus_fac = bot_fac
        for c in FACTION_NATIONS[bot_fac]:
            train_n[c] = False; bot_n[c] = True
        return mode, train_n, opp_n, bot_n, None, focus_fac

    if mode == "PFSP_FACTION":
        opp_fac = update % 3
        active_snap = league.sample_pfsp(opp_fac)
        if active_snap is None:
            return "FULL_SP", train_n, opp_n, bot_n, None, -1
        focus_fac = opp_fac
        for c in FACTION_NATIONS[opp_fac]:
            train_n[c] = False; opp_n[c] = True
        return mode, train_n, opp_n, bot_n, active_snap, focus_fac

    if mode == "PFSP_TEAM_MIX":
        # Randomize junior/partner nations inside a coalition against a historical PFSP snapshot!
        mix_presets = (
            (0, (1, 2)),     # Axis mix: GER=Main, ITA+AXM=PFSP
            (1, (4, 5)),     # Allies mix: ENG+USA=Main, FRA+ALM=PFSP
            (1, (3, 6)),     # Allies mix: FRA+ALM=Main, ENG+USA=PFSP
            (0, (0,)),       # Axis reverse: ITA+AXM=Main, GER=PFSP
        )
        opp_fac, frozen_nations = mix_presets[update % len(mix_presets)]
        active_snap = league.sample_pfsp(opp_fac)
        if active_snap is None:
            return "FULL_SP", train_n, opp_n, bot_n, None, -1
        focus_fac = opp_fac
        for c in frozen_nations:
            train_n[c] = False; opp_n[c] = True
        return mode, train_n, opp_n, bot_n, active_snap, focus_fac

    if mode == "EXP_TRN":
        # Exploiter plays `exp_fac` (trains!) while frozen Main plays the other 2 factions
        for c in range(NUM_NATIONS_V5):
            in_exp = c in FACTION_NATIONS[exp_fac]
            train_n[c] = in_exp
            opp_n[c] = not in_exp
        return mode, train_n, opp_n, bot_n, None, exp_fac

    # EXP_HARD: Main plays 2 factions (trains!) against frozen Exploiter playing `exp_fac`
    for c in range(NUM_NATIONS_V5):
        in_exp = c in FACTION_NATIONS[exp_fac]
        train_n[c] = not in_exp
        opp_n[c] = in_exp
    return mode, train_n, opp_n, bot_n, None, exp_fac


def main() -> None:
    parser = argparse.ArgumentParser(description="MEGA v5 True 3-Faction 8-Nation AlphaStar League Trainer")
    parser.add_argument("--scenario", type=str, default="data/europe_1936_v5_8nation.bin")
    parser.add_argument("--run-name", type=str, default="europe_1936_mega_v5_league")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--step-hours", type=int, default=4, help="Fine-grained tactical step hours (default 4h)")
    parser.add_argument("--rollout-steps", type=int, default=24, help="Tactical steps per rollout (24 * 4h = 4 war days)")
    parser.add_argument("--op-interval", type=int, default=6, help="L2 Theater update cadence (6 * 4h = 24h)")
    parser.add_argument("--macro-interval", type=int, default=3, help="Wartime L3 macro cadence in updates (3 * 4d = 12d)")
    parser.add_argument("--peace-tick-days", type=int, default=14)
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--max-minutes", type=float, default=120.0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatch-envs", type=int, default=128, help="Env-timesteps per L1 PPO minibatch")
    parser.add_argument("--micro-batch-envs", type=int, default=64, help="Env-timesteps per L1 grad-accum microbatch (64 = RTX 5090 Triton sweet spot!)")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True, help="Enable Triton torch.compile for L1/L2 PPO training")
    parser.add_argument("--async-rollout", action=argparse.BooleanOptionalAction, default=True, help="Enable 2x(B/2) double-buffered async CPU/GPU rollout")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--grid-h", type=int, default=96)
    parser.add_argument("--grid-w", type=int, default=128)
    parser.add_argument("--bc-rounds", type=int, default=4)
    parser.add_argument("--bc-steps", type=int, default=16)
    parser.add_argument("--l2-warm-steps", type=int, default=60)
    parser.add_argument("--l3-warm-steps", type=int, default=160)
    parser.add_argument("--l2-actor-start", type=int, default=10)
    parser.add_argument("--l3-actor-start", type=int, default=75)
    parser.add_argument("--l3-flush-war-steps", type=int, default=12)
    parser.add_argument("--early-cycle-updates", type=int, default=68, help="Pool C Early-War cycle (~272 war days @ 4d/upd)")
    parser.add_argument("--barb-cycle-updates", type=int, default=135, help="Pool B Barbarossa->1943+ cycle (~540 war days @ 4d/upd)")
    parser.add_argument("--deep-cycle-updates", type=int, default=270, help="Pool A Deep 1936->1944+ cycle (~1080 war days @ 4d/upd)")
    parser.add_argument("--kl-prior-coef", type=float, default=0.025)
    parser.add_argument("--kl-zero-frac", type=float, default=0.35)
    parser.add_argument("--ema-tau", type=float, default=0.992)
    parser.add_argument("--brain-frac", type=float, default=0.50)
    parser.add_argument("--snapshot-every", type=int, default=30)
    parser.add_argument("--exploiter-reset-every", type=int, default=80)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-envs", type=int, default=4)
    parser.add_argument("--eval-war-days", type=int, default=90)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--auto-resume", action="store_true",
                        help="Resume from checkpoints/<run_name>_state.pt automatically if present.")
    parser.add_argument("--state-every", type=int, default=25,
                        help="Save full resumable trainer state every N updates.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--arbiter-dir", type=str, default=os.environ.get("GPU_ARBITER_DIR", ""),
                        help="Optional shared GPU arbiter dir; yields cleanly with exit code 75 when high-prio lease is active.")
    parser.add_argument("--log-jsonl", type=str, default="")
    args = parser.parse_args()

    yield_state = {"requested": False, "reason": "", "sigint_count": 0}

    def _on_yield_signal(signum: int, _frame) -> None:
        name = signal.Signals(signum).name if hasattr(signal, "Signals") else str(signum)
        if signum == signal.SIGINT:
            yield_state["sigint_count"] += 1
            if yield_state["sigint_count"] >= 2:
                raise KeyboardInterrupt
        yield_state["requested"] = True
        if not yield_state["reason"]:
            yield_state["reason"] = f"signal:{name}"
        print(f"\n[MEGA v5] Yield requested ({yield_state['reason']}); will save & exit cleanly at current boundary...", flush=True)

    signal.signal(signal.SIGINT, _on_yield_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_yield_signal)

    def _check_yield() -> str:
        if yield_state["requested"]:
            return yield_state["reason"] or "signal"
        lr = _arbiter_yield_reason(args.arbiter_dir)
        if lr:
            yield_state["requested"] = True
            yield_state["reason"] = lr
            return lr
        return ""

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported()) or device.type == "cpu"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    B = max(2, args.num_envs)
    # 3-Era Pool partition: Pool A (37.5% Deep), Pool B (37.5% Barbarossa), Pool C (25% Early War)
    b_a = max(1, int(B * 0.375))
    b_b = max(1, int(B * 0.375))
    if b_a + b_b > B:
        b_b = max(0, B - b_a)
    b_c = B - b_a - b_b
    pA = (0, b_a)
    pB = (b_a, b_a + b_b)
    pC = (b_a + b_b, B)

    use_async = bool(args.async_rollout and B >= 16 and B % 2 == 0)
    if use_async:
        env = AsyncDoubleVecEnv(args.scenario, num_envs=B, step_hours=args.step_hours, seed=101, domain_randomize=True)
    else:
        env = me_sim_py.MeVecEnv(args.scenario, num_envs=B, step_hours=args.step_hours, seed=101, domain_randomize=True)
    eval_env = me_sim_py.MeVecEnv(args.scenario, num_envs=max(1, args.eval_envs), step_hours=args.step_hours, seed=777, domain_randomize=False)
    if not env.is_8nation:
        raise ValueError(f"Scenario `{args.scenario}` is not an 8-nation V5 scenario (`num_nations={env.num_nations}`).")
    env.set_rl_controlled_mask(0xFF)
    eval_env.set_rl_controlled_mask(0xFF)

    graph = env.get_graph_tensors()
    unit_countries = env.get_compact_state_v5()["unit_meta"][0, :, 0]
    obs_b = GpuObsBuilder(
        graph,
        max_days=env.max_days,
        max_degree=env.max_degree,
        grid_h=args.grid_h,
        grid_w=args.grid_w,
        unit_countries=unit_countries,
        device=device,
        is_8nation=True,
        actor_out_ch=24,
    )

    N_nat = env.num_nations
    Fm = env.macro_feat_dim_v5
    Nf, Nt, Nd = env.num_focuses, env.num_techs, env.num_decisions
    R, Fp, Fu = env.num_regions, env.prov_feat_dim, env.unit_feat_dim
    C_ag = obs_b.actor_out_ch
    U_f, D, A = obs_b.u_fac, env.max_degree, env.max_degree + 1
    H, W = args.grid_h, args.grid_w

    nb_t = torch.from_numpy(graph["neighbor_table"])
    nb_a = torch.from_numpy(graph["neighbor_attr"])
    pxy = torch.from_numpy(graph["prov_xy"])

    def _build_triplet() -> tuple[MegaV5TacticalGNNNet, TheaterTransformerV5, TemporalMacroTransformerV5]:
        m1 = MegaV5TacticalGNNNet(Fp, Fu, nb_t, nb_a, pxy, args.hidden_dim, H, W, num_nations=N_nat).to(device)
        m2 = TheaterTransformerV5(Fp, R, Fm, 256, 3, 8, num_nations=N_nat).to(device)
        m3 = TemporalMacroTransformerV5(Fm, 384, 3, 8, 16, Nf, Nt, Nd, num_nations=N_nat).to(device)
        return m1, m2, m3

    layer1, layer2, layer3 = _build_triplet()
    ema_l1, ema_l2, ema_l3 = _build_triplet()
    opp_l1, opp_l2, opp_l3 = _build_triplet()
    exp_l1, exp_l2, exp_l3 = _build_triplet()
    prior_l3 = TemporalMacroTransformerV5(Fm, 384, 3, 8, 16, Nf, Nt, Nd, num_nations=N_nat).to(device).eval()

    use_compile = False
    if args.compile and device.type == "cuda":
        try:
            import triton  # noqa: F401
            import torch._inductor.config as ind_cfg
            # Required on Windows x64 where C `long` is 32-bit (CUDA stream ptrs are 64-bit);
            # on Linux/WSL2 keep native StaticCudaLauncher enabled for lower launch overhead!
            if os.name == "nt":
                ind_cfg.use_static_cuda_launcher = False
            use_compile = True
        except Exception:
            use_compile = False

    l1_eval_main = torch.compile(layer1.evaluate_all_nations) if use_compile else layer1.evaluate_all_nations
    l1_eval_exp = torch.compile(exp_l1.evaluate_all_nations) if use_compile else exp_l1.evaluate_all_nations
    l2_eval_main = torch.compile(layer2.evaluate_all_nations) if use_compile else layer2.evaluate_all_nations
    l2_eval_exp = torch.compile(exp_l2.evaluate_all_nations) if use_compile else exp_l2.evaluate_all_nations
    if use_compile:
        layer1.enable_compiled_rollout()
        exp_l1.enable_compiled_rollout()
        opp_l1.enable_compiled_rollout()

    p1 = sum(p.numel() for p in layer1.parameters())
    p2 = sum(p.numel() for p in layer2.parameters())
    p3 = sum(p.numel() for p in layer3.parameters())
    print(
        f"=== MEGA v5 True 3-Faction 8-Nation AlphaStar League [{args.run_name}] ===\n"
        f"Scenario : {args.scenario} ({env.num_provs} provs, {env.num_units} units -> U_fac={U_f}, {R} regions, {N_nat} nations)\n"
        f"Pools    : B={B} | Pool A Deep={pA[1]-pA[0]} ({pA[0]}:{pA[1]}) | Pool B Barbarossa={pB[1]-pB[0]} ({pB[0]}:{pB[1]}) | Pool C Early={pC[1]-pC[0]} ({pC[0]}:{pC[1]})\n"
        f"Params   : L1={p1/1e6:.2f}M + L2={p2/1e6:.2f}M + L3={p3/1e6:.2f}M = {(p1+p2+p3)/1e6:.2f}M | step={args.step_hours}h T={args.rollout_steps} bf16={use_bf16} triton={use_compile} async={use_async}\n"
        f"Policy   : 0.0 econ shaping | 3-Fac Shared FPN + 1xB Omniscient Critic | 5-Group L3 PPO | 8N Matchmaking",
        flush=True,
    )

    ckpt_dir = Path("checkpoints")
    snap_dir = ckpt_dir / f"{args.run_name}_league"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)
    state_ckpt_path = ckpt_dir / f"{args.run_name}_state.pt"
    if args.log_jsonl:
        Path(args.log_jsonl).parent.mkdir(parents=True, exist_ok=True)
    log_fp = open(args.log_jsonl, "a", encoding="utf-8") if args.log_jsonl else None

    def _save_ckpt(path: Path, upd: int, score: float, m1: nn.Module, m2: nn.Module, m3: nn.Module) -> None:
        _torch_save_atomic(
            {
                "arch": "mega_v5",
                "scenario": args.scenario,
                "num_nations": N_nat,
                "prov_feat_dim": Fp,
                "unit_feat_dim": Fu,
                "macro_feat_dim": Fm,
                "num_focuses": Nf,
                "num_techs": Nt,
                "num_decisions": Nd,
                "num_regions": R,
                "hidden_dim": args.hidden_dim,
                "grid_h": H,
                "grid_w": W,
                "update": upd,
                "eval_score": score,
                "layer1": m1.state_dict(),
                "layer2": m2.state_dict(),
                "layer3": m3.state_dict(),
            },
            path,
        )

    ret_norm1 = RunningReturnNorm(); ret_norm2 = RunningReturnNorm(); ret_norm3 = RunningReturnNorm()
    exp_rn1 = RunningReturnNorm(); exp_rn2 = RunningReturnNorm(); exp_rn3 = RunningReturnNorm()
    league = AlphaStarLeaguePoolV5(max_snapshots=18)

    fused = device.type == "cuda"
    base_lrs = {"l1a": 2.2e-4, "l1c": 3.5e-4, "l2a": 1.6e-4, "l2c": 3.0e-4, "l3p": 1.2e-4, "l3w": 1.8e-4, "l3c": 3.5e-4}
    l1_a_params = list(layer1.actor_parameters()); l1_c_params = list(layer1.critic_parameters())
    exp_l1_a_params = list(exp_l1.actor_parameters()); exp_l1_c_params = list(exp_l1.critic_parameters())
    l1_a_opt = torch.optim.AdamW(l1_a_params, lr=base_lrs["l1a"], eps=1e-5, fused=fused)
    l1_c_opt = torch.optim.AdamW(l1_c_params, lr=base_lrs["l1c"], eps=1e-5, fused=fused)
    l2_a_opt = torch.optim.AdamW(layer2.actor_parameters(), lr=base_lrs["l2a"], eps=1e-5, fused=fused)
    l2_c_opt = torch.optim.AdamW(layer2.critic_parameters(), lr=base_lrs["l2c"], eps=1e-5, fused=fused)
    l3_p_opt = torch.optim.AdamW(layer3.peace_actor_parameters(), lr=base_lrs["l3p"], eps=1e-5, fused=fused)
    l3_w_opt = torch.optim.AdamW(layer3.war_actor_parameters(), lr=base_lrs["l3w"], eps=1e-5, fused=fused)
    l3_c_opt = torch.optim.AdamW(layer3.critic_parameters(), lr=base_lrs["l3c"], eps=1e-5, fused=fused)

    exp_l1_a_opt = torch.optim.AdamW(exp_l1_a_params, lr=2.4e-4, eps=1e-5, fused=fused)
    exp_l1_c_opt = torch.optim.AdamW(exp_l1_c_params, lr=3.5e-4, eps=1e-5, fused=fused)
    exp_l2_a_opt = torch.optim.AdamW(exp_l2.actor_parameters(), lr=1.8e-4, eps=1e-5, fused=fused)
    exp_l2_c_opt = torch.optim.AdamW(exp_l2.critic_parameters(), lr=3.0e-4, eps=1e-5, fused=fused)
    exp_l3_p_opt = torch.optim.AdamW(exp_l3.peace_actor_parameters(), lr=1.4e-4, eps=1e-5, fused=fused)
    exp_l3_w_opt = torch.optim.AdamW(exp_l3.war_actor_parameters(), lr=2.0e-4, eps=1e-5, fused=fused)
    exp_l3_c_opt = torch.optim.AdamW(exp_l3.critic_parameters(), lr=3.5e-4, eps=1e-5, fused=fused)

    all_opts = {
        "l1_a": l1_a_opt, "l1_c": l1_c_opt, "l2_a": l2_a_opt, "l2_c": l2_c_opt,
        "l3_p": l3_p_opt, "l3_w": l3_w_opt, "l3_c": l3_c_opt,
        "exp_l1_a": exp_l1_a_opt, "exp_l1_c": exp_l1_c_opt, "exp_l2_a": exp_l2_a_opt, "exp_l2_c": exp_l2_c_opt,
        "exp_l3_p": exp_l3_p_opt, "exp_l3_w": exp_l3_w_opt, "exp_l3_c": exp_l3_c_opt,
    }

    best_score = -1e9
    prior_elapsed_s = 0.0
    total_sim_hours = 0
    total_agent_steps = 0
    l3_flushes = 0; last_kl3 = 0.0
    l3_war_ticks_main = 0; l3_war_ticks_exp = 0
    war_u_a = war_u_b = war_u_c = 0
    gens_a = gens_b = gens_c = 0
    main_steps_done = 0
    resumed_update = 0
    last_eval_upd = -1
    league_counts = {"FULL_SP": 0, "PFSP_FACTION": 0, "PFSP_TEAM_MIX": 0, "EXP_TRN": 0, "EXP_HARD": 0, "VS_BOT": 0}
    warmstart_done = False

    def _save_trainer_state(upd: int, cur_elapsed_s: float) -> None:
        rng_state: dict = {
            "py": random.getstate(),
            "np": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
        }
        if device.type == "cuda":
            rng_state["torch_cuda"] = torch.cuda.get_rng_state(device)
        _torch_save_atomic(
            {
                "arch": "mega_v5",
                "scenario": args.scenario,
                "num_nations": N_nat,
                "prov_feat_dim": Fp,
                "unit_feat_dim": Fu,
                "macro_feat_dim": Fm,
                "num_focuses": Nf,
                "num_techs": Nt,
                "num_decisions": Nd,
                "num_regions": R,
                "hidden_dim": args.hidden_dim,
                "grid_h": H,
                "grid_w": W,
                "update": upd,
                "eval_score": best_score,
                "layer1": ema_l1.state_dict(),
                "layer2": ema_l2.state_dict(),
                "layer3": ema_l3.state_dict(),
                "trainer_state": {
                    "version": 1,
                    "main_l1": layer1.state_dict(),
                    "main_l2": layer2.state_dict(),
                    "main_l3": layer3.state_dict(),
                    "ema_l1": ema_l1.state_dict(),
                    "ema_l2": ema_l2.state_dict(),
                    "ema_l3": ema_l3.state_dict(),
                    "exp_l1": exp_l1.state_dict(),
                    "exp_l2": exp_l2.state_dict(),
                    "exp_l3": exp_l3.state_dict(),
                    "prior_l3": prior_l3.state_dict(),
                    "opts": {k: opt.state_dict() for k, opt in all_opts.items()},
                    "ret_norms": {
                        "r1": _export_ret_norm(ret_norm1), "r2": _export_ret_norm(ret_norm2), "r3": _export_ret_norm(ret_norm3),
                        "e1": _export_ret_norm(exp_rn1), "e2": _export_ret_norm(exp_rn2), "e3": _export_ret_norm(exp_rn3),
                    },
                    "league": league.export_meta(),
                    "counters": {
                        "update": int(upd),
                        "best_score": float(best_score),
                        "elapsed_train_s": float(cur_elapsed_s),
                        "total_sim_hours": int(total_sim_hours),
                        "total_agent_steps": int(total_agent_steps),
                        "l3_flushes": int(l3_flushes),
                        "last_kl3": float(last_kl3),
                        "gens_a": int(gens_a),
                        "gens_b": int(gens_b),
                        "gens_c": int(gens_c),
                        "main_steps_done": int(main_steps_done),
                        "last_eval_upd": int(last_eval_upd),
                        "league_counts": dict(league_counts),
                    },
                    "rng": rng_state,
                },
            },
            state_ckpt_path,
        )

    resume_path = ""
    if args.auto_resume and state_ckpt_path.is_file():
        resume_path = str(state_ckpt_path)
    elif args.resume:
        resume_path = args.resume

    def _sync_exploiter_from_main(actor_src1: nn.Module, actor_src2: nn.Module, actor_src3: nn.Module) -> None:
        nonlocal l3_war_ticks_exp
        exp_l1.load_state_dict(actor_src1.state_dict())
        exp_l2.load_state_dict(actor_src2.state_dict())
        exp_l3.load_state_dict(actor_src3.state_dict())
        # Keep Exploiter critic heads strictly paired with live `ret_norm1/2/3` (PopArt scale parity!)
        with torch.no_grad():
            for ep, mp in zip(exp_l1.critic_parameters(), layer1.critic_parameters()):
                ep.data.copy_(mp.data)
            for ep, mp in zip(exp_l2.critic_parameters(), layer2.critic_parameters()):
                ep.data.copy_(mp.data)
            for ep, mp in zip(exp_l3.critic_parameters(), layer3.critic_parameters()):
                ep.data.copy_(mp.data)
        _restore_ret_norm(exp_rn1, _export_ret_norm(ret_norm1))
        _restore_ret_norm(exp_rn2, _export_ret_norm(ret_norm2))
        _restore_ret_norm(exp_rn3, _export_ret_norm(ret_norm3))
        for k_opt in ("exp_l1_a", "exp_l1_c", "exp_l2_a", "exp_l2_c", "exp_l3_p", "exp_l3_w", "exp_l3_c"):
            all_opts[k_opt].state.clear()
        l3_war_ticks_exp = 0

    if resume_path:
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        ts = ck.get("trainer_state")
        if isinstance(ts, dict):
            layer1.load_state_dict(ts["main_l1"]); layer2.load_state_dict(ts["main_l2"]); layer3.load_state_dict(ts["main_l3"])
            ema_l1.load_state_dict(ts["ema_l1"]); ema_l2.load_state_dict(ts["ema_l2"]); ema_l3.load_state_dict(ts["ema_l3"])
            exp_l1.load_state_dict(ts["exp_l1"]); exp_l2.load_state_dict(ts["exp_l2"]); exp_l3.load_state_dict(ts["exp_l3"])
            prior_l3.load_state_dict(ts["prior_l3"])
            for k, opt in all_opts.items():
                if k in ts.get("opts", {}):
                    opt.load_state_dict(ts["opts"][k])
            rns = ts.get("ret_norms", {})
            _restore_ret_norm(ret_norm1, rns.get("r1")); _restore_ret_norm(ret_norm2, rns.get("r2")); _restore_ret_norm(ret_norm3, rns.get("r3"))
            _restore_ret_norm(exp_rn1, rns.get("e1")); _restore_ret_norm(exp_rn2, rns.get("e2")); _restore_ret_norm(exp_rn3, rns.get("e3"))
            cnts = ts.get("counters", {})
            resumed_update = int(cnts.get("update", ck.get("update", 0)))
            best_score = float(cnts.get("best_score", ck.get("eval_score", -1e9)))
            prior_elapsed_s = float(cnts.get("elapsed_train_s", 0.0))
            total_sim_hours = int(cnts.get("total_sim_hours", 0))
            total_agent_steps = int(cnts.get("total_agent_steps", 0))
            l3_flushes = int(cnts.get("l3_flushes", 0))
            last_kl3 = float(cnts.get("last_kl3", 0.0))
            gens_a = int(cnts.get("gens_a", 0)); gens_b = int(cnts.get("gens_b", 0)); gens_c = int(cnts.get("gens_c", 0))
            main_steps_done = int(cnts.get("main_steps_done", 0))
            last_eval_upd = int(cnts.get("last_eval_upd", -1))
            if isinstance(cnts.get("league_counts"), dict):
                league_counts.update({k: int(v) for k, v in cnts["league_counts"].items() if k in league_counts})
            n_snaps = league.restore_from_meta(ts.get("league"))
            if n_snaps == 0:
                bc_p = snap_dir / f"{args.run_name}_u{resumed_update:04d}_resume.pt"
                _save_ckpt(bc_p, resumed_update, best_score, ema_l1, ema_l2, ema_l3)
                league.add_snapshot(resumed_update, f"resume_u{resumed_update}", ema_l1, ema_l2, ema_l3, ckpt_path=str(bc_p))
            rng_s = ts.get("rng", {})
            try:
                if "py" in rng_s:
                    random.setstate(rng_s["py"])
                if "np" in rng_s:
                    np.random.set_state(rng_s["np"])
                if "torch_cpu" in rng_s:
                    torch.set_rng_state(rng_s["torch_cpu"].cpu())
                if device.type == "cuda" and "torch_cuda" in rng_s:
                    torch.cuda.set_rng_state(rng_s["torch_cuda"].cpu(), device)
            except Exception as exc:
                print(f"[Resume] Warning: could not restore RNG state: {exc}", flush=True)
            print(
                f"[Resume] Restored FULL MEGA v5 trainer state from {resume_path} "
                f"(update={resumed_update}, elapsed={prior_elapsed_s/60.0:.1f}m, snaps={len(league.snapshots)}, best={best_score:+.1f})",
                flush=True,
            )
        else:
            layer1.load_state_dict(ck["layer1"]); layer2.load_state_dict(ck["layer2"]); layer3.load_state_dict(ck["layer3"])
            prior_l3.load_state_dict(layer3.state_dict())
            ema_l1.load_state_dict(layer1.state_dict()); ema_l2.load_state_dict(layer2.state_dict()); ema_l3.load_state_dict(layer3.state_dict())
            _sync_exploiter_from_main(layer1, layer2, layer3)
            resumed_update = int(ck.get("update", 0))
            best_score = float(ck.get("eval_score", -1e9))
            bc_p = snap_dir / f"{args.run_name}_u{resumed_update:04d}_resume.pt"
            _save_ckpt(bc_p, resumed_update, best_score, ema_l1, ema_l2, ema_l3)
            league.add_snapshot(resumed_update, f"resume_u{resumed_update}", ema_l1, ema_l2, ema_l3, ckpt_path=str(bc_p))
            print(f"[Resume] Loaded legacy MEGA v5 weights from {resume_path} (update={resumed_update}, best={best_score:+.1f})", flush=True)
        warmstart_done = True
    else:
        yr0 = _check_yield()
        if yr0:
            print(f"[MEGA v5] Yielded before warmstart ({yr0}).", flush=True)
            if log_fp is not None:
                log_fp.close()
            if use_async:
                env.close()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            sys.exit(YIELD_EXIT_CODE)
        prior_sd = warmstart_l3_v5(env, layer3, device, steps=args.l3_warm_steps)
        prior_l3.load_state_dict(prior_sd)
        if _check_yield():
            print(f"[MEGA v5] Yielded during L3/L2 warmstart ({yield_state['reason']}).", flush=True)
            if log_fp is not None:
                log_fp.close()
            if use_async:
                env.close()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            sys.exit(YIELD_EXIT_CODE)
        warmstart_l2_v5(env, obs_b, layer2, device, use_bf16, steps=args.l2_warm_steps)
        run_l1_v5_bc(
            env, obs_b, layer1, ret_norm1, device, use_bf16,
            args.bc_rounds, args.bc_steps, args.micro_batch_envs,
            should_stop=_check_yield,
        )
        if _check_yield():
            print(f"[MEGA v5] Yielded during L1 BC warmstart ({yield_state['reason']}).", flush=True)
            if log_fp is not None:
                log_fp.close()
            if use_async:
                env.close()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            sys.exit(YIELD_EXIT_CODE)
        ema_l1.load_state_dict(layer1.state_dict()); ema_l2.load_state_dict(layer2.state_dict()); ema_l3.load_state_dict(layer3.state_dict())
        _sync_exploiter_from_main(layer1, layer2, layer3)
        bc_p = snap_dir / f"{args.run_name}_u0000_bc_init.pt"
        _save_ckpt(bc_p, 0, best_score, ema_l1, ema_l2, ema_l3)
        league.add_snapshot(0, "bc_init", ema_l1, ema_l2, ema_l3, ckpt_path=str(bc_p))
        warmstart_done = True
        _save_trainer_state(0, 0.0)

    for p in prior_l3.parameters():
        p.requires_grad_(False)
    ema_l1.eval(); ema_l2.eval(); ema_l3.eval()
    opp_l1.eval(); opp_l2.eval(); opp_l3.eval()

    max_secs = args.max_minutes * 60.0 if args.max_minutes > 0 else 1e12
    last_update_done = resumed_update
    start_update = resumed_update + 1
    if start_update > args.updates or prior_elapsed_s >= max_secs:
        print(
            f"[MEGA v5] Training already completed (update={resumed_update}/{args.updates}, "
            f"elapsed={prior_elapsed_s/60.0:.1f}m/{args.max_minutes:.0f}m).",
            flush=True,
        )
        if log_fp is not None:
            log_fp.close()
        if use_async:
            env.close()
        return
    yr_pre = _check_yield()
    if yr_pre:
        print(f"[MEGA v5] Yielded before buffer allocation ({yr_pre}) at update {resumed_update}.", flush=True)
        if log_fp is not None:
            log_fp.close()
        if use_async:
            env.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        sys.exit(YIELD_EXIT_CODE)

    # Pre-allocated GPU rollout buffers (`[3, T, B, ...]` faction-major: ZERO transpose in Rollout AND PPO + 100% warp coherence!)
    T = args.rollout_steps
    T_op = max(1, (T + args.op_interval - 1) // args.op_interval)

    b1_ag = torch.empty((3, T, B, H, W, C_ag), dtype=torch.bfloat16, device=device)
    b1_cg = torch.empty((T, B, H, W, 24), dtype=torch.bfloat16, device=device)
    b1_ur = torch.empty((3, T, B, U_f, Fp), dtype=torch.bfloat16, device=device)
    b1_nr = torch.empty((3, T, B, U_f, D, Fp), dtype=torch.bfloat16, device=device)
    b1_nh2 = torch.empty((3, T, B, U_f, D, 6), dtype=torch.bfloat16, device=device)
    b1_uc = torch.empty((3, T, B, U_f), dtype=torch.int16, device=device)
    b1_nc = torch.empty((3, T, B, U_f, D), dtype=torch.int16, device=device)
    b1_uch = torch.empty((3, T, B, U_f), dtype=torch.int16, device=device)
    b1_nch = torch.empty((3, T, B, U_f, D), dtype=torch.int16, device=device)
    b1_uf = torch.empty((3, T, B, U_f, Fu), dtype=torch.bfloat16, device=device)
    b1_up = torch.empty((3, T, B, U_f), dtype=torch.int32, device=device)
    b1_ut = torch.empty((3, T, B, U_f), dtype=torch.uint8, device=device)
    b1_ua = torch.empty((3, T, B, U_f), dtype=torch.uint8, device=device)
    b1_un = torch.empty((3, T, B, U_f), dtype=torch.uint8, device=device)
    b1_am = torch.empty((3, T, B, U_f, A), dtype=torch.uint8, device=device)
    b1_si = torch.empty((3, T, B), dtype=torch.float32, device=device)
    b1_dir = torch.empty((T, B, N_nat, 4, 24, 36), dtype=torch.bfloat16, device=device)
    b1_ctx = torch.empty((T, B, N_nat, 3), dtype=torch.float32, device=device)
    b1_act = torch.empty((3, T, B, U_f), dtype=torch.uint8, device=device)
    b1_sr = torch.empty((3, T, B, U_f), dtype=torch.uint8, device=device)
    b1_exm = torch.empty((3, T, B, U_f), dtype=torch.uint8, device=device)
    b1_lp = torch.empty((T, B, N_nat), dtype=torch.float32, device=device)
    b1_val = torch.empty((T, B, N_nat), dtype=torch.float32, device=device)
    b1_rew = torch.empty((T, B, N_nat), dtype=torch.float32, device=device)
    b1_done = torch.empty((T, B, N_nat), dtype=torch.float32, device=device)
    b1_mask = torch.empty((T, B, N_nat), dtype=torch.float32, device=device)
    b1_war = torch.empty((T, B, N_nat), dtype=torch.float32, device=device)

    b2_ag = torch.empty((3, T_op, B, H, W, C_ag), dtype=torch.bfloat16, device=device)
    b2_cg = torch.empty((T_op, B, H, W, 24), dtype=torch.bfloat16, device=device)
    b2_mob = torch.empty((T_op, B, N_nat, Fm), dtype=torch.float32, device=device)
    b2_fm = torch.empty((3, T_op, B, 24, 36), dtype=torch.float32, device=device)
    b2_rdir = torch.empty((T_op, B, N_nat, 4, 24, 36), dtype=torch.float32, device=device)
    b2_rair = torch.empty((T_op, B, N_nat, R), dtype=torch.float32, device=device)
    b2_cp = torch.empty((T_op, B, N_nat, 6), dtype=torch.uint8, device=device)
    b2_lp = torch.empty((T_op, B, N_nat), dtype=torch.float32, device=device)
    b2_val = torch.empty((T_op, B, N_nat), dtype=torch.float32, device=device)
    b2_rew = torch.empty((T_op, B, N_nat), dtype=torch.float32, device=device)
    b2_done = torch.empty((T_op, B, N_nat), dtype=torch.float32, device=device)
    b2_mask = torch.empty((T_op, B, N_nat), dtype=torch.float32, device=device)

    def _new_l3_buf() -> dict[str, list]:
        return {k: [] for k in ("hobs", "allobs", "cd", "rc", "fa", "ta", "da", "exa", "soa", "dsa", "m2a", "m3a", "lla", "fm", "tm", "dm", "lpg", "val", "rew", "term", "trunc", "actm", "iswar", "stepped")}

    l3_buf_main = _new_l3_buf()
    l3_buf_exp = _new_l3_buf()
    nid_all = torch.arange(N_nat, device=device).repeat_interleave(B)

    def _flush_l3(
        buf: dict[str, list],
        mod_l3: TemporalMacroTransformerV5,
        p_opt: torch.optim.Optimizer,
        w_opt: torch.optim.Optimizer,
        c_opt: torch.optim.Optimizer,
        rn: RunningReturnNorm,
        last_h_buf: torch.Tensor,
        last_all_bn: torch.Tensor,
        train_actor: bool,
        kl_prior_w: float,
    ) -> tuple[float, int]:
        if not buf["hobs"]:
            return 0.0, 0
        t_len = len(buf["hobs"])
        rew_t = torch.stack(buf["rew"], dim=0)     # [T3, N, B]
        val_t = torch.stack(buf["val"], dim=0)     # [T3, N, B]
        term_t = torch.stack(buf["term"], dim=0)   # [T3, N, B]
        trunc_t = torch.stack(buf["trunc"], dim=0) # [T3, N, B]
        actm_t = torch.stack(buf["actm"], dim=0)   # [T3, N, B]
        isw_t = torch.stack(buf["iswar"], dim=0)   # [T3, N, B]
        stepped_t = torch.stack(buf["stepped"], dim=0)  # [T3, N, B] bool (True only for envs that actually advanced!)
        # Per-nation peace/war gamma & GAE lambda:
        # Peace (`gamma=1.0, lam=0.99`) propagates 1940+ war returns back to 1936 without crushing credit!
        gam_t = torch.where(isw_t, torch.full_like(rew_t, 0.999), torch.ones_like(rew_t))
        lam_t = torch.where(isw_t, torch.full_like(rew_t, 0.95), torch.full_like(rew_t, 0.99))

        # Compute exact bootstrap `last_v` via 8-Nation Omniscient Critic, then DENORMALIZE to raw reward scale!
        all_exp = last_all_bn.unsqueeze(0).expand(N_nat, B, N_nat, Fm).reshape(N_nat * B, N_nat, Fm)
        with torch.no_grad():
            last_v = mod_l3.critic_value(last_h_buf, nid_all, all_exp).view(N_nat, B)
        val_raw = rn.denormalize(val_t)
        last_v_raw = rn.denormalize(last_v)

        # Masked backward GAE: skips non-stepped frames (`!stepped_t[k]`) so already-at-war envs are NEVER discounted by `0.99^95`!
        adv = torch.zeros_like(rew_t)
        gae = torch.zeros((N_nat, B), dtype=torch.float32, device=device)
        nv = last_v_raw.clone()
        for k in range(t_len - 1, -1, -1):
            st_k = stepped_t[k]
            not_term = 1.0 - term_t[k]
            not_reset = (1.0 - term_t[k]) * (1.0 - trunc_t[k])
            delta = rew_t[k] + gam_t[k] * nv * not_term - val_raw[k]
            gae_new = delta + gam_t[k] * lam_t[k] * not_reset * gae
            adv[k] = torch.where(st_k, gae_new, torch.zeros_like(gae_new))
            gae = torch.where(st_k, gae_new, gae)
            nv = torch.where(st_k, val_raw[k], nv)
        ret = adv + val_raw

        valid = (actm_t > 0.5) & stepped_t
        if not bool(valid.any().item()):
            for lst in buf.values():
                lst.clear()
            return 0.0, 0

        _popart_update(rn, ret[valid], mod_l3.critic_out)
        ret_n = rn.normalize(ret)
        adv_v = adv[valid]
        adv_n = (adv - adv_v.mean()) / (adv_v.std(unbiased=False) + 1e-8)

        # Stack `[T3, N, B, ...]` -> select only `valid` entries `[M, ...]`!
        t_h = torch.stack(buf["hobs"], dim=0)[valid]       # [M, H, 160]
        # Expand `[T3, B, N, 160]` -> `[T3, N, B, N, 160]` then mask -> `[M, N, 160]`
        t_all = torch.stack(buf["allobs"], dim=0).unsqueeze(1).expand(t_len, N_nat, B, N_nat, Fm)[valid]
        t_nid = torch.arange(N_nat, device=device).view(1, N_nat, 1).expand(t_len, N_nat, B)[valid]
        t_cd = torch.stack(buf["cd"], dim=0)[valid]
        t_rc = torch.stack(buf["rc"], dim=0)[valid]
        t_fa = torch.stack(buf["fa"], dim=0)[valid]
        t_ta = torch.stack(buf["ta"], dim=0)[valid]
        t_da = torch.stack(buf["da"], dim=0)[valid]
        t_exa = torch.stack(buf["exa"], dim=0)[valid]
        t_soa = torch.stack(buf["soa"], dim=0)[valid]
        t_dsa = torch.stack(buf["dsa"], dim=0)[valid]
        t_m2a = torch.stack(buf["m2a"], dim=0)[valid]
        t_m3a = torch.stack(buf["m3a"], dim=0)[valid]
        t_lla = torch.stack(buf["lla"], dim=0)[valid]
        t_fm = torch.stack(buf["fm"], dim=0)[valid]
        t_tm = torch.stack(buf["tm"], dim=0)[valid]
        t_dm = torch.stack(buf["dm"], dim=0)[valid]
        t_olpg = torch.stack(buf["lpg"], dim=0)[valid]     # [M, 5]
        t_adv = adv_n[valid]
        t_ret = ret_n[valid]

        def _masked_cat_kl(logits: torch.Tensor, logits0: torch.Tensor, mask: torch.Tensor, min_choices: int = 1) -> torch.Tensor:
            valid_m = mask.sum(dim=-1) >= min_choices
            if not bool(valid_m.any().item()):
                return logits.new_zeros((), dtype=torch.float32)
            m_b = mask[valid_m] > 0
            lp = F.log_softmax(logits[valid_m].float().masked_fill(~m_b, -1e9), dim=-1)
            lp0 = F.log_softmax(logits0[valid_m].float().masked_fill(~m_b, -1e9), dim=-1)
            return (lp.exp() * (lp - lp0).clamp(-20.0, 20.0)).sum(dim=-1).mean()

        m_tot = t_h.shape[0]
        mod_l3.train()
        kl_sum = 0.0; cnt = 0
        mb_sz = min(256, m_tot)
        for _ in range(args.epochs):
            perm = torch.randperm(m_tot, device=device)
            for s in range(0, m_tot, mb_sz):
                mb = perm[s : s + mb_sz]
                nlpg, ent, vp, (mu_mb, ls_mb, fl_mb, tl_mb, dl_mb, el_mb) = mod_l3.evaluate_grouped(
                    t_h[mb], t_nid[mb], t_rc[mb], t_fa[mb], t_ta[mb], t_da[mb],
                    t_exa[mb], t_soa[mb], t_dsa[mb], t_m2a[mb], t_m3a[mb], t_lla[mb],
                    t_fm[mb], t_tm[mb], t_dm[mb], all_nations_obs=t_all[mb], op_cooldowns=t_cd[mb],
                    return_dist=True,
                )
                vf = 0.5 * F.smooth_l1_loss(vp.float(), t_ret[mb], beta=2.0)
                c_opt.zero_grad(set_to_none=True)
                if train_actor:
                    p_opt.zero_grad(set_to_none=True); w_opt.zero_grad(set_to_none=True)
                    # 5-Group Independent PPO Clip (`econ / sys / mil / strat / lend_lease`)!
                    lr_g = (nlpg.float() - t_olpg[mb]).clamp(-5.0, 5.0)
                    rat_g = lr_g.exp()
                    kl_g = ((rat_g - 1.0) - lr_g).mean(dim=0)
                    kl_mean = float(kl_g.mean().item())
                    if not math.isfinite(kl_mean) or kl_mean > 0.08:
                        continue
                    adv_col = t_adv[mb].unsqueeze(-1)
                    pg = -torch.min(adv_col * rat_g, adv_col * rat_g.clamp(0.85, 1.15)).mean()
                    # Tiny shift-invariance centering L2 keeps softmax `mu` well-conditioned without fighting real allocations!
                    mu_reg = 2e-4 * mu_mb.float().pow(2).mean()
                    loss = pg - 0.008 * ent.float().mean() + vf + mu_reg
                    if kl_prior_w > 1e-5:
                        mu0, ls0, fl0, tl0, dl0, el0 = prior_l3.prior_dist(t_h[mb], t_nid[mb], op_cooldowns=t_cd[mb])
                        # Strictly convex analytic Gaussian KL (unique global min at `mu == mu0`, ZERO mirror inversion!)
                        std_mb = ls_mb.float().exp()
                        std0 = ls0.float().exp().clamp_min(1e-3)
                        kl_cont = (
                            (ls0.float() - ls_mb.float())
                            + (std_mb.pow(2) + (mu_mb.float() - mu0.float()).pow(2)) / (2.0 * std0.pow(2))
                            - 0.5
                        ).mean()
                        kl_f = _masked_cat_kl(fl_mb, fl0, t_fm[mb], min_choices=1)
                        kl_t = _masked_cat_kl(tl_mb, tl0, t_tm[mb], min_choices=1)
                        kl_d = _masked_cat_kl(dl_mb, dl0, t_dm[mb], min_choices=2)
                        all_e = torch.ones((mb.shape[0], mod_l3.num_exp_lines), dtype=torch.uint8, device=device)
                        kl_e = _masked_cat_kl(el_mb, el0, all_e, min_choices=1)
                        loss = loss + kl_prior_w * (kl_cont + 0.25 * (kl_f + kl_t + kl_d + 0.5 * kl_e))
                    loss.backward()
                    nn.utils.clip_grad_norm_(mod_l3.actor_parameters(), 0.5)
                    nn.utils.clip_grad_norm_(mod_l3.critic_parameters(), 0.5)
                    p_opt.step(); w_opt.step(); c_opt.step()
                    kl_sum += kl_mean; cnt += 1
                else:
                    vf.backward()
                    nn.utils.clip_grad_norm_(mod_l3.critic_parameters(), 0.5)
                    c_opt.step()
        for lst in buf.values():
            lst.clear()
        return kl_sum / max(cnt, 1), cnt

    # Initialize unified 3-Era 32-Env pool:
    # Step A: reset all, sample budgets, initialize Pool B to 1941.65 Barbarossa FIRST (when all are at 1936,
    #         actually even cleaner: advance all 1936->1939.9 once, fast-forward Pool B -> 1941.65, then reset Pool A & C to 1936
    #         so Update 1 records genuine 1936->1939.9 peace buildup for Pool A & C while Pool B starts at 1941.65!)
    env.reset_all(0, 0)
    budgets = sample_v5_budgets(B, N_nat, args.brain_frac)
    env.set_micro_budget_all(budgets)
    hist_ring = MacroHistoryRing(N_nat * B, layer3.max_hist, Fm, device)
    cd_ring = OpCooldownTrackerV5(N_nat * B, device)

    t_init_b = time.perf_counter()
    barb_init, prem_init = prepare_pool_b_barbarossa(
        env, pB[0], pB[1], layer3, hist_ring, cd_ring, device, peace_tick_days=args.peace_tick_days
    )
    # Reset Pool A & Pool C back to 1936.1.1 so they enter recorded 1936->1939.9 buildup cleanly on Update 1!
    env.reset_range(pA[0], pA[1], 0, 0)
    if pC[1] > pC[0]:
        env.reset_range(pC[0], pC[1], 0, 0)
    hist_ring.initialized.zero_()
    cd_ring.buf.fill_(1.0)
    print(f"[Pool B Init] Prepared {pB[1]-pB[0]} Barbarossa 1941.65 envs in {time.perf_counter()-t_init_b:.2f}s (Barbarossa={barb_init}/{pB[1]-pB[0]}, early_done={prem_init})", flush=True)

    dir_state = torch.full((B, N_nat, 4, 24, 36), 0.5, dtype=torch.float32, device=device)
    if use_async:
        pins_ab = [obs_b.alloc_pinned_compact_v5(env.halves[0]), obs_b.alloc_pinned_compact_v5(env.halves[1])]
        pinned_c5 = None
    else:
        pins_ab = None
        pinned_c5 = obs_b.alloc_pinned_compact_v5(env)
    t_global = time.perf_counter()
    yielded_cleanly = False
    yield_reason = ""

    try:
        for update in range(start_update, args.updates + 1):
            elapsed_s = prior_elapsed_s + (time.perf_counter() - t_global)
            if elapsed_s >= max_secs:
                print(f"[MEGA v5] Reached wall-clock budget ({elapsed_s/60.0:.1f}m >= {args.max_minutes:.0f}m) at update {last_update_done}.", flush=True)
                break
            yr = _check_yield()
            if yr:
                yielded_cleanly = True
                yield_reason = yr
                break
            t_u0 = time.perf_counter()
            layer1.eval(); layer2.eval(); layer3.eval()
            exp_l1.eval(); exp_l2.eval(); exp_l3.eval()

            prog_t = min(1.0, elapsed_s / max_secs) if args.max_minutes > 0 else (update / max(args.updates, 1))
            prog = max(prog_t, update / max(args.updates, 1))
            kl_prior_cur = args.kl_prior_coef * max(0.0, 1.0 - prog / max(args.kl_zero_frac, 0.05))
            lr_mult = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for opt_i, k_lr in [(l1_a_opt, "l1a"), (l1_c_opt, "l1c"), (l2_a_opt, "l2a"), (l2_c_opt, "l2c"), (l3_p_opt, "l3p"), (l3_w_opt, "l3w"), (l3_c_opt, "l3c")]:
                for pg in opt_i.param_groups:
                    pg["lr"] = base_lrs[k_lr] * lr_mult

            exp_fac = (update // 3) % 3
            mode, train_n, opp_n, bot_n, active_snap, focus_fac = _select_matchmaking_mode(update, league, exp_fac)
            league_counts[mode] += 1

            is_exp = mode == "EXP_TRN"
            trn_l1 = exp_l1 if is_exp else layer1
            trn_l2 = exp_l2 if is_exp else layer2
            trn_l3 = exp_l3 if is_exp else layer3
            use_nn_opp = any(opp_n)
            opp_factions = tuple(sorted({NATION_FACTION_8[c] for c in range(N_nat) if opp_n[c]})) if use_nn_opp else ()
            if active_snap is not None:
                opp_l1.load_state_dict(active_snap.l1); opp_l2.load_state_dict(active_snap.l2); opp_l3.load_state_dict(active_snap.l3)
            elif mode == "EXP_HARD":
                opp_l1.load_state_dict(exp_l1.state_dict()); opp_l2.load_state_dict(exp_l2.state_dict()); opp_l3.load_state_dict(exp_l3.state_dict())
            elif mode == "EXP_TRN":
                opp_l1.load_state_dict(layer1.state_dict()); opp_l2.load_state_dict(layer2.state_dict()); opp_l3.load_state_dict(layer3.state_dict())

            # Flush `l3_buf_main` cleanly with truncation BEFORE switching into an `EXP_TRN` update (zero trajectory stitching!)
            if is_exp and l3_buf_main["hobs"]:
                l3_buf_main["trunc"][-1].fill_(1.0)
                m_pre_bn = torch.from_numpy(env.get_macro_obs_all()).to(device).view(N_nat, B, Fm).transpose(0, 1)
                kl3_v, c3_v = _flush_l3(
                    l3_buf_main, layer3, l3_p_opt, l3_w_opt, l3_c_opt, ret_norm3,
                    hist_ring.buf, m_pre_bn, update >= args.l3_actor_start, kl_prior_cur,
                )
                if c3_v > 0:
                    last_kl3 = kl3_v; l3_flushes += 1
                l3_war_ticks_main = 0

            l3_buf = l3_buf_exp if is_exp else l3_buf_main
            train_n_t = torch.tensor(train_n, dtype=torch.bool, device=device)
            opp_n_t = torch.tensor(opp_n, dtype=torch.bool, device=device)
            bot_mask_val = sum((1 << c) for c in range(N_nat) if bot_n[c])
            bot_mask_np = np.full(B, bot_mask_val, dtype=np.uint8)
            bot_arch_np = np.random.randint(0, 5, size=(B, N_nat), dtype=np.uint8)

            # 1. Recorded 1936->1939.9 Peace Buildup for any peace envs (Pool A & Pool C; strict 0.0 shaping!)
            had_peace_ticks = False
            for _ in range(110):
                wc = env.get_war_clock()["war_active"]
                if np.all(wc == 1):
                    break
                had_peace_ticks = True
                m_all = torch.from_numpy(env.get_macro_obs_all()).to(device)  # [N*B, 160]
                all_bn = m_all.view(N_nat, B, Fm).transpose(0, 1)             # [B, N, 160]
                all_exp = all_bn.unsqueeze(0).expand(N_nat, B, N_nat, Fm).reshape(N_nat * B, N_nat, Fm)
                war_env_np = wc == 1
                war_all_np = np.tile(war_env_np, N_nat)
                h_prev = hist_ring.buf.clone()
                hi_prev = hist_ring.initialized.clone()
                h_all = hist_ring.push_and_get(m_all)
                if np.any(war_env_np):
                    war_all_t = torch.from_numpy(war_all_np).to(device)
                    hist_ring.buf[war_all_t] = h_prev[war_all_t]
                    hist_ring.initialized[war_all_t] = hi_prev[war_all_t]
                cd_cur = cd_ring.get()
                ms = env.get_macro_masks_all()
                fm_all = torch.from_numpy(ms["focus_mask"]).to(device)
                tm_all = torch.from_numpy(ms["tech_mask"]).to(device)
                dm_all = torch.from_numpy(ms["decision_mask"]).to(device)
                act_bn = torch.from_numpy(ms["active_mask"]).to(device)       # [B, N]

                p_bmode = "auto" if np.any(war_env_np) else "peace"
                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    rc, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, lla, lpg, v3 = trn_l3.act_grouped(
                        h_all, nid_all, fm_all, tm_all, dm_all, all_nations_obs=all_exp, op_cooldowns=cd_cur, branch_mode=p_bmode
                    )
                w_np = wm.float().cpu().numpy(); fa_np = fa.cpu().numpy(); ta_np = ta.cpu().numpy(); da_np = da.cpu().numpy()
                ex_np = exa.cpu().numpy(); so_np = soa.cpu().numpy(); ds_np = dsa.cpu().numpy()
                m2_np = m2a.cpu().numpy(); m3_np = m3a.cpu().numpy(); ll_np = lla.cpu().numpy()
                soa_eff, dsa_eff, m2_eff, m3_eff, lla_eff = soa.clone(), dsa.clone(), m2a.clone(), m3a.clone(), lla.clone()

                if use_nn_opp:
                    opp_rows = opp_n_t.repeat_interleave(B)
                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        _, owm, ofa, ota, oda, oex, oso, ods, om2, om3, oll, _, _ = opp_l3.act_grouped(
                            h_all[opp_rows], nid_all[opp_rows], fm_all[opp_rows], tm_all[opp_rows], dm_all[opp_rows],
                            op_cooldowns=cd_cur[opp_rows],
                        )
                    om_np = opp_rows.cpu().numpy()
                    w_np[om_np] = owm.float().cpu().numpy(); fa_np[om_np] = ofa.cpu().numpy(); ta_np[om_np] = ota.cpu().numpy()
                    da_np[om_np] = oda.cpu().numpy(); ex_np[om_np] = oex.cpu().numpy(); so_np[om_np] = oso.cpu().numpy()
                    ds_np[om_np] = ods.cpu().numpy(); m2_np[om_np] = om2.cpu().numpy(); m3_np[om_np] = om3.cpu().numpy()
                    ll_np[om_np] = oll.cpu().numpy()
                    soa_eff[opp_rows] = oso; dsa_eff[opp_rows] = ods; m2_eff[opp_rows] = om2
                    m3_eff[opp_rows] = om3; lla_eff[opp_rows] = oll
                # Isolate already-at-war envs (e.g. Pool B) from event/PP/Lend-Lease triggers & cooldown steps during peace ticks!
                war_env_np = wc == 1
                war_all_np = np.tile(war_env_np, N_nat)
                da_np[war_all_np] = 0; so_np[war_all_np] = 0; ds_np[war_all_np] = 0
                m2_np[war_all_np] = 0; m3_np[war_all_np] = 0; ll_np[war_all_np] = 0
                cd_prev = cd_ring.buf.clone()
                cd_ring.step_after_ops(soa_eff, dsa_eff, m2_eff, m3_eff, lla_eff)
                if np.any(war_env_np):
                    war_all_t = torch.from_numpy(war_all_np).to(device)
                    cd_ring.buf[war_all_t] = cd_prev[war_all_t]

                _apply_l3_all(env, w_np, fa_np, ta_np, da_np, ex_np, so_np, ds_np, m2_np, m3_np, ll_np, skip_mask=bot_mask_val, only_peace=True)
                for c in range(N_nat):
                    if bot_n[c]:
                        env.apply_macro_archetype(c, np.ascontiguousarray(bot_arch_np[:, c]), only_peace=True)
                env.step_peace_days(args.peace_tick_days)
                total_sim_hours += int(np.sum(wc == 0)) * args.peace_tick_days * 24

                p_mask = torch.from_numpy((wc == 0).astype(np.float32)).to(device)  # [B]
                act_m = (act_bn.transpose(0, 1).float() * train_n_t.float().unsqueeze(1)) * p_mask.unsqueeze(0)  # [N, B]
                l3_buf["hobs"].append(h_all.view(N_nat, B, layer3.max_hist, Fm))
                l3_buf["allobs"].append(all_bn)
                l3_buf["cd"].append(cd_cur.view(N_nat, B, 9))
                l3_buf["rc"].append(rc.view(N_nat, B, 17)); l3_buf["fa"].append(fa.view(N_nat, B))
                l3_buf["ta"].append(ta.view(N_nat, B)); l3_buf["da"].append(da.view(N_nat, B))
                l3_buf["exa"].append(exa.view(N_nat, B)); l3_buf["soa"].append(soa.view(N_nat, B))
                l3_buf["dsa"].append(dsa.view(N_nat, B)); l3_buf["m2a"].append(m2a.view(N_nat, B, 4))
                l3_buf["m3a"].append(m3a.view(N_nat, B, 2)); l3_buf["lla"].append(lla.view(N_nat, B))
                l3_buf["fm"].append(fm_all.view(N_nat, B, Nf)); l3_buf["tm"].append(tm_all.view(N_nat, B, Nt))
                l3_buf["dm"].append(dm_all.view(N_nat, B, Nd))
                l3_buf["lpg"].append(lpg.view(N_nat, B, 5)); l3_buf["val"].append(v3.view(N_nat, B))
                l3_buf["rew"].append(torch.zeros((N_nat, B), dtype=torch.float32, device=device))  # Strict 0.0 peace reward!
                l3_buf["term"].append(torch.zeros((N_nat, B), dtype=torch.float32, device=device))
                l3_buf["trunc"].append(torch.zeros((N_nat, B), dtype=torch.float32, device=device))
                l3_buf["actm"].append(act_m)
                l3_buf["iswar"].append(torch.zeros((N_nat, B), dtype=torch.bool, device=device))
                l3_buf["stepped"].append((p_mask > 0.5).unsqueeze(0).expand(N_nat, B).clone())

            # 2. Wartime L3 Macro Decision every `macro_interval` updates, OR after peace-to-war / empty buffer!
            if update == 1 or update % args.macro_interval == 0 or is_exp or had_peace_ticks or not l3_buf["hobs"]:
                m_all = torch.from_numpy(env.get_macro_obs_all()).to(device)
                all_bn = m_all.view(N_nat, B, Fm).transpose(0, 1)
                all_exp = all_bn.unsqueeze(0).expand(N_nat, B, N_nat, Fm).reshape(N_nat * B, N_nat, Fm)
                h_all = hist_ring.push_and_get(m_all)
                cd_cur = cd_ring.get()
                ms = env.get_macro_masks_all()
                fm_all = torch.from_numpy(ms["focus_mask"]).to(device)
                tm_all = torch.from_numpy(ms["tech_mask"]).to(device)
                dm_all = torch.from_numpy(ms["decision_mask"]).to(device)
                act_bn = torch.from_numpy(ms["active_mask"]).to(device)
                war_bn = torch.from_numpy(ms["at_war_mask"]).to(device)

                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    rc, wm, fa, ta, da, exa, soa, dsa, m2a, m3a, lla, lpg, v3 = trn_l3.act_grouped(
                        h_all, nid_all, fm_all, tm_all, dm_all, all_nations_obs=all_exp, op_cooldowns=cd_cur, branch_mode="auto"
                    )
                w_np = wm.float().cpu().numpy(); fa_np = fa.cpu().numpy(); ta_np = ta.cpu().numpy(); da_np = da.cpu().numpy()
                ex_np = exa.cpu().numpy(); so_np = soa.cpu().numpy(); ds_np = dsa.cpu().numpy()
                m2_np = m2a.cpu().numpy(); m3_np = m3a.cpu().numpy(); ll_np = lla.cpu().numpy()
                soa_eff, dsa_eff, m2_eff, m3_eff, lla_eff = soa.clone(), dsa.clone(), m2a.clone(), m3a.clone(), lla.clone()

                if use_nn_opp:
                    opp_rows = opp_n_t.repeat_interleave(B)
                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        _, owm, ofa, ota, oda, oex, oso, ods, om2, om3, oll, _, _ = opp_l3.act_grouped(
                            h_all[opp_rows], nid_all[opp_rows], fm_all[opp_rows], tm_all[opp_rows], dm_all[opp_rows],
                            op_cooldowns=cd_cur[opp_rows],
                        )
                    om_np = opp_rows.cpu().numpy()
                    w_np[om_np] = owm.float().cpu().numpy(); fa_np[om_np] = ofa.cpu().numpy(); ta_np[om_np] = ota.cpu().numpy()
                    da_np[om_np] = oda.cpu().numpy(); ex_np[om_np] = oex.cpu().numpy(); so_np[om_np] = oso.cpu().numpy()
                    ds_np[om_np] = ods.cpu().numpy(); m2_np[om_np] = om2.cpu().numpy(); m3_np[om_np] = om3.cpu().numpy()
                    ll_np[om_np] = oll.cpu().numpy()
                    soa_eff[opp_rows] = oso; dsa_eff[opp_rows] = ods; m2_eff[opp_rows] = om2
                    m3_eff[opp_rows] = om3; lla_eff[opp_rows] = oll
                cd_ring.step_after_ops(soa_eff, dsa_eff, m2_eff, m3_eff, lla_eff)

                _apply_l3_all(env, w_np, fa_np, ta_np, da_np, ex_np, so_np, ds_np, m2_np, m3_np, ll_np, skip_mask=bot_mask_val)

                act_m_w = act_bn.transpose(0, 1).float() * train_n_t.float().unsqueeze(1)
                l3_buf["hobs"].append(h_all.view(N_nat, B, layer3.max_hist, Fm))
                l3_buf["allobs"].append(all_bn)
                l3_buf["cd"].append(cd_cur.view(N_nat, B, 9))
                l3_buf["rc"].append(rc.view(N_nat, B, 17)); l3_buf["fa"].append(fa.view(N_nat, B))
                l3_buf["ta"].append(ta.view(N_nat, B)); l3_buf["da"].append(da.view(N_nat, B))
                l3_buf["exa"].append(exa.view(N_nat, B)); l3_buf["soa"].append(soa.view(N_nat, B))
                l3_buf["dsa"].append(dsa.view(N_nat, B)); l3_buf["m2a"].append(m2a.view(N_nat, B, 4))
                l3_buf["m3a"].append(m3a.view(N_nat, B, 2)); l3_buf["lla"].append(lla.view(N_nat, B))
                l3_buf["fm"].append(fm_all.view(N_nat, B, Nf)); l3_buf["tm"].append(tm_all.view(N_nat, B, Nt))
                l3_buf["dm"].append(dm_all.view(N_nat, B, Nd))
                l3_buf["lpg"].append(lpg.view(N_nat, B, 5)); l3_buf["val"].append(v3.view(N_nat, B))
                l3_buf["rew"].append(torch.zeros((N_nat, B), dtype=torch.float32, device=device))
                l3_buf["term"].append(torch.zeros((N_nat, B), dtype=torch.float32, device=device))
                l3_buf["trunc"].append(torch.zeros((N_nat, B), dtype=torch.float32, device=device))
                l3_buf["actm"].append(act_m_w)
                # Per-nation war flag: SOV stays `False` (`gamma=1.0`) until Barbarossa; USA until Dec 1941!
                l3_buf["iswar"].append(war_bn.transpose(0, 1) > 0)
                l3_buf["stepped"].append(torch.ones((N_nat, B), dtype=torch.bool, device=device))
                if is_exp:
                    l3_war_ticks_exp += 1
                else:
                    l3_war_ticks_main += 1

            # 3. Unified 8-Nation / 3-Faction Wartime Rollout (`T` steps of `step_hours`)
            #    When `use_async=True`, runs 2x(B/2) Double-Buffered Async CPU/GPU overlap (hiding 100% of Rust!)
            t_ro0 = time.perf_counter()
            op_idx = 0
            b2_rew.zero_(); b2_done.zero_()
            pfsp_score_t = torch.zeros((), dtype=torch.float32, device=device)
            n_train_nations = sum(train_n)

            if use_async and pins_ab is not None:
                bh = env.bh
                def _v3_h(t: torch.Tensor) -> torch.Tensor:
                    return t.view(3, bh, *t.shape[1:])

                obs_b.fill_pinned_compact_v5(env.halves[0], pins_ab[0])
                obs_b.fill_pinned_compact_v5(env.halves[1], pins_ab[1])
                mob_bn_ab = [
                    torch.from_numpy(env.halves[0].get_macro_obs_all()).to(device, non_blocking=True).view(N_nat, bh, Fm).transpose(0, 1),
                    torch.from_numpy(env.halves[1].get_macro_obs_all()).to(device, non_blocking=True).view(N_nat, bh, Fm).transpose(0, 1),
                ]
                ctx3_ab = [extract_ctx3_bn(mob_bn_ab[0]), extract_ctx3_bn(mob_bn_ab[1])]
                futs: list[concurrent.futures.Future | None] = [None, None]
                fut_meta: list[tuple[int, int] | None] = [None, None]

                def _step_half_bg(slot_i: int, af, sf, uf, bm_h, ba_h, l2_pkg, need_mob: bool):
                    h_env = env.halves[slot_i]
                    if l2_pkg is not None:
                        _apply_l2_all(h_env, l2_pkg[0], l2_pkg[1], l2_pkg[2], skip_mask=bot_mask_val)
                    res_h = h_env.step_multi_nation(af, sf, uf, bm_h, ba_h, True)
                    obs_b.fill_pinned_compact_v5(h_env, pins_ab[slot_i])
                    mob_out = h_env.get_macro_obs_all() if need_mob else None
                    return res_h, mob_out

                def _record_half_res(slot_i: int, t_rec: int, op_rec: int, res_h: dict) -> None:
                    nonlocal total_agent_steps, total_sim_hours
                    s0, s1 = slot_i * bh, (slot_i + 1) * bh
                    total_agent_steps += bh * n_train_nations
                    total_sim_hours += bh * args.step_hours
                    rn_h = torch.from_numpy(res_h["nation_rewards"][:, :N_nat]).to(device, non_blocking=True)
                    dn_h = torch.from_numpy(res_h["done"].astype(np.float32)).to(device, non_blocking=True)
                    dn_bn_h = dn_h.unsqueeze(-1).expand(bh, N_nat)
                    b1_rew[t_rec, s0:s1].copy_(rn_h)
                    b1_done[t_rec, s0:s1].copy_(dn_bn_h)
                    b2_rew[op_rec, s0:s1] += rn_h
                    b2_done[op_rec, s0:s1] = torch.maximum(b2_done[op_rec, s0:s1], dn_bn_h)
                    if l3_buf["rew"]:
                        l3_buf["rew"][-1][:, s0:s1] += rn_h.transpose(0, 1)
                        l3_buf["term"][-1][:, s0:s1] = torch.maximum(l3_buf["term"][-1][:, s0:s1], dn_bn_h.transpose(0, 1))
                    if active_snap is not None:
                        pfsp_score_t.add_(rn_h[:, train_n_t].mean() * 0.5)
                    dm_h = res_h["done"] == 1
                    if np.any(dm_h):
                        rm_full = np.zeros((N_nat, B), dtype=bool)
                        rm_full[:, s0:s1] = dm_h[None, :]
                        rm_t = torch.from_numpy(rm_full.reshape(-1)).to(device)
                        hist_ring.initialized[rm_t] = False
                        cd_ring.reset_mask(rm_t)

                for t in range(T):
                    op_cur = t // args.op_interval
                    do_l2 = (t % args.op_interval == 0)
                    need_mob_next = ((t + 1) % args.op_interval == 0) or (t == T - 1)
                    for slot in (0, 1):
                        if futs[slot] is not None:
                            res_h, mob_h = futs[slot].result()
                            futs[slot] = None
                            t_prev, op_prev = fut_meta[slot]
                            _record_half_res(slot, t_prev, op_prev, res_h)
                            if mob_h is not None:
                                mob_bn_ab[slot] = torch.from_numpy(mob_h).to(device, non_blocking=True).view(N_nat, bh, Fm).transpose(0, 1)
                                ctx3_ab[slot] = extract_ctx3_bn(mob_bn_ab[slot])
                        s0, s1 = slot * bh, (slot + 1) * bh
                        ob = obs_b.build_v5_8nation_pinned(pins_ab[slot])
                        mob_bn = mob_bn_ab[slot]
                        nf = ob["nation_flags"]
                        active_bn = (nf & 1) != 0
                        at_war_bn = (nf & 4) != 0
                        train_bn = train_n_t.unsqueeze(0) & active_bn & at_war_bn

                        l2_pkg = None
                        if do_l2:
                            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                rdir, rair, dm_sig, air_p, cp_a, lp2, v2 = trn_l2.act_all_nations(
                                    ob["actor_grid"], mob_bn,
                                    front_mask_3b=ob["front_mask_24x36"],
                                    global_critic_grid=ob["global_critic_grid"],
                                )
                            b2_ag[:, op_cur, s0:s1].copy_(_v3_h(ob["actor_grid"]))
                            b2_cg[op_cur, s0:s1].copy_(ob["global_critic_grid"])
                            b2_mob[op_cur, s0:s1].copy_(mob_bn)
                            b2_fm[:, op_cur, s0:s1].copy_(_v3_h(ob["front_mask_24x36"]))
                            b2_rdir[op_cur, s0:s1].copy_(rdir.float()); b2_rair[op_cur, s0:s1].copy_(rair.float())
                            b2_cp[op_cur, s0:s1].copy_(cp_a); b2_lp[op_cur, s0:s1].copy_(lp2.float()); b2_val[op_cur, s0:s1].copy_(v2.float())
                            b2_mask[op_cur, s0:s1].copy_(train_bn.float())

                            eff_dm = dm_sig.float().clone(); eff_ap = air_p.float().clone(); eff_cp = cp_a.clone()
                            if use_nn_opp:
                                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                    _, _, odm, oap, ocp, _, _ = opp_l2.act_all_nations(
                                        ob["actor_grid"], mob_bn, front_mask_3b=ob["front_mask_24x36"]
                                    )
                                for c in range(N_nat):
                                    if opp_n[c]:
                                        eff_dm[:, c] = odm[:, c].float(); eff_ap[:, c] = oap[:, c].float(); eff_cp[:, c] = ocp[:, c]
                            dir_state[s0:s1].copy_(eff_dm)
                            l2_pkg = (eff_dm.cpu().numpy(), eff_ap.cpu().numpy(), eff_cp.cpu().numpy())

                        ctx3_bn = ctx3_ab[slot]
                        dir_h = dir_state[s0:s1]
                        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            acts, sr_f, urg, lp1, v1, exm, has_u = trn_l1.act_all_nations(
                                ob["actor_grid"], ob["u_raw"], ob["nb_raw"], ob["u_cell"], ob["nb_cell"],
                                ob["unit_feats"], ob["unit_provs"], ob["unit_target_slot"], ob["unit_alive"],
                                ob["unit_nation"], ob["action_mask"], ob["side_id"], dir_h, ctx3_bn,
                                global_critic_grid=ob["global_critic_grid"], at_war_bn=at_war_bn.float(),
                                nb_hop2=ob["nb_hop2"], u_cell_hi=ob["u_cell_hi"], nb_cell_hi=ob["nb_cell_hi"],
                            )

                        b1_ag[:, t, s0:s1].copy_(_v3_h(ob["actor_grid"])); b1_cg[t, s0:s1].copy_(ob["global_critic_grid"])
                        b1_ur[:, t, s0:s1].copy_(_v3_h(ob["u_raw"])); b1_nr[:, t, s0:s1].copy_(_v3_h(ob["nb_raw"])); b1_nh2[:, t, s0:s1].copy_(_v3_h(ob["nb_hop2"]))
                        b1_uc[:, t, s0:s1].copy_(_v3_h(ob["u_cell"])); b1_nc[:, t, s0:s1].copy_(_v3_h(ob["nb_cell"]))
                        b1_uch[:, t, s0:s1].copy_(_v3_h(ob["u_cell_hi"])); b1_nch[:, t, s0:s1].copy_(_v3_h(ob["nb_cell_hi"]))
                        b1_uf[:, t, s0:s1].copy_(_v3_h(ob["unit_feats"])); b1_up[:, t, s0:s1].copy_(_v3_h(ob["unit_provs"]))
                        b1_ut[:, t, s0:s1].copy_(_v3_h(ob["unit_target_slot"])); b1_ua[:, t, s0:s1].copy_(_v3_h(ob["unit_alive"]))
                        b1_un[:, t, s0:s1].copy_(_v3_h(ob["unit_nation"])); b1_am[:, t, s0:s1].copy_(_v3_h(ob["action_mask"]))
                        b1_si[:, t, s0:s1].copy_(_v3_h(ob["side_id"]))
                        b1_dir[t, s0:s1].copy_(dir_h.to(torch.bfloat16)); b1_ctx[t, s0:s1].copy_(ctx3_bn)
                        b1_act[:, t, s0:s1].copy_(_v3_h(acts)); b1_sr[:, t, s0:s1].copy_(_v3_h(sr_f)); b1_exm[:, t, s0:s1].copy_(_v3_h(exm.to(torch.uint8)))
                        b1_lp[t, s0:s1].copy_(lp1.float()); b1_val[t, s0:s1].copy_(v1.float())
                        b1_mask[t, s0:s1].copy_((train_bn & has_u).float())
                        b1_war[t, s0:s1].copy_(at_war_bn.float())

                        eff_acts, eff_sr, eff_urg = acts, sr_f, urg
                        if use_nn_opp:
                            eff_acts = acts.clone(); eff_sr = sr_f.clone(); eff_urg = urg.clone()
                            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                for f_idx in opp_factions:
                                    sl = slice(f_idx * bh, (f_idx + 1) * bh)
                                    o_acts, o_sr, o_urg, _, _, _, _ = opp_l1.act_all_nations(
                                        ob["actor_grid"][sl], ob["u_raw"][sl], ob["nb_raw"][sl], ob["u_cell"][sl], ob["nb_cell"][sl],
                                        ob["unit_feats"][sl], ob["unit_provs"][sl], ob["unit_target_slot"][sl], ob["unit_alive"][sl],
                                        ob["unit_nation"][sl], ob["action_mask"][sl], ob["side_id"][sl], dir_h, ctx3_bn,
                                        nb_hop2=ob["nb_hop2"][sl], u_cell_hi=ob["u_cell_hi"][sl], nb_cell_hi=ob["nb_cell_hi"][sl],
                                        need_lp=False,
                                    )
                                    u_is_opp = opp_n_t[ob["unit_nation"][sl].long().clamp(0, N_nat - 1)]
                                    eff_acts[sl] = torch.where(u_is_opp, o_acts, acts[sl])
                                    eff_sr[sl] = torch.where(u_is_opp, o_sr, sr_f[sl])
                                    eff_urg[sl] = torch.where(u_is_opp, o_urg, urg[sl])

                        act_sr_h = torch.stack([obs_b.unpack_actions_v5(eff_acts, bh), obs_b.unpack_actions_v5(eff_sr, bh)], dim=0).cpu().numpy()
                        urg_h = obs_b.unpack_f32_v5(eff_urg, bh).cpu().numpy()
                        futs[slot] = env.pool.submit(
                            _step_half_bg, slot,
                            np.ascontiguousarray(act_sr_h[0]), np.ascontiguousarray(act_sr_h[1]), urg_h,
                            np.ascontiguousarray(bot_mask_np[s0:s1]), np.ascontiguousarray(bot_arch_np[s0:s1]),
                            l2_pkg, need_mob_next,
                        )
                        fut_meta[slot] = (t, op_cur)

                # Drain final step's async futures (also leaves `pins_ab` & `mob_bn_ab` ready for GAE bootstrap!)
                lv1_parts, lv2_parts = [], []
                for slot in (0, 1):
                    if futs[slot] is not None:
                        res_h, mob_h = futs[slot].result()
                        futs[slot] = None
                        t_prev, op_prev = fut_meta[slot]
                        _record_half_res(slot, t_prev, op_prev, res_h)
                        if mob_h is not None:
                            mob_bn_ab[slot] = torch.from_numpy(mob_h).to(device, non_blocking=True).view(N_nat, bh, Fm).transpose(0, 1)
                            ctx3_ab[slot] = extract_ctx3_bn(mob_bn_ab[slot])
                    ob_fh = obs_b.build_v5_8nation_pinned(pins_ab[slot])
                    mob_fh = mob_bn_ab[slot]
                    war_fh = ((ob_fh["nation_flags"] & 4) != 0).float()
                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        lv1_parts.append(trn_l1.critic_value_all_nations(ob_fh["global_critic_grid"], ctx3_ab[slot], war_fh).float().clone())
                        lv2_parts.append(trn_l2.critic_net.forward_all_nations(ob_fh["global_critic_grid"], trn_l2._critic_ctx(mob_fh)).float().clone())
                lv1 = torch.cat(lv1_parts, dim=0)
                lv2 = torch.cat(lv2_parts, dim=0)
                if active_snap is not None and focus_fac >= 0:
                    league.record_outcome(active_snap, focus_fac, float(pfsp_score_t.item()))
            else:
                def _v3(t: torch.Tensor) -> torch.Tensor:
                    return t.view(3, B, *t.shape[1:])

                for t in range(T):
                    obs_b.fill_pinned_compact_v5(env, pinned_c5)
                    ob = obs_b.build_v5_8nation_pinned(pinned_c5)
                    mob_bn = torch.from_numpy(env.get_macro_obs_all()).to(device).view(N_nat, B, Fm).transpose(0, 1)
                    nf = ob["nation_flags"]
                    active_bn = (nf & 1) != 0
                    at_war_bn = (nf & 4) != 0
                    train_bn = train_n_t.unsqueeze(0) & active_bn & at_war_bn

                    if t % args.op_interval == 0:
                        op_idx = t // args.op_interval
                        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            rdir, rair, dm_sig, air_p, cp_a, lp2, v2 = trn_l2.act_all_nations(
                                ob["actor_grid"], mob_bn,
                                front_mask_3b=ob["front_mask_24x36"],
                                global_critic_grid=ob["global_critic_grid"],
                            )
                        b2_ag[:, op_idx].copy_(_v3(ob["actor_grid"]))
                        b2_cg[op_idx].copy_(ob["global_critic_grid"])
                        b2_mob[op_idx].copy_(mob_bn)
                        b2_fm[:, op_idx].copy_(_v3(ob["front_mask_24x36"]))
                        b2_rdir[op_idx].copy_(rdir.float()); b2_rair[op_idx].copy_(rair.float())
                        b2_cp[op_idx].copy_(cp_a); b2_lp[op_idx].copy_(lp2.float()); b2_val[op_idx].copy_(v2.float())
                        b2_mask[op_idx].copy_(train_bn.float())

                        eff_dm = dm_sig.float().clone()
                        eff_ap = air_p.float().clone()
                        eff_cp = cp_a.clone()
                        if use_nn_opp:
                            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                _, _, odm, oap, ocp, _, _ = opp_l2.act_all_nations(
                                    ob["actor_grid"], mob_bn, front_mask_3b=ob["front_mask_24x36"]
                                )
                            for c in range(N_nat):
                                if opp_n[c]:
                                    eff_dm[:, c] = odm[:, c].float()
                                    eff_ap[:, c] = oap[:, c].float()
                                    eff_cp[:, c] = ocp[:, c]
                        dir_state.copy_(eff_dm)
                        dp_np = eff_dm.cpu().numpy(); ap_np = eff_ap.cpu().numpy(); cp_np = eff_cp.cpu().numpy()
                        _apply_l2_all(env, dp_np, ap_np, cp_np, skip_mask=bot_mask_val)

                    ctx3_bn = extract_ctx3_bn(mob_bn)
                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        acts, sr_f, urg, lp1, v1, exm, has_u = trn_l1.act_all_nations(
                            ob["actor_grid"], ob["u_raw"], ob["nb_raw"], ob["u_cell"], ob["nb_cell"],
                            ob["unit_feats"], ob["unit_provs"], ob["unit_target_slot"], ob["unit_alive"],
                            ob["unit_nation"], ob["action_mask"], ob["side_id"], dir_state, ctx3_bn,
                            global_critic_grid=ob["global_critic_grid"], at_war_bn=at_war_bn.float(),
                            nb_hop2=ob["nb_hop2"], u_cell_hi=ob["u_cell_hi"], nb_cell_hi=ob["nb_cell_hi"],
                        )

                    b1_ag[:, t].copy_(_v3(ob["actor_grid"])); b1_cg[t].copy_(ob["global_critic_grid"])
                    b1_ur[:, t].copy_(_v3(ob["u_raw"])); b1_nr[:, t].copy_(_v3(ob["nb_raw"])); b1_nh2[:, t].copy_(_v3(ob["nb_hop2"]))
                    b1_uc[:, t].copy_(_v3(ob["u_cell"])); b1_nc[:, t].copy_(_v3(ob["nb_cell"]))
                    b1_uch[:, t].copy_(_v3(ob["u_cell_hi"])); b1_nch[:, t].copy_(_v3(ob["nb_cell_hi"]))
                    b1_uf[:, t].copy_(_v3(ob["unit_feats"])); b1_up[:, t].copy_(_v3(ob["unit_provs"]))
                    b1_ut[:, t].copy_(_v3(ob["unit_target_slot"])); b1_ua[:, t].copy_(_v3(ob["unit_alive"]))
                    b1_un[:, t].copy_(_v3(ob["unit_nation"])); b1_am[:, t].copy_(_v3(ob["action_mask"]))
                    b1_si[:, t].copy_(_v3(ob["side_id"]))
                    b1_dir[t].copy_(dir_state.to(torch.bfloat16)); b1_ctx[t].copy_(ctx3_bn)
                    b1_act[:, t].copy_(_v3(acts)); b1_sr[:, t].copy_(_v3(sr_f)); b1_exm[:, t].copy_(_v3(exm.to(torch.uint8)))
                    b1_lp[t].copy_(lp1.float()); b1_val[t].copy_(v1.float())
                    b1_mask[t].copy_((train_bn & has_u).float())
                    b1_war[t].copy_(at_war_bn.float())

                    eff_acts, eff_sr, eff_urg = acts, sr_f, urg
                    if use_nn_opp:
                        eff_acts = acts.clone(); eff_sr = sr_f.clone(); eff_urg = urg.clone()
                        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            for f_idx in opp_factions:
                                sl = slice(f_idx * B, (f_idx + 1) * B)
                                o_acts, o_sr, o_urg, _, _, _, _ = opp_l1.act_all_nations(
                                    ob["actor_grid"][sl], ob["u_raw"][sl], ob["nb_raw"][sl], ob["u_cell"][sl], ob["nb_cell"][sl],
                                    ob["unit_feats"][sl], ob["unit_provs"][sl], ob["unit_target_slot"][sl], ob["unit_alive"][sl],
                                    ob["unit_nation"][sl], ob["action_mask"][sl], ob["side_id"][sl], dir_state, ctx3_bn,
                                    nb_hop2=ob["nb_hop2"][sl], u_cell_hi=ob["u_cell_hi"][sl], nb_cell_hi=ob["nb_cell_hi"][sl],
                                    need_lp=False,
                                )
                                u_is_opp = opp_n_t[ob["unit_nation"][sl].long().clamp(0, N_nat - 1)]
                                eff_acts[sl] = torch.where(u_is_opp, o_acts, acts[sl])
                                eff_sr[sl] = torch.where(u_is_opp, o_sr, sr_f[sl])
                                eff_urg[sl] = torch.where(u_is_opp, o_urg, urg[sl])

                    act_sr_f = torch.stack([obs_b.unpack_actions_v5(eff_acts, B), obs_b.unpack_actions_v5(eff_sr, B)], dim=0).cpu().numpy()
                    urg_full = obs_b.unpack_f32_v5(eff_urg, B).cpu().numpy()
                    res = env.step_multi_nation(np.ascontiguousarray(act_sr_f[0]), np.ascontiguousarray(act_sr_f[1]), urg_full, bot_mask_np, bot_arch_np, True)

                    total_agent_steps += B * n_train_nations
                    total_sim_hours += B * args.step_hours
                    rn_step = torch.from_numpy(res["nation_rewards"][:, :N_nat]).to(device)
                    dn_env = torch.from_numpy(res["done"].astype(np.float32)).to(device)
                    dn_bn = dn_env.unsqueeze(-1).expand(B, N_nat)

                    b1_rew[t].copy_(rn_step); b1_done[t].copy_(dn_bn)
                    b2_rew[op_idx] += rn_step
                    b2_done[op_idx] = torch.maximum(b2_done[op_idx], dn_bn)
                    if l3_buf["rew"]:
                        l3_buf["rew"][-1] += rn_step.transpose(0, 1)
                        l3_buf["term"][-1] = torch.maximum(l3_buf["term"][-1], dn_bn.transpose(0, 1))
                    if active_snap is not None:
                        pfsp_score_t += rn_step[:, train_n_t].mean()

                    dm_np = res["done"] == 1
                    if np.any(dm_np):
                        rm = torch.from_numpy(np.tile(dm_np, N_nat)).to(device)
                        hist_ring.initialized[rm] = False
                        cd_ring.reset_mask(rm)

                if active_snap is not None and focus_fac >= 0:
                    league.record_outcome(active_snap, focus_fac, float(pfsp_score_t.item()))

                obs_b.fill_pinned_compact_v5(env, pinned_c5)
                ob_f = obs_b.build_v5_8nation_pinned(pinned_c5)
                mob_f_bn = torch.from_numpy(env.get_macro_obs_all()).to(device).view(N_nat, B, Fm).transpose(0, 1)
                war_f_bn = ((ob_f["nation_flags"] & 4) != 0).float()
                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    lv1 = trn_l1.critic_value_all_nations(ob_f["global_critic_grid"], extract_ctx3_bn(mob_f_bn), war_f_bn).float()
                    lv2 = trn_l2.critic_net.forward_all_nations(ob_f["global_critic_grid"], trn_l2._critic_ctx(mob_f_bn)).float()

            # 4. PPO Update Layer 1 (Triton-compiled 3-Faction Shared FPN + 1xB Global Critic, strictly masked by `b1_mask`)
            dt_ro = time.perf_counter() - t_ro0
            t_p10 = time.perf_counter()

            rn1 = exp_rn1 if is_exp else ret_norm1
            a1_opt = exp_l1_a_opt if is_exp else l1_a_opt
            c1_opt = exp_l1_c_opt if is_exp else l1_c_opt
            # Denormalize Critic predictions to exact raw reward scale before GAE!
            adv1, ret1 = compute_gae_3d(b1_rew, rn1.denormalize(b1_val), b1_done, rn1.denormalize(lv1), 0.995, 0.95)
            m1_valid = b1_mask > 0.5
            if bool(m1_valid.any().item()):
                _popart_update(rn1, ret1[m1_valid], trn_l1.critic_net.head[-1])
                ret1_n = rn1.normalize(ret1).reshape(T * B, N_nat)
                adv1_v = adv1[m1_valid]
                adv1_f = ((adv1 - adv1_v.mean()) / (adv1_v.std(unbiased=False) + 1e-8)).reshape(T * B, N_nat)
            else:
                ret1_n = ret1.reshape(T * B, N_nat); adv1_f = adv1.reshape(T * B, N_nat)

            N1 = T * B
            f_ag = b1_ag.reshape(3, N1, H, W, C_ag); f_cg = b1_cg.reshape(N1, H, W, 24)
            f_ur = b1_ur.reshape(3, N1, U_f, Fp); f_nr = b1_nr.reshape(3, N1, U_f, D, Fp); f_nh2 = b1_nh2.reshape(3, N1, U_f, D, 6)
            f_uc = b1_uc.reshape(3, N1, U_f); f_nc = b1_nc.reshape(3, N1, U_f, D)
            f_uch = b1_uch.reshape(3, N1, U_f); f_nch = b1_nch.reshape(3, N1, U_f, D)
            f_uf = b1_uf.reshape(3, N1, U_f, Fu); f_up = b1_up.reshape(3, N1, U_f)
            f_ut = b1_ut.reshape(3, N1, U_f); f_ua = b1_ua.reshape(3, N1, U_f); f_un = b1_un.reshape(3, N1, U_f)
            f_am = b1_am.reshape(3, N1, U_f, A); f_si = b1_si.reshape(3, N1)
            f_dir = b1_dir.reshape(N1, N_nat, 4, 24, 36); f_ctx = b1_ctx.reshape(N1, N_nat, 3)
            f_act = b1_act.reshape(3, N1, U_f); f_sr = b1_sr.reshape(3, N1, U_f); f_exm = b1_exm.reshape(3, N1, U_f)
            f_olp = b1_lp.reshape(N1, N_nat); f_msk = b1_mask.reshape(N1, N_nat); f_war = b1_war.reshape(N1, N_nat)

            trn_l1.train()
            l1_eval_fn = l1_eval_exp if is_exp else l1_eval_main
            kl1_m = ent1_m = cnt1 = 0.0
            stop1 = False
            mb1_sz = min(args.minibatch_envs, N1)
            ub1 = max(2, min(args.micro_batch_envs, mb1_sz))
            for _ in range(args.epochs):
                if stop1:
                    break
                perm = torch.randperm(N1, device=device)
                for s in range(0, N1, mb1_sz):
                    mb_full = perm[s : s + mb1_sz]; m_full = mb_full.shape[0]
                    a1_opt.zero_grad(set_to_none=True); c1_opt.zero_grad(set_to_none=True)
                    mb_kl_t = torch.zeros((), dtype=torch.float32, device=device)
                    mb_ent_t = torch.zeros((), dtype=torch.float32, device=device)
                    mb_valid_w = torch.zeros((), dtype=torch.float32, device=device)
                    for ms0 in range(0, m_full, ub1):
                        mb = mb_full[ms0 : ms0 + ub1]
                        m_b = mb.shape[0]
                        msk_u = f_msk[mb]
                        w_frac = float(m_b) / float(m_full)
                        def _u3(x: torch.Tensor) -> torch.Tensor:
                            return x[:, mb].reshape(3 * m_b, *x.shape[2:])
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            nlp, ent, vp, _ = l1_eval_fn(
                                _u3(f_ag), f_cg[mb], _u3(f_ur), _u3(f_nr), _u3(f_uc), _u3(f_nc),
                                _u3(f_uf), _u3(f_up), _u3(f_ut), _u3(f_ua), _u3(f_un), _u3(f_am), _u3(f_si),
                                f_dir[mb], f_ctx[mb], _u3(f_act), _u3(f_sr), _u3(f_exm),
                                at_war_bn=f_war[mb], nb_hop2=_u3(f_nh2), u_cell_hi=_u3(f_uch), nb_cell_hi=_u3(f_nch),
                            )
                        msk_sum = msk_u.sum()
                        has_m = (msk_sum >= 0.5).float()
                        denom = msk_sum.clamp_min(1.0)
                        lr_d = (nlp.float() - f_olp[mb]).clamp(-8.0, 8.0)
                        ratio = lr_d.exp()
                        kl_t = (((ratio - 1.0) - lr_d) * msk_u).sum().detach() / denom
                        ent_mean = (ent.float() * msk_u).sum() / denom
                        ent_base = 0.006 - 0.004 * prog
                        ent_coef = torch.where(ent_mean.detach() < 0.40, 0.025, ent_base)
                        pg = -(torch.min(adv1_f[mb] * ratio, adv1_f[mb] * ratio.clamp(0.85, 1.15)) * msk_u).sum() / denom
                        vf = 0.5 * (F.smooth_l1_loss(vp.float(), ret1_n[mb], beta=2.0, reduction="none") * msk_u).sum() / denom
                        ((pg - ent_coef * ent_mean + vf) * (w_frac * has_m)).backward()
                        mb_kl_t += kl_t * (w_frac * has_m)
                        mb_ent_t += ent_mean.detach() * (w_frac * has_m)
                        mb_valid_w += has_m
                    mb_kl = float(mb_kl_t.item()); mb_ent = float(mb_ent_t.item()); valid_any = float(mb_valid_w.item()) > 0.5
                    if (not valid_any) or (not math.isfinite(mb_kl)):
                        a1_opt.zero_grad(set_to_none=True); c1_opt.zero_grad(set_to_none=True); continue
                    if mb_kl > 0.028:
                        a1_opt.zero_grad(set_to_none=True); c1_opt.zero_grad(set_to_none=True)
                        stop1 = True; break
                    nn.utils.clip_grad_norm_(exp_l1_a_params if is_exp else l1_a_params, 0.5)
                    nn.utils.clip_grad_norm_(exp_l1_c_params if is_exp else l1_c_params, 0.5)
                    a1_opt.step(); c1_opt.step()
                    kl1_m += mb_kl; ent1_m += mb_ent; cnt1 += 1.0

            # 5. PPO Update Layer 2 (3-Faction Shared Transformer + 8-Nation FiLM + 1xB Global Critic)
            dt_p1 = time.perf_counter() - t_p10
            t_p20 = time.perf_counter()
            rn2 = exp_rn2 if is_exp else ret_norm2
            a2_opt = exp_l2_a_opt if is_exp else l2_a_opt
            c2_opt = exp_l2_c_opt if is_exp else l2_c_opt
            # Denormalize Critic predictions to exact raw reward scale before GAE!
            adv2, ret2 = compute_gae_3d(b2_rew, rn2.denormalize(b2_val), b2_done, rn2.denormalize(lv2), 0.995, 0.95)
            m2_valid = b2_mask > 0.5
            if bool(m2_valid.any().item()):
                _popart_update(rn2, ret2[m2_valid], trn_l2.critic_net.head[-1])
                ret2_n = rn2.normalize(ret2).reshape(T_op * B, N_nat)
                adv2_v = adv2[m2_valid]
                adv2_f = ((adv2 - adv2_v.mean()) / (adv2_v.std(unbiased=False) + 1e-8)).reshape(T_op * B, N_nat)
            else:
                ret2_n = ret2.reshape(T_op * B, N_nat); adv2_f = adv2.reshape(T_op * B, N_nat)

            N2 = T_op * B
            f2_ag = b2_ag.reshape(3, N2, H, W, C_ag); f2_cg = b2_cg.reshape(N2, H, W, 24)
            f2_mob = b2_mob.reshape(N2, N_nat, Fm); f2_fm = b2_fm.reshape(3, N2, 24, 36)
            f2_rdir = b2_rdir.reshape(N2, N_nat, 4, 24, 36); f2_rair = b2_rair.reshape(N2, N_nat, R)
            f2_cp = b2_cp.reshape(N2, N_nat, 6); f2_olp = b2_lp.reshape(N2, N_nat); f2_msk = b2_mask.reshape(N2, N_nat)

            trn_l2.train()
            l2_eval_fn = l2_eval_exp if is_exp else l2_eval_main
            kl2_m = cnt2 = 0.0
            stop2 = False
            mb2_sz = min(64, N2); ub2 = max(2, min(args.micro_batch_envs, mb2_sz))
            for _ in range(args.epochs):
                if stop2:
                    break
                perm = torch.randperm(N2, device=device)
                for s in range(0, N2, mb2_sz):
                    mb_full = perm[s : s + mb2_sz]; m_full = mb_full.shape[0]
                    c2_opt.zero_grad(set_to_none=True)
                    if update >= args.l2_actor_start:
                        a2_opt.zero_grad(set_to_none=True)
                    mb_kl2_t = torch.zeros((), dtype=torch.float32, device=device)
                    mb_v2_t = torch.zeros((), dtype=torch.float32, device=device)
                    for ms0 in range(0, m_full, ub2):
                        mb = mb_full[ms0 : ms0 + ub2]; m_b = mb.shape[0]
                        msk_u = f2_msk[mb]
                        wf = float(m_b) / float(m_full)
                        ag_in = f2_ag[:, mb].reshape(3 * m_b, H, W, C_ag)
                        fm_in = f2_fm[:, mb].reshape(3 * m_b, 24, 36)
                        if update >= args.l2_actor_start:
                            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                nlp, ent, vp = l2_eval_fn(
                                    ag_in, f2_cg[mb], f2_mob[mb], f2_rdir[mb], f2_rair[mb], f2_cp[mb], front_mask_3b=fm_in
                                )
                        else:
                            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                vp = trn_l2.critic_net.forward_all_nations(f2_cg[mb], trn_l2._critic_ctx(f2_mob[mb]))
                        msk_sum = msk_u.sum()
                        has_m = (msk_sum >= 0.5).float()
                        denom = msk_sum.clamp_min(1.0)
                        vf = 0.5 * (F.smooth_l1_loss(vp.float(), ret2_n[mb], beta=2.0, reduction="none") * msk_u).sum() / denom
                        if update >= args.l2_actor_start:
                            lr_d = (nlp.float() - f2_olp[mb]).clamp(-6.0, 6.0)
                            ratio = lr_d.exp()
                            kl_t = (((ratio - 1.0) - lr_d) * msk_u).sum().detach() / denom
                            pg = -(torch.min(adv2_f[mb] * ratio, adv2_f[mb] * ratio.clamp(0.85, 1.15)) * msk_u).sum() / denom
                            ent_m = (ent.float() * msk_u).sum() / denom
                            ((pg - 0.008 * ent_m + vf) * (wf * has_m)).backward()
                            mb_kl2_t += kl_t * (wf * has_m)
                        else:
                            (vf * (wf * has_m)).backward()
                        mb_v2_t += has_m
                    mb_kl2 = float(mb_kl2_t.item()); did2 = float(mb_v2_t.item()) > 0.5
                    if (not did2) or (update >= args.l2_actor_start and not math.isfinite(mb_kl2)):
                        c2_opt.zero_grad(set_to_none=True)
                        if update >= args.l2_actor_start:
                            a2_opt.zero_grad(set_to_none=True)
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

            # 6. 3-Era Pool Cycling with EXACT Time-Limit Bootstrap vs Terminal Done + L3 5-Group Flush!
            dt_p2 = time.perf_counter() - t_p20
            war_u_a += 1; war_u_b += 1; war_u_c += 1
            hit_a = args.deep_cycle_updates > 0 and war_u_a >= args.deep_cycle_updates
            hit_b = args.barb_cycle_updates > 0 and war_u_b >= args.barb_cycle_updates and (pB[1] > pB[0])
            hit_c = args.early_cycle_updates > 0 and war_u_c >= args.early_cycle_updates and (pC[1] > pC[0])

            for buf_i in (l3_buf_main, l3_buf_exp):
                if buf_i["trunc"]:
                    if hit_a: buf_i["trunc"][-1][:, pA[0]:pA[1]] = 1.0
                    if hit_b: buf_i["trunc"][-1][:, pB[0]:pB[1]] = 1.0
                    if hit_c: buf_i["trunc"][-1][:, pC[0]:pC[1]] = 1.0

            m_next_bn = torch.from_numpy(env.get_macro_obs_all()).to(device).view(N_nat, B, Fm).transpose(0, 1)
            if (hit_a or hit_b or hit_c or l3_war_ticks_main >= args.l3_flush_war_steps) and l3_buf_main["hobs"]:
                kl3_v, c3_v = _flush_l3(
                    l3_buf_main, layer3, l3_p_opt, l3_w_opt, l3_c_opt, ret_norm3,
                    hist_ring.buf, m_next_bn, update >= args.l3_actor_start, kl_prior_cur,
                )
                if c3_v > 0:
                    last_kl3 = kl3_v; l3_flushes += 1
                l3_war_ticks_main = 0
            if (is_exp or hit_a or hit_b or hit_c or l3_war_ticks_exp >= 4) and l3_buf_exp["hobs"]:
                _flush_l3(
                    l3_buf_exp, exp_l3, exp_l3_p_opt, exp_l3_w_opt, exp_l3_c_opt, exp_rn3,
                    hist_ring.buf, m_next_bn, update >= args.l3_actor_start, 0.0,
                )
                l3_war_ticks_exp = 0

            if not is_exp:
                main_steps_done += 1
                tau_cur = min(args.ema_tau, 1.0 - 1.0 / (main_steps_done + 10.0))
                update_ema(ema_l1, layer1, tau_cur)
                update_ema(ema_l2, layer2, tau_cur)
                update_ema(ema_l3, layer3, tau_cur)

            # Cycle Pool B FIRST while Pool A & Pool C are still at war (so `step_peace_days` isolates Pool B!)
            if hit_b:
                war_u_b = 0; gens_b += 1
                prepare_pool_b_barbarossa(env, pB[0], pB[1], ema_l3, hist_ring, cd_ring, device, peace_tick_days=args.peace_tick_days)
                budgets[pB[0]:pB[1]] = sample_v5_budgets(pB[1] - pB[0], N_nat, args.brain_frac)
                env.set_micro_budget_all(budgets)
            if hit_a:
                war_u_a = 0; gens_a += 1
                env.reset_range(pA[0], pA[1], 0, 0)
                budgets[pA[0]:pA[1]] = sample_v5_budgets(pA[1] - pA[0], N_nat, args.brain_frac)
                env.set_micro_budget_all(budgets)
                rm = torch.zeros((N_nat, B), dtype=torch.bool, device=device); rm[:, pA[0]:pA[1]] = True
                hist_ring.initialized[rm.reshape(-1)] = False; cd_ring.reset_mask(rm.reshape(-1))
            if hit_c:
                war_u_c = 0; gens_c += 1
                env.reset_range(pC[0], pC[1], 0, 0)
                budgets[pC[0]:pC[1]] = sample_v5_budgets(pC[1] - pC[0], N_nat, args.brain_frac)
                env.set_micro_budget_all(budgets)
                rm = torch.zeros((N_nat, B), dtype=torch.bool, device=device); rm[:, pC[0]:pC[1]] = True
                hist_ring.initialized[rm.reshape(-1)] = False; cd_ring.reset_mask(rm.reshape(-1))

            last_update_done = update
            cur_elapsed_s = prior_elapsed_s + (time.perf_counter() - t_global)

            if update % args.snapshot_every == 0:
                snap_p = snap_dir / f"{args.run_name}_u{update:04d}.pt"
                _save_ckpt(snap_p, update, best_score, ema_l1, ema_l2, ema_l3)
                sn = league.add_snapshot(update, f"v5_u{update}", ema_l1, ema_l2, ema_l3, ckpt_path=str(snap_p))
                print(f"  [League] Added V5 EMA Snapshot #{sn.snap_id} ({sn.tag}) | pool={len(league.snapshots)} | modes={league_counts}", flush=True)
            if update % args.exploiter_reset_every == 0:
                for lst in l3_buf_exp.values():
                    lst.clear()
                _sync_exploiter_from_main(ema_l1, ema_l2, ema_l3)
                print(f"  [League] Re-forked 3-Faction Full-Stack Exploiter (actor=EMA, critic+PopArt=Main, opts cleared) @ update {update}", flush=True)

            dt_u = time.perf_counter() - t_u0
            sps = (T * B * n_train_nations) / max(dt_u, 1e-6)
            vram = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            if update == start_update or (args.log_every > 0 and update % args.log_every == 0) or update == args.updates:
                tel = env.get_v5_telemetry()
                el_min = cur_elapsed_s / 60.0
                print(
                    f"[Upd {update:04d} {el_min:5.1f}m] {mode:13s} | {dt_u:4.2f}s (ro={dt_ro:.2f} p1={dt_p1:.2f} p2={dt_p2:.2f}) SPS={sps:5.0f} VRAM={vram:4.1f}G klP={kl_prior_cur:.3f} lr={lr_mult:.2f} | "
                    f"L1(k={kl1_m/max(cnt1,1):.4f} e={ent1_m/max(cnt1,1):.2f}) L2(k={kl2_m/max(cnt2,1):.4f}) L3(k={last_kl3:.4f} f={l3_flushes}) | "
                    f"Yr={tel['cur_year'].mean():.2f} Barb={tel['barbarossa_active'].mean()*100:3.0f}% USA={tel['entered_war'][:,6].mean()*100:3.0f}% "
                    f"LL={tel['lend_lease_recv'].sum(1).mean()/1e3:4.1f}k gA/B/C={gens_a}/{gens_b}/{gens_c}",
                    flush=True,
                )

            if args.state_every > 0 and update % args.state_every == 0:
                _save_trainer_state(update, cur_elapsed_s)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            yr_post = _check_yield()
            if yr_post:
                yielded_cleanly = True
                yield_reason = yr_post
                break

            if args.eval_every > 0 and (update % args.eval_every == 0 or update == args.updates):
                last_eval_upd = update
                ev_ax_bot = eval_v5_comprehensive(eval_env, obs_b, ema_l1, ema_l2, ema_l3, device, use_bf16, 1.0, args.eval_war_days, False, bot_faction=1)
                ev_al_bot = eval_v5_comprehensive(eval_env, obs_b, ema_l1, ema_l2, ema_l3, device, use_bf16, 1.0, args.eval_war_days, True, bot_faction=0)
                ev_barb_sp = eval_v5_comprehensive(eval_env, obs_b, ema_l1, ema_l2, ema_l3, device, use_bf16, 1.0, args.eval_war_days, True, bot_faction=None)
                comb = (
                    0.50 * ev_ax_bot["axis_rew"]
                    + 0.25 * (ev_al_bot["allies_rew"] + ev_al_bot["comintern_rew"])
                    + 0.25 * (ev_barb_sp["axis_rew"] + ev_barb_sp["allies_rew"] + ev_barb_sp["comintern_rew"])
                )
                is_best = comb >= best_score
                _save_ckpt(ckpt_dir / f"{args.run_name}_latest.pt", update, comb, ema_l1, ema_l2, ema_l3)
                if is_best:
                    best_score = comb
                    _save_ckpt(ckpt_dir / f"{args.run_name}_best.pt", update, comb, ema_l1, ema_l2, ema_l3)
                cur_elapsed_s = prior_elapsed_s + (time.perf_counter() - t_global)
                _save_trainer_state(update, cur_elapsed_s)
                el_min = cur_elapsed_s / 60.0
                print(
                    f"  >>> [MEGA v5 EMA EVAL @ Upd {update:04d} | {el_min:.1f}m | simH={total_sim_hours/1e6:.2f}M]\n"
                    f"      Early(vs Allied Bot): Ax={ev_ax_bot['axis_rew']:+6.1f} FRA_cap={ev_ax_bot['fra_cap_pct']:.0f}% CIV(36-39)={ev_ax_bot['p36_civ']:.0f}/{ev_ax_bot['p37_civ']:.0f}/{ev_ax_bot['p38_civ']:.0f}/{ev_ax_bot['p39_civ']:.0f}%\n"
                    f"      Barb41(vs Axis Bot) : Al={ev_al_bot['allies_rew']:+6.1f} Co={ev_al_bot['comintern_rew']:+6.1f} VP%={ev_al_bot['fac_vp']} Enc={ev_al_bot['fac_enc']}\n"
                    f"      Barb41(3-Fac SP)    : Rew[Ax/Al/Co]={ev_barb_sp['axis_rew']:+.1f}/{ev_barb_sp['allies_rew']:+.1f}/{ev_barb_sp['comintern_rew']:+.1f} "
                    f"VP%={ev_barb_sp['fac_vp']} Barb={ev_barb_sp['barb_pct']:.0f}% USA={ev_barb_sp['usa_pct']:.0f}% LL={ev_barb_sp['ll_ic']/1e3:.1f}k "
                    f"MIL[GER/ITA/ENG/USA/SOV]={ev_barb_sp['mil_8'][0]:.0f}/{ev_barb_sp['mil_8'][1]:.0f}/{ev_barb_sp['mil_8'][3]:.0f}/{ev_barb_sp['mil_8'][6]:.0f}/{ev_barb_sp['mil_8'][7]:.0f} "
                    f"{'*NEW BEST*' if is_best else ''}",
                    flush=True,
                )
                if log_fp is not None:
                    log_fp.write(json.dumps({
                        "event": "eval", "update": update, "elapsed_min": round(el_min, 2),
                        "total_sim_hours": total_sim_hours, "total_agent_steps": total_agent_steps,
                        "kl_prior": round(kl_prior_cur, 5), "gens": [gens_a, gens_b, gens_c],
                        "combined_score": round(comb, 2), "is_best": is_best,
                        "early_vs_bot": ev_ax_bot, "barb_vs_axis_bot": ev_al_bot, "barb_3fac_sp": ev_barb_sp,
                    }) + "\n")
                    log_fp.flush()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        final_elapsed_s = prior_elapsed_s + (time.perf_counter() - t_global)
        if warmstart_done:
            if last_update_done > 0 and last_eval_upd != last_update_done:
                _save_ckpt(ckpt_dir / f"{args.run_name}_latest.pt", last_update_done, best_score, ema_l1, ema_l2, ema_l3)
            _save_trainer_state(last_update_done, final_elapsed_s)
    finally:
        if warmstart_done:
            _save_ckpt(ckpt_dir / f"{args.run_name}_exploiter.pt", last_update_done, best_score, exp_l1, exp_l2, exp_l3)
        if log_fp is not None:
            log_fp.close()
        if use_async:
            env.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    total_min = (prior_elapsed_s + (time.perf_counter() - t_global)) / 60.0
    if yielded_cleanly:
        print(
            f"\n[MEGA v5] Yielded cleanly ({yield_reason}) at update {last_update_done} "
            f"(elapsed={total_min:.1f}m, agent_steps={total_agent_steps:,}, state={state_ckpt_path}).",
            flush=True,
        )
        sys.exit(YIELD_EXIT_CODE)

    print(
        f"\nMEGA v5 8-Nation League [{args.run_name}] finished in {total_min:.1f}m "
        f"(updates={last_update_done}, agent_steps={total_agent_steps:,}, sim_hours={total_sim_hours:,}, best={best_score:+.1f}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
