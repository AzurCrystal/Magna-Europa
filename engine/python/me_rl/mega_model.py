"""
Unified 3-Layer Full-System HOI4 v1.20.1 Hierarchical MEGA AI Architecture.

Three coupled decision timescales sharing ONE deterministic Lockstep command protocol:
  Layer 3 (`GrandStrategyMacroNet`, every 14d peace / 4d war):
      Reads the FULL 96-dim National Command + Fog-of-War Opponent Intelligence Dashboard:
      factories, building slots, 6 strategic resources (Oil/Steel/Alum/Tung/Chrom/Rubber),
      8 equipment stockpiles & 8 live production line efficiencies, politics (PP/Stab/WS/XP),
      laws, advisors, intel agency, doctrines, focus/research status, and noisy opponent intel.
      Controls ALL 6 HOI4 global strategic systems simultaneously:
        1) 6-Type Construction Queue (`[CIV, MIL, Synth, Infra/Rail, Radar/AA, Forts/Hubs]`)
        2) 8-Line MIL Production (`[Inf, Art, AT, AA, Mot/Mech, Armor, Fighter, CAS]`)
        3) 3-Type Division Recruitment (`[Inf, Mot, Armor]`)
        4) National Focus DAG Selection (32 GER / 32 SOV real focuses, strictly masked)
        5) Research Slot Allocation (40 real 1936-1943 techs, strictly masked)
        6) PP Laws / Cabinet Advisors / Intel Agency / Land & Air Doctrines (19 actions, masked)
  Layer 2 (`TheaterChiefOfStaffNet`, every 24h war):
      Reads strict-FoW theater NHWC grid + 96-dim Macro/Intel Ledger.
      Outputs `16x24` Spatial Operational Directive Maps (`offensive_map`, `defensive_map`) +
      Strategic Air Wing Region Allocation (`[B, R_air]`).
  Layer 1 (`GoalConditionedTacticalNet`, every 4h war):
      Upgraded v6 Zero-Loss NHWC + Active-Unit Compaction pointer policy conditioned on Layer 2's
      spatial directive maps + `[micro_budget, fuel_ratio, at_aa_level]`.
      Co-exists natively in BOTH "精细版" (`micro_budget=1.0`) AND "大脑版" (`micro_budget=0.08..0.25`)!
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from me_rl.model import FastResBlock2d, FastSpatialCritic2d, FastSpatialUNet2d

MACRO_FEAT_DIM = 96
MACRO_CONT_DIM = 17  # 6 build + 8 prod + 3 recruit
NUM_FOCUSES = 32
NUM_TECHS = 40
NUM_DECISIONS = 20


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.scale = nn.Parameter(torch.tensor(0.4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(F.silu(self.fc1(self.norm(x))))
        return x + self.scale * h


def _masked_categorical_sample(
    logits: torch.Tensor, mask: torch.Tensor, deterministic: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample from masked categorical logits `[B, K]`; returns `(action, log_prob, active_flag)`."""
    has_choice = mask.sum(dim=-1) > 0
    # Ensure at least index 0 is unmasked internally (branchless CUDAGraph-safe, zero nonzero sync!)
    safe_mask = mask.clone()
    safe_mask[:, 0] = torch.where(has_choice, mask[:, 0], torch.ones_like(mask[:, 0]))
    masked_logits = logits.float().masked_fill(safe_mask == 0, -1e9)
    log_p = F.log_softmax(masked_logits, dim=-1)
    if deterministic:
        act = masked_logits.argmax(dim=-1)
    else:
        u = torch.rand_like(masked_logits).clamp_(1e-6, 1.0 - 1e-6)
        gumbel = -(-u.log()).log()
        act = (masked_logits + gumbel).argmax(dim=-1)
    chosen_lp = log_p.gather(-1, act.unsqueeze(-1)).squeeze(-1)
    active_f = has_choice.float()
    return act.to(torch.uint8), chosen_lp * active_f, active_f


def _masked_categorical_eval(
    logits: torch.Tensor, mask: torch.Tensor, act: torch.Tensor, min_choices: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate masked categorical `(log_prob, entropy)` only on rows with `>= min_choices` legal options."""
    has_choice = mask.sum(dim=-1) >= min_choices
    safe_mask = mask.clone()
    safe_mask[mask.sum(dim=-1) == 0, 0] = 1
    masked_logits = logits.float().masked_fill(safe_mask == 0, -1e9)
    log_p = F.log_softmax(masked_logits, dim=-1)
    probs = log_p.exp()
    chosen_lp = log_p.gather(-1, act.long().unsqueeze(-1)).squeeze(-1)
    ent = -(probs * log_p.clamp_min(-50.0)).sum(dim=-1)
    af = has_choice.float()
    return chosen_lp * af, ent * af


class _MacroPhaseBranch(nn.Module):
    """Dedicated single-phase (Peace OR War) 6-head HOI4 Grand Strategy branch — prevents cross-phase forgetting!"""

    def __init__(self, macro_dim: int, hidden_dim: int, cont_dim: int, num_focuses: int, num_techs: int, num_decisions: int) -> None:
        super().__init__()
        self.actor_in = nn.Sequential(
            nn.LayerNorm(macro_dim),
            nn.Linear(macro_dim, hidden_dim),
            nn.SiLU(),
            ResMLPBlock(hidden_dim),
            ResMLPBlock(hidden_dim),
            ResMLPBlock(hidden_dim),
        )
        self.cont_mu = nn.Linear(hidden_dim, cont_dim)
        self.cont_log_std = nn.Parameter(torch.full((cont_dim,), -1.35))
        self.focus_head = nn.Linear(hidden_dim, num_focuses)
        self.tech_head = nn.Linear(hidden_dim, num_techs)
        self.decision_head = nn.Linear(hidden_dim, num_decisions)

    def forward(self, x: torch.Tensor):
        h = self.actor_in(x)
        return (
            self.cont_mu(h).clamp(-4.0, 4.0),
            self.cont_log_std.clamp(-2.4, -0.95),
            self.focus_head(h),
            self.tech_head(h),
            self.decision_head(h),
        )


class GrandStrategyMacroNet(nn.Module):
    """
    Layer 3 Full-System HOI4 Grand Strategy Super-Brain with **Strict Peace/War Phase Separation**:
    - `peace_branch` (`macro_obs[:, 84] < 0.5`): owns 1936->1939.8 CIV compounding, early Focuses/Techs/Laws.
      Receives ZERO gradient updates during pure wartime rollouts -> 0% catastrophic forgetting by construction!
    - `war_branch` (`macro_obs[:, 84] >= 0.5`): owns 1939.8->1943.2 wartime construction, 8-line MIL counter-build,
      wartime Focuses/Techs/Doctrines & emergency slot-full CIV->MIL conversion!
    """

    def __init__(
        self,
        macro_dim: int = MACRO_FEAT_DIM,
        hidden_dim: int = 256,
        num_focuses: int = NUM_FOCUSES,
        num_techs: int = NUM_TECHS,
        num_decisions: int = NUM_DECISIONS,
    ) -> None:
        super().__init__()
        self.macro_dim = macro_dim
        self.cont_dim = MACRO_CONT_DIM
        self.num_focuses = num_focuses
        self.num_techs = num_techs
        self.num_decisions = num_decisions

        self.peace_branch = _MacroPhaseBranch(macro_dim, hidden_dim, self.cont_dim, num_focuses, num_techs, num_decisions)
        self.war_branch = _MacroPhaseBranch(macro_dim, hidden_dim, self.cont_dim, num_focuses, num_techs, num_decisions)

        # Strictly disjoint Long-Horizon Macro Critic (gamma=0.9985!)
        self.critic_net = nn.Sequential(
            nn.LayerNorm(macro_dim),
            nn.Linear(macro_dim, hidden_dim),
            nn.SiLU(),
            ResMLPBlock(hidden_dim),
            ResMLPBlock(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )

    def actor_parameters(self):
        for n, p in self.named_parameters():
            if not n.startswith("critic_net."):
                yield p

    def critic_parameters(self):
        return self.critic_net.parameters()

    @staticmethod
    def raw_to_weights(raw_17: torch.Tensor) -> torch.Tensor:
        b = F.softmax(raw_17[:, 0:6], dim=-1)    # [CIV, MIL, Synth, Infra, Radar/AA, Forts]
        p = F.softmax(raw_17[:, 6:14], dim=-1)   # [Inf, Art, AT, AA, Mot, Armor, Fighter, CAS]
        r = F.softmax(raw_17[:, 14:17], dim=-1)  # [Inf, Mot, Armor]
        return torch.cat([b, p, r], dim=-1)

    def forward_all(self, macro_obs: torch.Tensor):
        is_war = macro_obs[:, 84] >= 0.5  # [B] bool
        b = macro_obs.shape[0]
        dev = macro_obs.device

        # Route peace rows strictly through `peace_branch` and war rows strictly through `war_branch`!
        # When a batch is 100% wartime (e.g. 300 war updates), `peace_branch` is NEVER even invoked -> 0 gradient leakage!
        if bool(is_war.all().item()):
            mu, ls, fl, tl, dl = self.war_branch(macro_obs)
            log_std = ls.unsqueeze(0).expand(b, -1)
        elif bool((~is_war).all().item()):
            mu, ls, fl, tl, dl = self.peace_branch(macro_obs)
            log_std = ls.unsqueeze(0).expand(b, -1)
        else:
            p_idx = torch.nonzero(~is_war, as_tuple=False).squeeze(-1)
            w_idx = torch.nonzero(is_war, as_tuple=False).squeeze(-1)
            pmu, pls, pfl, ptl, pdl = self.peace_branch(macro_obs[p_idx])
            wmu, wls, wfl, wtl, wdl = self.war_branch(macro_obs[w_idx])
            mu = torch.empty((b, self.cont_dim), dtype=pmu.dtype, device=dev)
            log_std = torch.empty((b, self.cont_dim), dtype=pls.dtype, device=dev)
            fl = torch.empty((b, self.num_focuses), dtype=pfl.dtype, device=dev)
            tl = torch.empty((b, self.num_techs), dtype=ptl.dtype, device=dev)
            dl = torch.empty((b, self.num_decisions), dtype=pdl.dtype, device=dev)
            mu[p_idx] = pmu; mu[w_idx] = wmu
            log_std[p_idx] = pls.unsqueeze(0); log_std[w_idx] = wls.unsqueeze(0)
            fl[p_idx] = pfl; fl[w_idx] = wfl
            tl[p_idx] = ptl; tl[w_idx] = wtl
            dl[p_idx] = pdl; dl[w_idx] = wdl

        val = self.critic_net(macro_obs).squeeze(-1)
        return mu, log_std, fl, tl, dl, val

    def critic_value(self, macro_obs: torch.Tensor) -> torch.Tensor:
        return self.critic_net(macro_obs).squeeze(-1)

    @torch.no_grad()
    def act(
        self,
        macro_obs: torch.Tensor,
        focus_mask: torch.Tensor,
        tech_mask: torch.Tensor,
        decision_mask: torch.Tensor,
        deterministic: bool = False,
    ):
        mu, log_std, f_logits, t_logits, d_logits, val = self.forward_all(macro_obs)
        std = log_std.exp()
        raw_c = mu if deterministic else (mu + std * torch.randn_like(mu))
        lp_c = (-0.5 * (((raw_c - mu) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))).mean(dim=-1) * 4.0
        weights = self.raw_to_weights(raw_c)

        f_act, lp_f, _ = _masked_categorical_sample(f_logits, focus_mask, deterministic)
        t_act, lp_t, _ = _masked_categorical_sample(t_logits, tech_mask, deterministic)
        d_act, lp_d_raw, _ = _masked_categorical_sample(d_logits, decision_mask, deterministic)
        has_real_dec = (decision_mask.sum(dim=-1) >= 2).float()
        lp_d = lp_d_raw * has_real_dec

        total_lp = lp_c + lp_f + lp_t + lp_d
        return raw_c, weights, f_act, t_act, d_act, total_lp, val

    def evaluate(
        self,
        macro_obs: torch.Tensor,
        raw_c: torch.Tensor,
        f_act: torch.Tensor,
        t_act: torch.Tensor,
        d_act: torch.Tensor,
        focus_mask: torch.Tensor,
        tech_mask: torch.Tensor,
        decision_mask: torch.Tensor,
    ):
        mu, log_std, f_logits, t_logits, d_logits, val = self.forward_all(macro_obs)
        std = log_std.exp()
        lp_c = (-0.5 * (((raw_c - mu) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))).mean(dim=-1) * 4.0
        ent_c = (0.5 + 0.5 * math.log(2.0 * math.pi) + log_std).mean(dim=-1)

        lp_f, ent_f = _masked_categorical_eval(f_logits, focus_mask, f_act, min_choices=1)
        lp_t, ent_t = _masked_categorical_eval(t_logits, tech_mask, t_act, min_choices=1)
        lp_d, ent_d = _masked_categorical_eval(d_logits, decision_mask, d_act, min_choices=2)

        total_lp = lp_c + lp_f + lp_t + lp_d
        total_ent = ent_c + ent_f + ent_t + ent_d
        return total_lp, total_ent, val


@torch.no_grad()
def intel_counter_teacher_weights(macro_obs: torch.Tensor) -> torch.Tensor:
    """
    Full-System Historically Grounded + Intel-Driven Counter-Build Teacher (`[B, 96] -> [B, 17]`).
    Reads ONLY legal Fog-of-War `macro_obs` (`build[6] + prod[8] + recruit[3]`).
    """
    dev = macro_obs.device
    B = macro_obs.shape[0]
    own_mil = macro_obs[:, 1]
    slot_util = macro_obs[:, 8]
    fuel_ratio = macro_obs[:, 10]
    fuel_frac = macro_obs[:, 11]
    rub_bal = macro_obs[:, 17]
    inf_eq = macro_obs[:, 20]
    own_f = macro_obs[:, 38]

    # Fog-of-War Opponent Intelligence Ledger (`[64..82]`)
    opp_mil = macro_obs[:, 66]
    opp_arm_r = macro_obs[:, 71]
    opp_f = macro_obs[:, 72]
    opp_cas = macro_obs[:, 73]
    opp_at = macro_obs[:, 75]
    opp_aa = macro_obs[:, 76]
    opp_arm_t = macro_obs[:, 77]

    war = macro_obs[:, 84]
    yr_norm = macro_obs[:, 86]  # 0.0 = 1936, 0.25 = 1938, 0.50 = 1940
    side = macro_obs[:, 95]     # +1 GER/Axis, -1 SOV/Allies

    # 1. 6-Type Construction `[CIV, MIL, Synth(Oil+Rubber), Infra/Rail, Radar/AA, Forts/Hubs]`
    # Exact Veteran HOI4 / ME_EAI_production.txt CIV Compounding Curve:
    # - GER builds ~80% pure CIV until 1938.5 (`yr_norm < 0.31`, ~1.3 yrs before Sept 1939 war!)
    # - SOV builds ~82% pure CIV until 1939.4 (`yr_norm < 0.43`, ~1.7 yrs before Barbarossa!)
    # - Pivots earlier ONLY if Fog-of-War Intel detects enemy early MIL rush (`opp_mil > 1.35 * own_mil` after 1937.6)!
    # - During early war (`yr < 1941`) when building slots are open, STILL builds modest new CIV + new MIL + Synth + Infra!
    civ_cutoff = torch.where(side > 0, 0.31, 0.43)
    is_civ_boom = (war < 0.5) & (yr_norm < civ_cutoff)
    is_late_peace = (war < 0.5) & (yr_norm >= civ_cutoff)
    enemy_early_mil = (opp_mil > own_mil * 1.35) & (war < 0.5) & (yr_norm > 0.20)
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
    need_synth = (fuel_ratio < 0.78) | (fuel_frac < 0.35) | (rub_bal < -0.10)
    synth_base = torch.where(is_civ_boom, 0.05, torch.where(side > 0, 0.12, 0.06))
    synth_w = torch.where(need_synth & (~is_civ_boom), synth_base + 0.16, synth_base)
    infra_w = torch.where(slot_util > 0.88, 0.16, 0.06)
    radar_w = torch.where(
        is_civ_boom,
        0.02,
        (0.04 + (opp_cas - 0.35).clamp_min(0.0) * 0.08 + (opp_f - own_f).clamp_min(0.0) * 0.04).clamp(0.03, 0.14),
    )
    fort_w = torch.where(is_civ_boom, 0.02, torch.where((side < 0) | (opp_arm_r > 0.22), 0.06, 0.03))
    build = torch.stack([civ_w, mil_w, synth_w, infra_w, radar_w, fort_w], dim=-1)
    build = build / build.sum(dim=-1, keepdim=True)

    # 2. 8-Line MIL Production `[Inf, Art, AT, AA, Mot, Armor, Fighter, CAS]`
    inf_w = torch.where(inf_eq < 0.40, 0.30, torch.where(side > 0, 0.20, 0.24))
    # Ramp Artillery when opponent stacks AT/AA infantry wall!
    art_w = (0.12 + (opp_at - 0.25).clamp_min(0.0) * 0.14).clamp(0.08, 0.22)
    # Counter enemy Panzer Rush / Armor Tech with Anti-Tank line!
    at_w = (0.05 + (opp_arm_r - 0.13).clamp_min(0.0) * 0.75 + (opp_arm_t - 0.30).clamp_min(0.0) * 0.14).clamp(0.04, 0.24)
    # Counter enemy CAS / Air Rush with Anti-Air line!
    aa_w = (0.04 + (opp_cas - 0.30).clamp_min(0.0) * 0.16 + (opp_f - own_f * 1.1).clamp_min(0.0) * 0.08).clamp(0.03, 0.20)
    mot_w = torch.where(side > 0, 0.08, 0.06)
    arm_w = (torch.where(side > 0, 0.22, 0.16) + torch.where(opp_at < 0.18, 0.05, -0.04)).clamp(0.08, 0.30)
    f_w = (0.14 + (opp_f - own_f * 0.90).clamp_min(0.0) * 0.14).clamp(0.08, 0.28)
    cas_w = (0.08 + torch.where(opp_aa < 0.22, 0.04, -0.04)).clamp(0.03, 0.16)
    prod = torch.stack([inf_w, art_w, at_w, aa_w, mot_w, arm_w, f_w, cas_w], dim=-1)
    prod = prod / prod.sum(dim=-1, keepdim=True)

    # 3. Division Recruitment `[Inf, Mot, Armor]`
    r_inf = torch.where(side > 0, 0.56, 0.68) + torch.where(opp_arm_r > 0.22, 0.06, 0.0)
    r_mot = torch.full((B,), 0.16, device=dev)
    r_arm = (torch.where(side > 0, 0.28, 0.16) - torch.where(need_synth, 0.06, 0.0)).clamp_min(0.06)
    rec = torch.stack([r_inf, r_mot, r_arm], dim=-1)
    rec = rec / rec.sum(dim=-1, keepdim=True)
    return torch.cat([build, prod, rec], dim=-1)


class TheaterChiefOfStaffNet(nn.Module):
    """Layer 2 Daily Operational Commander: outputs `16x24` Schwerpunkt/Defense maps + Strategic Air Allocation."""

    def __init__(self, prov_feat_dim: int, num_regions: int, macro_dim: int = MACRO_FEAT_DIM, base_ch: int = 32) -> None:
        super().__init__()
        self.prov_feat_dim = prov_feat_dim
        self.num_regions = max(num_regions, 1)
        self.dir_h = 16
        self.dir_w = 24

        self.enc1 = nn.Conv2d(prov_feat_dim + 1, base_ch, 3, stride=2, padding=1)
        self.res1 = FastResBlock2d(base_ch)
        self.macro_film = nn.Sequential(nn.LayerNorm(macro_dim), nn.Linear(macro_dim, base_ch * 2))
        self.dir_head = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_ch, 2, 1),
        )
        self.air_head = nn.Sequential(
            nn.Linear(base_ch * 2 + macro_dim, 96),
            nn.SiLU(),
            nn.Linear(96, self.num_regions),
        )
        self.dir_log_std = nn.Parameter(torch.full((2,), -0.65))
        self.air_log_std = nn.Parameter(torch.tensor(-0.60))

        # Disjoint Operational Critic
        self.critic_cnn = FastSpatialCritic2d(prov_feat_dim + 1, base_ch=24)
        self.critic_macro = nn.Sequential(
            nn.LayerNorm(macro_dim),
            nn.Linear(macro_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

        self.enc1.to(memory_format=torch.channels_last)
        self.res1.to(memory_format=torch.channels_last)
        self.critic_cnn.to(memory_format=torch.channels_last)

    def actor_parameters(self):
        for n, p in self.named_parameters():
            if not n.startswith(("critic_cnn.", "critic_macro.")):
                yield p

    def critic_parameters(self):
        for n, p in self.named_parameters():
            if n.startswith(("critic_cnn.", "critic_macro.")):
                yield p

    def _encode_actor(self, actor_grid: torch.Tensor, macro_obs: torch.Tensor):
        if actor_grid.shape[-1] == self.prov_feat_dim + 1:
            actor_grid = actor_grid.permute(0, 3, 1, 2)
        h = self.res1(F.silu(self.enc1(actor_grid)))
        if h.shape[-2:] != (self.dir_h, self.dir_w):
            h = F.adaptive_avg_pool2d(h, (self.dir_h, self.dir_w))
        film = self.macro_film(macro_obs.to(h.dtype)).view(h.shape[0], -1, 1, 1)
        gamma_f, beta_f = film.chunk(2, dim=1)
        h = h * (1.0 + 0.3 * torch.tanh(gamma_f)) + 0.3 * beta_f
        dir_mu = self.dir_head(h).float().clamp(-3.5, 3.5)
        g_avg = h.mean(dim=(2, 3)).float()
        g_max = h.amax(dim=(2, 3)).float()
        air_mu = self.air_head(torch.cat([g_avg, g_max, macro_obs.float()], dim=-1)).clamp(-4.0, 4.0)
        return dir_mu, air_mu

    def critic_value(self, critic_grid: torch.Tensor, macro_obs: torch.Tensor, side_id: torch.Tensor) -> torch.Tensor:
        if critic_grid.shape[-1] == self.prov_feat_dim + 1:
            critic_grid = critic_grid.permute(0, 3, 1, 2)
        return self.critic_cnn(critic_grid, side_id) + self.critic_macro(macro_obs.float()).squeeze(-1)

    @torch.no_grad()
    def act(
        self,
        actor_grid: torch.Tensor,
        critic_grid: torch.Tensor | None,
        macro_obs: torch.Tensor,
        side_id: torch.Tensor,
        deterministic: bool = False,
    ):
        dir_mu, air_mu = self._encode_actor(actor_grid, macro_obs)
        d_ls = self.dir_log_std.clamp(-2.2, 0.1).view(1, 2, 1, 1)
        a_ls = self.air_log_std.clamp(-2.2, 0.1)
        if deterministic:
            raw_dir = dir_mu
            raw_air = air_mu
        else:
            raw_dir = dir_mu + d_ls.exp() * torch.randn_like(dir_mu)
            raw_air = air_mu + a_ls.exp() * torch.randn_like(air_mu)

        # Variance-preserving sqrt(N) scaling across 768 spatial cells + R air regions!
        lp_dir = (-0.5 * (((raw_dir - dir_mu) / d_ls.exp()) ** 2 + 2.0 * d_ls + math.log(2.0 * math.pi))).mean(
            dim=(1, 2, 3)
        ) * 24.0
        lp_air = (-0.5 * (((raw_air - air_mu) / a_ls.exp()) ** 2 + 2.0 * a_ls + math.log(2.0 * math.pi))).mean(
            dim=-1
        ) * 8.0
        log_prob = lp_dir + lp_air
        dir_prob = torch.sigmoid(raw_dir)
        air_prob = F.softmax(raw_air, dim=-1)
        val = self.critic_value(critic_grid, macro_obs, side_id) if critic_grid is not None else None
        return raw_dir, raw_air, dir_prob, air_prob, log_prob, val

    def evaluate(
        self,
        actor_grid: torch.Tensor,
        critic_grid: torch.Tensor,
        macro_obs: torch.Tensor,
        side_id: torch.Tensor,
        raw_dir: torch.Tensor,
        raw_air: torch.Tensor,
    ):
        dir_mu, air_mu = self._encode_actor(actor_grid, macro_obs)
        d_ls = self.dir_log_std.clamp(-2.2, 0.1).view(1, 2, 1, 1)
        a_ls = self.air_log_std.clamp(-2.2, 0.1)
        lp_dir = (-0.5 * (((raw_dir - dir_mu) / d_ls.exp()) ** 2 + 2.0 * d_ls + math.log(2.0 * math.pi))).mean(
            dim=(1, 2, 3)
        ) * 24.0
        lp_air = (-0.5 * (((raw_air - air_mu) / a_ls.exp()) ** 2 + 2.0 * a_ls + math.log(2.0 * math.pi))).mean(
            dim=-1
        ) * 8.0
        ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + d_ls.mean()) + (0.5 + 0.5 * math.log(2.0 * math.pi) + a_ls)
        val = self.critic_value(critic_grid, macro_obs, side_id)
        return lp_dir + lp_air, ent.expand(actor_grid.shape[0]), val


class GoalConditionedTacticalNet(nn.Module):
    """
    Layer 1 Goal-Conditioned 4h Tactical Micro Commander (Co-Existing 精细版 & 大脑版!).
    Conditioned on Layer 2's `16x24` directive map + `[micro_budget, fuel_ratio, at_aa_level]`
    and emits `(move_action, strat_redeploy_flag, surgical_urgency)`.
    """

    def __init__(
        self,
        prov_feat_dim: int,
        unit_feat_dim: int,
        neighbor_table: torch.Tensor,
        neighbor_attr: torch.Tensor,
        prov_xy: torch.Tensor,
        hidden_dim: int = 64,
        grid_h: int = 48,
        grid_w: int = 64,
    ) -> None:
        super().__init__()
        self.prov_feat_dim = prov_feat_dim
        self.unit_feat_dim = unit_feat_dim
        self.hidden_dim = hidden_dim
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.out_h = grid_h // 2
        self.out_w = grid_w // 2
        self.num_provs = neighbor_table.size(0)

        px = prov_xy[:, 0].float()
        py = prov_xy[:, 1].float()
        op_x = (px * 23.0).round().long().clamp(0, 23)
        op_y = (py * 15.0).round().long().clamp(0, 15)
        self.register_buffer("prov_op_cell", op_y * 24 + op_x)
        self.register_buffer("nb_idx", neighbor_table.clamp_min(0).long())
        self.register_buffer("nb_attr", neighbor_attr.float())

        spatial_ch = 48
        self.actor_unet = FastSpatialUNet2d(prov_feat_dim + 1, base_ch=spatial_ch)
        self.unit_query = nn.Sequential(
            nn.Linear(unit_feat_dim + prov_feat_dim + spatial_ch + 6, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.key_raw_proj = nn.Linear(prov_feat_dim, hidden_dim, bias=False)
        self.key_sp_proj = nn.Linear(spatial_ch, hidden_dim, bias=False)
        self.key_edge_proj = nn.Linear(4, hidden_dim, bias=False)
        self.key_dir_proj = nn.Linear(2, hidden_dim, bias=False)
        self.hold_head = nn.Linear(hidden_dim, 1)
        self.sr_head = nn.Linear(hidden_dim, 1)
        self.continue_bias = nn.Parameter(torch.tensor([0.30, 0.75], dtype=torch.float32))

        self.critic_net = FastSpatialCritic2d(prov_feat_dim + 1, base_ch=32)
        self.actor_unet.to(memory_format=torch.channels_last)
        self.critic_net.to(memory_format=torch.channels_last)

    def actor_parameters(self):
        for name, p in self.named_parameters():
            if not name.startswith("critic_net."):
                yield p

    def critic_parameters(self):
        return self.critic_net.parameters()

    def load_v6_backbone(self, ckpt_path: str, device: torch.device) -> int:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        src = ckpt.get("model", {})
        cur = self.state_dict()
        skip = {"grid_idx", "out_grid_idx", "grid_inv", "nb_idx", "nb_attr", "prov_op_cell"}
        copied = 0
        for k, v in src.items():
            if k not in skip and k in cur and cur[k].shape == v.shape:
                cur[k] = v
                copied += 1
        self.load_state_dict(cur)
        return copied

    def actor_logits_and_sr(
        self,
        actor_grid: torch.Tensor,
        u_raw: torch.Tensor,
        nb_raw: torch.Tensor,
        u_cell: torch.Tensor,
        nb_cell: torch.Tensor,
        unit_feats: torch.Tensor,
        unit_provs: torch.Tensor,
        unit_target_slot: torch.Tensor,
        action_mask: torch.Tensor,
        side_id: torch.Tensor,
        dir_map: torch.Tensor,
        ctx_3: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = actor_grid.shape[0]
        u = unit_provs.shape[1]
        if actor_grid.shape[-1] == self.prov_feat_dim + 1:
            actor_grid = actor_grid.permute(0, 3, 1, 2)

        spatial_map = self.actor_unet(actor_grid)
        sp_cells = spatial_map.permute(0, 2, 3, 1).reshape(b, self.out_h * self.out_w, -1)
        k_sp_cells = self.key_sp_proj(sp_cells)

        batch_idx = torch.arange(b, device=actor_grid.device).unsqueeze(1)
        u_sp = sp_cells[batch_idx, u_cell.long()]

        dir_flat = dir_map.permute(0, 2, 3, 1).reshape(b, 384, 2).to(unit_feats.dtype)
        up_l = unit_provs.long()
        u_op = self.prov_op_cell[up_l]
        nb_op = self.prov_op_cell[self.nb_idx[up_l]]
        u_dir = dir_flat[batch_idx, u_op]
        nb_dir = dir_flat[batch_idx.unsqueeze(-1), nb_op]

        ctx_4 = torch.cat([side_id.unsqueeze(-1), ctx_3], dim=-1).to(unit_feats.dtype).unsqueeze(1).expand(b, u, 4)
        q = self.unit_query(torch.cat([unit_feats, u_raw, u_sp, u_dir, ctx_4], dim=-1))
        hold_logit = self.hold_head(q)
        sr_logit = self.sr_head(q).squeeze(-1).float() - 1.5

        u_nb_attr = self.nb_attr[up_l].to(nb_raw.dtype)
        k_nbs = (
            self.key_raw_proj(nb_raw)
            + k_sp_cells[batch_idx.unsqueeze(-1), nb_cell.long()]
            + self.key_edge_proj(u_nb_attr)
            + self.key_dir_proj(nb_dir)
        )

        scale = 1.0 / math.sqrt(self.hidden_dim)
        move_logits = (q.unsqueeze(2) * k_nbs).sum(dim=-1) * scale
        logits = torch.cat([hold_logit, move_logits], dim=-1).float()

        slot = unit_target_slot.long()
        is_moving = (slot > 0).float()
        move_prog = unit_feats[:, :, 11].float()
        bonus = is_moving * (self.continue_bias[0] + self.continue_bias[1] * move_prog)
        logits.scatter_add_(2, slot.unsqueeze(-1), bonus.unsqueeze(-1))

        return logits.masked_fill(action_mask == 0, -1e9), sr_logit

    def critic_value_fast(self, critic_grid: torch.Tensor, side_id: torch.Tensor) -> torch.Tensor:
        if critic_grid.shape[-1] == self.prov_feat_dim + 1:
            critic_grid = critic_grid.permute(0, 3, 1, 2)
        return self.critic_net(critic_grid, side_id)

    @torch.no_grad()
    def act_fast(
        self,
        actor_grid: torch.Tensor,
        u_raw: torch.Tensor,
        nb_raw: torch.Tensor,
        u_cell: torch.Tensor,
        nb_cell: torch.Tensor,
        unit_feats: torch.Tensor,
        unit_provs: torch.Tensor,
        unit_target_slot: torch.Tensor,
        unit_alive: torch.Tensor,
        action_mask: torch.Tensor,
        side_id: torch.Tensor,
        dir_map: torch.Tensor,
        ctx_3: torch.Tensor,
        critic_grid: torch.Tensor | None = None,
        deterministic: bool = False,
    ):
        logits, sr_logit = self.actor_logits_and_sr(
            actor_grid, u_raw, nb_raw, u_cell, nb_cell, unit_feats, unit_provs,
            unit_target_slot, action_mask, side_id, dir_map, ctx_3,
        )
        log_probs = F.log_softmax(logits, dim=-1)
        if deterministic:
            actions = logits.argmax(dim=-1)
            sr_flag = (sr_logit > 0.0).to(torch.uint8)
        else:
            u_rand = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
            gumbel = -(-u_rand.log()).log()
            actions = (logits + gumbel).argmax(dim=-1)
            sr_prob = torch.sigmoid(sr_logit)
            sr_flag = (torch.rand_like(sr_prob) < sr_prob).to(torch.uint8)

        best_move = logits[:, :, 1:].amax(dim=-1)
        urgency = (best_move - logits[:, :, 0]).clamp(-10.0, 20.0) + unit_feats[:, :, 4].float() * 1.25

        # Exact Dual-Mode Top-K Execution Mask matching Rust's `apply_dual_mode_actions`!
        # In 精细版 (`micro_budget >= 0.99`), 100% of alive units get L1 gradients.
        # In 大脑版 (`micro_budget < 0.99`), ONLY the Top-K urgency units that actually executed L1 orders
        # contribute to L1's log_prob — eliminating 100% of off-policy noise from Battleplan-delegated units!
        b, u = urgency.shape
        micro_b = ctx_3[:, 0].float()
        alive_bool = unit_alive > 0
        n_alive = alive_bool.sum(dim=-1)
        k_lim = torch.ceil(n_alive.float() * micro_b).long().clamp(min=1)
        urg_sort = urgency.masked_fill(~alive_bool, -1e9)
        order = urg_sort.argsort(dim=-1, descending=True)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(u, device=urgency.device).unsqueeze(0).expand(b, u))
        exec_mask = (alive_bool & ((micro_b.unsqueeze(1) >= 0.99) | (rank < k_lim.unsqueeze(1)))).to(torch.uint8)

        chosen_lp = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        sr_lp = -F.binary_cross_entropy_with_logits(sr_logit, sr_flag.float(), reduction="none") * (actions > 0).float()
        mask_f = exec_mask.float()
        denom = mask_f.sum(dim=-1).clamp_min(1.0).sqrt()
        log_prob = ((chosen_lp + 0.15 * sr_lp) * mask_f).sum(dim=-1) / denom
        value = self.critic_value_fast(critic_grid, side_id) if critic_grid is not None else None
        return actions.to(torch.uint8), sr_flag, urgency, exec_mask, log_prob, value

    def evaluate_actions_fast(
        self,
        actor_grid: torch.Tensor,
        critic_grid: torch.Tensor,
        u_raw: torch.Tensor,
        nb_raw: torch.Tensor,
        u_cell: torch.Tensor,
        nb_cell: torch.Tensor,
        unit_feats: torch.Tensor,
        unit_provs: torch.Tensor,
        unit_target_slot: torch.Tensor,
        unit_alive: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        sr_flags: torch.Tensor,
        side_id: torch.Tensor,
        dir_map: torch.Tensor,
        ctx_3: torch.Tensor,
    ):
        logits, sr_logit = self.actor_logits_and_sr(
            actor_grid, u_raw, nb_raw, u_cell, nb_cell, unit_feats, unit_provs,
            unit_target_slot, action_mask, side_id, dir_map, ctx_3,
        )
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        chosen_lp = log_probs.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
        sr_lp = -F.binary_cross_entropy_with_logits(sr_logit, sr_flags.float(), reduction="none") * (actions > 0).float()
        unit_ent = -(probs * log_probs.clamp_min(-50.0)).sum(dim=-1)

        mask_f = unit_alive.float()
        n_alive = mask_f.sum(dim=-1).clamp_min(1.0)
        log_prob = ((chosen_lp + 0.15 * sr_lp) * mask_f).sum(dim=-1) / n_alive.sqrt()
        entropy = (unit_ent * mask_f).sum(dim=-1) / n_alive
        value = self.critic_value_fast(critic_grid, side_id)
        return log_prob, entropy, value
