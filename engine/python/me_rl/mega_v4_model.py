"""
Magna Europa: Reforged — `MEGA v4` (~14M Params) Spatio-Temporal 3-Layer Hierarchical Architecture.

Designed specifically for 10-Year (1936-1946) Full-Complexity 1:1 HOI4 v1.20.1 Emergence on RTX 5090:
  - Layer 3 (`TemporalMacroTransformerV4`, ~6.4M):
      Causal Multi-Year Temporal Transformer (4 layers, d_model=384, history window T_hist=16 ticks)
      with strict Peace/War dual-branch zero-forgetting routing + Event-Triggered Low-Frequency Sub-Heads:
        * Sticky Production Expansion (`10`) & Explicit Transfer/Upgrade (`21`)
        * Event-Triggered 5x5+5 Division Designer (`23`, gated on `army_xp >= 10`)
        * National Focus (`32`), Research Tech (`40`), Laws/Advisors/Doctrines (`20`)
        * Map Construction & Recruitment Mix (`17`)
  - Layer 2 (`TheaterTransformerV4`, ~2.6M):
      `96x128` -> `12x18` (216 tokens) 3-Layer Multi-Head Self-Attention Theater Transformer -> `24x36` (`864` cells)
      outputting 4 Role-Specialized Schwerpunkt Maps (`off_inf`, `def_hold`, `off_armor`, `off_spec`),
      Strategic Air Region Priorities (`[B, R]`), and 6-Army Command Power Ability Triggers (`[B, 6, 5]`).
  - Layer 1 (`MegaV4TacticalGNNNet`, ~5.2M):
      `96x128` Multi-Scale Spatial U-Net (eliminating 48x64 All-Europe aliasing 4x!) +
      2-Hop Exact Province Adjacency Ego-GNN (edge-conditioned on distance, rivers, railways, straits) +
      hidden_dim=192 pointer head outputting 4h moves, Strategic Redeployment, and Brain-Mode Urgency.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from me_rl.mega_model import (
    _masked_categorical_eval,
    _masked_categorical_sample,
    intel_counter_teacher_weights,
)


class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, groups: int = 8) -> None:
        super().__init__()
        g = groups if out_ch % groups == 0 else 4
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResConvBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.c1 = ConvGNAct(ch, ch)
        self.c2 = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.c2(self.c1(x)), inplace=True)


class MultiScaleSpatialUNetV4(nn.Module):
    """High-resolution `96x128 -> 48x64 -> 24x32 -> 12x16 -> 48x64` U-Net eliminating All-Europe spatial aliasing."""

    def __init__(self, in_ch: int, out_ch: int = 96) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvGNAct(in_ch, 64, stride=1),
            ConvGNAct(64, 64, stride=2),  # 96x128 -> 48x64
            ResConvBlock(64),
        )
        self.down1 = nn.Sequential(ConvGNAct(64, 128, stride=2), ResConvBlock(128))   # 24x32
        self.down2 = nn.Sequential(ConvGNAct(128, 192, stride=2), ResConvBlock(192))  # 12x16
        self.down3 = nn.Sequential(ConvGNAct(192, 256, stride=2), ResConvBlock(256))  # 6x8
        self.up2 = nn.Sequential(ConvGNAct(256 + 192, 160), ResConvBlock(160))
        self.up1 = nn.Sequential(ConvGNAct(160 + 128, 128), ResConvBlock(128))
        self.up0 = nn.Sequential(ConvGNAct(128 + 64, out_ch), ResConvBlock(out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)     # [B, 64, 48, 64]
        s1 = self.down1(s0)   # [B, 128, 24, 32]
        s2 = self.down2(s1)   # [B, 192, 12, 16]
        s3 = self.down3(s2)   # [B, 256, 6, 8]
        u2 = self.up2(torch.cat([F.interpolate(s3, size=s2.shape[-2:], mode="nearest"), s2], dim=1))
        u1 = self.up1(torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode="nearest"), s1], dim=1))
        return self.up0(torch.cat([F.interpolate(u1, size=s0.shape[-2:], mode="nearest"), s0], dim=1))


class FastSpatialCriticV4(nn.Module):
    def __init__(self, in_ch: int) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            ConvGNAct(in_ch, 48, stride=2),
            ConvGNAct(48, 96, stride=2),
            ResConvBlock(96),
            ConvGNAct(96, 160, stride=2),
            ResConvBlock(160),
            ConvGNAct(160, 192, stride=2),
        )
        self.head = nn.Sequential(
            nn.Linear(192 * 2 + 1, 192),
            nn.SiLU(inplace=True),
            nn.Linear(192, 1),
        )

    def forward(self, grid: torch.Tensor, side_id: torch.Tensor) -> torch.Tensor:
        h = self.enc(grid)
        avg_p = h.mean(dim=(2, 3))
        max_p = h.amax(dim=(2, 3))
        x = torch.cat([avg_p, max_p, side_id.to(h.dtype).unsqueeze(-1)], dim=-1)
        return self.head(x).squeeze(-1)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, ffn_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + a
        return x + self.ffn(self.norm2(x))


class FactorizedEventHead(nn.Module):
    """
    AlphaStar-style Factorized Binary-Gate Low-Frequency Event Head:
      1) Binary Trigger Gate `gate` (`[Hold, Act]` with modest `hold_bias ~ 0.6..1.2` -> ~70-75% Hold exploration)
      2) Unbiased `num_ops` Non-Hold Action Choice head (ZERO Hold dominance!)
    Normalized probability: `P(0) = P(gate=0)`, `P(k) = P(gate=1) * P(op=k-1 | gate=1)` for `k = 1..num_ops`.
    Solves the flat-softmax Hold-bias wall discovered in M1 probe!
    """

    def __init__(self, in_dim: int, num_ops: int, hold_bias: float = 1.0) -> None:
        super().__init__()
        self.num_ops = num_ops
        self.gate = nn.Linear(in_dim, 2)
        self.op = nn.Linear(in_dim, num_ops)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.gate.bias.data[0] = hold_bias

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.gate(h), self.op(h)

    @staticmethod
    def sample(
        gate_l: torch.Tensor,
        op_l: torch.Tensor,
        unlocked: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(act_u8 [B] in 0..=K, log_prob [B])`."""
        glp = F.log_softmax(gate_l, dim=-1)
        olp = F.log_softmax(op_l, dim=-1)
        if deterministic:
            do_act = (gate_l[:, 1] > gate_l[:, 0]) & unlocked
            op_idx = op_l.argmax(dim=-1)
        else:
            g_draw = torch.distributions.Categorical(logits=gate_l).sample()
            do_act = (g_draw == 1) & unlocked
            op_idx = torch.distributions.Categorical(logits=op_l).sample()
        act = torch.where(do_act, op_idx + 1, torch.zeros_like(op_idx))
        lp_hold = glp[:, 0]
        lp_act = glp[:, 1] + olp.gather(-1, op_idx.unsqueeze(-1)).squeeze(-1)
        lp = torch.where(do_act, lp_act, lp_hold) * unlocked.float()
        return act.to(torch.uint8), lp

    @staticmethod
    def eval_lp_ent(
        gate_l: torch.Tensor,
        op_l: torch.Tensor,
        act: torch.Tensor,
        unlocked: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact normalized log-prob and chain-rule entropy `H(gate) + P(gate=1) * H(op)`."""
        glp = F.log_softmax(gate_l, dim=-1)
        gp = glp.exp()
        olp = F.log_softmax(op_l, dim=-1)
        op_p = olp.exp()
        act_l = act.long()
        is_act = act_l > 0
        op_idx = (act_l - 1).clamp_min(0)
        lp_hold = glp[:, 0]
        lp_act = glp[:, 1] + olp.gather(-1, op_idx.unsqueeze(-1)).squeeze(-1)
        uf = unlocked.float()
        lp = torch.where(is_act, lp_act, lp_hold) * uf
        ent_g = -(gp * glp.clamp_min(-30.0)).sum(dim=-1)
        ent_o = -(op_p * olp.clamp_min(-30.0)).sum(dim=-1)
        ent = (ent_g + gp[:, 1] * ent_o) * uf
        return lp, ent


# =================================================================================================
# Layer 3: Temporal Macro Transformer V4 (~6.6M params, Zero-Forgetting Dual Peace/War + Factorized M1+M2 Sub-Heads)
# =================================================================================================

class TemporalMacroBranchV4(nn.Module):
    """Causal Temporal Transformer over the last `T_hist` macro ticks + ALL M1+M2 Factorized Binary-Gate heads."""

    def __init__(
        self,
        macro_dim: int = 112,
        d_model: int = 384,
        n_layers: int = 4,
        nhead: int = 8,
        max_hist: int = 16,
        num_focuses: int = 32,
        num_techs: int = 40,
        num_decisions: int = 20,
        num_exp_lines: int = 10,
    ) -> None:
        super().__init__()
        self.max_hist = max_hist
        self.in_proj = nn.Sequential(
            nn.Linear(macro_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, max_hist, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, nhead, d_model * 3) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)

        # Continuous macro control (`build[6] + prod[8] + recruit[3]`)
        self.cont_mu = nn.Linear(d_model, 17)
        self.cont_log_std = nn.Parameter(torch.full((17,), -1.40))
        # Discrete HOI4 Global Systems Heads
        self.focus_head = nn.Linear(d_model, num_focuses)
        self.tech_head = nn.Linear(d_model, num_techs)
        self.decision_head = nn.Linear(d_model, num_decisions)
        self.exp_line_head = nn.Linear(d_model, num_exp_lines)
        # M1 + M2 + M3 Factorized Binary-Gate Event Sub-Heads (75% Hold exploration, ~1.0-logit deterministic activation!)
        self.sticky_op_head = FactorizedEventHead(d_model, 20, hold_bias=1.1)
        self.design_op_head = FactorizedEventHead(d_model, 22, hold_bias=1.1)
        self.tank_op_head = FactorizedEventHead(d_model, 12, hold_bias=1.0)
        self.plane_op_head = FactorizedEventHead(d_model, 12, hold_bias=1.0)
        self.mio_op_head = FactorizedEventHead(d_model, 16, hold_bias=0.5)
        self.occ_intel_head = FactorizedEventHead(d_model, 14, hold_bias=1.0)
        self.naval_op_head = FactorizedEventHead(d_model, 16, hold_bias=0.8)
        self.diplo_proj_head = FactorizedEventHead(d_model, 14, hold_bias=0.8)

    def forward(self, hist_obs: torch.Tensor):
        """`hist_obs`: `[B, T, Fm]` (or `[B, Fm]` promoted to `T=1`)."""
        if hist_obs.dim() == 2:
            hist_obs = hist_obs.unsqueeze(1)
        t = hist_obs.shape[1]
        x = self.in_proj(hist_obs) + self.pos_emb[:, self.max_hist - t :, :]
        mask = torch.triu(torch.full((t, t), float("-inf"), device=x.device, dtype=x.dtype), diagonal=1) if t > 1 else None
        for blk in self.blocks:
            x = blk(x, attn_mask=mask)
        h = self.out_norm(x[:, -1, :])  # Latest causal temporal state
        mu = self.cont_mu(h)
        ls = self.cont_log_std.clamp(-2.5, -1.0)
        return (
            mu,
            ls,
            self.focus_head(h),
            self.tech_head(h),
            self.decision_head(h),
            self.exp_line_head(h),
            self.sticky_op_head(h),
            self.design_op_head(h),
            self.tank_op_head(h),
            self.plane_op_head(h),
            self.mio_op_head(h),
            self.occ_intel_head(h),
            self.naval_op_head(h),
            self.diplo_proj_head(h),
        )


class TemporalMacroTransformerV4(nn.Module):
    """Dual-Expert Peace/War Temporal Macro Transformer (~6.8M params, M1+M2+M3 Factorized Binary-Gate sub-heads)."""

    def __init__(
        self,
        macro_dim: int = 128,
        d_model: int = 320,
        n_layers: int = 3,
        nhead: int = 8,
        max_hist: int = 16,
        num_focuses: int = 32,
        num_techs: int = 40,
        num_decisions: int = 20,
    ) -> None:
        super().__init__()
        self.macro_dim = macro_dim
        self.cont_dim = 17
        self.max_hist = max_hist
        self.num_focuses = num_focuses
        self.num_techs = num_techs
        self.num_decisions = num_decisions
        self.num_exp_lines = 10

        self.peace_branch = TemporalMacroBranchV4(
            macro_dim, d_model, n_layers, nhead, max_hist,
            num_focuses, num_techs, num_decisions, self.num_exp_lines,
        )
        self.war_branch = TemporalMacroBranchV4(
            macro_dim, d_model, n_layers, nhead, max_hist,
            num_focuses, num_techs, num_decisions, self.num_exp_lines,
        )
        # Temporal Critic (takes latest snapshot + sequence mean for low-variance 10-year value estimation)
        self.critic_net = nn.Sequential(
            nn.Linear(macro_dim * 2, 320),
            nn.LayerNorm(320),
            nn.GELU(),
            nn.Linear(320, 320),
            nn.LayerNorm(320),
            nn.GELU(),
            nn.Linear(320, 1),
        )

    def actor_parameters(self):
        for n, p in self.named_parameters():
            if not n.startswith("critic_net."):
                yield p

    def peace_actor_parameters(self):
        return self.peace_branch.parameters()

    def war_actor_parameters(self):
        return self.war_branch.parameters()

    def critic_parameters(self):
        return self.critic_net.parameters()

    @staticmethod
    def raw_to_weights(raw_17: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                F.softmax(raw_17[:, 0:6], dim=-1),
                F.softmax(raw_17[:, 6:14], dim=-1),
                F.softmax(raw_17[:, 14:17], dim=-1),
            ],
            dim=-1,
        )

    @staticmethod
    def _merge_pair(b: int, dev, p_idx, w_idx, p_pair, w_pair):
        g = torch.empty((b, 2), dtype=p_pair[0].dtype, device=dev)
        o = torch.empty((b, p_pair[1].shape[-1]), dtype=p_pair[1].dtype, device=dev)
        g[p_idx] = p_pair[0]; g[w_idx] = w_pair[0]
        o[p_idx] = p_pair[1]; o[w_idx] = w_pair[1]
        return g, o

    def forward_all(self, hist_obs: torch.Tensor):
        if hist_obs.dim() == 2:
            hist_obs = hist_obs.unsqueeze(1)
        cur = hist_obs[:, -1, :]
        is_war = cur[:, 84] >= 0.5
        b = cur.shape[0]
        dev = cur.device

        if bool(is_war.all().item()):
            mu, ls, fl, tl, dl, el, sop, dop, tkp, plp, miop, oip, nvp, dpp = self.war_branch(hist_obs)
            log_std = ls.unsqueeze(0).expand(b, -1)
        elif bool((~is_war).all().item()):
            mu, ls, fl, tl, dl, el, sop, dop, tkp, plp, miop, oip, nvp, dpp = self.peace_branch(hist_obs)
            log_std = ls.unsqueeze(0).expand(b, -1)
        else:
            p_idx = torch.nonzero(~is_war, as_tuple=False).squeeze(-1)
            w_idx = torch.nonzero(is_war, as_tuple=False).squeeze(-1)
            pmu, pls, pfl, ptl, pdl, pel, psop, pdop, ptkp, pplp, pmiop, poip, pnvp, pdpp = self.peace_branch(hist_obs[p_idx])
            wmu, wls, wfl, wtl, wdl, wel, wsop, wdop, wtkp, wplp, wmiop, woip, wnvp, wdpp = self.war_branch(hist_obs[w_idx])
            mu = torch.empty((b, 17), dtype=pmu.dtype, device=dev)
            log_std = torch.empty((b, 17), dtype=pls.dtype, device=dev)
            fl = torch.empty((b, self.num_focuses), dtype=pfl.dtype, device=dev)
            tl = torch.empty((b, self.num_techs), dtype=ptl.dtype, device=dev)
            dl = torch.empty((b, self.num_decisions), dtype=pdl.dtype, device=dev)
            el = torch.empty((b, self.num_exp_lines), dtype=pel.dtype, device=dev)
            mu[p_idx] = pmu; mu[w_idx] = wmu
            log_std[p_idx] = pls.unsqueeze(0); log_std[w_idx] = wls.unsqueeze(0)
            fl[p_idx] = pfl; fl[w_idx] = wfl
            tl[p_idx] = ptl; tl[w_idx] = wtl
            dl[p_idx] = pdl; dl[w_idx] = wdl
            el[p_idx] = pel; el[w_idx] = wel
            sop = self._merge_pair(b, dev, p_idx, w_idx, psop, wsop)
            dop = self._merge_pair(b, dev, p_idx, w_idx, pdop, wdop)
            tkp = self._merge_pair(b, dev, p_idx, w_idx, ptkp, wtkp)
            plp = self._merge_pair(b, dev, p_idx, w_idx, pplp, wplp)
            miop = self._merge_pair(b, dev, p_idx, w_idx, pmiop, wmiop)
            oip = self._merge_pair(b, dev, p_idx, w_idx, poip, woip)
            nvp = self._merge_pair(b, dev, p_idx, w_idx, pnvp, wnvp)
            dpp = self._merge_pair(b, dev, p_idx, w_idx, pdpp, wdpp)

        c_in = torch.cat([cur, hist_obs.mean(dim=1)], dim=-1)
        val = self.critic_net(c_in).squeeze(-1)
        return mu, log_std, fl, tl, dl, el, sop, dop, tkp, plp, miop, oip, nvp, dpp, val

    def critic_value(self, hist_obs: torch.Tensor) -> torch.Tensor:
        if hist_obs.dim() == 2:
            hist_obs = hist_obs.unsqueeze(1)
        c_in = torch.cat([hist_obs[:, -1, :], hist_obs.mean(dim=1)], dim=-1)
        return self.critic_net(c_in).squeeze(-1)

    @torch.no_grad()
    def act(
        self,
        hist_obs: torch.Tensor,
        focus_mask: torch.Tensor,
        tech_mask: torch.Tensor,
        decision_mask: torch.Tensor,
        deterministic: bool = False,
    ):
        mu, log_std, fl, tl, dl, el, sop, dop, tkp, plp, miop, oip, nvp, dpp, val = self.forward_all(hist_obs)
        cur = hist_obs[:, -1, :] if hist_obs.dim() == 3 else hist_obs
        std = log_std.exp()
        raw_c = mu if deterministic else (mu + std * torch.randn_like(mu))
        lp_c = (-0.5 * (((raw_c - mu) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))).mean(dim=-1) * 4.0
        weights = self.raw_to_weights(raw_c)

        f_act, lp_f, _ = _masked_categorical_sample(fl, focus_mask, deterministic)
        t_act, lp_t, _ = _masked_categorical_sample(tl, tech_mask, deterministic)
        d_act, lp_d_raw, _ = _masked_categorical_sample(dl, decision_mask, deterministic)
        lp_d = lp_d_raw * (decision_mask.sum(dim=-1) >= 2).float()

        b = cur.shape[0]
        dev = cur.device
        all_exp = torch.ones((b, self.num_exp_lines), dtype=torch.uint8, device=dev)
        always_on = torch.ones((b,), dtype=torch.bool, device=dev)
        has_div_xp = cur[:, 51] >= 0.05   # army_xp >= 10
        has_tank_xp = cur[:, 51] >= 0.075 # army_xp >= 15
        has_air_xp = cur[:, 52] >= 0.075  # air_xp >= 15

        exp_act, lp_e, _ = _masked_categorical_sample(el, all_exp, deterministic)
        sop_act, lp_s = FactorizedEventHead.sample(sop[0], sop[1], always_on, deterministic)
        des_act, lp_ds = FactorizedEventHead.sample(dop[0], dop[1], has_div_xp, deterministic)
        tk_act, lp_tk = FactorizedEventHead.sample(tkp[0], tkp[1], has_tank_xp, deterministic)
        pl_act, lp_pl = FactorizedEventHead.sample(plp[0], plp[1], has_air_xp, deterministic)
        mio_act, lp_mio = FactorizedEventHead.sample(miop[0], miop[1], always_on, deterministic)
        oi_act, lp_oi = FactorizedEventHead.sample(oip[0], oip[1], always_on, deterministic)
        nv_act, lp_nv = FactorizedEventHead.sample(nvp[0], nvp[1], always_on, deterministic)
        dp_act, lp_dp = FactorizedEventHead.sample(dpp[0], dpp[1], always_on, deterministic)
        m2_ops = torch.stack([tk_act, pl_act, mio_act, oi_act], dim=-1)  # [B, 4] uint8
        m3_ops = torch.stack([nv_act, dp_act], dim=-1)                   # [B, 2] uint8

        total_lp = lp_c + lp_f + lp_t + lp_d + 0.4 * (lp_e + lp_s + lp_ds + lp_tk + lp_pl + lp_mio + lp_oi + lp_nv + lp_dp)
        return raw_c, weights, f_act, t_act, d_act, exp_act, sop_act, des_act, m2_ops, m3_ops, total_lp, val

    def evaluate(
        self,
        hist_obs: torch.Tensor,
        raw_c: torch.Tensor,
        f_act: torch.Tensor,
        t_act: torch.Tensor,
        d_act: torch.Tensor,
        exp_act: torch.Tensor,
        sop_act: torch.Tensor,
        des_act: torch.Tensor,
        m2_ops: torch.Tensor,
        m3_ops: torch.Tensor,
        focus_mask: torch.Tensor,
        tech_mask: torch.Tensor,
        decision_mask: torch.Tensor,
    ):
        mu, log_std, fl, tl, dl, el, sop, dop, tkp, plp, miop, oip, nvp, dpp, val = self.forward_all(hist_obs)
        cur = hist_obs[:, -1, :] if hist_obs.dim() == 3 else hist_obs
        std = log_std.exp()
        lp_c = (-0.5 * (((raw_c - mu) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))).mean(dim=-1) * 4.0
        ent_c = (0.5 + 0.5 * math.log(2.0 * math.pi) + log_std).mean(dim=-1)

        lp_f, ent_f = _masked_categorical_eval(fl, focus_mask, f_act, min_choices=1)
        lp_t, ent_t = _masked_categorical_eval(tl, tech_mask, t_act, min_choices=1)
        lp_d, ent_d = _masked_categorical_eval(dl, decision_mask, d_act, min_choices=2)

        b = cur.shape[0]
        dev = cur.device
        all_exp = torch.ones((b, self.num_exp_lines), dtype=torch.uint8, device=dev)
        always_on = torch.ones((b,), dtype=torch.bool, device=dev)
        has_div_xp = cur[:, 51] >= 0.05
        has_tank_xp = cur[:, 51] >= 0.075
        has_air_xp = cur[:, 52] >= 0.075

        lp_e, ent_e = _masked_categorical_eval(el, all_exp, exp_act, min_choices=1)
        lp_s, ent_s = FactorizedEventHead.eval_lp_ent(sop[0], sop[1], sop_act, always_on)
        lp_ds, ent_ds = FactorizedEventHead.eval_lp_ent(dop[0], dop[1], des_act, has_div_xp)
        lp_tk, ent_tk = FactorizedEventHead.eval_lp_ent(tkp[0], tkp[1], m2_ops[:, 0], has_tank_xp)
        lp_pl, ent_pl = FactorizedEventHead.eval_lp_ent(plp[0], plp[1], m2_ops[:, 1], has_air_xp)
        lp_mio, ent_mio = FactorizedEventHead.eval_lp_ent(miop[0], miop[1], m2_ops[:, 2], always_on)
        lp_oi, ent_oi = FactorizedEventHead.eval_lp_ent(oip[0], oip[1], m2_ops[:, 3], always_on)
        lp_nv, ent_nv = FactorizedEventHead.eval_lp_ent(nvp[0], nvp[1], m3_ops[:, 0], always_on)
        lp_dp, ent_dp = FactorizedEventHead.eval_lp_ent(dpp[0], dpp[1], m3_ops[:, 1], always_on)

        total_lp = lp_c + lp_f + lp_t + lp_d + 0.4 * (lp_e + lp_s + lp_ds + lp_tk + lp_pl + lp_mio + lp_oi + lp_nv + lp_dp)
        total_ent = ent_c + ent_f + ent_t + ent_d + 0.2 * (ent_e + ent_s + ent_ds + ent_tk + ent_pl + ent_mio + ent_oi + ent_nv + ent_dp)
        return total_lp, total_ent, val


# =================================================================================================
# Layer 2: `24x36` Theater Transformer V4 (~2.6M params, 4 Role Maps + Air + 6-Army CP Abilities)
# =================================================================================================

class TheaterTransformerV4(nn.Module):
    """Global Multi-Front Self-Attention Theater Chief of Staff (`96x128` -> `12x18` Transformer -> `24x36` x 4)."""

    def __init__(
        self,
        prov_feat_dim: int = 18,
        num_regions: int = 169,
        macro_dim: int = 96,
        d_model: int = 256,
        n_layers: int = 3,
        nhead: int = 8,
    ) -> None:
        super().__init__()
        self.prov_feat_dim = prov_feat_dim
        self.num_regions = num_regions
        self.op_h = 24
        self.op_w = 36
        self.tok_h = 12
        self.tok_w = 18

        self.enc = nn.Sequential(
            ConvGNAct(prov_feat_dim + 1, 48, stride=2),  # 48x64
            ConvGNAct(48, 96, stride=2),                 # 24x32
            ResConvBlock(96),
            ConvGNAct(96, d_model, stride=2),            # 12x16 -> adaptive 12x18
        )
        self.macro_proj = nn.Linear(macro_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.tok_h * self.tok_w, d_model) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, nhead, d_model * 3) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

        self.up_dir = nn.Sequential(
            nn.ConvTranspose2d(d_model, 96, kernel_size=2, stride=2, bias=False),  # 12x18 -> 24x36
            nn.GroupNorm(8, 96),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, 4, kernel_size=3, padding=1),  # [off_inf, def_hold, off_armor, off_spec]
        )
        self.dir_log_std = nn.Parameter(torch.full((4,), -1.25))
        self.air_head = nn.Linear(d_model + macro_dim, num_regions)
        self.air_log_std = nn.Parameter(torch.full((num_regions,), -1.15))
        # 6-Army Factorized Binary-Gate CP Ability Heads (`gate[Hold/Act, bias=+1.1]` + unbiased 4-ability choice!)
        self.cp_gate = nn.Linear(d_model + macro_dim, 6 * 2)
        self.cp_op = nn.Linear(d_model + macro_dim, 6 * 4)
        nn.init.zeros_(self.cp_gate.weight)
        nn.init.zeros_(self.cp_gate.bias)
        self.cp_gate.bias.data[0::2] = 1.1  # ~75% Hold per army, easily crossed in deterministic mode!

        self.critic_net = FastSpatialCriticV4(prov_feat_dim + 1)
        self.enc.to(memory_format=torch.channels_last)
        self.critic_net.to(memory_format=torch.channels_last)

    def actor_parameters(self):
        for n, p in self.named_parameters():
            if not n.startswith("critic_net."):
                yield p

    def critic_parameters(self):
        return self.critic_net.parameters()

    def _encode(self, actor_grid: torch.Tensor, macro_obs: torch.Tensor):
        if actor_grid.shape[-1] == self.prov_feat_dim + 1:
            actor_grid = actor_grid.permute(0, 3, 1, 2)
        h = self.enc(actor_grid)
        h = F.interpolate(h, size=(self.tok_h, self.tok_w), mode="bilinear", align_corners=False)
        b, c, th, tw = h.shape
        toks = h.flatten(2).transpose(1, 2)  # [B, 216, d_model]
        m_cond = self.macro_proj(macro_obs.to(toks.dtype)).unsqueeze(1)
        toks = toks + self.pos_emb.to(toks.dtype) + m_cond
        for blk in self.blocks:
            toks = blk(toks)
        toks = self.norm(toks)
        fmap = toks.transpose(1, 2).reshape(b, c, th, tw)
        dir_mu = self.up_dir(fmap).float()  # [B, 4, 24, 36]
        g_pool = torch.cat([toks.mean(dim=1).float(), macro_obs.float()], dim=-1)
        air_mu = self.air_head(g_pool).float()
        cp_gate = self.cp_gate(g_pool).float().view(b, 6, 2)
        cp_op = self.cp_op(g_pool).float().view(b, 6, 4)
        return dir_mu, air_mu, cp_gate, cp_op

    def critic_value(self, critic_grid: torch.Tensor, side_id: torch.Tensor) -> torch.Tensor:
        if critic_grid.shape[-1] == self.prov_feat_dim + 1:
            critic_grid = critic_grid.permute(0, 3, 1, 2)
        return self.critic_net(critic_grid, side_id)

    @torch.no_grad()
    def act(
        self,
        actor_grid: torch.Tensor,
        critic_grid: torch.Tensor | None,
        macro_obs: torch.Tensor,
        side_id: torch.Tensor,
        deterministic: bool = False,
    ):
        dir_mu, air_mu, cp_gate, cp_op = self._encode(actor_grid, macro_obs)
        d_ls = self.dir_log_std.clamp(-2.5, -0.4).view(1, 4, 1, 1)
        a_ls = self.air_log_std.clamp(-2.5, -0.4).view(1, -1)
        d_std = d_ls.exp()
        a_std = a_ls.exp()
        raw_dir = dir_mu if deterministic else (dir_mu + d_std * torch.randn_like(dir_mu))
        raw_air = air_mu if deterministic else (air_mu + a_std * torch.randn_like(air_mu))
        # Variance-preserving Gaussian log-prob (`sqrt(4*24*36) ~ 58`, scaled cleanly to match PPO clip)
        lp_d = (-0.5 * (((raw_dir - dir_mu) / d_std) ** 2 + 2.0 * d_ls + math.log(2.0 * math.pi))).mean(dim=(1, 2, 3)) * 28.0
        lp_a = (-0.5 * (((raw_air - air_mu) / a_std) ** 2 + 2.0 * a_ls + math.log(2.0 * math.pi))).mean(dim=-1) * 8.0

        glp = F.log_softmax(cp_gate, dim=-1)
        olp = F.log_softmax(cp_op, dim=-1)
        if deterministic:
            do_act = cp_gate[:, :, 1] > cp_gate[:, :, 0]
            op_idx = cp_op.argmax(dim=-1)
        else:
            do_act = torch.distributions.Categorical(logits=cp_gate).sample() == 1
            op_idx = torch.distributions.Categorical(logits=cp_op).sample()
        cp_act = torch.where(do_act, op_idx + 1, torch.zeros_like(op_idx))
        lp_cp = torch.where(
            do_act,
            glp[:, :, 1] + olp.gather(-1, op_idx.unsqueeze(-1)).squeeze(-1),
            glp[:, :, 0],
        ).mean(dim=-1)

        val = self.critic_value(critic_grid, side_id) if critic_grid is not None else torch.zeros_like(side_id)
        return (
            raw_dir,
            raw_air,
            torch.sigmoid(raw_dir),
            F.softmax(raw_air, dim=-1),
            cp_act.to(torch.uint8),
            lp_d + lp_a + lp_cp,
            val,
        )

    def evaluate(
        self,
        actor_grid: torch.Tensor,
        critic_grid: torch.Tensor,
        macro_obs: torch.Tensor,
        side_id: torch.Tensor,
        raw_dir: torch.Tensor,
        raw_air: torch.Tensor,
        cp_act: torch.Tensor,
    ):
        dir_mu, air_mu, cp_gate, cp_op = self._encode(actor_grid, macro_obs)
        d_ls = self.dir_log_std.clamp(-2.5, -0.4).view(1, 4, 1, 1)
        a_ls = self.air_log_std.clamp(-2.5, -0.4).view(1, -1)
        d_std = d_ls.exp()
        a_std = a_ls.exp()
        lp_d = (-0.5 * (((raw_dir - dir_mu) / d_std) ** 2 + 2.0 * d_ls + math.log(2.0 * math.pi))).mean(dim=(1, 2, 3)) * 28.0
        lp_a = (-0.5 * (((raw_air - air_mu) / a_std) ** 2 + 2.0 * a_ls + math.log(2.0 * math.pi))).mean(dim=-1) * 8.0
        ent_d = (0.5 + 0.5 * math.log(2.0 * math.pi) + d_ls).mean()
        ent_a = (0.5 + 0.5 * math.log(2.0 * math.pi) + a_ls).mean()

        glp = F.log_softmax(cp_gate, dim=-1)
        gp = glp.exp()
        olp = F.log_softmax(cp_op, dim=-1)
        op_p = olp.exp()
        act_l = cp_act.long()
        is_act = act_l > 0
        op_idx = (act_l - 1).clamp_min(0)
        lp_cp = torch.where(
            is_act,
            glp[:, :, 1] + olp.gather(-1, op_idx.unsqueeze(-1)).squeeze(-1),
            glp[:, :, 0],
        ).mean(dim=-1)
        ent_g = -(gp * glp.clamp_min(-30.0)).sum(dim=-1)
        ent_o = -(op_p * olp.clamp_min(-30.0)).sum(dim=-1)
        ent_cp = (ent_g + gp[:, :, 1] * ent_o).mean(dim=-1)
        val = self.critic_value(critic_grid, side_id)
        return lp_d + lp_a + lp_cp, ent_d + ent_a + 0.25 * ent_cp, val


# =================================================================================================
# Layer 1: `96x128` U-Net + 2-Hop Exact Province Adjacency Ego-GNN (~5.2M params)
# =================================================================================================

class MegaV4TacticalGNNNet(nn.Module):
    """
    Eliminates 48x64 All-Europe aliasing via:
      1) `96x128` Multi-Scale Spatial U-Net (`out_ch=96`, 4x finer cells!)
      2) Exact Province-Border 2-Hop Ego-GNN Message Passing around every active division
         using exact `(distance_km, small_river, large_river, railway_level)` edge attributes!
      3) Conditioned on Layer 2's `24x36 x 4` Role-Specialized Schwerpunkt Maps + `ctx_3`.
    """

    def __init__(
        self,
        prov_feat_dim: int,
        unit_feat_dim: int,
        neighbor_table: torch.Tensor,
        neighbor_attr: torch.Tensor,
        prov_xy: torch.Tensor,
        hidden_dim: int = 192,
        grid_h: int = 96,
        grid_w: int = 128,
    ) -> None:
        super().__init__()
        self.prov_feat_dim = prov_feat_dim
        self.unit_feat_dim = unit_feat_dim
        self.hidden_dim = hidden_dim
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.out_h = grid_h // 2
        self.out_w = grid_w // 2
        self.max_degree = neighbor_table.shape[1]

        self.register_buffer("nb_valid", neighbor_table >= 0)
        self.register_buffer("nb_idx", neighbor_table.clamp_min(0).long())
        self.register_buffer("nb_attr", neighbor_attr.float())  # [N, D, 4]

        gx = (prov_xy[:, 0] * (grid_w - 1)).round().long().clamp(0, grid_w - 1)
        gy = (prov_xy[:, 1] * (grid_h - 1)).round().long().clamp(0, grid_h - 1)
        op_x = (prov_xy[:, 0] * 35.0).round().long().clamp(0, 35)
        op_y = (prov_xy[:, 1] * 23.0).round().long().clamp(0, 23)
        self.register_buffer("prov_op_cell", op_y * 36 + op_x)  # 24x36 Layer-2 cell index!

        spatial_ch = 96
        self.actor_unet = MultiScaleSpatialUNetV4(prov_feat_dim + 1, out_ch=spatial_ch)

        # 2-Hop Exact Province Ego-GNN (aggregates exact border-neighbor raw + spatial + edge features!)
        # Hop 1: per-neighbor edge-conditioned message `[prov_feat + spatial_ch + edge_4 + dir_4] -> hidden_dim`
        self.gnn_nb_msg = nn.Sequential(
            nn.Linear(prov_feat_dim + spatial_ch + 4 + 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
        )
        # Attention gate so each unit focuses on critical enemy/river/rail neighbors during Hop-1 aggregation
        self.gnn_att_gate = nn.Linear(hidden_dim, 1)
        # Hop 2: factorized `[nb_h, gnn_ctx]` fusion (mathematically identical to Linear(2H->H)(cat), zero 2H copy!)
        self.gnn_hop2_nb = nn.Linear(hidden_dim, hidden_dim)
        self.gnn_hop2_ctx = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.gnn_hop2_out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Unit query fuses `[unit_feats, u_raw, u_sp, u_dir(4), gnn_ctx(hidden_dim), ctx_4]`
        self.unit_query = nn.Sequential(
            nn.Linear(unit_feat_dim + prov_feat_dim + spatial_ch + 4 + hidden_dim + 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.hold_head = nn.Linear(hidden_dim, 1)
        self.sr_head = nn.Linear(hidden_dim, 1)
        self.continue_bias = nn.Parameter(torch.tensor([0.30, 0.75], dtype=torch.float32))

        self.critic_net = FastSpatialCriticV4(prov_feat_dim + 1)
        self.actor_unet.to(memory_format=torch.channels_last)
        self.critic_net.to(memory_format=torch.channels_last)

    def actor_parameters(self):
        for n, p in self.named_parameters():
            if not n.startswith("critic_net."):
                yield p

    def critic_parameters(self):
        return self.critic_net.parameters()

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

        spatial_map = self.actor_unet(actor_grid)  # [B, 96, 48, 64]
        sp_cells = spatial_map.permute(0, 2, 3, 1).reshape(b, self.out_h * self.out_w, -1)

        batch_idx = torch.arange(b, device=actor_grid.device).unsqueeze(1)
        u_sp = sp_cells[batch_idx, u_cell.long()]                      # [B, U, 96]
        nb_sp = sp_cells[batch_idx.unsqueeze(-1), nb_cell.long()]      # [B, U, D, 96]

        dir_flat = dir_map.permute(0, 2, 3, 1).reshape(b, 864, 4).to(unit_feats.dtype)
        up_l = unit_provs.clamp_min(0).long()
        u_op = self.prov_op_cell[up_l]
        nb_op = self.prov_op_cell[self.nb_idx[up_l]]
        u_dir = dir_flat[batch_idx, u_op]                              # [B, U, 4]
        nb_dir = dir_flat[batch_idx.unsqueeze(-1), nb_op]              # [B, U, D, 4]
        u_nb_attr = self.nb_attr[up_l].to(nb_raw.dtype)                # [B, U, D, 4]

        # Hop 1: Edge-conditioned neighbor messages directly on exact province borders!
        nb_in = torch.cat([nb_raw, nb_sp, u_nb_attr, nb_dir], dim=-1)  # [B, U, D, Fp+96+8]
        nb_h = self.gnn_nb_msg(nb_in)                                  # [B, U, D, H]

        # Masked attention aggregation across valid neighbors -> exact local frontline ego-context
        nb_mask = action_mask[:, :, 1:] > 0                            # [B, U, D]
        att_s = self.gnn_att_gate(nb_h).squeeze(-1).float().masked_fill(~nb_mask, -1e9)
        att_w = F.softmax(att_s, dim=-1).to(nb_h.dtype)
        att_w = torch.where(nb_mask, att_w, torch.zeros_like(att_w))
        gnn_ctx = (nb_h * att_w.unsqueeze(-1)).sum(dim=2)              # [B, U, H]

        # Hop 2: Refine each neighbor key with the aggregated ego-neighborhood context!
        k_nbs = self.gnn_hop2_out(self.gnn_hop2_nb(nb_h) + self.gnn_hop2_ctx(gnn_ctx).unsqueeze(2))

        ctx_4 = torch.cat([side_id.unsqueeze(-1), ctx_3], dim=-1).to(unit_feats.dtype).unsqueeze(1).expand(b, u, 4)
        q = self.unit_query(torch.cat([unit_feats, u_raw, u_sp, u_dir, gnn_ctx, ctx_4], dim=-1))
        hold_logit = self.hold_head(q)
        sr_logit = self.sr_head(q).squeeze(-1).float() - 1.5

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
            actor_grid, u_raw, nb_raw, u_cell, nb_cell,
            unit_feats, unit_provs, unit_target_slot, action_mask, side_id, dir_map, ctx_3,
        )
        alive_f = unit_alive.float()
        if deterministic:
            actions = logits.argmax(dim=-1)
            sr_flags = (sr_logit > 0.0).to(torch.uint8)
        else:
            u_r = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
            actions = (logits - torch.log(-torch.log(u_r))).argmax(dim=-1)
            sr_flags = (torch.rand_like(sr_logit) < torch.sigmoid(sr_logit)).to(torch.uint8)

        log_p = F.log_softmax(logits, dim=-1)
        chosen_lp = log_p.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        sr_lp = -F.binary_cross_entropy_with_logits(sr_logit, sr_flags.float(), reduction="none")

        # Brain-mode urgency score: preference margin over HOLD + armor/frontline tactical saliency!
        p_hold = log_p[:, :, 0].exp()
        is_armor = unit_feats[:, :, 4].float()
        urgency = (1.0 - p_hold) * (1.0 + 0.55 * is_armor) * alive_f

        # Exact GPU Top-K Dual-Mode `exec_mask` matching Rust `apply_dual_mode_actions` (100% On-Policy!)
        mb = ctx_3[:, 0].float()
        b_sz, u_sz = actions.shape
        exec_mask = alive_f.clone()
        is_brain = mb < 0.99
        if is_brain.any():
            n_alive = alive_f.sum(dim=-1)
            k_cap = torch.where(mb <= 0.001, torch.zeros_like(mb), (n_alive * mb).ceil().clamp(1.0, 64.0)).long()
            ranks = urgency.masked_fill(unit_alive == 0, -1e9).argsort(dim=-1, descending=True).argsort(dim=-1)
            brain_exec = (ranks < k_cap.unsqueeze(-1)) & (unit_alive > 0)
            exec_mask = torch.where(is_brain.unsqueeze(-1), brain_exec.float(), alive_f)

        n_exec = exec_mask.sum(dim=-1).clamp_min(1.0)
        total_lp = ((chosen_lp + 0.08 * sr_lp) * exec_mask).sum(dim=-1) / n_exec.sqrt()
        val = self.critic_value_fast(critic_grid, side_id) if critic_grid is not None else torch.zeros_like(side_id)
        return actions.to(torch.uint8), sr_flags, urgency, total_lp, val, exec_mask

    def evaluate_fast(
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
        side_id: torch.Tensor,
        dir_map: torch.Tensor,
        ctx_3: torch.Tensor,
        actions: torch.Tensor,
        sr_flags: torch.Tensor,
        exec_mask: torch.Tensor | None = None,
    ):
        logits, sr_logit = self.actor_logits_and_sr(
            actor_grid, u_raw, nb_raw, u_cell, nb_cell,
            unit_feats, unit_provs, unit_target_slot, action_mask, side_id, dir_map, ctx_3,
        )
        log_p = F.log_softmax(logits, dim=-1)
        probs = log_p.exp()
        chosen_lp = log_p.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
        sr_lp = -F.binary_cross_entropy_with_logits(sr_logit, sr_flags.float(), reduction="none")
        ent = -(probs * log_p.clamp_min(-30.0)).sum(dim=-1)

        mask_f = exec_mask.float() if exec_mask is not None else unit_alive.float()
        n_exec = mask_f.sum(dim=-1).clamp_min(1.0)
        total_lp = ((chosen_lp + 0.08 * sr_lp) * mask_f).sum(dim=-1) / n_exec.sqrt()
        mean_ent = (ent * mask_f).sum(dim=-1) / n_exec
        val = self.critic_value_fast(critic_grid, side_id)
        return total_lp, mean_ent, val


__all__ = [
    "MegaV4TacticalGNNNet",
    "TheaterTransformerV4",
    "TemporalMacroTransformerV4",
    "intel_counter_teacher_weights",
]
