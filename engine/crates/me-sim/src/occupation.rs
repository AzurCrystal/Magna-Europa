//! Authentic HOI4 v1.20.1 + Magna Europa Occupation, Resistance, Compliance & Garrison System
//! on Single-Track `TagId(u16)` + Live `ScriptWorld` State Cores!
//!
//! Grounded directly in:
//!   - `mods/Magna-Europa/common/occupation_laws/occupation_laws.txt` (exact 8 core laws)
//!   - `mods/Magna-Europa/common/defines/EDO_defines.lua`:
//!       `NDefines.NResistance.SUPPRESSION_NEEDED_BY_RESISTANCE_POINT = 0.6`
//!   - Live `ScriptWorld.states[si].cores` (so Anschluss, Munich, Danzig, etc. core states automatically!)

use crate::buildings::MapBuildingsState;
use crate::designer::{StickyProductionState, EQ_INF, EQ_LTANK};
use me_core::*;
use me_script::world::ScriptWorld;
use serde::{Deserialize, Serialize};

pub const NUM_OCCUPATION_LAWS: usize = 8;

/// Exact Magna Europa define (`EDO_defines.lua:103`).
pub const ME_SUPPRESSION_PER_RES_POINT: f32 = 0.6;

#[derive(Debug, Clone, Copy)]
pub struct OccupationLawDef {
    pub id: u8,
    pub name: &'static str,
    pub resistance_target: f32,
    pub compliance_gain: f32,
    pub required_garrison_factor: f32,
    pub resistance_damage_to_garrison: f32,
    pub local_factories: f32,
    pub local_resources: f32,
    pub counter_spy_bonus: f32,
}

/// Exact Magna Europa `occupation_laws.txt` state modifiers.
pub const OCCUPATION_LAWS: [OccupationLawDef; NUM_OCCUPATION_LAWS] = [
    OccupationLawDef {
        id: 0, name: "foreign_civilian_oversight",
        resistance_target: 0.00, compliance_gain: 0.000, required_garrison_factor: -0.25,
        resistance_damage_to_garrison: -0.25, local_factories: 0.00, local_resources: 0.00, counter_spy_bonus: 0.0,
    },
    OccupationLawDef {
        id: 1, name: "local_police_force_garrison",
        resistance_target: -0.15, compliance_gain: -0.025, required_garrison_factor: -0.35,
        resistance_damage_to_garrison: -0.50, local_factories: 0.00, local_resources: 0.00, counter_spy_bonus: 0.0,
    },
    OccupationLawDef {
        id: 2, name: "secret_police_oversight",
        resistance_target: -0.30, compliance_gain: -0.040, required_garrison_factor: -0.15,
        resistance_damage_to_garrison: -0.15, local_factories: 0.05, local_resources: 0.05, counter_spy_bonus: 0.25,
    },
    OccupationLawDef {
        id: 3, name: "military_governor_occupation",
        resistance_target: -0.35, compliance_gain: -0.045, required_garrison_factor: 0.00,
        resistance_damage_to_garrison: 0.00, local_factories: 0.00, local_resources: 0.10, counter_spy_bonus: 0.0,
    },
    OccupationLawDef {
        id: 4, name: "martial_law_occupation",
        resistance_target: -0.60, compliance_gain: -0.055, required_garrison_factor: 0.00,
        resistance_damage_to_garrison: 0.00, local_factories: 0.00, local_resources: 0.10, counter_spy_bonus: 0.05,
    },
    OccupationLawDef {
        id: 5, name: "forced_labor_occupation",
        resistance_target: -0.40, compliance_gain: -0.080, required_garrison_factor: 0.15,
        resistance_damage_to_garrison: 0.30, local_factories: 0.05, local_resources: 0.40, counter_spy_bonus: 0.0,
    },
    OccupationLawDef {
        id: 6, name: "harsh_quotas_occupation",
        resistance_target: -0.40, compliance_gain: -0.080, required_garrison_factor: 0.25,
        resistance_damage_to_garrison: 0.50, local_factories: 0.25, local_resources: 0.00, counter_spy_bonus: 0.0,
    },
    OccupationLawDef {
        id: 7, name: "brutally_oppressive_occupation",
        resistance_target: -0.75, compliance_gain: -0.110, required_garrison_factor: 0.50,
        resistance_damage_to_garrison: 1.00, local_factories: 0.00, local_resources: 0.00, counter_spy_bonus: 0.10,
    },
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OccupationState {
    pub resistance: Vec<f32>, // 0..=100 per state_local_id
    pub compliance: Vec<f32>, // 0..=100 per state_local_id
    /// Active national occupation law per `TagId` (`0..=7`, default `3 = military_governor_occupation`).
    pub law: Vec<u8>,
    pub garrison_fulfillment: Vec<f32>,
    pub garrison_manpower_lost: Vec<f32>,
    pub garrison_eq_ic_lost: Vec<f32>,
    pub sabotage_incidents: Vec<u32>,
    pub occupied_state_count: Vec<u16>,
    pub avg_resistance: Vec<f32>,
    pub avg_compliance: Vec<f32>,
}

impl OccupationState {
    pub fn from_scenario(sc: &TheaterScenario) -> Self {
        let ns = sc.states.len();
        let nt = sc.tags.len().max(1);
        Self {
            resistance: vec![0.0; ns],
            compliance: vec![0.0; ns],
            law: vec![3; nt], // `military_governor_occupation` (exact HOI4 `starting_law = yes`)
            garrison_fulfillment: vec![1.0; nt],
            garrison_manpower_lost: vec![0.0; nt],
            garrison_eq_ic_lost: vec![0.0; nt],
            sabotage_incidents: vec![0; nt],
            occupied_state_count: vec![0; nt],
            avg_resistance: vec![0.0; nt],
            avg_compliance: vec![0.0; nt],
        }
    }

    pub fn set_law(&mut self, country: CountryId, law_id: u8) {
        if (country as usize) < self.law.len() && (law_id as usize) < NUM_OCCUPATION_LAWS {
            self.law[country as usize] = law_id;
        }
    }

    /// True if `country` holds a live core on `si` (checked directly in `ScriptWorld`!).
    #[inline]
    pub fn is_state_core_live(script: &ScriptWorld, si: usize, country: CountryId) -> bool {
        script
            .states
            .get(si)
            .map_or(false, |st| st.cores.contains(&country))
    }

    /// Occupied factory access multiplier (`1.0` on core states; `0.25 + 0.65*comp + law_bonus` on non-core!).
    #[inline]
    pub fn state_factory_mult(&self, script: &ScriptWorld, si: usize, country: CountryId) -> f32 {
        if Self::is_state_core_live(script, si, country) {
            return 1.0;
        }
        // Colonial/owned non-core territories controlled in peace start at high baseline compliance
        let st_owner = script.states.get(si).map_or(TAG_NONE, |s| s.owner);
        if st_owner != country && script.are_allied(st_owner, country) {
            return 1.0;
        }
        let cid = (country as usize).min(self.law.len().saturating_sub(1));
        let law = &OCCUPATION_LAWS[self.law[cid] as usize];
        let comp = self.compliance[si] / 100.0;
        let res_pen = (self.resistance[si] / 100.0) * 0.25;
        let c_loc_fac = script.countries.get(cid).map_or(0.0, |c| c.modifiers.local_factories);
        ((0.25 + 0.65 * comp + law.local_factories - res_pen) * (1.0 + c_loc_fac).clamp(0.50, 1.50)).clamp(0.10, 1.0)
    }

    /// Occupied resource access multiplier (`1.0` on core states; `0.35 + 0.60*comp + law_res` on non-core!).
    #[inline]
    pub fn state_resource_mult(&self, script: &ScriptWorld, si: usize, country: CountryId) -> f32 {
        if Self::is_state_core_live(script, si, country) {
            return 1.0;
        }
        let st_owner = script.states.get(si).map_or(TAG_NONE, |s| s.owner);
        if st_owner != country && script.are_allied(st_owner, country) {
            return 1.0;
        }
        let cid = (country as usize).min(self.law.len().saturating_sub(1));
        let law = &OCCUPATION_LAWS[self.law[cid] as usize];
        let comp = self.compliance[si] / 100.0;
        (0.35 + 0.60 * comp + law.local_resources).clamp(0.15, 1.0)
    }

    /// Occupied non-core manpower access multiplier (HOI4: `1.0` on core; `0.02 + 0.18*comp + non_core_manpower` on non-core!).
    #[inline]
    pub fn state_manpower_mult(&self, script: &ScriptWorld, si: usize, country: CountryId) -> f32 {
        if Self::is_state_core_live(script, si, country) {
            return 1.0;
        }
        let extra_nc = script
            .countries
            .get(country as usize)
            .map_or(0.0, |c| c.modifiers.non_core_manpower);
        let st_owner = script.states.get(si).map_or(TAG_NONE, |s| s.owner);
        let comp = if st_owner == country {
            (self.compliance[si] / 100.0).max(0.70) // Peacetime colonies (~70% compliance equiv)
        } else {
            self.compliance[si] / 100.0
        };
        (0.02 + 0.18 * comp + extra_nc).clamp(0.02, 0.45)
    }

    #[inline]
    pub fn counter_spy_bonus(&self, country: CountryId) -> f32 {
        let cid = country as usize;
        if cid >= self.law.len() || self.occupied_state_count[cid] == 0 {
            0.0
        } else {
            OCCUPATION_LAWS[self.law[cid] as usize].counter_spy_bonus
        }
    }

    /// Daily occupation tick: resistance/compliance evolution, garrison manpower & equipment drain,
    /// and resistance sabotage on occupied non-core states (synced bidirectionally with `ScriptWorld`!).
    #[allow(clippy::too_many_arguments)]
    pub fn tick_daily(
        &mut self,
        sc: &TheaterScenario,
        script: &mut ScriptWorld,
        controllers: &[CountryId],
        state_rep_prov: &[u16],
        country_slot: &[u16],
        buildings: &mut MapBuildingsState,
        sticky_prod: &mut [StickyProductionState],
        economy: &mut [crate::economy::EconomyState],
    ) -> bool {
        let nt = self.law.len();
        let mut supply_dirty = false;
        let mut occ_cnt = vec![0u16; nt];
        let mut res_sum = vec![0.0f32; nt];
        let mut comp_sum = vec![0.0f32; nt];
        let mut req_mp = vec![0.0f32; nt];
        let mut req_ic = vec![0.0f32; nt];

        for (si, st) in sc.states.iter().enumerate() {
            let rep = state_rep_prov[si] as usize;
            let ctrl = controllers.get(rep).copied().unwrap_or(COUNTRY_NEUTRAL);
            let cid = ctrl as usize;
            if ctrl == TAG_NONE
                || cid >= nt
                || Self::is_state_core_live(script, si, ctrl)
                || script.states[si].owner == ctrl
                || script.are_allied(script.states[si].owner, ctrl)
            {
                self.resistance[si] = 0.0;
                self.compliance[si] = 0.0;
                if si < script.states.len() {
                    script.states[si].resistance = 0.0;
                    script.states[si].compliance = 0.0;
                }
                continue;
            }
            let law = &OCCUPATION_LAWS[self.law[cid] as usize];
            let c_mods = &script.countries[cid].modifiers;
            let at_war = script.is_at_war(ctrl);
            occ_cnt[cid] = occ_cnt[cid].saturating_add(1);

            let vp_add = (st.total_vp as f32 * 0.4).min(15.0);
            let miss_pen = (1.0 - self.garrison_fulfillment[cid]) * 18.0;
            let res_target = (35.0
                + if at_war { 10.0 } else { 0.0 }
                + vp_add
                + (law.resistance_target + c_mods.resistance_target) * 100.0
                + (c_mods.resistance_growth + c_mods.resistance_growth_occupied) * 25.0
                - self.compliance[si] * 0.50
                + miss_pen)
                .clamp(0.0, 100.0);

            self.resistance[si] = (self.resistance[si] + (res_target - self.resistance[si]) * 0.045).clamp(0.0, 100.0);
            let comp_delta = (0.075 + law.compliance_gain + c_mods.compliance_growth * 0.05).clamp(-0.04, 0.12);
            self.compliance[si] = (self.compliance[si] + comp_delta).clamp(0.0, 100.0);

            if si < script.states.len() {
                script.states[si].resistance = self.resistance[si];
                script.states[si].compliance = self.compliance[si];
            }

            res_sum[cid] += self.resistance[si];
            comp_sum[cid] += self.compliance[si];

            let supp_needed = self.resistance[si]
                * ME_SUPPRESSION_PER_RES_POINT
                * (1.0 + law.required_garrison_factor + c_mods.required_garrison_factor).max(0.10);
            let dmg_mult = (1.0 + law.resistance_damage_to_garrison + c_mods.resistance_damage_to_garrison).max(0.20);
            let slot = country_slot.get(cid).copied().unwrap_or(u16::MAX);
            let has_armored_mp = slot != u16::MAX
                && (slot as usize) < sticky_prod.len()
                && sticky_prod[slot as usize].stockpiles_ic[EQ_LTANK] > 150.0;
            let hardness_red = if has_armored_mp { 0.65 } else { 1.0 };

            req_mp[cid] += supp_needed * 3.8 * dmg_mult * hardness_red;
            req_ic[cid] += supp_needed * 0.30 * dmg_mult * hardness_red;

            if self.resistance[si] >= 25.0 {
                let sab = ((self.resistance[si] - 25.0) / 75.0) * 0.035;
                let mut st_sab = false;
                {
                    let sb = &mut buildings.states[si];
                    if sb.effective_mil() > 0.1 {
                        sb.damaged_mil = (sb.damaged_mil + sab).min(sb.mil as f32);
                        st_sab = true;
                    } else if sb.effective_civ() > 0.1 {
                        sb.damaged_civ = (sb.damaged_civ + sab).min(sb.civ as f32);
                        st_sab = true;
                    }
                    if sb.effective_infra() > 0.1 {
                        sb.damaged_infra = (sb.damaged_infra + sab * 0.6).min(sb.infra as f32);
                        st_sab = true;
                    }
                }
                if st_sab {
                    buildings.mark_state_damaged(si);
                }
                let es = sc.provinces[rep].edge_start as usize;
                let ee = es + sc.provinces[rep].edge_len as usize;
                for ei in es..ee {
                    if buildings.edge_rail[ei] > 0 && self.resistance[si] >= 40.0 {
                        buildings.edge_rail_damage[ei] =
                            (buildings.edge_rail_damage[ei] + sab * 2.0).min(buildings.edge_rail[ei] as f32);
                        buildings.mark_rail_damaged(rep, ei);
                        supply_dirty = true;
                        break;
                    }
                }
                if sab > 0.008 {
                    self.sabotage_incidents[cid] = self.sabotage_incidents[cid].saturating_add(1);
                }
            }
        }

        for cid in 0..nt {
            self.occupied_state_count[cid] = occ_cnt[cid];
            if occ_cnt[cid] > 0 {
                self.avg_resistance[cid] = res_sum[cid] / occ_cnt[cid] as f32;
                self.avg_compliance[cid] = comp_sum[cid] / occ_cnt[cid] as f32;
            } else {
                self.avg_resistance[cid] = 0.0;
                self.avg_compliance[cid] = 0.0;
                self.garrison_fulfillment[cid] = 1.0;
                continue;
            }
            let mp_need = req_mp[cid];
            let ic_need = req_ic[cid];
            if mp_need <= 1.0 && ic_need <= 0.1 {
                self.garrison_fulfillment[cid] = 1.0;
                continue;
            }
            let slot = country_slot.get(cid).copied().unwrap_or(u16::MAX);
            if slot == u16::MAX || (slot as usize) >= economy.len() {
                self.garrison_fulfillment[cid] = 1.0;
                continue;
            }
            let s = slot as usize;
            let take_mp = mp_need.min(economy[s].manpower_pool.max(0.0));
            economy[s].manpower_pool = (economy[s].manpower_pool - take_mp).max(0.0);
            self.garrison_manpower_lost[cid] += take_mp;

            let take_ic = ic_need.min(sticky_prod[s].stockpiles_ic[EQ_INF].max(0.0));
            sticky_prod[s].stockpiles_ic[EQ_INF] = (sticky_prod[s].stockpiles_ic[EQ_INF] - take_ic).max(0.0);
            self.garrison_eq_ic_lost[cid] += take_ic;

            let f_mp = if mp_need > 1.0 { take_mp / mp_need } else { 1.0 };
            let f_ic = if ic_need > 0.1 { take_ic / ic_need } else { 1.0 };
            self.garrison_fulfillment[cid] = (0.5 * f_mp + 0.5 * f_ic).clamp(0.0, 1.0);
        }
        supply_dirty
    }

    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        for (i, &cnt) in self.occupied_state_count.iter().enumerate() {
            if cnt > 0 {
                h ^= ((i as u64) << 16) | (self.law[i] as u64);
                h = h.wrapping_mul(PRIME);
            }
        }
        for i in 0..self.resistance.len() {
            if self.resistance[i] > 0.01 || self.compliance[i] > 0.01 {
                let p = ((i as u64) << 32)
                    | (((self.resistance[i] * 10.0) as u64) << 16)
                    | ((self.compliance[i] * 10.0) as u64);
                h ^= p;
                h = h.wrapping_mul(PRIME);
            }
        }
        h
    }
}
