//! M2 Authentic HOI4 v1.20.1 + Magna Europa Occupation, Resistance, Compliance & Garrison System.
//!
//! Grounded directly in:
//!   - `mods/Magna-Europa/common/occupation_laws/occupation_laws.txt` (exact 8 core laws)
//!   - `mods/Magna-Europa/common/defines/EDO_defines.lua`:
//!       `NDefines.NResistance.SUPPRESSION_NEEDED_BY_RESISTANCE_POINT = 0.6`
//!
//! Every non-core occupied state tracks real `resistance (0..100)` and `compliance (0..100)`:
//!   - Resistance drains real manpower & Infantry/Armor equipment from `manpower_pool` and `StickyProductionState`
//!   - High resistance (>25%) physically sabotages local factories, infra, and railways (forcing CIV repair!)
//!   - Compliance unlocks up to 90% of occupied factories & resources (`0.25 + 0.65 * compliance + law_bonus`).

use crate::buildings::MapBuildingsState;
use crate::designer::{StickyProductionState, EQ_INF, EQ_LTANK};
use me_core::*;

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

#[derive(Debug, Clone)]
pub struct OccupationState {
    pub resistance: Vec<f32>, // 0..=100 per state_local_id
    pub compliance: Vec<f32>, // 0..=100 per state_local_id
    /// Active national occupation law (`0..=7`, default `3 = military_governor_occupation`).
    pub law: [u8; MAX_NATIONS],
    /// Live garrison fulfillment ratio (`0.0..=1.0`) per country.
    pub garrison_fulfillment: [f32; MAX_NATIONS],
    /// Telemetry: cumulative garrison manpower & equipment IC drained + sabotage count.
    pub garrison_manpower_lost: [f32; MAX_NATIONS],
    pub garrison_eq_ic_lost: [f32; MAX_NATIONS],
    pub sabotage_incidents: [u32; MAX_NATIONS],
    /// Cached summary averages per country for O(1) macro obs.
    pub occupied_state_count: [u16; MAX_NATIONS],
    pub avg_resistance: [f32; MAX_NATIONS],
    pub avg_compliance: [f32; MAX_NATIONS],
    /// True once Anschluss cores Austrian states (`AUS`) for Germany (HOI4 `add_core_of = GER`).
    pub ger_anschluss_cored: bool,
    /// True once Munich Agreement cores Sudetenland western border states for Germany.
    pub ger_sudeten_cored: bool,
}

impl OccupationState {
    pub fn from_scenario(sc: &TheaterScenario) -> Self {
        let ns = sc.states.len();
        let start_post_anschluss = !sc.start_date.starts_with("1936");
        Self {
            resistance: vec![0.0; ns],
            compliance: vec![0.0; ns],
            law: [3; MAX_NATIONS], // `military_governor_occupation` (exact HOI4 `starting_law = yes`)
            garrison_fulfillment: [1.0; MAX_NATIONS],
            garrison_manpower_lost: [0.0; MAX_NATIONS],
            garrison_eq_ic_lost: [0.0; MAX_NATIONS],
            sabotage_incidents: [0; MAX_NATIONS],
            occupied_state_count: [0; MAX_NATIONS],
            avg_resistance: [0.0; MAX_NATIONS],
            avg_compliance: [0.0; MAX_NATIONS],
            ger_anschluss_cored: start_post_anschluss,
            ger_sudeten_cored: start_post_anschluss,
        }
    }

    pub fn set_law(&mut self, country: CountryId, law_id: u8) {
        if (country as usize) < MAX_NATIONS && (law_id as usize) < NUM_OCCUPATION_LAWS {
            self.law[country as usize] = law_id;
        }
    }

    #[inline]
    pub fn is_state_core(sc: &TheaterScenario, si: usize, st: &StateData, country: CountryId) -> bool {
        if country as usize >= MAX_NATIONS {
            return true;
        }
        sc.is_state_core_for(si, country) || st.initial_owner == country
    }

    #[inline]
    pub fn is_state_core_live(&self, sc: &TheaterScenario, si: usize, st: &StateData, country: CountryId) -> bool {
        if Self::is_state_core(sc, si, st, country) {
            return true;
        }
        if self.ger_anschluss_cored
            && country == NATION_GER
            && sc.state_owner_tag_real(si) == Some(*b"AUS")
        {
            return true;
        }
        false
    }

    /// Occupied factory access multiplier (`1.0` on core/allied states; `0.25 + 0.65*comp + law_bonus` on occupied!).
    #[inline]
    pub fn state_factory_mult(&self, sc: &TheaterScenario, si: usize, country: CountryId) -> f32 {
        let st = &sc.states[si];
        if self.is_state_core_live(sc, si, st, country) || same_faction(st.initial_owner, country, sc.is_8nation()) {
            return 1.0;
        }
        let cid = (country as usize).min(MAX_NATIONS - 1);
        let law = &OCCUPATION_LAWS[self.law[cid] as usize];
        let comp = self.compliance[si] / 100.0;
        let res_pen = (self.resistance[si] / 100.0) * 0.25;
        (0.25 + 0.65 * comp + law.local_factories - res_pen).clamp(0.10, 1.0)
    }

    /// Occupied resource access multiplier (`1.0` on core/allied states; `0.35 + 0.60*comp + law_res` on occupied!).
    #[inline]
    pub fn state_resource_mult(&self, sc: &TheaterScenario, si: usize, country: CountryId) -> f32 {
        let st = &sc.states[si];
        if self.is_state_core_live(sc, si, st, country) || same_faction(st.initial_owner, country, sc.is_8nation()) {
            return 1.0;
        }
        let cid = (country as usize).min(MAX_NATIONS - 1);
        let law = &OCCUPATION_LAWS[self.law[cid] as usize];
        let comp = self.compliance[si] / 100.0;
        (0.35 + 0.60 * comp + law.local_resources).clamp(0.15, 1.0)
    }

    /// Occupied non-core manpower access multiplier (HOI4: `1.0` on core states; `0.02 + 0.18*compliance` on non-core!).
    #[inline]
    pub fn state_manpower_mult(&self, sc: &TheaterScenario, si: usize, country: CountryId) -> f32 {
        let st = &sc.states[si];
        if sc.is_8nation() && sc.v5_meta.is_some() {
            if sc.is_state_core_for(si, country)
                || (self.ger_anschluss_cored && country == NATION_GER && sc.state_owner_tag_real(si) == Some(*b"AUS"))
            {
                return 1.0;
            }
            // Colonial / allied territories owned at start start at ~70% compliance equivalent (`~0.14x` non-core mp)
            let comp = if same_faction(st.initial_owner, country, true) {
                0.70
            } else {
                self.compliance[si] / 100.0
            };
            return (0.02 + 0.18 * comp).clamp(0.02, 0.25);
        }
        if self.is_state_core_live(sc, si, st, country) || same_faction(st.initial_owner, country, sc.is_8nation()) {
            return 1.0;
        }
        let comp = self.compliance[si] / 100.0;
        (0.02 + 0.18 * comp).clamp(0.02, 0.25)
    }

    /// Counter-spy bonus from Secret Police / Martial Law on occupied territories.
    #[inline]
    pub fn counter_spy_bonus(&self, country: CountryId) -> f32 {
        let cid = (country as usize).min(MAX_NATIONS - 1);
        if self.occupied_state_count[cid] == 0 {
            0.0
        } else {
            OCCUPATION_LAWS[self.law[cid] as usize].counter_spy_bonus
        }
    }

    /// Daily occupation tick: resistance/compliance evolution, real garrison manpower & equipment drain,
    /// and physical resistance sabotage on occupied factories, infra, and railways!
    #[allow(clippy::too_many_arguments)]
    pub fn tick_daily(
        &mut self,
        sc: &TheaterScenario,
        controllers: &[CountryId],
        state_rep_prov: &[u16],
        buildings: &mut MapBuildingsState,
        sticky_prod: &mut [StickyProductionState; MAX_NATIONS],
        manpower_pools: &mut [f32; MAX_NATIONS],
        war_active: bool,
        is_8nation: bool,
        num_nations: usize,
        himmler_active: bool,
    ) -> bool {
        let mut supply_dirty = false;
        let mut occ_cnt = [0u16; MAX_NATIONS];
        let mut res_sum = [0.0f32; MAX_NATIONS];
        let mut comp_sum = [0.0f32; MAX_NATIONS];
        let mut req_mp = [0.0f32; MAX_NATIONS];
        let mut req_ic = [0.0f32; MAX_NATIONS];

        for (si, st) in sc.states.iter().enumerate() {
            let rep = state_rep_prov[si] as usize;
            let ctrl = controllers.get(rep).copied().unwrap_or(COUNTRY_NEUTRAL);
            if (ctrl as usize) >= num_nations || self.is_state_core_live(sc, si, st, ctrl) || same_faction(st.initial_owner, ctrl, is_8nation) {
                self.resistance[si] = 0.0;
                self.compliance[si] = 0.0;
                continue;
            }
            let cid = ctrl as usize;
            let law = &OCCUPATION_LAWS[self.law[cid] as usize];
            occ_cnt[cid] = occ_cnt[cid].saturating_add(1);

            // Base resistance target (`35%` + `10%` war + VP importance + law - compliance/2 + missing garrison penalty)
            let vp_add = (st.total_vp as f32 * 0.4).min(15.0);
            let miss_pen = (1.0 - self.garrison_fulfillment[cid]) * 18.0;
            let himmler_red = if himmler_active && ctrl == NATION_GER { -10.0 } else { 0.0 };
            let res_target = (35.0
                + if war_active { 10.0 } else { 0.0 }
                + vp_add
                + law.resistance_target * 100.0
                + himmler_red
                - self.compliance[si] * 0.50
                + miss_pen)
                .clamp(0.0, 100.0);

            self.resistance[si] = (self.resistance[si] + (res_target - self.resistance[si]) * 0.045).clamp(0.0, 100.0);
            // Base daily compliance growth `+0.075%/day` modified by law
            let comp_delta = (0.075 + law.compliance_gain).clamp(-0.04, 0.095);
            self.compliance[si] = (self.compliance[si] + comp_delta).clamp(0.0, 100.0);

            res_sum[cid] += self.resistance[si];
            comp_sum[cid] += self.compliance[si];

            // Exact Magna Europa garrison requirement (`SUPPRESSION_NEEDED_BY_RESISTANCE_POINT = 0.6`)
            let supp_needed = self.resistance[si]
                * ME_SUPPRESSION_PER_RES_POINT
                * (1.0 + law.required_garrison_factor).max(0.10);
            let dmg_mult = (1.0 + law.resistance_damage_to_garrison).max(0.20);
            // Armored car / light tank hardness reduces garrison casualties if available
            let has_armored_mp = sticky_prod[cid].stockpiles_ic[EQ_LTANK] > 150.0;
            let hardness_red = if has_armored_mp { 0.65 } else { 1.0 };

            req_mp[cid] += supp_needed * 3.8 * dmg_mult * hardness_red;
            req_ic[cid] += supp_needed * 0.30 * dmg_mult * hardness_red;

            // Physical Resistance Sabotage when resistance > 25% (damages local factories, infra, and railways!)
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
                // Sabotage railway connected to state's representative province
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

        // Deduct real daily garrison manpower & equipment IC from national pools!
        for cid in 0..num_nations.min(MAX_NATIONS) {
            self.occupied_state_count[cid] = occ_cnt[cid];
            if occ_cnt[cid] > 0 {
                self.avg_resistance[cid] = res_sum[cid] / occ_cnt[cid] as f32;
                self.avg_compliance[cid] = comp_sum[cid] / occ_cnt[cid] as f32;
            } else {
                self.avg_resistance[cid] = 0.0;
                self.avg_compliance[cid] = 0.0;
            }
            let mp_need = req_mp[cid];
            let ic_need = req_ic[cid];
            if mp_need <= 1.0 && ic_need <= 0.1 {
                self.garrison_fulfillment[cid] = 1.0;
                continue;
            }
            let take_mp = mp_need.min(manpower_pools[cid].max(0.0));
            manpower_pools[cid] = (manpower_pools[cid] - take_mp).max(0.0);
            self.garrison_manpower_lost[cid] += take_mp;

            let take_ic = ic_need.min(sticky_prod[cid].stockpiles_ic[EQ_INF].max(0.0));
            sticky_prod[cid].stockpiles_ic[EQ_INF] =
                (sticky_prod[cid].stockpiles_ic[EQ_INF] - take_ic).max(0.0);
            self.garrison_eq_ic_lost[cid] += take_ic;

            let f_mp = if mp_need > 1.0 { take_mp / mp_need } else { 1.0 };
            let f_ic = if ic_need > 0.1 { take_ic / ic_need } else { 1.0 };
            self.garrison_fulfillment[cid] = (0.5 * f_mp + 0.5 * f_ic).clamp(0.0, 1.0);
        }
        supply_dirty
    }

    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        for &l in &self.law {
            h ^= l as u64;
            h = h.wrapping_mul(PRIME);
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
