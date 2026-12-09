//! Native Single-Track `TagId(u16)` + `ScriptWorld` National Economy, Construction,
//! Real 6-Resource Extraction & Trade, Sticky MIL Production, Fuel, Manpower, & Recruitment Engine!

use crate::buildings::MapBuildingsState;
use crate::designer::{
    DivisionEquipState, EQ_AA, EQ_ART, EQ_AT, EQ_CAS, EQ_FIGHTER, EQ_HTANK, EQ_INF, EQ_LTANK,
    EQ_MECH, EQ_MTANK, EQ_SPG, EQ_SUP, EQ_TAC, EQ_TD, EQ_TRUCK,
};
use crate::grand_systems::{self, NUM_BUILD_TYPES, NUM_PROD_LINES, NUM_RECRUIT_TYPES};
use crate::{Division, SimState};
use me_core::*;
use me_script::world::{CountryRuntime, ScriptWorld};
use serde::{Deserialize, Serialize};

pub const MACRO_FEAT_DIM: usize = 128;
pub const MACRO_FEAT_DIM_V5: usize = 160;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EconomyState {
    pub base_civ: u32,
    pub base_mil: u32,
    pub built_civ: f32,
    pub built_mil: f32,
    pub built_synth: f32,
    pub built_infra: f32,
    pub built_radar_aa: f32,
    pub radar_total: f32,
    pub static_aa_total: f32,
    pub built_forts: f32,
    pub pending_civ_to_mil: u8,
    pub civ_factories: u32,
    pub mil_factories: u32,
    pub trade_civ: u32,
    pub free_civ: f32,
    pub max_building_slots: f32,

    pub coal_supply: f32,
    pub energy_ratio: f32,
    pub fuel_stockpile: f32,
    pub fuel_max: f32,
    pub fuel_ratio: f32,

    pub resources_avail: [f32; 6],
    pub resources_balance: [f32; 6],

    pub manpower_pool: f32,
    pub core_population: f32,

    pub inf_eq_ic: f32,
    pub art_eq_ic: f32,
    pub at_eq_ic: f32,
    pub aa_eq_ic: f32,
    pub mot_eq_ic: f32,
    pub armor_eq_ic: f32,
    pub fighter_ic: f32,
    pub cas_ic: f32,
    pub at_aa_ic: f32,
    pub equipment_ic: f32,
    pub air_ic: f32,

    pub art_level: f32,
    pub at_level: f32,
    pub aa_level: f32,
    pub at_aa_level: f32,

    pub line_mils: [f32; NUM_PROD_LINES],
    pub line_eff: [f32; NUM_PROD_LINES],
    pub line_res_factor: [f32; NUM_PROD_LINES],

    pub daily_mil_ic: f32,
    pub daily_civ_ic: f32,

    pub build_weights: [f32; NUM_BUILD_TYPES],
    pub prod_weights: [f32; NUM_PROD_LINES],
    pub recruit_weights: [f32; NUM_RECRUIT_TYPES],
    pub build_progress: [f32; NUM_BUILD_TYPES],
    pub recruit_accum: f32,
    pub divs_recruited: u16,
}

impl Default for EconomyState {
    fn default() -> Self {
        Self {
            base_civ: 0,
            base_mil: 0,
            built_civ: 0.0,
            built_mil: 0.0,
            built_synth: 0.0,
            built_infra: 0.0,
            built_radar_aa: 0.0,
            radar_total: 0.0,
            static_aa_total: 0.0,
            built_forts: 0.0,
            pending_civ_to_mil: 0,
            civ_factories: 0,
            mil_factories: 0,
            trade_civ: 0,
            free_civ: 10.0,
            max_building_slots: 120.0,
            coal_supply: 0.0,
            energy_ratio: 1.0,
            fuel_stockpile: 25_000.0,
            fuel_max: 50_000.0,
            fuel_ratio: 1.0,
            resources_avail: [20.0, 120.0, 40.0, 25.0, 20.0, 15.0],
            resources_balance: [10.0, 40.0, 10.0, 5.0, 5.0, 2.0],
            manpower_pool: 200_000.0,
            core_population: 10_000_000.0,
            inf_eq_ic: 12_000.0,
            art_eq_ic: 0.0,
            at_eq_ic: 0.0,
            aa_eq_ic: 0.0,
            mot_eq_ic: 3_000.0,
            armor_eq_ic: 6_000.0,
            fighter_ic: 2_000.0,
            cas_ic: 1_000.0,
            at_aa_ic: 0.0,
            equipment_ic: 18_000.0,
            air_ic: 3_000.0,
            art_level: 0.0,
            at_level: 0.0,
            aa_level: 0.0,
            at_aa_level: 0.0,
            line_mils: [2.0; NUM_PROD_LINES],
            line_eff: [0.50; NUM_PROD_LINES],
            line_res_factor: [1.0; NUM_PROD_LINES],
            daily_mil_ic: 40.0,
            daily_civ_ic: 30.0,
            build_weights: [0.34, 0.42, 0.10, 0.06, 0.04, 0.04],
            prod_weights: [0.24, 0.13, 0.07, 0.06, 0.08, 0.18, 0.15, 0.09],
            recruit_weights: [0.64, 0.18, 0.18],
            build_progress: [0.0; NUM_BUILD_TYPES],
            recruit_accum: 0.0,
            divs_recruited: 0,
        }
    }
}

fn normalize_arr<const K: usize>(v: [f32; K], fallback: [f32; K]) -> [f32; K] {
    let mut out = [0.0f32; K];
    let mut s = 0.0f32;
    for i in 0..K {
        let x = if v[i].is_finite() { v[i].max(0.0) } else { 0.0 };
        out[i] = x;
        s += x;
    }
    if s <= 1e-6 {
        return fallback;
    }
    for x in &mut out {
        *x /= s;
    }
    out
}

impl EconomyState {
    pub fn set_macro_policy(
        &mut self,
        build_weights: [f32; NUM_BUILD_TYPES],
        prod_weights: [f32; NUM_PROD_LINES],
        recruit_weights: [f32; NUM_RECRUIT_TYPES],
    ) {
        self.build_weights = normalize_arr(build_weights, [0.34, 0.42, 0.10, 0.06, 0.04, 0.04]);
        self.prod_weights = normalize_arr(prod_weights, [0.24, 0.13, 0.07, 0.06, 0.08, 0.18, 0.15, 0.09]);
        self.recruit_weights = normalize_arr(recruit_weights, [0.64, 0.18, 0.18]);
    }

    pub fn init_for_tag(
        scenario: &TheaterScenario,
        script: &ScriptWorld,
        controllers: &[CountryId],
        state_rep_prov: &[u16],
        country: CountryId,
    ) -> Self {
        let mut st = Self::default();
        let c = &script.countries[country as usize];
        let mut total_pop = 0.0f32;
        let mut total_slots = 0.0f32;
        for (si, s) in scenario.states.iter().enumerate() {
            let p = state_rep_prov[si] as usize;
            if controllers.get(p).copied() == Some(country) {
                st.base_civ += s.civ_factories as u32;
                st.base_mil += s.mil_factories as u32;
                let is_core = script.states.get(si).map_or(false, |rs| rs.cores.contains(&country));
                let mp_m = if is_core { 1.0 } else { 0.14 };
                total_pop += s.manpower as f32 * mp_m;
                total_slots += s.max_slots as f32;
            }
        }
        st.civ_factories = (st.base_civ as i32 + c.offsite_civ as i32).max(0) as u32;
        st.mil_factories = (st.base_mil as i32 + c.offsite_mil as i32).max(0) as u32;
        st.core_population = total_pop.max(500_000.0);
        let rec_ratio = c.effective_recruitable_pop();
        st.manpower_pool = (st.core_population * rec_ratio * 0.60 + c.manpower_bonus).max(15_000.0);
        st.max_building_slots = total_slots.max(40.0);

        let base_mil = st.mil_factories.max(2) as f32;
        st.coal_supply = (st.civ_factories + st.mil_factories) as f32 * 1.15;
        st.energy_ratio = 1.0;
        st.daily_mil_ic = base_mil * 4.50;
        st.daily_civ_ic = (st.civ_factories as f32) * 3.5;

        let tag_name = scenario.tag_name(country);
        st.fuel_max = (base_mil * 1_600.0).clamp(20_000.0, 450_000.0);
        st.fuel_stockpile = st.fuel_max * c.synced_fuel_ratio.clamp(0.4, 1.0);
        st.fuel_ratio = (st.fuel_stockpile / st.fuel_max).clamp(0.0, 1.0);

        match tag_name {
            "GER" => {
                st.build_weights = [0.34, 0.40, 0.14, 0.05, 0.04, 0.03];
                st.prod_weights = [0.22, 0.13, 0.06, 0.05, 0.09, 0.20, 0.15, 0.10];
                st.recruit_weights = [0.58, 0.18, 0.24];
            }
            "ENG" => {
                st.build_weights = [0.36, 0.40, 0.04, 0.08, 0.08, 0.04];
                st.prod_weights = [0.20, 0.11, 0.07, 0.06, 0.09, 0.16, 0.21, 0.10];
                st.recruit_weights = [0.58, 0.20, 0.22];
            }
            "FRA" => {
                st.build_weights = [0.30, 0.44, 0.04, 0.06, 0.06, 0.10];
                st.prod_weights = [0.26, 0.16, 0.11, 0.08, 0.07, 0.15, 0.12, 0.05];
                st.recruit_weights = [0.74, 0.12, 0.14];
            }
            "ITA" => {
                st.build_weights = [0.32, 0.44, 0.08, 0.07, 0.05, 0.04];
                st.prod_weights = [0.28, 0.14, 0.08, 0.07, 0.08, 0.13, 0.14, 0.08];
                st.recruit_weights = [0.74, 0.14, 0.12];
            }
            "SOV" => {
                st.build_weights = [0.42, 0.40, 0.02, 0.08, 0.04, 0.04];
                st.prod_weights = [0.24, 0.14, 0.09, 0.07, 0.08, 0.20, 0.11, 0.07];
                st.recruit_weights = [0.66, 0.14, 0.20];
            }
            "USA" => {
                st.build_weights = [0.46, 0.36, 0.02, 0.08, 0.04, 0.04];
                st.prod_weights = [0.18, 0.12, 0.06, 0.06, 0.14, 0.18, 0.16, 0.10];
                st.recruit_weights = [0.45, 0.28, 0.27];
            }
            _ => {
                st.build_weights = [0.34, 0.46, 0.04, 0.06, 0.04, 0.06];
                st.prod_weights = [0.32, 0.16, 0.10, 0.08, 0.06, 0.12, 0.10, 0.06];
                st.recruit_weights = [0.80, 0.10, 0.10];
            }
        }

        let init_eff = (grand_systems::prod_eff_cap(c) * 0.78).clamp(0.35, 0.85);
        for k in 0..NUM_PROD_LINES {
            st.line_mils[k] = base_mil * st.prod_weights[k];
            st.line_eff[k] = init_eff;
            st.line_res_factor[k] = 1.0;
        }

        st.inf_eq_ic = st.daily_mil_ic * 0.28 * 35.0;
        st.art_eq_ic = 0.0;
        st.at_eq_ic = 0.0;
        st.aa_eq_ic = 0.0;
        st.mot_eq_ic = st.daily_mil_ic * 0.10 * 25.0;
        st.armor_eq_ic = st.daily_mil_ic * 0.20 * 35.0;
        st.fighter_ic = st.daily_mil_ic * 0.15 * 25.0;
        st.cas_ic = st.daily_mil_ic * 0.09 * 25.0;
        st.equipment_ic = st.inf_eq_ic + st.armor_eq_ic;
        st.air_ic = st.fighter_ic + st.cas_ic;
        st
    }
}

/// Autonomous macro build/production policy for non-RL countries (and RL fallback).
pub fn compute_macro_archetype_policy(
    state: &SimState,
    country: CountryId,
    archetype: u8,
) -> ([f32; NUM_BUILD_TYPES], [f32; NUM_PROD_LINES], [f32; NUM_RECRUIT_TYPES]) {
    let cur_year = grand_systems::current_year_float(&state.scenario.start_date, state.hour);
    let tag_name = state.scenario.tag_name(country);
    let civ_cutoff = match tag_name {
        "GER" => 1938.30,
        "ITA" => 1937.90,
        "ENG" => 1938.45,
        "FRA" => 1938.65,
        "USA" => 1936.90,
        "SOV" => 1938.85,
        _ => 1938.20,
    };
    let nation_war = state.script.is_at_war(country);
    let is_civ_boom = !nation_war && cur_year < civ_cutoff;
    let is_late_peace = !nation_war && cur_year >= civ_cutoff;
    let low_fuel = state
        .tag_slot(country)
        .map_or(false, |s| state.economy[s].fuel_stockpile < state.economy[s].fuel_max * 0.35 || state.economy[s].resources_balance[5] < -8.0);

    match archetype % 5 {
        0 => {
            let build = if tag_name == "USA" {
                // USA starts with 300 offsite CIV + 29 on-map CIV across 14 states, builds MILs 1937-1940,
                // then pivots heavily into Dockyards after the Two-Ocean Navy Act (mid-1940)!
                if is_civ_boom {
                    [0.06, 0.09, 0.02, 0.51, 0.16, 0.16]
                } else if !nation_war {
                    if cur_year < 1938.80 {
                        [0.02, 0.66, 0.02, 0.14, 0.08, 0.08]
                    } else if cur_year < 1940.55 {
                        [0.02, 0.88, 0.02, 0.04, 0.02, 0.02]
                    } else {
                        [0.02, 0.34, 0.02, 0.40, 0.11, 0.11]
                    }
                } else {
                    [0.02, 0.34, 0.02, 0.36, 0.14, 0.14]
                }
            } else if tag_name == "ENG" {
                // ENG balances CIV/MIL/Dockyards/Airbases/Radar in peace (~47C / 38M by 1939.09, ~47C / 100M by 1942.01!)
                if is_civ_boom {
                    [0.68, 0.14, 0.02, 0.06, 0.06, 0.04]
                } else if is_late_peace {
                    [0.14, 0.54, 0.02, 0.12, 0.09, 0.09]
                } else {
                    [0.01, 0.96, 0.01, 0.01, 0.01, 0.00]
                }
            } else if tag_name == "FRA" {
                if is_civ_boom {
                    [0.76, 0.10, 0.02, 0.04, 0.04, 0.04]
                } else if is_late_peace {
                    [0.32, 0.50, 0.04, 0.05, 0.05, 0.04]
                } else {
                    [0.06, 0.80, 0.05, 0.03, 0.03, 0.03]
                }
            } else if tag_name == "ITA" {
                if is_civ_boom {
                    [0.84, 0.10, 0.02, 0.02, 0.01, 0.01]
                } else if is_late_peace {
                    [0.24, 0.62, 0.04, 0.04, 0.03, 0.03]
                } else {
                    [0.05, 0.36, 0.08, 0.31, 0.11, 0.09]
                }
            } else if tag_name == "GER" {
                if is_civ_boom {
                    [0.84, 0.10, 0.02, 0.02, 0.01, 0.01]
                } else if is_late_peace {
                    [0.12, 0.78, 0.04, 0.03, 0.02, 0.01]
                } else if low_fuel {
                    [0.04, 0.56, 0.22, 0.08, 0.06, 0.04]
                } else {
                    [0.06, 0.62, 0.12, 0.09, 0.06, 0.05]
                }
            } else if tag_name == "SOV" {
                if is_civ_boom {
                    [0.84, 0.10, 0.02, 0.02, 0.01, 0.01]
                } else if is_late_peace {
                    [0.54, 0.38, 0.02, 0.02, 0.02, 0.02]
                } else {
                    [0.14, 0.76, 0.04, 0.02, 0.02, 0.02]
                }
            } else if is_civ_boom {
                [0.84, 0.10, 0.02, 0.02, 0.01, 0.01]
            } else if is_late_peace {
                [0.14, 0.76, 0.04, 0.03, 0.02, 0.01]
            } else if low_fuel {
                [0.08, 0.68, 0.16, 0.04, 0.02, 0.02]
            } else {
                [0.08, 0.78, 0.06, 0.03, 0.03, 0.02]
            };
            let prod = if tag_name == "GER" {
                [0.21, 0.12, 0.07, 0.06, 0.08, 0.21, 0.15, 0.10]
            } else {
                [0.25, 0.14, 0.10, 0.07, 0.07, 0.16, 0.14, 0.07]
            };
            let rec = if tag_name == "GER" {
                [0.56, 0.18, 0.26]
            } else {
                [0.68, 0.14, 0.18]
            };
            (build, prod, rec)
        }
        1 => {
            let build = if !nation_war { [0.78, 0.10, 0.04, 0.04, 0.02, 0.02] } else { [0.20, 0.58, 0.10, 0.04, 0.04, 0.04] };
            (build, [0.24, 0.13, 0.07, 0.06, 0.08, 0.18, 0.15, 0.09], [0.64, 0.16, 0.20])
        }
        2 => {
            let build = if is_civ_boom { [0.54, 0.20, 0.18, 0.04, 0.02, 0.02] } else { [0.06, 0.54, 0.28, 0.05, 0.04, 0.03] };
            (build, [0.16, 0.09, 0.04, 0.04, 0.13, 0.36, 0.11, 0.07], [0.36, 0.22, 0.42])
        }
        3 => {
            let build = if is_civ_boom { [0.60, 0.18, 0.12, 0.04, 0.04, 0.02] } else { [0.08, 0.58, 0.18, 0.04, 0.09, 0.03] };
            (build, [0.18, 0.09, 0.04, 0.05, 0.06, 0.12, 0.27, 0.19], [0.72, 0.14, 0.14])
        }
        _ => {
            let build = if is_civ_boom { [0.66, 0.20, 0.02, 0.05, 0.03, 0.04] } else { [0.08, 0.66, 0.02, 0.06, 0.08, 0.10] };
            (build, [0.27, 0.19, 0.20, 0.16, 0.04, 0.08, 0.04, 0.02], [0.84, 0.08, 0.08])
        }
    }
}

/// Complete Daily Economy Tick across ALL Active Independent Countries on `ScriptWorld`!
pub fn tick_daily_economy(state: &mut SimState) {
    let scenario = state.scenario.clone();
    let _cur_year = grand_systems::current_year_float(&scenario.start_date, state.hour);
    let n_slots = state.slot_to_tag.len();

    // 1. Count divisions, armor, motorized, deployed manpower, and planes per active slot in ONE O(U + W) scan!
    let mut total_divs = vec![0u32; n_slots];
    let mut armor_divs = vec![0u32; n_slots];
    let mut mot_divs = vec![0u32; n_slots];
    let mut deployed_mp = vec![0.0f32; n_slots];
    let mut active_planes = vec![0.0f32; n_slots];
    for s in 0..n_slots {
        for arm in &mut state.command[s].armies {
            arm.assigned_divs = 0;
        }
    }
    for u in &state.units {
        if !u.alive {
            continue;
        }
        let Some(s) = state.tag_slot(u.country) else { continue };
        total_divs[s] += 1;
        let ai = (u.army_id as usize).min(crate::command::MAX_ARMIES_PER_SIDE - 1);
        state.command[s].armies[ai].assigned_divs = state.command[s].armies[ai].assigned_divs.saturating_add(1);
        if let Some(t) = state.designer[s].templates.get(u.template_id as usize) {
            if t.is_armor { armor_divs[s] += 1; } else if t.is_motorized { mot_divs[s] += 1; }
            deployed_mp[s] += t.manpower as f32 * u.equip.manpower_ratio;
        }
    }
    for w in &state.air_wings {
        if w.count < 1.0 {
            continue;
        }
        if let Some(s) = state.tag_slot(w.country) {
            active_planes[s] += w.count;
        }
    }

    // Combat XP gain from active battles
    let mut slot_combats = vec![0usize; n_slots];
    for c in &state.combats {
        if let Some(s) = state.tag_slot(c.attacker_country) {
            slot_combats[s] += 1;
        }
        let dc = state.controllers[c.defender_prov as usize];
        if let Some(s) = state.tag_slot(dc) {
            slot_combats[s] += 1;
        }
    }

    // 2. Tick Tech, Special Projects, & XP per active country; also mirror state factories FROM ScriptWorld!
    let mut slot_mults = vec![1.0f32; n_slots];
    let mut active_slot_flag = vec![false; n_slots];
    for s in 0..n_slots {
        let tid = state.slot_to_tag[s];
        let ti = tid as usize;
        let is_alive = state.script.countries[ti].exists && !state.script.countries[ti].capitulated;
        active_slot_flag[s] = is_alive;
        if !is_alive {
            continue;
        }
        let is_rl = state.script.rl_tags.contains(&tid);
        let auto_ai = !is_rl;

        // Add combat Army/Air XP natively into `ScriptWorld.countries[ti]`!
        let cbt = slot_combats[s] as f32;
        if cbt > 0.0 {
            state.script.countries[ti].army_xp = (state.script.countries[ti].army_xp + (cbt * 0.22).min(2.5)).min(500.0);
        }
        if active_planes[s] > 10.0 && state.script.is_at_war(tid) {
            state.script.countries[ti].air_xp = (state.script.countries[ti].air_xp + (active_planes[s] * 0.0005).min(1.5)).min(500.0);
        }

        // Native Tech/Doctrine/MIO/SpecialProjects already ticked inside `me_script::tick_world_daily`!
        slot_mults[s] = grand_systems::building_slot_mult(&state.script.countries[ti]);

        // Refresh non-RL autonomous build/prod/recruit weights weekly
        if auto_ai && (state.hour / 24) % 7 == 0 {
            let (bw, pw, rw) = compute_macro_archetype_policy(state, tid, 0);
            state.economy[s].set_macro_policy(bw, pw, rw);
        }
    }

    // 3. ONE single 2,986-state pass aggregating ALL active countries' buildings, slots, coal & real resources!
    let mut all_bsum = vec![crate::buildings::CountryBuildingSummary::default(); n_slots];
    let mut all_occ_civ = vec![0.0f32; n_slots];
    let mut all_occ_mil = vec![0.0f32; n_slots];
    let mut all_coal = vec![0.0f32; n_slots];
    let mut all_res_raw = vec![[0.0f32; 6]; n_slots];
    // Track highest-infrastructure buildable states per country (HOI4 builds factories in max-infra heartland states!)
    let mut all_best_infra = vec![0.0f32; n_slots];

    for (si, s_static) in scenario.states.iter().enumerate() {
        let rp = state.state_rep_prov[si] as usize;
        let ctrl = state.controllers[rp];
        let Some(slot) = state.tag_slot(ctrl) else { continue };
        if !active_slot_flag[slot] {
            continue;
        }
        let sb = &state.buildings.states[si];
        let bsum = &mut all_bsum[slot];
        let eff_civ = sb.effective_civ();
        let eff_mil = sb.effective_mil();
        let eff_infra = sb.effective_infra();
        if sb.free_slots(slot_mults[slot]) > 0 && eff_infra > all_best_infra[slot] {
            all_best_infra[slot] = eff_infra;
        }
        bsum.state_count += 1;
        bsum.civ_total += sb.civ as u32;
        bsum.mil_total += sb.mil as u32;
        bsum.civ_effective += eff_civ;
        bsum.mil_effective += eff_mil;
        bsum.synth_total += sb.synth as u32;
        bsum.infra_sum += eff_infra;
        bsum.radar_total += sb.radar as u32;
        bsum.static_aa_total += sb.static_aa as u32;
        bsum.airbase_total += sb.air_base as u32;
        bsum.max_slots += sb.max_slots(slot_mults[slot]) as u32;
        bsum.used_slots += (sb.civ as u32) + (sb.mil as u32) + (sb.synth as u32);
        bsum.total_damage += sb.total_damage();
        let mp_m = state.occupation.state_manpower_mult(&state.script, si, ctrl);
        bsum.core_population += s_static.manpower as f32 * mp_m;

        let fac_m = state.occupation.state_factory_mult(&state.script, si, ctrl);
        let res_m = state.occupation.state_resource_mult(&state.script, si, ctrl);
        all_occ_civ[slot] += eff_civ * fac_m;
        all_occ_mil[slot] += eff_mil * fac_m;

        let infra_ratio = (1.0 + eff_infra * 0.20) / (1.0 + s_static.infra as f32 * 0.20);
        let real_res = &state.script.states[si].resources;
        all_coal[slot] += (real_res[6] + eff_infra * 0.45 + eff_civ * 0.65) * infra_ratio * res_m;
        for r in 0..6 {
            all_res_raw[slot][r] += real_res[r] * infra_ratio * res_m;
        }
    }

    // 4. Per-active-country economy, trade, construction, sticky production, fuel, & manpower tick!
    const BUILD_COSTS: [f32; NUM_BUILD_TYPES] = [10_800.0, 7_200.0, 14_500.0, 6_000.0, 3_000.0, 2_000.0];
    let mut overlord_civ_bonus = vec![0.0f32; n_slots];
    let mut overlord_mil_bonus = vec![0.0f32; n_slots];
    for s in 0..n_slots {
        if !active_slot_flag[s] { continue; }
        let tid = state.slot_to_tag[s];
        let c = &state.script.countries[tid as usize];
        if let Some(ov) = c.overlord {
            if let Some(os) = state.tag_slot(ov) {
                let cf = c.modifiers.cic_to_overlord_factor.clamp(0.0, 0.75);
                let mf = c.modifiers.mic_to_overlord_factor.clamp(0.0, 0.75);
                overlord_civ_bonus[os] += all_occ_civ[s] * cf;
                overlord_mil_bonus[os] += all_occ_mil[s] * mf;
                all_occ_civ[s] *= 1.0 - cf;
                all_occ_mil[s] *= 1.0 - mf;
            }
        }
    }

    for s in 0..n_slots {
        if !active_slot_flag[s] {
            continue;
        }
        let tid = state.slot_to_tag[s];
        let ti = tid as usize;
        let nation_war = state.script.is_at_war(tid);

        let bsum = all_bsum[s];
        let coal_units = all_coal[s] + (state.script.countries[ti].offsite_civ.max(0) as f32) * 1.2;
        let res_raw = all_res_raw[s];

        let offsite_civ = state.script.countries[ti].offsite_civ.max(0) as f32;
        let offsite_mil = state.script.countries[ti].offsite_mil.max(0) as f32;
        let total_civ = (all_occ_civ[s] + offsite_civ + overlord_civ_bonus[s]).round().max(0.0) as u32;
        let total_mil = (all_occ_mil[s] + offsite_mil + overlord_mil_bonus[s]).round().max(0.0) as u32;

        {
            let e = &mut state.economy[s];
            e.base_civ = bsum.civ_total;
            e.base_mil = bsum.mil_total;
            e.core_population = bsum.core_population.max(250_000.0);
            e.civ_factories = total_civ;
            e.mil_factories = total_mil;
            e.built_synth = bsum.synth_total as f32;
            e.built_infra = bsum.infra_sum;
            e.radar_total = bsum.radar_total as f32;
            e.static_aa_total = bsum.static_aa_total as f32;
            e.built_radar_aa = (bsum.radar_total + bsum.static_aa_total) as f32;
            e.max_building_slots = bsum.max_slots.max(40) as f32;
        }
        let has_slot_room = bsum.used_slots < bsum.max_slots;
        let avg_infra = if bsum.state_count > 0 { bsum.infra_sum / bsum.state_count as f32 } else { 2.5 };
        // HOI4 constructs factories in high-infrastructure states with free slots (`1.0 + 0.20 * target_infra`)
        let build_infra = all_best_infra[s].max(avg_infra).clamp(1.0, 5.0);
        let synth_total_f = bsum.synth_total as f32;

        // Resources & Trade (100% native `min_export` + `local_resources_factor` from `ScriptWorld`!)
        let c_ref = &state.script.countries[ti];
        let ext_mult = grand_systems::resource_extract_mult(c_ref);
        let export_ratio = c_ref.modifiers.min_export.clamp(0.0, 0.90);
        let keep_frac = 1.0 - export_ratio;
        let (synth_oil, synth_rub) = grand_systems::synth_oil_rubber_per_unit(c_ref);
        let oil_prod_m = (1.0 + c_ref.modifiers.production_oil_factor).clamp(0.5, 2.5);
        let mut dom_res = [0.0f32; 6];
        for r in 0..6 {
            dom_res[r] = res_raw[r] * ext_mult * keep_frac;
        }
        dom_res[0] = (dom_res[0] + synth_total_f * synth_oil) * oil_prod_m;
        dom_res[5] += synth_total_f * synth_rub;

        let eff_base = grand_systems::prod_eff_base(c_ref);
        let eff_cap = grand_systems::prod_eff_cap(c_ref);
        state.sticky_prod[s].reconcile_total_mils(total_mil, eff_base, eff_cap);
        let res_demand = state.sticky_prod[s].compute_resource_demand();

        // Exact HOI4 v1.20.1 Consumer Goods directly from `ScriptWorld::effective_cg_ratio_of()` (includes war stability)!
        let eff_cg_ratio = state.script.effective_cg_ratio_of(tid);
        let cg_civ = ((total_civ + total_mil) as f32 * eff_cg_ratio).floor();
        let special_civ_use = c_ref.modifiers.civilian_factory_use.max(0.0);
        let avail_for_trade_and_build = (total_civ as f32 - cg_civ - special_civ_use).max(0.0);

        let ce = state.naval.convoy_eff_of(tid);
        let mut trade_civ_used = 0.0f32;
        let mut final_res = dom_res;
        for r in 0..5 {
            let def = (res_demand[r] - dom_res[r + 1]).max(0.0);
            if def > 0.1 && avail_for_trade_and_build > trade_civ_used + 1.0 {
                let trade_access = if r == 4 && nation_war { ce.clamp(0.20, 1.0) } else { 1.0 };
                let max_buy = def * trade_access;
                let civ_need = (max_buy / 8.0).ceil();
                let civ_spend = civ_need.min((avail_for_trade_and_build - trade_civ_used).floor());
                trade_civ_used += civ_spend;
                final_res[r + 1] += (civ_spend * 8.0).min(max_buy);
            }
        }
        state.economy[s].trade_civ = trade_civ_used as u32;
        state.economy[s].resources_avail = final_res;
        state.economy[s].resources_balance[0] = final_res[0];
        for r in 0..5 {
            state.economy[s].resources_balance[r + 1] = final_res[r + 1] - res_demand[r];
        }

        let lack_pen_mult = (1.0 + c_ref.modifiers.lack_of_resource_penalty).clamp(0.3, 1.5);
        let mut res_sat = [1.0f32; 5];
        for r in 0..5 {
            if res_demand[r] > 0.1 && final_res[r + 1] < res_demand[r] {
                let missing = res_demand[r] - final_res[r + 1];
                res_sat[r] = (1.0 - 0.05 * missing * lack_pen_mult).clamp(0.20, 1.0);
            }
        }

        // Coal/Energy curve (`civ_ic 4.0..5.0`, `mil_ic 3.5..4.5`, modulated by `factory_energy_consumption`)
        let en_cons_m = (1.0 + c_ref.modifiers.factory_energy_consumption).clamp(0.5, 1.8);
        let eff_fac_en = ((total_civ + total_mil) as f32 * en_cons_m).round() as u32;
        let (energy_ratio, civ_ic_unit, mil_ic_unit) =
            MapBuildingsState::compute_v120_energy(coal_units, eff_fac_en);
        state.economy[s].coal_supply = coal_units;
        state.economy[s].energy_ratio = energy_ratio;
        state.economy[s].free_civ = (avail_for_trade_and_build - trade_civ_used).max(0.0);
        let base_civ_ic = state.economy[s].free_civ * civ_ic_unit;
        let infra_mult = 1.0 + (build_infra * 0.20).min(1.0);
        state.economy[s].daily_civ_ic = base_civ_ic * infra_mult;

        // Unified Human-Identical HOI4 Construction & Auto-Repair Queue:
        //   Pass A: Construction orders manually promoted above auto-repairs (or full queue if `!prioritize_repairs`)
        //   Pass B: Exact `00_defines.lua` auto-repairs (`BASE_FACTORY_REPAIR=1%/day` free + `BASE_FACTORY_REPAIR_FACTOR=2.0`,
        //           `MAX_CIV_FACTORIES_PER_LINE=15`, `INITIAL_ALLOWED_FACTORY_RATIO_FOR_REPAIRS=1.0`, user-adjustable!)
        //   Pass C: Remaining explicit construction orders below auto-repairs
        let prio_repairs = state.buildings.repair_priority_top.get(ti).copied().unwrap_or(true);
        let repair_ratio = state
            .buildings
            .repair_civ_ratio
            .get(ti)
            .copied()
            .unwrap_or(crate::buildings::INITIAL_ALLOWED_FACTORY_RATIO_FOR_REPAIRS)
            .clamp(0.0, 1.0);
        let free_rep_mod = state.script.countries[ti].modifiers.industry_free_repair;
        let rep_spd_mod = state.script.countries[ti].modifiers.industry_repair;

        let mut rem_ic = base_civ_ic;
        let mut dirty_q = false;

        let (r_a, d_a) = state.buildings.tick_explicit_queue(
            &scenario,
            &mut state.script,
            &state.controllers,
            &state.state_rep_prov,
            &state.prov_op_cells,
            &state.theater_directive[s],
            tid,
            rem_ic,
            civ_ic_unit,
            if prio_repairs { Some(true) } else { None },
        );
        rem_ic = r_a;
        dirty_q |= d_a;

        let repair_budget = rem_ic * repair_ratio;
        let repair_used = state.buildings.tick_repairs(
            &scenario,
            &state.controllers,
            &state.state_rep_prov,
            tid,
            repair_budget,
            civ_ic_unit,
            free_rep_mod,
            rep_spd_mod,
        );
        rem_ic = (rem_ic - repair_used).max(0.0);

        if prio_repairs {
            let (r_c, d_c) = state.buildings.tick_explicit_queue(
                &scenario,
                &mut state.script,
                &state.controllers,
                &state.state_rep_prov,
                &state.prov_op_cells,
                &state.theater_directive[s],
                tid,
                rem_ic,
                civ_ic_unit,
                Some(false),
            );
            rem_ic = r_c;
            dirty_q |= d_c;
        }
        if dirty_q {
            state.supply_dirty = true;
        }
        let rem_civ_ic = rem_ic * infra_mult;

        // Continuous Macro Build Mix -> builds real buildings onto real map states & mirrors to `ScriptWorld`!
        for k in 0..NUM_BUILD_TYPES {
            let speed = grand_systems::build_speed_mult(&state.script.countries[ti], k);
            let slot_ok = k >= 3 || has_slot_room;
            if slot_ok && rem_civ_ic > 0.1 {
                state.economy[s].build_progress[k] += rem_civ_ic * state.economy[s].build_weights[k] * speed;
                while state.economy[s].build_progress[k] >= BUILD_COSTS[k] {
                    state.economy[s].build_progress[k] -= BUILD_COSTS[k];
                    let map_kind = match k {
                        0 => 0,
                        1 => 1,
                        2 => 2,
                        3 => if (state.hour / 24) % 2 == 0 { 8 } else { 3 },
                        4 => if (state.hour / 24) % 2 == 0 { 4 } else { 5 },
                        _ => if (state.hour / 24) % 3 == 0 { 9 } else { 7 },
                    };
                    if state.buildings.apply_completed_building(
                        &scenario,
                        &mut state.script,
                        &state.controllers,
                        &state.state_rep_prov,
                        &state.prov_op_cells,
                        &state.theater_directive[s],
                        tid,
                        map_kind,
                        None,
                    ) {
                        state.supply_dirty = true;
                    }
                    match k {
                        0 => state.economy[s].built_civ += 1.0,
                        1 => state.economy[s].built_mil += 1.0,
                        5 => state.economy[s].built_forts += 1.0,
                        _ => {}
                    }
                }
            }
        }

        // Sticky Production Lines + MIO Funds
        state.equip_designer[s].tick_daily_mio_funds(&state.sticky_prod[s]);
        let (mio_out_b, mio_cap_b) = state.equip_designer[s].avg_mio_prod_bonus();
        let base_mil_ic = mil_ic_unit * grand_systems::factory_output_mult(&state.script.countries[ti]);
        state.sticky_prod[s].tick_daily_with_mio(
            base_mil_ic,
            &res_sat,
            &state.script_db,
            &state.script.countries[ti],
            mio_out_b,
            mio_cap_b,
        );

        // Mirror sticky stockpiles onto `EconomyState`
        {
            let sp = &state.sticky_prod[s];
            let econ = &mut state.economy[s];
            econ.daily_mil_ic = sp.total_daily_mil_ic;
            econ.inf_eq_ic = sp.stockpiles_ic[EQ_INF] + sp.stockpiles_ic[EQ_SUP] * 0.5;
            econ.art_eq_ic = sp.stockpiles_ic[EQ_ART] + sp.stockpiles_ic[EQ_SPG] * 0.5;
            econ.at_eq_ic = sp.stockpiles_ic[EQ_AT] + sp.stockpiles_ic[EQ_TD] * 0.6;
            econ.aa_eq_ic = sp.stockpiles_ic[EQ_AA];
            econ.mot_eq_ic = sp.stockpiles_ic[EQ_TRUCK] + sp.stockpiles_ic[EQ_MECH];
            econ.armor_eq_ic = sp.stockpiles_ic[EQ_LTANK] + sp.stockpiles_ic[EQ_MTANK] + sp.stockpiles_ic[EQ_HTANK] + sp.stockpiles_ic[EQ_SPG] + sp.stockpiles_ic[EQ_TD];
            econ.fighter_ic = sp.stockpiles_ic[EQ_FIGHTER];
            econ.cas_ic = sp.stockpiles_ic[EQ_CAS] + sp.stockpiles_ic[EQ_TAC];
            let avg_e = sp.avg_weighted_efficiency();
            for k in 0..NUM_PROD_LINES {
                econ.line_eff[k] = avg_e;
            }
            for l in &sp.lines {
                if l.active && l.assigned_mils > 0 {
                    let map_idx = match l.equip_type as usize {
                        EQ_INF | EQ_SUP => 0,
                        EQ_ART => 1,
                        EQ_AT => 2,
                        EQ_AA => 3,
                        EQ_TRUCK | EQ_MECH => 4,
                        EQ_LTANK | EQ_MTANK | EQ_HTANK | EQ_TD | EQ_SPG => 5,
                        EQ_FIGHTER => 6,
                        _ => 7,
                    };
                    econ.line_eff[map_idx] = l.efficiency;
                    econ.line_mils[map_idx] = l.assigned_mils as f32;
                    econ.line_res_factor[map_idx] = l.resource_factor;
                }
            }
        }

        let c_ref2 = &state.script.countries[ti];
        let econ = &mut state.economy[s];
        let div_scale = total_divs[s].max(20) as f32;
        econ.art_level = (econ.art_eq_ic / (div_scale * 240.0)).clamp(0.0, 1.0);
        econ.at_level = (econ.at_eq_ic / (div_scale * 165.0)).clamp(0.0, 1.0);
        econ.aa_level = (econ.aa_eq_ic / (div_scale * 145.0)).clamp(0.0, 1.0);
        econ.at_aa_ic = econ.at_eq_ic + econ.aa_eq_ic;
        econ.at_aa_level = 0.5 * (econ.at_level + econ.aa_level);
        econ.equipment_ic = econ.inf_eq_ic + econ.armor_eq_ic + econ.mot_eq_ic;
        econ.air_ic = econ.fighter_ic + econ.cas_ic;

        // Fuel & Oil Balance (100% native `fuel_gain_factor` from `oil_processing` techs & ideas!)
        let oil_to_fuel = (1.0 + c_ref2.modifiers.fuel_gain_factor).clamp(0.3, 3.0);
        let fuel_gain = 110.0 + final_res[0] * 14.0 * oil_to_fuel + (econ.civ_factories as f32) * 0.6;
        let burn_mult = (if nation_war { 1.0 } else { 0.15 })
            * (1.0 + c_ref2.modifiers.army_fuel_consumption_factor).clamp(0.3, 2.0);
        let fuel_burn = burn_mult
            * (armor_divs[s] as f32 * 9.5 + mot_divs[s] as f32 * 3.5 + active_planes[s] * 0.08);
        econ.fuel_stockpile = (econ.fuel_stockpile + fuel_gain - fuel_burn).clamp(0.0, econ.fuel_max);
        econ.fuel_ratio = if econ.fuel_stockpile > econ.fuel_max * 0.10 {
            1.0
        } else {
            (econ.fuel_stockpile / (econ.fuel_max * 0.10).max(1.0)).clamp(0.15, 1.0)
        };

        // Finite Manpower Mobilization directly from `ScriptWorld::effective_recruitable_pop()`!
        let spent_mp = deployed_mp[s]
            + state.nation_casualties[ti] as f32
            + state.occupation.garrison_manpower_lost[ti];
        let target_mp = (econ.core_population * c_ref2.effective_recruitable_pop() + c_ref2.manpower_bonus - spent_mp).max(0.0);
        if econ.manpower_pool < target_mp {
            let mob = ((target_mp - econ.manpower_pool) * 0.0085).max(500.0);
            econ.manpower_pool = (econ.manpower_pool + mob).min(target_mp);
        }
        econ.manpower_pool = (econ.manpower_pool + c_ref2.modifiers.weekly_manpower / 7.0).clamp(0.0, 20_000_000.0);
    }

    // 5. Naval Daily Tick across ALL 76 Real Sea Zones & Amphibious Landings
    let landings = state.naval.tick_daily(
        &state.script_db,
        &mut state.script,
        &state.tag_coalition_vec,
        &state.country_slot,
        &state.economy,
    );
    for landing in landings {
        state.execute_amphibious_landing(landing);
    }

    // 6. Occupation, Resistance, Compliance & Garrison Drain
    if state.occupation.tick_daily(
        &scenario,
        &mut state.script,
        &state.controllers,
        &state.state_rep_prov,
        &state.country_slot,
        &mut state.buildings,
        &mut state.sticky_prod,
        &mut state.economy,
    ) {
        state.supply_dirty = true;
    }

    // 7. 4-Channel NIntel Daily Tick across all active Coalition FogTrackers
    let nf = state.fog_groups.len();
    for fi in 0..nf {
        let rep_tag = state.fog_groups[fi].country;
        let agency = state
            .script
            .countries
            .get(rep_tag as usize)
            .map_or(0, |c| c.agency_level());
        let radars = state
            .tag_slot(rep_tag)
            .map_or(0, |s| state.economy[s].radar_total as u32);
        let at_war = state.script.is_at_war(rep_tag);
        state.fog_groups[fi].tick_daily_intel(agency, radars, 0.0, 0.0, at_war);
        if state.hour % (24 * 7) == 0 {
            state.fog_groups[fi].sync_live_radar(&scenario, &state.buildings, &state.state_rep_prov);
        }
    }

    // 8. Daily Per-Division Reinforcement along live supply chain
    for u in &mut state.units {
        if !u.alive {
            continue;
        }
        let slot = state.country_slot.get(u.country as usize).copied().unwrap_or(u16::MAX);
        if slot == u16::MAX || !active_slot_flag[slot as usize] {
            continue;
        }
        let s = slot as usize;
        if let Some(tmpl) = state.designer[s].templates.get(u.template_id as usize) {
            u.equip.reinforce_daily(
                tmpl,
                &mut state.sticky_prod[s],
                &mut state.economy[s].manpower_pool,
                u.supply_ratio,
                u.encircled,
            );
        }
    }

    // 9. Daily Air Wing Replacements
    for w in &mut state.air_wings {
        let slot = state.country_slot.get(w.country as usize).copied().unwrap_or(u16::MAX);
        if slot == u16::MAX || !active_slot_flag[slot as usize] {
            continue;
        }
        let s = slot as usize;
        let (eq_idx, pslot) = match w.role {
            AirRole::Fighter => (EQ_FIGHTER, 0usize),
            AirRole::Cas => (EQ_CAS, 1usize),
            AirRole::TacBomber => (EQ_TAC, 2usize),
            AirRole::Recon => (EQ_FIGHTER, 0usize),
        };
        let pv = state.equip_designer[s].planes[pslot];
        let cost = pv.ic_cost.max(18.0);
        let sp = &mut state.sticky_prod[s];
        let cap = w.max_count.max(100.0);
        if w.count + 1.0 <= cap {
            let need = (cap - w.count).min(6.0);
            let affordable = (sp.stockpiles_ic[eq_idx] / cost).floor().min(need);
            if affordable >= 1.0 {
                let old_c = w.count.max(0.0);
                let new_c = old_c + affordable;
                let alpha = (affordable / new_c.max(1.0)).clamp(0.0, 1.0);
                w.air_attack = w.air_attack * (1.0 - alpha) + pv.air_attack * alpha;
                w.air_defense = w.air_defense * (1.0 - alpha) + pv.air_defense * alpha;
                w.agility = w.agility * (1.0 - alpha) + pv.agility * alpha;
                w.speed = w.speed * (1.0 - alpha) + pv.speed * alpha;
                w.ground_attack = w.ground_attack * (1.0 - alpha) + pv.ground_attack * alpha;
                w.range_px = w.range_px * (1.0 - alpha) + pv.range_px * alpha;
                w.count = new_c;
                sp.stockpiles_ic[eq_idx] -= affordable * cost;
                state.economy[s].fighter_ic = sp.stockpiles_ic[EQ_FIGHTER];
                state.economy[s].cas_ic = sp.stockpiles_ic[EQ_CAS] + sp.stockpiles_ic[EQ_TAC];
                state.economy[s].air_ic = state.economy[s].fighter_ic + state.economy[s].cas_ic;
            }
        }
    }

    // 10. Dynamic Division Recruitment (honors real equipment & manpower pools + reasonable major/minor division caps!)
    for s in 0..n_slots {
        if !active_slot_flag[s] {
            continue;
        }
        let tid = state.slot_to_tag[s];
        let tag_nm = scenario.tag_name(tid);
        let is_major = state.script.countries[tid as usize].is_major;
        let max_divs = match tag_nm {
            "SOV" | "GER" => 420u32,
            "ENG" => 140u32,
            _ if is_major => 260u32,
            _ => {
                let fac = state.economy[s].mil_factories * 2 + state.economy[s].civ_factories / 2;
                let war_bonus = if state.script.is_at_war(tid) { 25 } else { 0 };
                (fac + war_bonus).clamp(6, 70)
            }
        };
        if total_divs[s] >= max_divs {
            continue;
        }
        // Prefer deploying newly trained divisions onto friendly border core provinces (guarding borders without OOS stacking!)
        let cap_prov = state.live_capital_prov(tid);
        if cap_prov == u16::MAX {
            continue;
        }
        let mut border_provs: Vec<u16> = Vec::new();
        let mut interior_provs: Vec<u16> = Vec::new();
        for (si, &rp) in state.state_rep_prov.iter().enumerate() {
            if rp != u16::MAX
                && state.controllers.get(rp as usize).copied() == Some(tid)
                && state.script.states.get(si).map_or(false, |st| st.cores.contains(&tid) && !st.impassable)
            {
                let touches_non_ally = scenario.neighbors(rp).iter().any(|e| {
                    let nc = state.controllers.get(e.to as usize).copied().unwrap_or(COUNTRY_NEUTRAL);
                    nc != COUNTRY_NEUTRAL && !state.script.are_allied(tid, nc)
                });
                if touches_non_ally {
                    border_provs.push(rp);
                } else {
                    interior_provs.push(rp);
                }
            }
        }
        let deploy_provs = if !border_provs.is_empty() { &border_provs } else { &interior_provs };
        let spawn_prov = if deploy_provs.is_empty() {
            cap_prov
        } else {
            deploy_provs[(state.economy[s].divs_recruited as usize) % deploy_provs.len()]
        };

        let rw = state.economy[s].recruit_weights;
        let phase = ((state.economy[s].divs_recruited as f32) * 0.618_034) % 1.0;
        let want_arm = phase >= rw[0] + rw[1];
        let want_mot = !want_arm && phase >= rw[0];

        let base_len = scenario.templates.len();
        let d_tmpls = &state.designer[s].templates;
        let owned_or_custom = |idx: usize| -> bool {
            idx >= base_len || scenario.templates[idx].country == tid
        };
        let pick_tmpl = |arm: bool, mot: bool| -> Option<usize> {
            d_tmpls
                .iter()
                .enumerate()
                .rev()
                .find(|&(idx, t)| t.active && owned_or_custom(idx) && t.is_armor == arm && t.is_motorized == (arm || mot))
                .or_else(|| d_tmpls.iter().enumerate().rev().find(|&(idx, t)| t.active && owned_or_custom(idx) && t.is_armor == arm))
                .or_else(|| d_tmpls.iter().enumerate().find(|&(idx, t)| t.active && owned_or_custom(idx)))
                .map(|(idx, _)| idx)
        };

        let sp = &mut state.sticky_prod[s];
        let arm_avail = sp.stockpiles_ic[EQ_MTANK] + sp.stockpiles_ic[EQ_LTANK] + sp.stockpiles_ic[EQ_HTANK] + sp.stockpiles_ic[EQ_SPG] + sp.stockpiles_ic[EQ_TD];
        let mot_avail = sp.stockpiles_ic[EQ_TRUCK] + sp.stockpiles_ic[EQ_MECH];
        let inf_avail = sp.stockpiles_ic[EQ_INF] + sp.stockpiles_ic[EQ_SUP] * 0.5 + sp.stockpiles_ic[EQ_ART] * 0.5;

        // Non-blocking recruitment: try preferred armor/mot template, else fall back to infantry so abundant inf equipment never stalls!
        let mut chosen: Option<usize> = None;
        for &(a, m) in &[(want_arm, want_mot), (false, false)] {
            if let Some(tidx) = pick_tmpl(a, m) {
                let t = &d_tmpls[tidx];
                let ic_n = (t.total_ic * 0.55).max(260.0); // Magna Europa half-cost battalions!
                let ok = if t.is_armor {
                    arm_avail >= ic_n * 1.05
                } else if t.is_motorized {
                    mot_avail + inf_avail * 0.5 >= ic_n * 1.05
                } else {
                    inf_avail >= ic_n * 1.05
                };
                if ok {
                    chosen = Some(tidx);
                    break;
                }
            }
        }
        let Some(tmpl_idx) = chosen else { continue };
        let tmpl = d_tmpls[tmpl_idx].clone();
        let mp_need = (tmpl.manpower as f32).max(4_000.0);
        let ic_need = (tmpl.total_ic * 0.55).max(260.0);
        let econ = &mut state.economy[s];
        if econ.manpower_pool >= mp_need * 1.15 {
            // Majors run parallel training lines (~2-3x faster deployment when equipment & manpower are abundant)
            econ.recruit_accum += if is_major { 0.65 } else { 0.10 };
            if econ.recruit_accum >= 1.0 {
                econ.recruit_accum -= 1.0;
                let mut drain_buckets = |buckets: &[usize], mut rem: f32| {
                    for &b in buckets {
                        if rem <= 0.01 { break; }
                        let take = sp.stockpiles_ic[b].min(rem);
                        sp.stockpiles_ic[b] -= take;
                        rem -= take;
                    }
                };
                if tmpl.is_armor {
                    drain_buckets(&[EQ_MTANK, EQ_LTANK, EQ_HTANK, EQ_SPG, EQ_TD, EQ_TRUCK, EQ_INF], ic_need);
                } else if tmpl.is_motorized {
                    let from_mot = mot_avail.min(ic_need * 0.65);
                    drain_buckets(&[EQ_TRUCK, EQ_MECH], from_mot);
                    drain_buckets(&[EQ_INF, EQ_SUP, EQ_ART], (ic_need - from_mot).max(0.0));
                } else {
                    drain_buckets(&[EQ_INF, EQ_ART, EQ_SUP], ic_need);
                }
                econ.manpower_pool -= mp_need;
                econ.divs_recruited += 1;

                let new_div = Division {
                    id: 0,
                    country: tid,
                    template_id: tmpl_idx as u16,
                    prov: spawn_prov,
                    target_prov: None,
                    move_progress: 0.0,
                    org: tmpl.max_org * 0.75,
                    hp: tmpl.max_hp,
                    supply_ratio: 1.0,
                    supply_grace_hours: 72.0,
                    entrenchment: 0.0,
                    planning: 0.0,
                    experience: 0.15,
                    encircled: false,
                    retreating: false,
                    strat_redeploy: false,
                    alive: true,
                    equip: DivisionEquipState::full(),
                    army_id: if tmpl.is_armor { 1 } else if tmpl.is_motorized { 3 } else { 0 },
                    used_battleplan: false,
                };
                if let Some(dead_idx) = state.units.iter().position(|u| !u.alive) {
                    let mut d = new_div;
                    d.id = dead_idx as u16;
                    state.units[dead_idx] = d;
                } else if state.units.len() < 8192 {
                    let mut d = new_div;
                    d.id = state.units.len() as u16;
                    state.units.push(d);
                }
            }
        }
    }
}

/// Export full 160-dim National Command Dashboard directly from `ScriptWorld` + Physical Subsystems!
pub fn write_macro_features_v5(state: &SimState, country: CountryId, out: &mut [f32]) {
    for x in out.iter_mut().take(MACRO_FEAT_DIM_V5) {
        *x = 0.0;
    }
    let Some(s) = state.tag_slot(country) else { return };
    let ti = country as usize;
    if ti >= state.script.countries.len() || out.len() < MACRO_FEAT_DIM_V5 {
        return;
    }
    let c: &CountryRuntime = &state.script.countries[ti];
    let econ = &state.economy[s];
    let sp = &state.sticky_prod[s];
    let eq = &state.equip_designer[s];
    let cur_year = grand_systems::current_year_float(&state.scenario.start_date, state.hour);

    // [0..24] Core Economy, CG, Resources, Fuel, Manpower
    out[0] = (cur_year - 1936.0) / 10.0;
    out[1] = if state.script.is_at_war(country) { 1.0 } else { 0.0 };
    out[2] = state.script.world_tension.clamp(0.0, 1.0);
    out[3] = (econ.civ_factories as f32 / 150.0).min(3.0);
    out[4] = (econ.mil_factories as f32 / 150.0).min(3.0);
    out[5] = (econ.free_civ / 100.0).min(3.0);
    out[6] = state.script.effective_cg_ratio_of(country);
    out[7] = (econ.trade_civ as f32 / 30.0).min(2.0);
    out[8] = econ.energy_ratio;
    out[9] = econ.fuel_ratio;
    out[10] = (econ.manpower_pool / 2_000_000.0).min(5.0);
    out[11] = c.effective_recruitable_pop() * 5.0;
    out[12] = (econ.daily_civ_ic / 400.0).min(3.0);
    out[13] = (econ.daily_mil_ic / 600.0).min(3.0);
    out[14] = sp.avg_weighted_efficiency();
    out[15] = (econ.built_synth / 20.0).min(2.0);
    out[16] = (econ.radar_total / 15.0).min(2.0);
    out[17] = (econ.static_aa_total / 25.0).min(2.0);
    for r in 0..6 {
        out[18 + r] = (econ.resources_balance[r] / 80.0).clamp(-1.0, 2.0);
    }

    // [24..44] Politics, PP, Stability, WS, XP, Ideology, Focus/Decisions, BoP, Autonomy
    out[24] = (c.pp / 300.0).clamp(-1.0, 3.0);
    out[25] = (c.cp / 200.0).clamp(0.0, 1.0);
    out[26] = c.effective_stability();
    out[27] = c.effective_war_support();
    out[28] = (c.army_xp / 200.0).min(2.5);
    out[29] = (c.air_xp / 200.0).min(2.5);
    out[30] = (c.navy_xp / 200.0).min(2.5);
    out[31] = (c.research_slots as f32) / 6.0;
    out[32] = if c.active_focus.is_some() { 1.0 } else { 0.0 };
    out[33] = (c.completed_focuses.len() as f32 / 60.0).min(2.0);
    out[34] = (c.ideas.len() as f32 / 20.0).min(2.0);
    out[35] = (c.dyn_mods.len() as f32 / 8.0).min(2.0);
    out[36] = (c.active_decisions.len() as f32 / 10.0).min(2.0);
    out[37] = c.bop.map_or(0.0, |(_, v)| v.clamp(-1.0, 1.0));
    out[38] = c.surrender_progress;
    out[39] = c.effective_surrender_limit(0.0);
    for k in 0..4 {
        out[40 + k] = (c.party_popularity[k] / 100.0).clamp(0.0, 1.0);
    }

    // [44..64] Techs, Doctrines, Modifiers, Equipment Stockpiles
    out[44] = (c.techs.len() as f32 / 80.0).min(2.0);
    out[45] = (c.land_doctrine_count as f32 / 8.0).min(2.0);
    out[46] = (c.air_doctrine_count as f32 / 6.0).min(2.0);
    out[47] = grand_systems::factory_output_mult(c) - 1.0;
    out[48] = grand_systems::build_speed_mult(c, 0) - 1.0;
    out[49] = grand_systems::build_speed_mult(c, 1) - 1.0;
    out[50] = grand_systems::research_speed_bonus(c);
    out[51] = c.modifiers.army_attack_factor;
    out[52] = c.modifiers.army_defence_factor;
    out[53] = c.modifiers.army_org_factor;
    out[54] = (econ.inf_eq_ic / 50_000.0).min(3.0);
    out[55] = (econ.art_eq_ic / 20_000.0).min(3.0);
    out[56] = (econ.armor_eq_ic / 40_000.0).min(3.0);
    out[57] = (econ.mot_eq_ic / 20_000.0).min(3.0);
    out[58] = (econ.fighter_ic / 20_000.0).min(3.0);
    out[59] = (econ.cas_ic / 15_000.0).min(3.0);
    out[60] = (eq.tanks[1].armor / 100.0).min(2.0);
    out[61] = (eq.tanks[1].soft_attack / 60.0).min(2.0);
    out[62] = eq.avg_tank_reliability();
    out[63] = (eq.planes[0].air_attack / 60.0).min(2.0);

    // [64..84] Occupation, Fog/Intel, Naval, Diplomacy
    out[64] = (state.occupation.occupied_state_count[ti] as f32 / 100.0).min(2.0);
    out[65] = state.occupation.avg_resistance[ti] / 100.0;
    out[66] = state.occupation.avg_compliance[ti] / 100.0;
    out[67] = state.occupation.garrison_fulfillment[ti];
    if let Some(f) = state.fog_for_tag(country) {
        out[68] = f.civilian_intel;
        out[69] = f.army_intel;
        out[70] = f.air_intel;
        out[71] = f.navy_intel;
        out[72] = f.spy_network;
        out[73] = f.cipher_progress;
        out[74] = if f.decrypt_days_left > 0 { 1.0 } else { 0.0 };
    }
    out[75] = c.agency_level() as f32 / 3.0;
    out[76] = state.naval.convoy_eff_of(country);
    out[77] = (state.naval.total_ships(country) / 150.0).min(3.0);
    if let Some(ns) = state.naval.slot_of(country) {
        out[78] = (state.naval.nations[ns].convoys / 500.0).min(3.0);
        out[79] = (state.naval.nations[ns].dockyards / 40.0).min(3.0);
        out[80] = state.naval.nations[ns].screen_ratio;
    }
    out[81] = (c.special_projects.len() as f32 / 6.0).min(2.0);
    out[82] = (state.nation_casualties[ti] as f32 / 1_000_000.0).min(5.0);
    out[83] = (state.nation_enc_kills[ti] as f32 / 50.0).min(3.0);

    // [84..128] Macro policy echoes + unit/air totals
    for k in 0..NUM_BUILD_TYPES {
        out[84 + k] = econ.build_weights[k];
    }
    for k in 0..NUM_PROD_LINES {
        out[90 + k] = econ.prod_weights[k];
        out[98 + k] = econ.line_eff[k];
    }
    for k in 0..NUM_RECRUIT_TYPES {
        out[106 + k] = econ.recruit_weights[k];
    }
    let own_divs = state.units.iter().filter(|u| u.alive && u.country == country).count() as f32;
    let own_planes: f32 = state.air_wings.iter().filter(|w| w.country == country).map(|w| w.count).sum();
    out[110] = (own_divs / 150.0).min(3.0);
    out[111] = (own_planes / 3000.0).min(3.0);
    out[112] = if c.faction_id.is_some() { 1.0 } else { 0.0 };
    out[113] = if c.capitulated { 1.0 } else { 0.0 };
    out[114] = if state.buildings.repair_priority_top.get(ti).copied().unwrap_or(true) { 1.0 } else { 0.0 };
    out[115] = state.buildings.repair_civ_ratio.get(ti).copied().unwrap_or(1.0);
    if let Some(q) = state.buildings.build_queues.get(ti) {
        out[116] = (q.len() as f32 / 16.0).min(2.0);
        out[117] = (q.iter().filter(|o| o.above_repairs).count() as f32 / 8.0).min(2.0);
    }
    out[118] = (state.buildings.total_damage_for_country(&state.controllers, &state.state_rep_prov, country) / 20.0).min(3.0);

    // [128..144] Allied Coalition Public Ledger
    let mut ally_civ = 0.0f32;
    let mut ally_mil = 0.0f32;
    let mut ally_divs = 0.0f32;
    let mut ally_cnt = 0.0f32;
    for &ot in &state.script.active_tags {
        if ot != country && state.script.are_allied(country, ot) {
            ally_cnt += 1.0;
            if let Some(os) = state.tag_slot(ot) {
                ally_civ += state.economy[os].civ_factories as f32;
                ally_mil += state.economy[os].mil_factories as f32;
            }
            ally_divs += state.script.countries[ot as usize].synced_num_divisions;
        }
    }
    out[128] = (ally_cnt / 10.0).min(2.0);
    out[129] = (ally_civ / 200.0).min(3.0);
    out[130] = (ally_mil / 200.0).min(3.0);
    out[131] = (ally_divs / 200.0).min(3.0);

    // [144..160] Active Enemy Coalition Ledger (Fog-of-War aware)
    let mut enemy_civ = 0.0f32;
    let mut enemy_mil = 0.0f32;
    let mut enemy_divs = 0.0f32;
    let mut enemy_cnt = 0.0f32;
    for &ot in &state.script.active_tags {
        if state.script.are_at_war(country, ot) {
            enemy_cnt += 1.0;
            if let Some(os) = state.tag_slot(ot) {
                enemy_civ += state.economy[os].civ_factories as f32;
                enemy_mil += state.economy[os].mil_factories as f32;
            }
            enemy_divs += state.script.countries[ot as usize].synced_num_divisions;
        }
    }
    let intel = state.fog_for_tag(country).map_or(0.30, |f| f.army_intel);
    let salt = (state.hour / 24) as u64 ^ (country as u64);
    out[144] = (enemy_cnt / 10.0).min(2.0);
    out[145] = (intel_noisy_estimate(enemy_civ, intel, salt + 1) / 250.0).min(3.0);
    out[146] = (intel_noisy_estimate(enemy_mil, intel, salt + 2) / 250.0).min(3.0);
    out[147] = (intel_noisy_estimate(enemy_divs, intel, salt + 3) / 250.0).min(3.0);
}

#[inline]
fn intel_noisy_estimate(true_val: f32, intel_lvl: f32, salt: u64) -> f32 {
    let err_band = (0.48 * (1.0 - intel_lvl)).clamp(0.03, 0.42);
    let h = salt.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u = ((h >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
    (true_val * (1.0 + u * err_band)).max(0.0)
}

pub fn write_macro_features(state: &SimState, country: CountryId, out: &mut [f32]) {
    let mut full = [0.0f32; MACRO_FEAT_DIM_V5];
    write_macro_features_v5(state, country, &mut full);
    for i in 0..MACRO_FEAT_DIM.min(out.len()) {
        out[i] = full[i];
    }
}
