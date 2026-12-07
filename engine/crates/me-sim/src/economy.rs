use crate::buildings::MapBuildingsState;
use crate::designer::{
    DivisionEquipState, EQ_AA, EQ_ART, EQ_AT, EQ_CAS, EQ_FIGHTER, EQ_HTANK, EQ_INF, EQ_LTANK,
    EQ_MECH, EQ_MTANK, EQ_SPG, EQ_SUP, EQ_TAC, EQ_TD, EQ_TRUCK,
};
use crate::grand_systems::{
    GrandSystemsState, NUM_BUILD_TYPES, NUM_DECISIONS, NUM_FOCUSES, NUM_PROD_LINES,
    NUM_RECRUIT_TYPES, NUM_TECHS,
};
use crate::{Division, SimState};
use me_core::*;

/// Full 128-dim National Command + Focus/Tech/Laws/Resources/StickyLines + 4-Channel NIntel + M2 Designer/MIO/Occupation + M3 Naval/Diplomacy/MajorMech/SpecialProjects Dashboard!
pub const MACRO_FEAT_DIM: usize = 128;

/// Complete HOI4 v1.20.1 Full-System National Economy:
/// - 6-Type Construction Queue (`[CIV, MIL, Synth(Oil+Rubber), Infra/Rail, Radar/AA, Forts/Hubs]`)
///   with Consumer Goods deduction, Trade CIV deduction, and Industry-Tech Building Slot Caps
/// - Real 6-Resource Economy (`[Oil, Steel, Aluminum, Tungsten, Chromium, Rubber]`) + Trade Law Exports
///   + Automatic 1-CIV:8-Res Trade + Wartime Blockade on Axis Rubber
/// - 8-Line Real Military Production (`[Inf, Art, AT, AA, Mot/Mech, Armor, Fighter, CAS]`)
///   with exact HOI4 Production Efficiency Cap/Base/Retention/Growth, MIL-shift dilution, & Resource penalties
/// - HOI4 v1.20.1 Coal/Energy powered MIL IC (`4.50` powered vs `3.50` unpowered)
/// - Fuel/Oil Economy + Manpower/Conscription Pool + Dynamic Division & Air Wing Expansion!
#[derive(Debug, Clone)]
pub struct EconomyState {
    pub base_civ: u32,
    pub base_mil: u32,
    pub built_civ: f32,
    pub built_mil: f32,
    pub built_synth: f32,
    pub built_infra: f32,
    pub built_radar_aa: f32,
    pub built_forts: f32,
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

    /// Net domestic + traded resource surplus/deficit `[Oil, Steel, Aluminum, Tungsten, Chromium, Rubber]`.
    pub resources_avail: [f32; 6],
    pub resources_balance: [f32; 6],

    pub manpower_pool: f32,
    pub core_population: f32,

    // 8 Real Equipment Stockpiles
    pub inf_eq_ic: f32,
    pub art_eq_ic: f32,
    pub at_eq_ic: f32,
    pub aa_eq_ic: f32,
    pub mot_eq_ic: f32,
    pub armor_eq_ic: f32,
    pub fighter_ic: f32,
    pub cas_ic: f32,
    /// Legacy combined fields for compatibility
    pub at_aa_ic: f32,
    pub equipment_ic: f32,
    pub air_ic: f32,

    /// Army-wide Artillery / Anti-Tank / Anti-Air saturation (`0.0..1.0`) fed directly into `combat.rs` & `air.rs`!
    pub art_level: f32,
    pub at_level: f32,
    pub aa_level: f32,
    pub at_aa_level: f32,

    /// Real per-line MIL assignment and exact HOI4 Production Efficiency (`base_eff .. eff_cap`)!
    pub line_mils: [f32; NUM_PROD_LINES],
    pub line_eff: [f32; NUM_PROD_LINES],
    pub line_res_factor: [f32; NUM_PROD_LINES],

    pub daily_mil_ic: f32,
    pub daily_civ_ic: f32,

    /// Layer 3 Grand Strategy continuous controls:
    /// `[civ, mil, synth, infra_rail, radar_aa, fort_hub]`
    pub build_weights: [f32; NUM_BUILD_TYPES],
    /// `[inf, art, at, aa, mot, armor, fighter, cas]`
    pub prod_weights: [f32; NUM_PROD_LINES],
    /// `[inf_div, mot_div, armor_div]`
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
            built_forts: 0.0,
            civ_factories: 0,
            mil_factories: 0,
            trade_civ: 0,
            free_civ: 10.0,
            max_building_slots: 400.0,
            coal_supply: 0.0,
            energy_ratio: 1.0,
            fuel_stockpile: 25_000.0,
            fuel_max: 50_000.0,
            fuel_ratio: 1.0,
            resources_avail: [20.0, 120.0, 40.0, 25.0, 20.0, 15.0],
            resources_balance: [10.0, 40.0, 10.0, 5.0, 5.0, 2.0],
            manpower_pool: 300_000.0,
            core_population: 40_000_000.0,
            inf_eq_ic: 20_000.0,
            art_eq_ic: 6_000.0,
            at_eq_ic: 0.0,
            aa_eq_ic: 0.0,
            mot_eq_ic: 6_000.0,
            armor_eq_ic: 12_000.0,
            fighter_ic: 4_000.0,
            cas_ic: 2_000.0,
            at_aa_ic: 0.0,
            equipment_ic: 32_000.0,
            air_ic: 6_000.0,
            art_level: 0.0,
            at_level: 0.0,
            aa_level: 0.0,
            at_aa_level: 0.0,
            line_mils: [6.0, 3.0, 1.0, 1.0, 2.0, 4.0, 4.0, 2.0],
            line_eff: [0.50; NUM_PROD_LINES],
            line_res_factor: [1.0; NUM_PROD_LINES],
            daily_mil_ic: 100.0,
            daily_civ_ic: 80.0,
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

/// Deterministic European resource belt extraction per state (grounded in Magna Europa `history/states/`).
#[inline]
fn state_resources(s: &StateData) -> [f32; 6] {
    // [Oil, Steel, Aluminum, Tungsten, Chromium, Rubber]
    let x = s.centroid_x;
    let y = s.centroid_y;
    let base_ind = (s.civ_factories as f32 * 0.7 + s.mil_factories as f32 * 0.5 + s.infra as f32 * 0.6).max(0.2);
    // Steel: Ruhr, Silesia, Lorraine, Donbass, Urals, Sweden
    let steel = base_ind * if x < 1650.0 { 1.35 } else if x > 2200.0 { 1.15 } else { 0.85 };
    // Aluminum: France, Hungary, Yugoslavia, Italy, Urals
    let alum = base_ind * if (x < 1450.0 && y > 1300.0) || (x > 1650.0 && x < 2100.0 && y > 1550.0) { 0.70 } else { 0.28 };
    // Oil: Caucasus / Baku (far SE), Ploesti (Romania), modest Germany/Galicia
    let oil = if x > 2400.0 && y > 1550.0 {
        6.5 + s.infra as f32 * 1.1
    } else if x > 1800.0 && x < 2250.0 && y > 1550.0 {
        2.6 + s.infra as f32 * 0.35
    } else {
        0.12 * s.infra as f32
    };
    // Tungsten: Iberia, Scandinavia, Urals
    let tung = if x < 1100.0 && y > 1650.0 {
        2.5
    } else if x > 2450.0 {
        1.15 + s.infra as f32 * 0.15
    } else {
        0.16 * base_ind
    };
    // Chromium: Balkans, Turkey, Urals
    let chrom = if (x > 1700.0 && x < 2350.0 && y > 1750.0) || x > 2500.0 {
        1.45 + s.infra as f32 * 0.15
    } else {
        0.10 * base_ind
    };
    // Europe has essentially 0 natural rubber -> forces overseas trade or Synthetic Refineries!
    let rubber = 0.0;
    [oil, steel, alum, tung, chrom, rubber]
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

    pub fn init_for_country(
        scenario: &TheaterScenario,
        controllers: &[CountryId],
        state_rep_prov: &[u16],
        country: CountryId,
        gs: &GrandSystemsState,
    ) -> Self {
        let mut st = Self::default();
        let mut total_pop = 0.0f32;
        let mut state_cnt = 0.0f32;
        for (si, s) in scenario.states.iter().enumerate() {
            let p = state_rep_prov[si] as usize;
            if controllers.get(p).copied() == Some(country) {
                st.base_civ += s.civ_factories as u32;
                st.base_mil += s.mil_factories as u32;
                total_pop += s.manpower as f32;
                state_cnt += 1.0;
            }
        }
        st.civ_factories = st.base_civ;
        st.mil_factories = st.base_mil;
        st.core_population = total_pop.max(8_000_000.0);
        st.manpower_pool = (st.core_population * gs.recruitable_pop_ratio() * 1.15).max(220_000.0);
        st.max_building_slots = ((st.base_civ + st.base_mil) as f32 * 1.45 + state_cnt * 2.2)
            .max(120.0);

        let base_mil = st.mil_factories.max(12) as f32;
        st.coal_supply = base_mil * 1.15;
        st.energy_ratio = 1.0;
        st.daily_mil_ic = base_mil * 4.50;
        st.daily_civ_ic = (st.civ_factories.max(10) as f32) * 3.5;

        let is_ger = country == COUNTRY_GER;
        st.fuel_max = (base_mil * 1_600.0).clamp(40_000.0, 450_000.0);
        st.fuel_stockpile = st.fuel_max * if is_ger { 0.72 } else { 0.88 };
        st.fuel_ratio = (st.fuel_stockpile / st.fuel_max).clamp(0.0, 1.0);

        if is_ger {
            st.build_weights = [0.34, 0.40, 0.14, 0.05, 0.04, 0.03];
            st.prod_weights = [0.22, 0.13, 0.06, 0.05, 0.09, 0.20, 0.15, 0.10];
            st.recruit_weights = [0.58, 0.18, 0.24];
        } else {
            st.build_weights = [0.38, 0.42, 0.05, 0.07, 0.04, 0.04];
            st.prod_weights = [0.26, 0.14, 0.09, 0.07, 0.07, 0.16, 0.14, 0.07];
            st.recruit_weights = [0.70, 0.14, 0.16];
        }

        let init_eff = (gs.prod_eff_cap() * 0.78).clamp(0.35, 0.85);
        for k in 0..NUM_PROD_LINES {
            st.line_mils[k] = base_mil * st.prod_weights[k];
            st.line_eff[k] = init_eff;
            st.line_res_factor[k] = 1.0;
        }

        st.inf_eq_ic = st.daily_mil_ic * 0.28 * 45.0;
        st.art_eq_ic = 0.0; // baseline 0.0 -> art_level=0 at tick 0 (vanilla verify-formulas parity!)
        st.at_eq_ic = 0.0;
        st.aa_eq_ic = 0.0;
        st.mot_eq_ic = st.daily_mil_ic * 0.10 * 35.0;
        st.armor_eq_ic = st.daily_mil_ic * 0.22 * 45.0;
        st.fighter_ic = st.daily_mil_ic * 0.15 * 30.0;
        st.cas_ic = st.daily_mil_ic * 0.09 * 30.0;
        st.equipment_ic = st.inf_eq_ic + st.armor_eq_ic;
        st.air_ic = st.fighter_ic + st.cas_ic;
        st
    }

    pub fn consume_land_reinforce(&mut self, is_armor: bool, ic_cost: f32, mp_cost: f32) -> f32 {
        let pool = if is_armor {
            &mut self.armor_eq_ic
        } else {
            &mut self.inf_eq_ic
        };
        if *pool >= ic_cost && self.manpower_pool >= mp_cost {
            *pool -= ic_cost;
            self.manpower_pool -= mp_cost;
            self.equipment_ic = self.inf_eq_ic + self.armor_eq_ic;
            return 1.0;
        }
        if *pool > 0.1 && self.manpower_pool > 10.0 {
            let frac = (*pool / ic_cost.max(1e-3))
                .min(self.manpower_pool / mp_cost.max(1.0))
                .clamp(0.0, 1.0);
            *pool = (*pool - ic_cost * frac).max(0.0);
            self.manpower_pool = (self.manpower_pool - mp_cost * frac).max(0.0);
            self.equipment_ic = self.inf_eq_ic + self.armor_eq_ic;
            return frac;
        }
        0.0
    }
}

/// 5 Full-System HOI4 Meta Archetype Bots (`[build 6], [prod 8], [recruit 3]`):
/// - `0`: Historical Balanced ME EAI (1936-37 CIV boom -> 1938+ MIL + balanced Art/AT/AA/Armor/Air)
/// - `1`: CIV-Greed Late-Boomer (greeds CIVs + Free Trade until war -> massive 1941+ snowball)
/// - `2`: Heavy Panzer / Armor Spearhead Rush (Armor + Mot + Synth -> countered by AT Tech + AT Line!)
/// - `3`: Luftwaffe / Air-Domination Rush (46% MIL on Fighters+CAS + Radar -> countered by Fighters or AA!)
/// - `4`: Mass-Assault No-Air Infantry + Heavy Art/AT/AA Fort Wall (countered by Armor/Soft-Attack!)
pub fn compute_macro_archetype_policy(
    state: &SimState,
    country: CountryId,
    archetype: u8,
) -> ([f32; NUM_BUILD_TYPES], [f32; NUM_PROD_LINES], [f32; NUM_RECRUIT_TYPES]) {
    let cur_year = GrandSystemsState::current_year_float(&state.scenario.start_date, state.hour);
    // Exact Veteran HOI4 / ME_EAI_production.txt CIV-to-MIL pivot dates:
    // GER pure CIV boom until 1938.5 (~1.3 yrs before war), SOV pure CIV boom until 1939.5!
    let civ_cutoff = if country == COUNTRY_GER { 1938.45 } else { 1939.40 };
    let is_civ_boom = state.diplomacy.peace_buildup_scenario && !state.war_active && cur_year < civ_cutoff;
    let is_late_peace = state.diplomacy.peace_buildup_scenario && !state.war_active && cur_year >= civ_cutoff;
    let c = country as usize;
    let low_fuel = state.economy[c].fuel_stockpile < state.economy[c].fuel_max * 0.35
        || state.economy[c].resources_balance[5] < -8.0;

    match archetype % 5 {
        0 => {
            // 0: Real ME EAI / Veteran HOI4 Macro (82%+ pure CIV boom until ~1yr before war -> new MIL + Synth + Infra!)
            let build = if is_civ_boom {
                [0.82, 0.04, 0.05, 0.05, 0.02, 0.02]
            } else if is_late_peace {
                [0.20, 0.52, 0.16, 0.06, 0.04, 0.02]
            } else if low_fuel {
                [0.10, 0.46, 0.30, 0.06, 0.04, 0.04]
            } else if cur_year < 1941.0 {
                [0.18, 0.54, 0.14, 0.06, 0.04, 0.04]
            } else {
                [0.10, 0.60, 0.14, 0.06, 0.05, 0.05]
            };
            let prod = if country == COUNTRY_GER {
                [0.21, 0.12, 0.07, 0.06, 0.08, 0.21, 0.15, 0.10]
            } else {
                [0.25, 0.14, 0.10, 0.07, 0.07, 0.16, 0.14, 0.07]
            };
            let rec = if country == COUNTRY_GER {
                [0.56, 0.18, 0.26]
            } else {
                [0.68, 0.14, 0.18]
            };
            (build, prod, rec)
        }
        1 => {
            let build = if !state.war_active {
                [0.78, 0.10, 0.04, 0.04, 0.02, 0.02]
            } else {
                [0.20, 0.58, 0.10, 0.04, 0.04, 0.04]
            };
            let prod = [0.24, 0.13, 0.07, 0.06, 0.08, 0.18, 0.15, 0.09];
            let rec = [0.64, 0.16, 0.20];
            (build, prod, rec)
        }
        2 => {
            let build = if is_civ_boom {
                [0.54, 0.20, 0.18, 0.04, 0.02, 0.02]
            } else {
                [0.06, 0.54, 0.28, 0.05, 0.04, 0.03]
            };
            let prod = [0.16, 0.09, 0.04, 0.04, 0.13, 0.36, 0.11, 0.07];
            let rec = [0.36, 0.22, 0.42];
            (build, prod, rec)
        }
        3 => {
            let build = if is_civ_boom {
                [0.60, 0.18, 0.12, 0.04, 0.04, 0.02]
            } else {
                [0.08, 0.58, 0.18, 0.04, 0.09, 0.03]
            };
            let prod = [0.18, 0.09, 0.04, 0.05, 0.06, 0.12, 0.27, 0.19];
            let rec = [0.72, 0.14, 0.14];
            (build, prod, rec)
        }
        _ => {
            let build = if is_civ_boom {
                [0.66, 0.20, 0.02, 0.05, 0.03, 0.04]
            } else {
                [0.08, 0.66, 0.02, 0.06, 0.08, 0.10]
            };
            let prod = [0.27, 0.19, 0.20, 0.16, 0.04, 0.08, 0.04, 0.02];
            let rec = [0.84, 0.08, 0.08];
            (build, prod, rec)
        }
    }
}

/// Complete Daily Full-System Economy + Focus + Research + Laws + 6-Resource + 8-Line Efficiency Tick!
pub fn tick_daily_economy(state: &mut SimState) {
    let scenario = state.scenario.clone();
    let is_war = state.war_active;
    let is_europe = scenario.provinces.len() >= 4000;
    let active_factions = if state.diplomacy.has_comintern { 3 } else { 2 };
    let cur_year = GrandSystemsState::current_year_float(&scenario.start_date, state.hour);

    let mut total_divs = [0u32; 3];
    let mut armor_divs = [0u32; 3];
    let mut mot_divs = [0u32; 3];
    let mut active_planes = [0.0f32; 3];
    for u in &state.units {
        if u.alive && (u.country as usize) < active_factions {
            total_divs[u.country as usize] += 1;
            let t = &scenario.templates[u.template_id as usize];
            if t.is_armor {
                armor_divs[u.country as usize] += 1;
            } else if t.is_motorized {
                mot_divs[u.country as usize] += 1;
            }
        }
    }
    for w in &state.air_wings {
        if w.count >= 1.0 && (w.country as usize) < active_factions {
            active_planes[w.country as usize] += w.count;
        }
    }
    let active_combats = state.combats.len();

    // Exact HOI4 construction IC costs: CIV=10800, MIL=7200, Synth=14500, Infra=6000, Radar/AA=3500, Fort/Hub=8000
    const BUILD_COSTS: [f32; NUM_BUILD_TYPES] = [10_800.0, 7_200.0, 14_500.0, 6_000.0, 3_500.0, 8_000.0];

    let mut research_speeds = [0.0f32; 3];
    let mut dockyard_mults = [1.0f32; 3];
    let mut fuel_ratios = [1.0f32; 3];
    let baltic_dom_axis = state.naval.dominance[0][crate::naval::SZ_BALTIC_SEA];

    for c in 0..active_factions {
        let cid = c as CountryId;
        // 1. Tick Focus Tree, Research Slots, PP, Army XP & Air XP FIRST so completions apply immediately!
        let prev_focus_civ = state.economy[c].built_civ;
        let prev_focus_mil = state.economy[c].built_mil;
        let prev_focus_syn = state.economy[c].built_synth;
        state.grand[c].tick_daily(&mut state.economy[c], cid, cur_year, active_combats, active_planes[c]);

        // Materialize any focus-granted bonus factories directly onto real map states!
        let d_fc = (state.economy[c].built_civ - prev_focus_civ).max(0.0) as u32;
        let d_fm = (state.economy[c].built_mil - prev_focus_mil).max(0.0) as u32;
        let d_fs = (state.economy[c].built_synth - prev_focus_syn).max(0.0) as u32;
        for _ in 0..d_fc {
            state.buildings.apply_completed_building(&scenario, &state.controllers, &state.state_rep_prov, &state.prov_op_cells, &state.theater_directive[c], cid, &state.grand[c], 0, None);
        }
        for _ in 0..d_fm {
            state.buildings.apply_completed_building(&scenario, &state.controllers, &state.state_rep_prov, &state.prov_op_cells, &state.theater_directive[c], cid, &state.grand[c], 1, None);
        }
        for _ in 0..d_fs {
            state.buildings.apply_completed_building(&scenario, &state.controllers, &state.state_rep_prov, &state.prov_op_cells, &state.theater_directive[c], cid, &state.grand[c], 2, None);
        }

        // 2. Aggregate LIVE physical map-owned buildings (States are the SINGLE source of truth — zero global drift!)
        let slot_mult = state.grand[c].building_slot_mult();
        let bsum = state.buildings.aggregate_country_totals(
            &scenario,
            &state.controllers,
            &state.state_rep_prov,
            cid,
            slot_mult,
        );
        let mut coal_units = 0.0f32;
        let mut res_raw = [0.0f32; 6];
        let mut occ_civ_eff = 0.0f32;
        let mut occ_mil_eff = 0.0f32;
        for (si, s) in scenario.states.iter().enumerate() {
            let rp = state.state_rep_prov[si] as usize;
            if state.controllers[rp] == cid {
                let sb = &state.buildings.states[si];
                // M2 Occupation Compliance/Law scaling on non-core states (`1.0` on cores!)
                let fac_m = state.occupation.state_factory_mult(&scenario, si, cid);
                let res_m = state.occupation.state_resource_mult(&scenario, si, cid);
                occ_civ_eff += sb.effective_civ() * fac_m;
                occ_mil_eff += sb.effective_mil() * fac_m;
                // Authentic coal proxy scaled for HOI4 v1.20.1 `10 + 9*coal` power supply curve
                coal_units += (sb.effective_infra() * 0.45 + sb.effective_civ() * 0.65) * res_m;
                let sr = state_resources(s);
                let infra_res_bonus = 1.0 + sb.effective_infra() * 0.15;
                for r in 0..6 {
                    res_raw[r] += sr[r] * (infra_res_bonus / (1.0 + s.infra as f32 * 0.15)) * res_m;
                }
            }
        }

        state.economy[c].base_civ = bsum.civ_total;
        state.economy[c].base_mil = bsum.mil_total;
        state.economy[c].core_population = bsum.core_population.max(5_000_000.0);
        state.economy[c].civ_factories = occ_civ_eff.round() as u32;
        state.economy[c].mil_factories = occ_mil_eff.round() as u32;
        state.economy[c].built_synth = bsum.synth_total as f32;
        state.economy[c].built_infra = bsum.infra_sum;
        state.economy[c].built_radar_aa = (bsum.radar_total + bsum.static_aa_total) as f32;
        state.economy[c].max_building_slots = bsum.max_slots.max(120) as f32;
        let has_slot_room = bsum.used_slots < bsum.max_slots;

        // 3. Real 6-Resource Extraction + Trade Law Export + Synthetic Oil/Rubber + Sticky Line Demand!
        let ext_mult = state.grand[c].resource_extract_mult();
        let keep_frac = 1.0 - state.grand[c].trade_export_ratio();
        let (synth_oil, synth_rub) = state.grand[c].synth_oil_rubber_per_unit();
        let mut dom_res = [0.0f32; 6];
        for r in 0..6 {
            dom_res[r] = res_raw[r] * ext_mult * keep_frac;
        }
        dom_res[0] += (bsum.synth_total as f32) * synth_oil;
        dom_res[5] += (bsum.synth_total as f32) * synth_rub;
        // M3 Neutral Resource Trade (SWE Iron / TUR Chromium / POR Tungsten / ROM Oil) & UK Imperial Convoy Lifeline!
        if is_europe {
            let ext_res = state.major_mech.neutral_and_imperial_resources(
                cid,
                state.naval.convoy_efficiency[c],
                baltic_dom_axis,
                state.diplomacy.at_war[0][1],
            );
            for r in 0..6 {
                dom_res[r] += ext_res[r];
            }
        }

        // Reconcile map MILs into STICKY production lines (existing MILs stay locked -> ZERO spurious efficiency churn!)
        let eff_base = state.grand[c].prod_eff_base();
        let eff_cap = state.grand[c].prod_eff_cap();
        state.sticky_prod[c].reconcile_total_mils(state.economy[c].mil_factories, eff_base, eff_cap);
        let res_demand = state.sticky_prod[c].compute_resource_demand();

        // Consumer Goods CIVs (`floor((CIV + MIL) * (cg_ratio + MEFO))` — exact HOI4 formula!)
        let (mefo_cg, mefo_mil_boost) = if is_europe && cid == COUNTRY_GER {
            state.major_mech.ger_mefo_modifiers()
        } else {
            (0.0, 0.0)
        };
        let eff_cg_ratio = (state.grand[c].consumer_goods_ratio() + mefo_cg).clamp(0.05, 0.72);
        let cg_civ = ((state.economy[c].civ_factories + state.economy[c].mil_factories) as f32
            * eff_cg_ratio)
        .floor();
        let avail_for_trade_and_build = (state.economy[c].civ_factories as f32 - cg_civ).max(0.0);

        // Trade 1 CIV for 8 missing resources (wartime Allied blockade caps Axis overseas Rubber trade at 20%!)
        let mut trade_civ_used = 0.0f32;
        let mut final_res = dom_res;
        for r in 0..5 {
            let def = (res_demand[r] - dom_res[r + 1]).max(0.0);
            if def > 0.1 && avail_for_trade_and_build > trade_civ_used + 1.0 {
                let trade_access = if r == 4 && is_war && cid == COUNTRY_GER {
                    0.20 // Wartime Axis overseas Rubber blockade -> Synthetic Refineries are vital!
                } else {
                    1.0
                };
                let max_buy = def * trade_access;
                let civ_need = (max_buy / 8.0).ceil();
                let civ_spend = civ_need.min((avail_for_trade_and_build - trade_civ_used).floor());
                trade_civ_used += civ_spend;
                final_res[r + 1] += (civ_spend * 8.0).min(max_buy);
            }
        }
        state.economy[c].trade_civ = trade_civ_used as u32;
        state.economy[c].resources_avail = final_res;
        state.economy[c].resources_balance[0] = final_res[0];
        for r in 0..5 {
            state.economy[c].resources_balance[r + 1] = final_res[r + 1] - res_demand[r];
        }

        // Exact HOI4 per-resource satisfaction ratio (`-5%` per missing unit, floor 20%)
        let mut res_sat = [1.0f32; 5];
        for r in 0..5 {
            if res_demand[r] > 0.1 && final_res[r + 1] < res_demand[r] {
                let missing = res_demand[r] - final_res[r + 1];
                res_sat[r] = (1.0 - 0.05 * missing).clamp(0.20, 1.0);
            }
        }

        // 4. Exact HOI4 v1.20.1 Coal/Energy Curve (`civ_ic 4.0..5.0`, `mil_ic 3.5..4.5`)!
        let (energy_ratio, civ_ic_unit, mil_ic_unit) = MapBuildingsState::compute_v120_energy(
            coal_units,
            state.economy[c].civ_factories + state.economy[c].mil_factories,
        );
        state.economy[c].coal_supply = coal_units;
        state.economy[c].energy_ratio = energy_ratio;
        state.economy[c].free_civ = (avail_for_trade_and_build - trade_civ_used).max(0.0);
        let avg_infra = if bsum.state_count > 0 { bsum.infra_sum / bsum.state_count as f32 } else { 2.0 };
        let infra_mult = 1.0 + (avg_infra * 0.10).min(0.50);
        let total_civ_ic = state.economy[c].free_civ * civ_ic_unit * infra_mult;
        state.economy[c].daily_civ_ic = total_civ_ic;

        // 4a. Repair damaged captured/bombed factories & infra first (up to 25% of free CIV IC)
        let repair_used = state.buildings.tick_repairs(
            &scenario,
            &state.controllers,
            &state.state_rep_prov,
            cid,
            total_civ_ic * 0.25,
        );
        let rem_after_repair = (total_civ_ic - repair_used).max(0.0);

        // 4b. Explicit Map-Bound Construction Queue (Layer 2/3 concrete state/prov orders)
        let (rem_civ_ic, dirty_q) = state.buildings.tick_explicit_queue(
            &scenario,
            &state.controllers,
            &state.state_rep_prov,
            &state.prov_op_cells,
            &state.theater_directive[c],
            cid,
            &state.grand[c],
            rem_after_repair,
        );
        if dirty_q {
            state.supply_dirty = true;
        }

        // 4c. Continuous Macro Build Mix -> materializes completed buildings onto REAL Map States & Frontline Provinces!
        for k in 0..NUM_BUILD_TYPES {
            let speed = state.grand[c].build_speed_mult(k) + if k == 1 { mefo_mil_boost } else { 0.0 };
            let slot_ok = k >= 3 || has_slot_room;
            if slot_ok && rem_civ_ic > 0.1 {
                state.economy[c].build_progress[k] += rem_civ_ic * state.economy[c].build_weights[k] * speed;
                while state.economy[c].build_progress[k] >= BUILD_COSTS[k] {
                    state.economy[c].build_progress[k] -= BUILD_COSTS[k];
                    let map_kind = match k {
                        0 => 0, // State CIV
                        1 => 1, // State MIL
                        2 => 2, // State Synth
                        3 => if (state.hour / 24) % 2 == 0 { 8 } else { 3 }, // Frontline Railway Upgrade + State Infra!
                        4 => if (state.hour / 24) % 2 == 0 { 4 } else { 5 }, // State Radar + Static AA
                        _ => if (state.hour / 24) % 3 == 0 { 9 } else { 7 }, // Frontline Fort + Supply Hub!
                    };
                    if state.buildings.apply_completed_building(
                        &scenario,
                        &state.controllers,
                        &state.state_rep_prov,
                        &state.prov_op_cells,
                        &state.theater_directive[c],
                        cid,
                        &state.grand[c],
                        map_kind,
                        None,
                    ) {
                        state.supply_dirty = true;
                    }
                    match k {
                        0 => state.economy[c].built_civ += 1.0,
                        1 => state.economy[c].built_mil += 1.0,
                        5 => state.economy[c].built_forts += 1.0,
                        _ => {}
                    }
                }
            }
        }

        // 5. Sticky HOI4 Production Lines Daily Tick + M2 41-File MIO Funds + M3 Inner Circle Speer Bonus!
        state.equip_designer[c].tick_daily_mio_funds(&state.sticky_prod[c]);
        let (mio_out_b, mio_cap_b) = state.equip_designer[c].avg_mio_prod_bonus();
        let m3_prod_m = state.major_mech.derived_bonus_mults(cid).0;
        let base_mil_ic = mil_ic_unit * state.grand[c].factory_output_mult() * m3_prod_m;
        state.sticky_prod[c].tick_daily_with_mio(base_mil_ic, &res_sat, &state.grand[c], mio_out_b, mio_cap_b);
        research_speeds[c] = state.grand[c].research_speed_bonus();
        dockyard_mults[c] = state.grand[c].factory_output_mult() * m3_prod_m * (1.0 + mefo_mil_boost * 0.5);

        // Mirror sticky line stockpiles & efficiencies onto `EconomyState` for telemetry & legacy obs compatibility
        {
            let sp = &state.sticky_prod[c];
            let econ = &mut state.economy[c];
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
            if is_war {
                econ.art_eq_ic = (econ.art_eq_ic * 0.997).max(0.0);
                econ.at_eq_ic = (econ.at_eq_ic * 0.997).max(0.0);
                econ.aa_eq_ic = (econ.aa_eq_ic * 0.997).max(0.0);
            }
        }
        let gs = &state.grand[c];
        let econ = &mut state.economy[c];

        // Army-wide Artillery / AT / AA saturation (drives real combat soft/hard/piercing/CAS-reduction!)
        let div_scale = total_divs[c].max(40) as f32;
        econ.art_level = (econ.art_eq_ic / (div_scale * 240.0)).clamp(0.0, 1.0);
        econ.at_level = (econ.at_eq_ic / (div_scale * 165.0)).clamp(0.0, 1.0);
        econ.aa_level = (econ.aa_eq_ic / (div_scale * 145.0)).clamp(0.0, 1.0);
        econ.at_aa_ic = econ.at_eq_ic + econ.aa_eq_ic;
        econ.at_aa_level = 0.5 * (econ.at_level + econ.aa_level);
        econ.equipment_ic = econ.inf_eq_ic + econ.armor_eq_ic + econ.mot_eq_ic;
        econ.air_ic = econ.fighter_ic + econ.cas_ic;

        // 6. Real Fuel & Oil Balance (driven by controlled Oil states + Synthetic Refineries + Oil Tech!)
        let oil_to_fuel = 1.0 + if gs.has_tech(15) { 0.25 } else { 0.0 } + if gs.has_tech(16) { 0.30 } else { 0.0 };
        let fuel_gain = 110.0 + final_res[0] * 14.0 * oil_to_fuel + (econ.civ_factories as f32) * 0.6;
        let burn_mult = if is_war { 1.0 } else { 0.15 };
        let fuel_burn = burn_mult
            * (armor_divs[c] as f32 * 9.5 + mot_divs[c] as f32 * 3.5 + active_planes[c] * 0.08);
        econ.fuel_stockpile = (econ.fuel_stockpile + fuel_gain - fuel_burn).clamp(0.0, econ.fuel_max);
        econ.fuel_ratio = if econ.fuel_stockpile > econ.fuel_max * 0.10 {
            1.0
        } else {
            (econ.fuel_stockpile / (econ.fuel_max * 0.10).max(1.0)).clamp(0.15, 1.0)
        };

        // 7. Real Manpower Mobilization driven by Conscription Law (`Volunteer 1.5% .. All Adults 20%`)!
        let target_mp = econ.core_population * gs.recruitable_pop_ratio();
        if econ.manpower_pool < target_mp {
            // Mobilizes at ~1/120th of the gap per day (realistic HOI4 mobilization ramp!)
            let mob = ((target_mp - econ.manpower_pool) * 0.0085).max(800.0);
            econ.manpower_pool = (econ.manpower_pool + mob).min(target_mp);
        }
        econ.manpower_pool = econ.manpower_pool.min(14_000_000.0);
        fuel_ratios[c] = econ.fuel_ratio;
    }

    // M3 Major-Power Mechanics, Special Projects, USA Lend-Lease (convoy-gated!), & Naval Warfare Daily Tick!
    if is_europe {
        state.major_mech.tick_daily(
            cur_year,
            state.diplomacy.at_war[0][1],
            state.diplomacy.at_war[0][2],
            research_speeds,
        );
        // USA Transatlantic & Murmansk Lend-Lease physically gated by live Naval Convoy Efficiency!
        if state.major_mech.us_lend_lease_active {
            let ll_allies = 280.0 * state.naval.convoy_efficiency[1];
            state.sticky_prod[1].stockpiles_ic[EQ_INF] += ll_allies * 0.30;
            state.sticky_prod[1].stockpiles_ic[EQ_TRUCK] += ll_allies * 0.25;
            state.sticky_prod[1].stockpiles_ic[EQ_MTANK] += ll_allies * 0.25;
            state.sticky_prod[1].stockpiles_ic[EQ_FIGHTER] += ll_allies * 0.20;
            state.major_mech.lend_lease_ic_delivered += ll_allies;
            if state.diplomacy.has_comintern && state.diplomacy.at_war[0][2] {
                let ll_sov = 210.0 * state.naval.convoy_efficiency[2];
                state.sticky_prod[2].stockpiles_ic[EQ_INF] += ll_sov * 0.25;
                state.sticky_prod[2].stockpiles_ic[EQ_TRUCK] += ll_sov * 0.35;
                state.sticky_prod[2].stockpiles_ic[EQ_MTANK] += ll_sov * 0.25;
                state.sticky_prod[2].stockpiles_ic[EQ_FIGHTER] += ll_sov * 0.15;
                state.major_mech.lend_lease_ic_delivered += ll_sov;
            }
        }
        // V-2 Rocket Special Project (`pid == 4`): uninterceptable strategic bombardment on warring enemy!
        if is_war && !scenario.regions.is_empty() {
            for c in 0..active_factions {
                if state.major_mech.projects[c].has(4) {
                    let target_opt = (0..active_factions).find(|&e| {
                        e != c && state.diplomacy.is_at_war(c as CountryId, e as CountryId, is_war)
                    });
                    if let Some(target) = target_opt {
                        let reg_id = ((state.hour / 24) as usize + c * 7) % scenario.regions.len();
                        state.buildings.apply_strategic_bombing_damage(
                            &scenario,
                            &state.controllers,
                            &state.state_rep_prov,
                            c as CountryId,
                            target as CountryId,
                            reg_id as u16,
                            0.35,
                        );
                    }
                }
            }
        }
        let has_mag = [
            state.major_mech.projects[0].has(0),
            state.major_mech.projects[1].has(0),
            state.major_mech.projects[2].has(0),
        ];
        let has_snk = [
            state.major_mech.projects[0].has(3),
            state.major_mech.projects[1].has(3),
            state.major_mech.projects[2].has(3),
        ];
        let air_nav = [
            active_planes[0] * 0.04,
            active_planes[1] * 0.04,
            active_planes[2] * 0.04,
        ];
        let landings = state.naval.tick_daily(
            &state.diplomacy.at_war,
            fuel_ratios,
            dockyard_mults,
            has_mag,
            has_snk,
            air_nav,
        );
        for landing in landings {
            state.execute_amphibious_landing(landing);
        }
    }

    // M2 Occupation, Resistance, Compliance & Real Garrison Manpower/Equipment Drain + Sabotage!
    {
        let mut mps = [
            state.economy[0].manpower_pool,
            state.economy[1].manpower_pool,
            state.economy[2].manpower_pool,
        ];
        let occ_dirty = state.occupation.tick_daily(
            &scenario,
            &state.controllers,
            &state.state_rep_prov,
            &mut state.buildings,
            &mut state.sticky_prod,
            &mut mps,
            is_war,
        );
        for c in 0..3 {
            state.economy[c].manpower_pool = mps[c];
        }
        if occ_dirty {
            state.supply_dirty = true;
        }
    }

    // M2 Exact 4-Channel `NIntel` Daily Tick + Live Dynamic Radar Footprint Sync!
    for c in 0..active_factions {
        let opp = if c == 0 { 1 } else { 0 };
        let opp_cspy = state.occupation.counter_spy_bonus(opp as CountryId)
            + state.fog[opp].active_counter_intel_bonus();
        let opp_dec_t = if state.grand[opp].has_tech(23) { 1.0 } else if state.grand[opp].has_tech(22) { 0.5 } else { 0.0 };
        let own_radars = state.economy[c].built_radar_aa as u32;
        state.fog[c].tick_daily_intel(state.grand[c].agency_level, own_radars, opp_cspy, opp_dec_t, is_war);
        if state.hour % (24 * 7) == 0 {
            state.fog[c].sync_live_radar(&scenario, &state.buildings, &state.state_rep_prov);
        }
    }

    // Daily Per-Division Real Equipment & Manpower Reinforcement along live supply chain!
    for u in &mut state.units {
        if !u.alive || (u.country as usize) >= active_factions {
            continue;
        }
        let cid = u.country as usize;
        if let Some(tmpl) = state.designer[cid].templates.get(u.template_id as usize) {
            u.equip.reinforce_daily(
                tmpl,
                &mut state.sticky_prod[cid],
                &mut state.economy[cid].manpower_pool,
                u.supply_ratio,
                u.encircled,
            );
        }
    }

    // Daily Air Wing replacements & expansion (draws from real sticky Fighter / CAS / TacBomber stockpiles & BBA costs!)
    for w in &mut state.air_wings {
        if (w.country as usize) >= active_factions {
            continue;
        }
        let cid = w.country as usize;
        let (eq_idx, pslot) = match w.role {
            AirRole::Fighter => (EQ_FIGHTER, 0usize),
            AirRole::Cas => (EQ_CAS, 1usize),
            AirRole::TacBomber => (EQ_TAC, 2usize),
            AirRole::Recon => (EQ_FIGHTER, 0usize),
        };
        let pv = state.equip_designer[cid].planes[pslot];
        let cost = pv.ic_cost.max(18.0);
        let sp = &mut state.sticky_prod[cid];
        let cap = (w.max_count * 2.2).max(120.0);
        if w.count + 1.0 <= cap {
            let need = (cap - w.count).min(6.0);
            let affordable = (sp.stockpiles_ic[eq_idx] / cost).floor().min(need);
            if affordable >= 1.0 {
                // Blend newly produced BBA variant stats into the wing as it reinforces!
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
                state.economy[cid].fighter_ic = sp.stockpiles_ic[EQ_FIGHTER];
                state.economy[cid].cas_ic = sp.stockpiles_ic[EQ_CAS] + sp.stockpiles_ic[EQ_TAC];
                state.economy[cid].air_ic = state.economy[cid].fighter_ic + state.economy[cid].cas_ic;
            }
        }
    }

    // Dynamic Division Recruitment into dormant reserve slots (using Inf, Mot, and Armor stockpiles!)
    for c in 0..active_factions {
        let cid = c as CountryId;
        let spawn_prov = match cid {
            COUNTRY_GER => scenario.ger_capital_prov,
            COUNTRY_POL => scenario.pol_capital_prov,
            _ => state.comintern_capital_prov,
        };
        if state.controllers[spawn_prov as usize] != cid {
            continue;
        }
        let Some(slot_idx) = state.units.iter().position(|u| !u.alive && u.country == cid) else {
            continue;
        };

        let rw = state.economy[c].recruit_weights;
        let phase = ((state.economy[c].divs_recruited as f32) * 0.618_034) % 1.0;
        let want_arm = phase >= rw[0] + rw[1];
        let want_mot = !want_arm && phase >= rw[0];

        let tid_opt = scenario
            .templates
            .iter()
            .position(|t| t.country == cid && t.is_armor == want_arm && t.is_motorized == (want_arm || want_mot))
            .or_else(|| scenario.templates.iter().position(|t| t.country == cid && t.is_armor == want_arm))
            .or_else(|| scenario.templates.iter().position(|t| t.country == cid));
        let Some(tid) = tid_opt else {
            continue;
        };
        let tmpl = &scenario.templates[tid];
        let mp_need = tmpl.manpower as f32;
        let ic_need = tmpl.ic_cost.max(600.0);

        let econ = &mut state.economy[c];
        let eq_ok = if tmpl.is_armor {
            econ.armor_eq_ic >= ic_need * 1.10
        } else if tmpl.is_motorized {
            econ.mot_eq_ic + econ.inf_eq_ic * 0.5 >= ic_need * 1.05
        } else {
            econ.inf_eq_ic >= ic_need * 1.10
        };
        if eq_ok && econ.manpower_pool >= mp_need * 1.15 {
            econ.recruit_accum += 0.35;
            if econ.recruit_accum >= 1.0 {
                econ.recruit_accum -= 1.0;
                if tmpl.is_armor {
                    econ.armor_eq_ic = (econ.armor_eq_ic - ic_need).max(0.0);
                } else if tmpl.is_motorized {
                    let from_mot = econ.mot_eq_ic.min(ic_need * 0.65);
                    econ.mot_eq_ic -= from_mot;
                    econ.inf_eq_ic = (econ.inf_eq_ic - (ic_need - from_mot)).max(0.0);
                } else {
                    econ.inf_eq_ic = (econ.inf_eq_ic - ic_need).max(0.0);
                }
                econ.equipment_ic = econ.inf_eq_ic + econ.armor_eq_ic + econ.mot_eq_ic;
                econ.manpower_pool -= mp_need;
                econ.divs_recruited += 1;

                state.units[slot_idx] = Division {
                    id: slot_idx as u16,
                    country: cid,
                    template_id: tid as u16,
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
            }
        }
    }
}

#[inline]
fn intel_noisy_estimate(true_val: f32, intel_lvl: f32, salt: u64) -> f32 {
    let err_band = (0.48 * (1.0 - intel_lvl)).clamp(0.03, 0.42);
    let h = salt.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u = ((h >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
    (true_val * (1.0 + u * err_band)).max(0.0)
}

/// Export full 128-dim National Command + Focus/Tech/Laws/Resources/8-Line-Eff + Fog-of-War Opponent Intelligence + M3 Naval/Diplomacy Dashboard!
pub fn write_macro_features(state: &SimState, country: CountryId, out: &mut [f32]) {
    let c = (country as usize).min(2);
    let opp = if c == 0 { 1 } else { 0 };
    let e = &state.economy[c];
    let eo = &state.economy[opp];
    let g = &state.grand[c];
    let go = &state.grand[opp];

    // M2 Exact 4-Channel `NIntel` Ledger Accuracy (ZERO cross-channel or ground-truth leak!)
    let tech_bon = g.intel_accuracy_bonus();
    let rad_bon = (e.built_radar_aa * 0.008).min(0.10);
    let civ_intel = (state.fog[c].civilian_intel + tech_bon).clamp(0.08, 0.98);
    let arm_intel = (state.fog[c].army_intel + tech_bon + rad_bon * 0.7).clamp(0.08, 0.98);
    let air_intel = (state.fog[c].air_intel + tech_bon + rad_bon).clamp(0.08, 0.98);
    let nav_intel = (state.fog[c].navy_intel + tech_bon * 0.7).clamp(0.08, 0.98);
    let intel = arm_intel;
    let week_salt = ((state.hour / 168) as u64).wrapping_mul(131) ^ (c as u64 * 997);

    let (gvp, pvp) = state.vp_held();
    let (own_vp_r, opp_vp_r) = if c == 0 {
        (gvp / state.ger_initial_vp, pvp / state.pol_initial_vp)
    } else {
        (pvp / state.pol_initial_vp, gvp / state.ger_initial_vp)
    };

    let mut own_divs = 0.0f32;
    let mut own_arm = 0.0f32;
    let mut opp_divs_true = 0.0f32;
    let mut opp_arm_true = 0.0f32;
    for u in &state.units {
        if !u.alive {
            continue;
        }
        let is_arm = state.scenario.templates[u.template_id as usize].is_armor;
        if u.country == country {
            own_divs += 1.0;
            if is_arm { own_arm += 1.0; }
        } else {
            opp_divs_true += 1.0;
            if is_arm { opp_arm_true += 1.0; }
        }
    }

    let mut own_f = 0.0f32;
    let mut own_cas = 0.0f32;
    let mut opp_f_true = 0.0f32;
    let mut opp_cas_true = 0.0f32;
    for w in &state.air_wings {
        if w.count < 1.0 {
            continue;
        }
        let is_f = matches!(w.role, AirRole::Fighter | AirRole::Recon);
        if w.country == country {
            if is_f { own_f += w.count; } else { own_cas += w.count; }
        } else {
            if is_f { opp_f_true += w.count; } else { opp_cas_true += w.count; }
        }
    }

    // Own Tech branch counts
    let own_ind_t = (0..17).filter(|&i| g.has_tech(i)).count() as f32 / 14.0;
    let own_elec_t = (17..24).filter(|&i| g.has_tech(i)).count() as f32 / 7.0;
    let own_land_t = (24..35).filter(|&i| g.has_tech(i)).count() as f32 / 11.0;
    let own_arm_t = (35..38).filter(|&i| g.has_tech(i)).count() as f32 / 3.0;
    let own_air_t = (38..40).filter(|&i| g.has_tech(i)).count() as f32 / 2.0;

    // Opponent Tech & Doctrine true values (masked via Fog-of-War noise!)
    let opp_ind_t_true = (0..17).filter(|&i| go.has_tech(i)).count() as f32 / 14.0;
    let opp_arm_t_true = (35..38).filter(|&i| go.has_tech(i)).count() as f32 / 3.0;
    let opp_air_t_true = (38..40).filter(|&i| go.has_tech(i)).count() as f32 / 2.0;
    let opp_doc_true = (go.land_doctrine as f32 + go.air_doctrine as f32) / 14.0;

    // Strictly channel-separated NIntel noisy opponent estimates:
    // Civilian Intel -> factories, synth, ind_tech, fuel;
    // Army Intel -> divisions, armor, art/at/aa, arm_tech, doctrine, forts;
    // Air Intel -> fighters, CAS, air_tech, radar!
    let opp_civ_est = intel_noisy_estimate(eo.civ_factories as f32, civ_intel, week_salt ^ 11);
    let opp_mil_est = intel_noisy_estimate(eo.mil_factories as f32, civ_intel, week_salt ^ 23);
    let opp_synth_est = intel_noisy_estimate(eo.built_synth, civ_intel, week_salt ^ 31);
    let opp_radar_est = intel_noisy_estimate(eo.built_radar_aa, air_intel, week_salt ^ 37);
    let opp_fort_est = intel_noisy_estimate(eo.built_forts, arm_intel, week_salt ^ 43);
    let opp_divs_est = intel_noisy_estimate(opp_divs_true, arm_intel, week_salt ^ 53);
    let opp_arm_r_est = intel_noisy_estimate(opp_arm_true / opp_divs_true.max(1.0), arm_intel, week_salt ^ 61);
    let opp_f_est = intel_noisy_estimate(opp_f_true, air_intel, week_salt ^ 71);
    let opp_cas_est = intel_noisy_estimate(opp_cas_true, air_intel, week_salt ^ 83);
    let opp_art_est = intel_noisy_estimate(eo.art_level, arm_intel, week_salt ^ 97);
    let opp_at_est = intel_noisy_estimate(eo.at_level, arm_intel, week_salt ^ 107);
    let opp_aa_est = intel_noisy_estimate(eo.aa_level, arm_intel, week_salt ^ 113);
    let opp_arm_t_est = intel_noisy_estimate(opp_arm_t_true, arm_intel, week_salt ^ 127);
    let opp_air_t_est = intel_noisy_estimate(opp_air_t_true, air_intel, week_salt ^ 137);
    let opp_ind_t_est = intel_noisy_estimate(opp_ind_t_true, civ_intel, week_salt ^ 149);
    let opp_doc_est = intel_noisy_estimate(opp_doc_true, arm_intel, week_salt ^ 157);
    let opp_fuel_est = intel_noisy_estimate(eo.fuel_ratio, civ_intel, week_salt ^ 167);

    let free_slots = (0..(g.num_research_slots as usize).min(5))
        .filter(|&i| g.active_research[i].is_none())
        .count() as f32;
    let focus_prog = if let Some(fid) = g.active_focus {
        let cost = GrandSystemsState::focus_tree(country)[fid as usize].cost_days.max(1) as f32;
        (g.focus_progress_days / cost).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let focus_done_frac = g.focus_done_mask.count_ones() as f32 / NUM_FOCUSES as f32;
    let cur_year = GrandSystemsState::current_year_float(&state.scenario.start_date, state.hour);
    let slot_util = ((e.civ_factories + e.mil_factories) as f32 + e.built_synth) / e.max_building_slots.max(1.0);
    let adv_cnt = g.advisors_mask.count_ones() as f32 / 3.0;
    let is_conc = if (g.tech_done_mask & ((1u64 << 4) | (1u64 << 5) | (1u64 << 6))) != 0 { 1.0 } else { 0.0 };
    let is_disp = if (g.tech_done_mask & ((1u64 << 7) | (1u64 << 8) | (1u64 << 9))) != 0 { 1.0 } else { 0.0 };

    let vals: [f32; MACRO_FEAT_DIM] = [
        // [0..20] Own Factories, Slots, Coal, Fuel, 6 Resource Balances, Manpower
        (e.civ_factories as f32 / 150.0).min(3.5),          // 0
        (e.mil_factories as f32 / 150.0).min(3.5),          // 1
        (e.built_synth / 20.0).min(3.0),                    // 2
        (e.built_infra / 30.0).min(3.0),                    // 3
        (e.built_radar_aa / 25.0).min(3.0),                 // 4
        (e.built_forts / 20.0).min(3.0),                    // 5
        (e.trade_civ as f32 / 60.0).min(2.0),               // 6
        (e.free_civ / 120.0).min(3.0),                      // 7
        slot_util.clamp(0.0, 1.5),                          // 8
        e.energy_ratio,                                     // 9
        e.fuel_ratio,                                       // 10  <-- ctx3[1] fuel_ratio!
        (e.fuel_stockpile / e.fuel_max.max(1.0)).clamp(0.0, 1.0), // 11
        (e.resources_balance[0] / 80.0).clamp(-1.0, 2.0),   // 12 Oil
        (e.resources_balance[1] / 120.0).clamp(-1.0, 2.0),  // 13 Steel
        (e.resources_balance[2] / 80.0).clamp(-1.0, 2.0),   // 14 Aluminum
        (e.resources_balance[3] / 60.0).clamp(-1.0, 2.0),   // 15 Tungsten
        (e.resources_balance[4] / 60.0).clamp(-1.0, 2.0),   // 16 Chromium
        (e.resources_balance[5] / 50.0).clamp(-1.0, 2.0),   // 17 Rubber
        (e.manpower_pool / 2_000_000.0).min(3.0),           // 18
        g.recruitable_pop_ratio() * 5.0,                    // 19
        // [20..36] 8 Equipment Stockpiles + 8 Live Production Line Efficiencies
        (e.inf_eq_ic / 50_000.0).min(3.0),                  // 20
        (e.art_eq_ic / 30_000.0).min(3.0),                  // 21
        (e.at_eq_ic / 25_000.0).min(3.0),                   // 22
        (e.aa_eq_ic / 25_000.0).min(3.0),                   // 23
        (e.mot_eq_ic / 30_000.0).min(3.0),                  // 24
        (e.armor_eq_ic / 50_000.0).min(3.0),                // 25
        (e.fighter_ic / 20_000.0).min(3.0),                 // 26
        (e.cas_ic / 20_000.0).min(3.0),                     // 27
        e.line_eff[0],                                      // 28
        e.line_eff[1],                                      // 29
        e.line_eff[2],                                      // 30
        e.line_eff[3],                                      // 31
        e.line_eff[4],                                      // 32
        e.line_eff[5],                                      // 33
        e.line_eff[6],                                      // 34
        e.line_eff[7],                                      // 35
        // [36..48] Army, Air, Support Saturation & Tech Branch Ratios
        (own_divs / 300.0).min(3.0),                        // 36
        (own_arm / 80.0).min(3.0),                          // 37
        (own_f / 3000.0).min(3.0),                          // 38
        (own_cas / 2000.0).min(3.0),                        // 39
        e.art_level,                                        // 40
        e.at_level,                                         // 41
        e.aa_level,                                         // 42  (at_aa_level = avg(41, 42))
        own_ind_t,                                          // 43
        own_elec_t,                                         // 44
        own_land_t,                                         // 45
        own_arm_t,                                          // 46
        own_air_t,                                          // 47
        // [48..64] Politics, Laws, Advisors, Agency, Doctrines, Focus & Research Slots
        (g.pp / 300.0).clamp(-0.2, 2.5),                    // 48
        g.stability,                                        // 49
        g.war_support,                                      // 50
        (g.army_xp / 200.0).min(2.5),                       // 51
        (g.air_xp / 200.0).min(2.5),                        // 52
        g.econ_law as f32 / 4.0,                            // 53
        g.trade_law as f32 / 3.0,                           // 54
        g.conscription_law as f32 / 4.0,                    // 55
        adv_cnt,                                            // 56
        g.agency_level as f32 / 3.0,                        // 57
        g.land_doctrine as f32 / 8.0,                       // 58
        g.air_doctrine as f32 / 6.0,                        // 59
        g.purge_level as f32 / 3.0,                         // 60
        focus_prog,                                         // 61
        free_slots / 5.0,                                   // 62
        focus_done_frac,                                    // 63
        // [64..82] Legal Fog-of-War Opponent Intelligence Ledger (drives targeted counter-building!)
        intel,                                              // 64
        (opp_civ_est / 150.0).min(3.5),                     // 65
        (opp_mil_est / 150.0).min(3.5),                     // 66
        (opp_synth_est / 20.0).min(3.0),                    // 67
        (opp_radar_est / 25.0).min(3.0),                    // 68
        (opp_fort_est / 20.0).min(3.0),                     // 69
        (opp_divs_est / 300.0).min(3.0),                    // 70
        opp_arm_r_est.clamp(0.0, 1.0),                      // 71
        (opp_f_est / 3000.0).min(3.0),                      // 72
        (opp_cas_est / 2000.0).min(3.0),                    // 73
        opp_art_est.clamp(0.0, 1.0),                        // 74
        opp_at_est.clamp(0.0, 1.0),                         // 75
        opp_aa_est.clamp(0.0, 1.0),                         // 76
        opp_arm_t_est.clamp(0.0, 1.5),                      // 77
        opp_air_t_est.clamp(0.0, 1.5),                      // 78
        opp_ind_t_est.clamp(0.0, 1.5),                      // 79
        opp_doc_est.clamp(0.0, 1.5),                        // 80
        opp_fuel_est.clamp(0.0, 1.0),                       // 81
        // [82..96] Strategic Situation, Branch Status, Modifiers & Mode Conditioning
        own_vp_r.clamp(0.0, 2.0),                           // 82
        opp_vp_r.clamp(0.0, 2.0),                           // 83
        if state.war_active { 1.0 } else { 0.0 },           // 84
        (state.hour as f32 / (state.scenario.max_days.max(1) as f32 * 24.0)).clamp(0.0, 1.5), // 85
        ((cur_year - 1936.0) / 8.0).clamp(0.0, 1.5),        // 86
        state.diplomacy.capitulated_count_for(country) as f32 / 4.0, // 87
        state.diplomacy.capitulated_count_for(opp as CountryId) as f32 / 4.0, // 88
        is_conc,                                            // 89
        is_disp,                                            // 90
        g.prod_eff_cap(),                                   // 91
        g.factory_output_mult(),                            // 92
        g.research_speed_bonus(),                           // 93
        state.micro_budget[c],                              // 94 <-- ctx3[0] micro_budget!
        if c == 0 { 1.0 } else { -1.0 },                    // 95 <-- side_id!
        // [96..112] M2 Exact 4-Channel NIntel, Spy Agency, Occupation/Resistance, NSB/BBA Designers, MIO & Airbase Health!
        civ_intel,                                          // 96
        air_intel,                                          // 97
        nav_intel,                                          // 98
        state.fog[c].spy_network,                           // 99
        state.fog[c].cipher_progress,                       // 100
        if state.fog[c].decrypt_days_left > 0 { 1.0 } else { 0.0 }, // 101
        state.occupation.avg_resistance[c] / 100.0,         // 102
        state.occupation.avg_compliance[c] / 100.0,         // 103
        state.occupation.law[c] as f32 / 7.0,               // 104
        state.occupation.garrison_fulfillment[c],           // 105
        state.equip_designer[c].avg_tank_reliability(),     // 106
        (state.equip_designer[c].tanks[1].armor / 100.0).min(2.0), // 107
        (state.equip_designer[c].planes[0].air_attack / 50.0).min(2.0), // 108
        (state.equip_designer[c].planes[0].range_px / 800.0).min(2.0), // 109
        state.equip_designer[c].avg_mio_level() / 10.0,     // 110
        crate::air::avg_airbase_crowd_ratio(state, country),// 111
        // [112..128] M3 3-Faction Diplomacy, Major Mechanics, Special Projects & Naval Warfare Dashboard!
        if state.diplomacy.is_at_war(country, opp as CountryId, state.war_active) { 1.0 } else { 0.0 }, // 112
        if state.diplomacy.at_war[0][2] { 1.0 } else { 0.0 }, // 113 Barbarossa active!
        if c == 0 {
            state.major_mech.mefo_cg_add
        } else if c == 1 {
            if state.major_mech.us_lend_lease_active { 1.0 } else { 0.0 }
        } else {
            state.major_mech.sov_paranoia / 100.0
        },                                                    // 114
        if c == 0 {
            state.major_mech.italy_bop
        } else {
            state.major_mech.gold_seized_count as f32 / 5.0
        },                                                    // 115
        state.major_mech.projects[c].completed_count() as f32 / 6.0, // 116
        state.major_mech.projects[c].breakthrough_pts / 5.0,  // 117
        state.naval.convoy_efficiency[c],                     // 118
        (state.naval.convoys[c] / 1200.0).min(2.0),           // 119
        (state.naval.dockyards[c] / 50.0).min(2.0),           // 120
        state.naval.screen_ratio[c],                          // 121
        (state.naval.ships[c][4] / 80.0).min(2.5),            // 122 Submarines
        (state.naval.total_ships(c) / 250.0).min(2.5),        // 123 Total fleet
        state.naval.dominance[c][crate::naval::SZ_ENGLISH_CHANNEL], // 124
        state.naval.dominance[c][crate::naval::SZ_ATLANTIC_GAP],    // 125
        state.naval.dominance[c][crate::naval::SZ_CENTRAL_MED],     // 126
        state.naval.dominance[c][crate::naval::SZ_BALTIC_SEA],      // 127
    ];
    for i in 0..MACRO_FEAT_DIM.min(out.len()) {
        out[i] = vals[i];
    }
}

/// Write legal discrete action masks (`focus[32]`, `tech[40]`, `decision[19]`) for `country`.
pub fn write_macro_action_masks(
    state: &SimState,
    country: CountryId,
    focus_mask: &mut [u8],
    tech_mask: &mut [u8],
    decision_mask: &mut [u8],
) {
    let c = (country as usize).min(2);
    let cur_year = GrandSystemsState::current_year_float(&state.scenario.start_date, state.hour);
    state.grand[c].write_focus_mask(country, state.war_active, cur_year, &mut focus_mask[..NUM_FOCUSES]);
    state.grand[c].write_tech_mask(&mut tech_mask[..NUM_TECHS]);
    state.grand[c].write_decision_mask(&state.economy[c], state.war_active, &mut decision_mask[..NUM_DECISIONS]);
}
