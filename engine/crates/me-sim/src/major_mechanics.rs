//! M3 Native High-Speed Major-Power Mechanics, 62-Nation World Diplomatic Ledger,
//! Neutral Resource Trade Routes, and 10-Year (1936-1946) HOI4 v1.20.1 Special Projects!
//!
//! Grounded directly in Magna Europa + HOI4 v1.20.1 (Götterdämmerung / Operation Postern):
//!   - Germany: MEFO Bills -> Economy of Conquest (escalating CG offset by seized gold reserves + Inner Circle)
//!   - Soviet Union: Stalin Paranoia, Great Purge rehabilitation, Move Industry to Urals, Order 227
//!   - UK / Allies: Imperial Colonial Resource Lifeline & USA Lend-Lease (physically gated by Naval Convoy Efficiency!)
//!   - Italy: Balance of Power (`-1.0..+1.0`, Duce vs Grand Council / RSI civil-war risk)
//!   - 62 Active 1936 Nations Roster + Neutral Exporters (`SWE / TUR / POR / SPA / SWI / IRE`)
//!   - 6 Special Projects (`CavityMagnetron`, `JetEngine`, `FlameTank/LandCruiser`, `SnorkelSub`, `V2Rocket`, `AtomicProgram`).

use me_core::*;

pub const NUM_SPECIAL_PROJECTS: usize = 6;
pub const NUM_WORLD_NATIONS: usize = 62;

/// Compact record for each of the 62 active 1936 nations in Magna Europa.
#[derive(Debug, Clone, Copy)]
pub struct WorldNationEntry {
    pub tag: &'static str,
    pub faction: CountryId, // 0=Axis, 1=Allies, 2=Comintern, 255=Neutral
    pub active: bool,
    pub capitulated: bool,
    /// Neutral/trade resource exports `[Oil, Steel, Aluminum, Tungsten, Chromium, Rubber]`
    pub trade_exports: [f32; 6],
}

/// 62 real active 1936 Magna Europa nations (matched to compiled `m3_world_catalog.bin`).
pub const WORLD_NATIONS_SEED: [(&'static str, CountryId, [f32; 6]); NUM_WORLD_NATIONS] = [
    // Major Powers & Core Faction Leaders
    ("GER", COUNTRY_GER, [0.0, 20.0, 6.0, 0.0, 0.0, 0.0]),
    ("ITA", COUNTRY_GER, [0.0, 6.0, 8.0, 0.0, 0.0, 0.0]),
    ("ENG", COUNTRY_POL, [18.0, 14.0, 10.0, 4.0, 4.0, 24.0]), // Imperial convoy lifeline!
    ("FRA", COUNTRY_POL, [0.0, 22.0, 14.0, 0.0, 0.0, 6.0]),
    ("SOV", COUNTRY_COMINTERN, [28.0, 30.0, 10.0, 10.0, 16.0, 0.0]),
    ("POL", COUNTRY_POL, [2.0, 8.0, 0.0, 0.0, 0.0, 0.0]),
    ("USA", COUNTRY_POL, [40.0, 35.0, 18.0, 12.0, 6.0, 8.0]),
    ("CAN", COUNTRY_POL, [4.0, 10.0, 10.0, 0.0, 0.0, 0.0]),
    // Key European Neutrals (real strategic resource exporters!)
    ("SWE", COUNTRY_NEUTRAL, [0.0, 42.0, 0.0, 18.0, 0.0, 0.0]), // Swedish iron & tungsten!
    ("TUR", COUNTRY_NEUTRAL, [0.0, 4.0, 0.0, 0.0, 34.0, 0.0]),  // Turkish chromium!
    ("POR", COUNTRY_NEUTRAL, [0.0, 0.0, 0.0, 28.0, 0.0, 0.0]),  // Portuguese tungsten!
    ("SPA", COUNTRY_NEUTRAL, [0.0, 12.0, 0.0, 16.0, 0.0, 0.0]), // Spanish tungsten & steel!
    ("SWI", COUNTRY_NEUTRAL, [0.0, 2.0, 4.0, 0.0, 0.0, 0.0]),
    ("IRE", COUNTRY_NEUTRAL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    // Axis Minors & Co-belligerents
    ("ROM", COUNTRY_GER, [36.0, 4.0, 0.0, 0.0, 0.0, 0.0]),      // Ploesti Oil!
    ("HUN", COUNTRY_GER, [2.0, 2.0, 18.0, 0.0, 0.0, 0.0]),      // Hungarian Bauxite/Aluminum!
    ("BUL", COUNTRY_GER, [0.0, 2.0, 0.0, 0.0, 4.0, 0.0]),
    ("FIN", COUNTRY_GER, [0.0, 2.0, 0.0, 0.0, 2.0, 0.0]),
    ("SLO", COUNTRY_GER, [0.0, 4.0, 0.0, 0.0, 0.0, 0.0]),
    ("AUS", COUNTRY_GER, [2.0, 6.0, 2.0, 0.0, 0.0, 0.0]),
    // Allied Minors
    ("CZE", COUNTRY_POL, [0.0, 10.0, 2.0, 0.0, 0.0, 0.0]),
    ("HOL", COUNTRY_POL, [0.0, 4.0, 2.0, 0.0, 0.0, 12.0]),
    ("BEL", COUNTRY_POL, [0.0, 10.0, 2.0, 0.0, 0.0, 4.0]),
    ("LUX", COUNTRY_POL, [0.0, 6.0, 0.0, 0.0, 0.0, 0.0]),
    ("NOR", COUNTRY_POL, [0.0, 4.0, 10.0, 0.0, 0.0, 0.0]),
    ("DEN", COUNTRY_POL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("YUG", COUNTRY_POL, [0.0, 4.0, 10.0, 0.0, 10.0, 0.0]),
    ("GRE", COUNTRY_POL, [0.0, 2.0, 4.0, 0.0, 12.0, 0.0]),
    ("ALB", COUNTRY_POL, [4.0, 0.0, 0.0, 0.0, 2.0, 0.0]),
    ("EGY", COUNTRY_POL, [4.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    // Comintern / Baltic
    ("LIT", COUNTRY_COMINTERN, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("LAT", COUNTRY_COMINTERN, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("EST", COUNTRY_COMINTERN, [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    // Middle East, North Africa & Atlantic Rim active ME 1936 nations (29 more -> 62 total!)
    ("IRQ", COUNTRY_POL, [18.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("PER", COUNTRY_NEUTRAL, [22.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("SAU", COUNTRY_NEUTRAL, [6.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("SYR", COUNTRY_POL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("LEB", COUNTRY_POL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("PAL", COUNTRY_POL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("JOR", COUNTRY_POL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("KUW", COUNTRY_POL, [4.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("YEM", COUNTRY_NEUTRAL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("OMA", COUNTRY_NEUTRAL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("LBA", COUNTRY_GER, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("TUN", COUNTRY_POL, [0.0, 2.0, 0.0, 0.0, 0.0, 0.0]),
    ("ALG", COUNTRY_POL, [0.0, 4.0, 0.0, 0.0, 0.0, 0.0]),
    ("MOR", COUNTRY_POL, [0.0, 2.0, 0.0, 0.0, 2.0, 0.0]),
    ("ICE", COUNTRY_POL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("DNZ", COUNTRY_POL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("MLT", COUNTRY_POL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("CYP", COUNTRY_POL, [0.0, 0.0, 0.0, 0.0, 2.0, 0.0]),
    ("GIB", COUNTRY_POL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("VAT", COUNTRY_NEUTRAL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("SAN", COUNTRY_NEUTRAL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("MCO", COUNTRY_NEUTRAL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("AND", COUNTRY_NEUTRAL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("LIE", COUNTRY_NEUTRAL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("TAN", COUNTRY_COMINTERN, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("MON", COUNTRY_COMINTERN, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("AFG", COUNTRY_NEUTRAL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("ETH", COUNTRY_NEUTRAL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("SUD", COUNTRY_POL, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
];

/// Per-faction 10-year Special Projects breakthrough tracker (`6` real HOI4 v1.20.1 projects).
#[derive(Debug, Clone, Default)]
pub struct SpecialProjectsState {
    pub active_project: Option<u8>,
    pub progress_days: f32,
    /// Bitmask of completed special projects (`0..6`).
    pub completed_mask: u8,
    pub breakthrough_pts: f32,
}

impl SpecialProjectsState {
    pub const PROJECT_COST_DAYS: [f32; NUM_SPECIAL_PROJECTS] = [180.0, 240.0, 160.0, 200.0, 220.0, 320.0];
    pub const PROJECT_MIN_YEAR: [f32; NUM_SPECIAL_PROJECTS] = [1939.5, 1942.5, 1940.5, 1941.5, 1942.0, 1943.5];

    pub fn try_start(&mut self, project_id: u8, cur_year: f32) -> bool {
        let p = project_id as usize;
        if p >= NUM_SPECIAL_PROJECTS || self.active_project.is_some() {
            return false;
        }
        if (self.completed_mask & (1 << p)) != 0 || cur_year < Self::PROJECT_MIN_YEAR[p] {
            return false;
        }
        if self.breakthrough_pts < 1.0 {
            return false;
        }
        self.breakthrough_pts -= 1.0;
        self.active_project = Some(project_id);
        self.progress_days = 0.0;
        true
    }

    pub fn tick_daily(&mut self, research_speed: f32) {
        // Research facilities passively accrue breakthrough points (~1 pt / 180 days)
        self.breakthrough_pts = (self.breakthrough_pts + 0.0055 * (1.0 + research_speed)).min(5.0);
        if let Some(pid) = self.active_project {
            self.progress_days += 1.0 + research_speed * 0.5;
            if self.progress_days >= Self::PROJECT_COST_DAYS[pid as usize] {
                self.completed_mask |= 1 << pid;
                self.active_project = None;
                self.progress_days = 0.0;
            }
        }
    }

    #[inline]
    pub fn has(&self, pid: u8) -> bool {
        (self.completed_mask & (1 << pid)) != 0
    }

    #[inline]
    pub fn completed_count(&self) -> u8 {
        self.completed_mask.count_ones() as u8
    }
}

/// Complete M3 Native Major-Power Mechanics, 62-Nation Ledger, and Special Projects!
#[derive(Debug, Clone)]
pub struct MajorMechanicsState {
    pub nations: Vec<WorldNationEntry>,
    // Germany (Axis) native mechanics (Götterdämmerung `WUW_dynamic_modifiers.txt`)
    pub mefo_cg_add: f32,        // Multiplicative `consumer_goods_factor` under MEFO / Economy of Conquest (0.10..=1.00)
    pub mefo_active: bool,       // Grants +10% MIL/Dockyard build speed while active (`GER_mefo_bills_modifier`)
    pub mefo_crash_days: u16,    // 180-day +75% CG factor repayment shock upon cancelling MEFO bills!
    pub gold_seized_count: u8,   // Gold reserves seized (Anschluss/Czech/Poland/Benelux/France)
    pub gold_seize_avail: u8,    // Pending conquered treasuries available for `GER_seize_gold_reserves` decision!
    pub inner_circle_mask: u8,   // bit0=Todt/Speer, bit1=Goebbels, bit2=Himmler/Bormann (set ONLY by GER focuses #12-#14!)
    pub anchluss_done: bool,
    pub sudeten_done: bool,
    pub czech_done: bool,
    pub molotov_ribbentrop_done: bool,
    pub weserubung_done: bool,
    pub benelux_done: bool,
    pub balkans_done: bool,
    pub albania_done: bool,
    pub baltics_done: bool,
    pub vichy_formed: bool,
    // Italy Balance of Power (`-1.0` Grand Council .. `+1.0` Duce)
    pub italy_bop: f32,
    // Soviet Union (Comintern) native mechanics
    pub sov_paranoia: f32,       // 0..=100
    pub sov_purge_done: bool,
    pub sov_urals_relocated: bool,
    pub sov_order_227: bool,
    pub sov_early_barbarossa_ordered: bool, // SOV 1941.0+ preemptive strike decision!
    // UK / Allies Imperial & USA Offshore Lend-Lease
    pub us_lend_lease_active: bool,
    pub lend_lease_ic_delivered: f32,
    pub lend_lease_sent_ic: [f32; MAX_NATIONS],
    pub lend_lease_recv_ic: [f32; MAX_NATIONS],
    pub lend_lease_ops_count: [u16; MAX_NATIONS],
    // Special Projects & Major Decisions per nation (`0..MAX_NATIONS`)
    pub projects: [SpecialProjectsState; MAX_NATIONS],
    pub major_decisions_taken: [u16; MAX_NATIONS],
}

impl Default for MajorMechanicsState {
    fn default() -> Self {
        Self::new()
    }
}

impl MajorMechanicsState {
    pub fn new() -> Self {
        let nations = WORLD_NATIONS_SEED
            .iter()
            .map(|&(tag, faction, trade_exports)| WorldNationEntry {
                tag,
                faction,
                active: true,
                capitulated: false,
                trade_exports,
            })
            .collect();
        Self {
            nations,
            mefo_cg_add: 0.10, // Exact `GER_industrial_consumer_goods_factor = 0.1` in `GER - Germany.txt`!
            mefo_active: true,
            mefo_crash_days: 0,
            gold_seized_count: 0,
            gold_seize_avail: 0,
            inner_circle_mask: 0,
            anchluss_done: false,
            sudeten_done: false,
            czech_done: false,
            molotov_ribbentrop_done: false,
            weserubung_done: false,
            benelux_done: false,
            balkans_done: false,
            albania_done: false,
            baltics_done: false,
            vichy_formed: false,
            italy_bop: 0.35,
            sov_paranoia: 0.0, // Exact `SOV_paranoia = 0` in `SOV - Soviet union.txt` (activates after 90d!)
            sov_purge_done: false,
            sov_urals_relocated: false,
            sov_order_227: false,
            sov_early_barbarossa_ordered: false,
            us_lend_lease_active: false,
            lend_lease_ic_delivered: 0.0,
            lend_lease_sent_ic: [0.0; MAX_NATIONS],
            lend_lease_recv_ic: [0.0; MAX_NATIONS],
            lend_lease_ops_count: [0; MAX_NATIONS],
            projects: std::array::from_fn(|_| SpecialProjectsState::default()),
            major_decisions_taken: [0; MAX_NATIONS],
        }
    }

    /// Daily neutral trade resource bonus `[Oil, Steel, Al, Tung, Chr, Rub]` delivered to `country`
    /// gated by real naval convoy efficiency (`convoy_eff`) & Swedish Baltic/Skagerrak access!
    pub fn neutral_and_imperial_resources(
        &self,
        country: CountryId,
        convoy_eff: f32,
        baltic_dom_axis: f32,
        war_with_allies: bool,
        is_8nation: bool,
    ) -> [f32; 6] {
        let mut out = [0.0f32; 6];
        if !is_8nation {
            match country {
                COUNTRY_GER => {
                    let swe_mult = if baltic_dom_axis >= 0.40 || self.weserubung_done { 0.85 } else { 0.30 };
                    out[1] += 36.0 * swe_mult;
                    out[3] += 14.0 * swe_mult + if !war_with_allies { 12.0 } else { 4.0 };
                    out[4] += 18.0;
                    out[0] += 22.0;
                    out[2] += 14.0;
                }
                COUNTRY_POL => {
                    let ce = convoy_eff.clamp(0.15, 1.0);
                    out[0] += 32.0 * ce;
                    out[1] += 24.0 * ce;
                    out[2] += 18.0 * ce;
                    out[3] += 16.0 * ce;
                    out[4] += 14.0 * ce;
                    out[5] += 34.0 * ce;
                }
                COUNTRY_COMINTERN => {
                    out[0] += 26.0;
                    out[1] += 28.0;
                    out[3] += 10.0;
                    out[4] += 16.0;
                    if self.us_lend_lease_active {
                        out[2] += 14.0 * convoy_eff;
                        out[5] += 10.0 * convoy_eff;
                    }
                }
                _ => {}
            }
            return out;
        }
        // Authentic 8-Nation OFF-MAP & NEUTRAL trade resources only!
        // When `has_map_resources` is true (V5 `v5_meta`), domestic European resources (Ploesti oil, Hungarian bauxite,
        // Lorraine steel/aluminum, Baku oil, etc.) are parsed directly from `history/states/` — NEVER double-counted here!
        let ce = convoy_eff.clamp(0.15, 1.0);
        match country {
            NATION_GER => {
                // Neutral European trade routes (Sweden Iron/Tungsten, Turkey Chromium, Iberia Tungsten)
                let swe_mult = if baltic_dom_axis >= 0.40 || self.weserubung_done { 0.85 } else { 0.30 };
                out[1] += 34.0 * swe_mult; // Swedish Iron (SWE neutral)
                out[3] += 14.0 * swe_mult + if !war_with_allies { 10.0 } else { 4.0 }; // SWE + POR/SPA Tungsten
                out[4] += 14.0; // Turkish Chromium (TUR neutral)
            }
            NATION_ITA => {
                // Modest neutral Mediterranean trade (no fake on-map resources)
                out[4] += 6.0; // Turkish Chromium
                out[0] += 6.0 * ce;
            }
            NATION_AXM => {
                // All Ploesti Oil & Hungarian Bauxite are physically parsed on AXM map states!
                out[4] += 4.0; // Turkish trade
            }
            NATION_ENG => {
                // Off-map British Empire Colonial Lifeline (Malaya Rubber, Persia/Iraq Oil, Dominions) — gated by `convoy_eff`!
                out[0] += 28.0 * ce;
                out[1] += 16.0 * ce;
                out[2] += 14.0 * ce;
                out[3] += 14.0 * ce;
                out[4] += 12.0 * ce;
                out[5] += 34.0 * ce; // Malayan rubber!
            }
            NATION_FRA => {
                // Off-map French Colonial Empire (Indochina rubber, overseas oil) — gated by `convoy_eff`!
                out[0] += 10.0 * ce;
                out[5] += 12.0 * ce;
            }
            NATION_ALM => {
                // Off-map Dutch East Indies / Belgian Congo rubber — gated by `convoy_eff`!
                out[5] += 12.0 * ce;
            }
            NATION_USA => {
                // Entirely off-map continental superpower (abundant Oil/Steel/Al/Tungsten; imports Rubber via convoys!)
                out[0] += 140.0;
                out[1] += 160.0;
                out[2] += 80.0;
                out[3] += 45.0;
                out[4] += 25.0;
                out[5] += 26.0 * ce;
            }
            NATION_SOV => {
                // Off-map Siberia/Far-East baseline + convoy-gated Allied Lend-Lease Aluminum/Rubber (Baku/Donbass on map!)
                out[1] += 18.0;
                out[3] += 8.0;
                out[4] += 10.0;
                if self.us_lend_lease_active {
                    out[2] += 18.0 * ce;
                    out[5] += 14.0 * ce;
                }
            }
            _ => {}
        }
        out
    }

    /// Germany MEFO / Economy of Conquest multiplicative `consumer_goods_factor` & MIL build speed bonus!
    /// Exact Götterdämmerung `WUW_dynamic_modifiers.txt`: `+0.10..+1.00` CG factor, `+0.10` MIL speed;
    /// cancelling MEFO triggers exact 180-day `+0.75` CG factor crash (`GER_economic_crash_consumer_goods = 0.75`)!
    #[inline]
    pub fn ger_mefo_modifiers(&self) -> (f32, f32) {
        if self.mefo_active {
            (self.mefo_cg_add.clamp(0.0, 1.00), 0.10)
        } else if self.mefo_crash_days > 0 {
            (0.75, 0.0)
        } else {
            (0.0, 0.0)
        }
    }

    /// Inner Circle + Italy BoP + Soviet Paranoia/Urals/227 + Special Project modifiers (ZERO focus double-stacking!).
    #[inline]
    pub fn derived_bonus_mults(&self, country: CountryId, is_8nation: bool) -> (f32, f32, f32) {
        let idx = (country as usize).min(MAX_NATIONS - 1);
        let mut prod_add = 0.0f32;
        let mut combat_add = 0.0f32;
        let mut air_add = 0.0f32;
        let is_sov = if is_8nation { country == NATION_SOV } else { country == COUNTRY_COMINTERN };
        if country == NATION_GER {
            // Speer/Todt (+10% output) lives in GER Focus #12 (`grand_systems.rs`) — NOT double-counted here!
            if (self.inner_circle_mask & 2) != 0 { combat_add += 0.04; } // Goebbels morale (Focus #13)
            if !is_8nation {
                combat_add += (self.italy_bop * 0.04).clamp(-0.04, 0.04);
            }
        } else if is_8nation && country == NATION_ITA {
            combat_add += (self.italy_bop * 0.08).clamp(-0.10, 0.08);
        } else if is_sov {
            if !self.sov_purge_done {
                combat_add -= (self.sov_paranoia / 100.0) * 0.10;
            }
            if self.sov_urals_relocated {
                prod_add += 0.08;
            }
            if self.sov_order_227 {
                combat_add += 0.10;
            }
        }
        if self.projects[idx].has(1) { air_add += 0.22; }
        if self.projects[idx].has(2) { combat_add += 0.10; }
        (1.0 + prod_add, 1.0 + combat_add, 1.0 + air_add)
    }

    /// Daily major-power mechanics & special projects tick across all `num_nations`!
    pub fn tick_daily(
        &mut self,
        cur_year: f32,
        war_axis_allies: bool,
        war_axis_sov: bool,
        research_speeds: &[f32; MAX_NATIONS],
        num_nations: usize,
    ) {
        if self.mefo_active {
            // Exact Götterdämmerung: +3%/mo (`0.001/d`) peace MEFO, +5%/mo (`0.00167/d`) wartime Economy of Conquest!
            let rate = if war_axis_allies || war_axis_sov { 0.00167 } else { 0.0010 };
            self.mefo_cg_add = (self.mefo_cg_add + rate).min(1.00);
        } else if self.mefo_crash_days > 0 {
            self.mefo_crash_days = self.mefo_crash_days.saturating_sub(1);
        }
        if !self.sov_purge_done && cur_year >= 1936.30 {
            // Exact NSB `SOV - Soviet union.txt`: Paranoia activates ~90d after start, +1/week (~0.143/d) until Great Purge completed!
            self.sov_paranoia = (self.sov_paranoia + 0.14).min(95.0);
        }
        if !self.us_lend_lease_active && cur_year >= 1941.92 && (war_axis_allies || war_axis_sov) {
            self.us_lend_lease_active = true;
        }
        for n in 0..num_nations.min(MAX_NATIONS) {
            self.projects[n].tick_daily(research_speeds[n]);
        }
    }

    /// Trigger an authentic HOI4 v1.20.1 Decision (`action_id 1..=8`, ZERO focus duplication!):
    /// - Universal (`1..=4`, from `_generic_decisions.txt`):
    ///   `1 = war_propaganda` (150 PP, 180d cd, +5% WS)
    ///   `2 = improved_worker_conditions` (100 PP, 180d cd, +12% stab, +15% CG factor 180d)
    ///   `3 = women_in_the_workforce` (100 PP, war + Total Mob, +3% rec pop, -5% stab)
    ///   `4 = war_bonds` (50 PP, war, 180d cd, -15% CG factor 180d)
    /// - Nation-Specific (`5..=8`, from `GER/SOV/ITA/USA/ENG/FRA.txt`):
    ///   GER: `5=cancel_mefos`, `6=guns_before_butter`, `7=seize_gold_reserves`, `8=construct_westwall`
    ///   SOV: `5=calm_down_stalin`, `6=inspection_in_the_army`, `7=order_227`, `8=preemptive_barbarossa`
    ///   ITA: `5=bolster_duce_bop`, `6=missiolini_strengthen_industry`
    ///   USA: `5=battle_domestic_isolationism`, `6=arsenal_of_democracy_decision`
    ///   ENG: `5=imperial_conference`
    ///   FRA: `5=arms_purchases_in_usa` (returns `fra_arms_bought = true` via helper!)
    pub fn apply_real_decision(
        &mut self,
        country: CountryId,
        action_id: u8,
        grand: &mut crate::grand_systems::GrandSystemsState,
        econ: &mut crate::economy::EconomyState,
        cur_year: f32,
        war_active: bool,
        is_8nation: bool,
    ) -> (bool, bool) {
        let idx = (country as usize).min(MAX_NATIONS - 1);
        let is_sov = if is_8nation { country == NATION_SOV } else { country == COUNTRY_COMINTERN };
        let mut fra_arms_bought = false;
        let ok = match action_id {
            // 1. War Propaganda (`_generic_decisions.txt`: 150 PP, 180d cd, +5% WS)
            1 if grand.decision_cd_days[0] == 0
                && grand.pp >= 150.0
                && grand.war_support < 0.90
                && (war_active || grand.war_support < 0.50) =>
            {
                grand.pp -= 150.0;
                grand.war_support = (grand.war_support + 0.05).min(1.0);
                grand.decision_cd_days[0] = 180;
                true
            }
            // 2. Improved Worker Conditions (`_generic_decisions.txt`: 100 PP, 180d cd, +12% stab, +15% CG factor 180d)
            2 if grand.decision_cd_days[1] == 0
                && grand.worker_cond_days == 0
                && grand.pp >= 100.0
                && grand.stability < 0.85 =>
            {
                grand.pp -= 100.0;
                grand.stability = (grand.stability + 0.12).min(1.0);
                grand.worker_cond_days = 180;
                grand.decision_cd_days[1] = 180;
                true
            }
            // 3. Women in the Workforce (`_generic_decisions.txt`: 100 PP, war + Total Mob -> +3% rec pop, -5% stab)
            3 if !grand.women_in_workforce && war_active && grand.econ_law == 4 && grand.pp >= 100.0 => {
                grand.pp -= 100.0;
                grand.women_in_workforce = true;
                grand.stability = (grand.stability - 0.05).max(0.10);
                true
            }
            // 4. War Bonds (`_generic_decisions.txt`: 50 PP, war, 180d cd -> -15% CG factor 180d)
            4 if grand.decision_cd_days[3] == 0 && grand.war_bonds_days == 0 && war_active && grand.pp >= 50.0 => {
                grand.pp -= 50.0;
                grand.war_bonds_days = 180;
                grand.decision_cd_days[3] = 180;
                true
            }
            // 5..=8 Nation-Specific Real HOI4 Decisions
            5..=8 if country == NATION_GER => match action_id {
                5 if self.mefo_active && self.mefo_cg_add >= 0.45 => {
                    self.mefo_active = false;
                    self.mefo_cg_add = 0.0;
                    self.mefo_crash_days = 180;
                    true
                }
                6 if !grand.guns_before_butter && grand.has_focus(5) && grand.pp >= 50.0 => {
                    grand.pp -= 50.0;
                    grand.guns_before_butter = true;
                    grand.spirit_cg_delta -= 0.10;
                    grand.spirit_mil_speed += 0.05;
                    grand.stability = (grand.stability - 0.05).max(0.10);
                    true
                }
                7 if self.mefo_active && self.gold_seize_avail > 0 && grand.pp >= 25.0 => {
                    grand.pp -= 25.0;
                    self.gold_seize_avail -= 1;
                    self.gold_seized_count = self.gold_seized_count.saturating_add(1);
                    self.mefo_cg_add = (self.mefo_cg_add - 0.15).max(0.0);
                    true
                }
                8 if !grand.westwall_built && grand.pp >= 50.0 => {
                    grand.pp -= 50.0;
                    grand.westwall_built = true;
                    econ.built_forts += 3.0;
                    true
                }
                _ => false,
            },
            5..=8 if is_sov => match action_id {
                // SOV_calm_down_stalin (`SOV.txt`: 25 PP, 180d cd, -10 paranoia)
                5 if !self.sov_purge_done && self.sov_paranoia >= 20.0 && grand.decision_cd_days[4] == 0 && grand.pp >= 25.0 => {
                    grand.pp -= 25.0;
                    self.sov_paranoia = (self.sov_paranoia - 10.0).max(0.0);
                    grand.decision_cd_days[4] = 180;
                    true
                }
                // SOV_inspection_in_the_army (`SOV.txt`: 50 PP, 180d cd, -20 paranoia, -10 AXP)
                6 if !self.sov_purge_done && self.sov_paranoia >= 35.0 && grand.decision_cd_days[5] == 0 && grand.pp >= 50.0 => {
                    grand.pp -= 50.0;
                    grand.army_xp = (grand.army_xp - 10.0).max(0.0);
                    self.sov_paranoia = (self.sov_paranoia - 20.0).max(0.0);
                    grand.decision_cd_days[5] = 180;
                    true
                }
                // SOV_order_227 (`SOV.txt`: 50 PP, war -> +10% defense/combat, -5% stab)
                7 if !self.sov_order_227 && war_active && grand.pp >= 50.0 => {
                    grand.pp -= 50.0;
                    self.sov_order_227 = true;
                    grand.stability = (grand.stability - 0.05).max(0.10);
                    true
                }
                // Preemptive Eastern Front Offensive (post-1941.0, 50 PP)
                8 if !self.sov_early_barbarossa_ordered && cur_year >= 1941.0 && grand.pp >= 50.0 => {
                    grand.pp -= 50.0;
                    self.sov_early_barbarossa_ordered = true;
                    true
                }
                _ => false,
            },
            5..=6 if is_8nation && country == NATION_ITA => match action_id {
                5 if grand.decision_cd_days[4] == 0 && self.italy_bop < 0.85 && grand.pp >= 30.0 => {
                    grand.pp -= 30.0;
                    self.italy_bop = (self.italy_bop + 0.15).min(1.0);
                    grand.decision_cd_days[4] = 180;
                    true
                }
                6 if !grand.ita_missiolini_done && grand.pp >= 50.0 => {
                    grand.pp -= 50.0;
                    grand.ita_missiolini_done = true;
                    econ.built_mil += 2.0;
                    grand.spirit_factory_output += 0.05;
                    true
                }
                _ => false,
            },
            5..=6 if is_8nation && country == NATION_USA => match action_id {
                5 if grand.decision_cd_days[4] == 0 && !war_active && grand.war_support < 0.50 && grand.pp >= 50.0 => {
                    grand.pp -= 50.0;
                    grand.war_support = (grand.war_support + 0.05).min(1.0);
                    grand.decision_cd_days[4] = 180;
                    true
                }
                6 if !grand.usa_arsenal_dec_done && grand.has_focus(7) && grand.pp >= 50.0 => {
                    grand.pp -= 50.0;
                    grand.usa_arsenal_dec_done = true;
                    grand.spirit_mil_speed += 0.05;
                    self.us_lend_lease_active = true;
                    true
                }
                _ => false,
            },
            5 if is_8nation && country == NATION_ENG && !grand.eng_imperial_conf_done && cur_year >= 1938.0 && grand.pp >= 75.0 => {
                grand.pp -= 75.0;
                grand.eng_imperial_conf_done = true;
                grand.spirit_factory_output += 0.05;
                grand.spirit_res_extract += 0.05;
                grand.spirit_recruit_pop += 0.01;
                true
            }
            5 if is_8nation && country == NATION_FRA && !grand.fra_us_arms_done && cur_year >= 1938.5 && grand.pp >= 50.0 => {
                grand.pp -= 50.0;
                grand.fra_us_arms_done = true;
                fra_arms_bought = true;
                true
            }
            _ => false,
        };
        if ok {
            self.major_decisions_taken[idx] = self.major_decisions_taken[idx].saturating_add(1);
        }
        (ok, fra_arms_bought)
    }

    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        let flags: u64 = (self.mefo_active as u64)
            | ((self.gold_seized_count as u64) << 4)
            | ((self.gold_seize_avail as u64) << 8)
            | ((self.inner_circle_mask as u64) << 12)
            | ((self.anchluss_done as u64) << 20)
            | ((self.sudeten_done as u64) << 21)
            | ((self.czech_done as u64) << 22)
            | ((self.molotov_ribbentrop_done as u64) << 23)
            | ((self.weserubung_done as u64) << 24)
            | ((self.vichy_formed as u64) << 25)
            | ((self.sov_purge_done as u64) << 26)
            | ((self.sov_urals_relocated as u64) << 27)
            | ((self.sov_order_227 as u64) << 28)
            | ((self.us_lend_lease_active as u64) << 29)
            | ((self.sov_early_barbarossa_ordered as u64) << 30)
            | ((self.benelux_done as u64) << 31)
            | ((self.balkans_done as u64) << 32)
            | ((self.albania_done as u64) << 33)
            | ((self.baltics_done as u64) << 34)
            | ((self.mefo_crash_days as u64) << 36);
        h ^= flags;
        h = h.wrapping_mul(PRIME);
        h ^= ((self.mefo_cg_add * 1000.0) as u64)
            | ((((self.italy_bop + 1.0) * 500.0) as u64) << 16)
            | (((self.sov_paranoia * 10.0) as u64) << 32)
            | (((self.lend_lease_ic_delivered * 0.1) as u64) << 44);
        h = h.wrapping_mul(PRIME);
        for p in &self.projects {
            h ^= (p.completed_mask as u64)
                | ((p.active_project.unwrap_or(255) as u64) << 8)
                | (((p.progress_days * 10.0) as u64) << 16);
            h = h.wrapping_mul(PRIME);
        }
        h
    }
}
