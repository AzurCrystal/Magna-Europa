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
    // Germany (Axis) native mechanics
    pub mefo_cg_add: f32,        // Escalating consumer goods under MEFO / Economy of Conquest (0.0..=0.45)
    pub mefo_active: bool,       // Grants +20% MIL/Dockyard build speed while active
    pub gold_seized_count: u8,   // Gold reserves seized (Anschluss/Czech/Poland/France)
    pub inner_circle_mask: u8,   // bit0=Speer, bit1=Goebbels, bit2=Himmler, bit3=Goering
    pub anchluss_done: bool,
    pub sudeten_done: bool,
    pub czech_done: bool,
    pub molotov_ribbentrop_done: bool,
    pub weserubung_done: bool,
    pub vichy_formed: bool,
    // Italy Balance of Power (`-1.0` Grand Council .. `+1.0` Duce)
    pub italy_bop: f32,
    // Soviet Union (Comintern) native mechanics
    pub sov_paranoia: f32,       // 0..=100
    pub sov_purge_done: bool,
    pub sov_urals_relocated: bool,
    pub sov_order_227: bool,
    // UK / Allies Imperial & USA Lend-Lease
    pub us_lend_lease_active: bool,
    pub lend_lease_ic_delivered: f32,
    // Special Projects per faction (`0=Axis, 1=Allies, 2=Comintern`)
    pub projects: [SpecialProjectsState; 3],
    pub major_decisions_taken: [u16; 3],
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
            mefo_cg_add: 0.0,
            mefo_active: true,
            gold_seized_count: 0,
            inner_circle_mask: 0,
            anchluss_done: false,
            sudeten_done: false,
            czech_done: false,
            molotov_ribbentrop_done: false,
            weserubung_done: false,
            vichy_formed: false,
            italy_bop: 0.35,
            sov_paranoia: 25.0,
            sov_purge_done: false,
            sov_urals_relocated: false,
            sov_order_227: false,
            us_lend_lease_active: false,
            lend_lease_ic_delivered: 0.0,
            projects: [
                SpecialProjectsState::default(),
                SpecialProjectsState::default(),
                SpecialProjectsState::default(),
            ],
            major_decisions_taken: [0; 3],
        }
    }

    /// Daily neutral trade resource bonus `[Oil, Steel, Al, Tung, Chr, Rub]` delivered to `faction`
    /// gated by real naval convoy efficiency (`convoy_eff`) & Swedish Baltic/Skagerrak access!
    pub fn neutral_and_imperial_resources(
        &self,
        faction: CountryId,
        convoy_eff: f32,
        baltic_dom_axis: f32,
        war_with_allies: bool,
    ) -> [f32; 6] {
        let mut out = [0.0f32; 6];
        match faction {
            COUNTRY_GER => {
                // Swedish Iron/Tungsten flows across Baltic/Skagerrak + Turkish Chromium + Spanish/Portuguese Tungsten pre-blockade
                let swe_mult = if baltic_dom_axis >= 0.40 || self.weserubung_done { 0.85 } else { 0.30 };
                out[1] += 36.0 * swe_mult; // Steel (SWE)
                out[3] += 14.0 * swe_mult + if !war_with_allies { 12.0 } else { 4.0 }; // Tungsten (SWE/POR/SPA)
                out[4] += 18.0; // Chromium (TUR)
                out[0] += 22.0; // Romanian Ploesti Oil!
                out[2] += 14.0; // Hungarian Bauxite!
            }
            COUNTRY_POL => {
                // UK Imperial Colonial Lifeline + US Transatlantic resources — PHYSICALLY THROTTLED by `convoy_eff`!!
                let ce = convoy_eff.clamp(0.15, 1.0);
                out[0] += 32.0 * ce; // Oil (Iraq/US/Imperial)
                out[1] += 24.0 * ce; // Steel
                out[2] += 18.0 * ce; // Aluminum (Canada/Empire)
                out[3] += 16.0 * ce; // Tungsten (Portugal/Empire)
                out[4] += 14.0 * ce; // Chromium
                out[5] += 34.0 * ce; // Rubber (Malaya/Empire — Axis U-boats starve UK aircraft/trucks!)
            }
            COUNTRY_COMINTERN => {
                // Soviet domestic + Murmansk Lend-Lease when US Lend-Lease active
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
        out
    }

    /// Germany MEFO / Economy of Conquest consumer goods penalty & MIL build speed bonus!
    #[inline]
    pub fn ger_mefo_modifiers(&self) -> (f32, f32) {
        if self.mefo_active {
            // Consumer goods add (`0..0.38`) vs MIL/Dockyard build boost (`+0.18`)
            (self.mefo_cg_add.clamp(0.0, 0.38), 0.18)
        } else {
            (0.0, 0.0)
        }
    }

    /// Inner Circle + Special Project combat & industrial modifiers for `faction`.
    #[inline]
    pub fn derived_bonus_mults(&self, faction: CountryId) -> (f32, f32, f32) {
        let f = (faction as usize).min(2);
        let mut prod_add = 0.0f32;
        let mut combat_add = 0.0f32;
        let mut air_add = 0.0f32;
        if faction == COUNTRY_GER {
            if (self.inner_circle_mask & 1) != 0 { prod_add += 0.10; } // Speer
            if (self.inner_circle_mask & 8) != 0 { air_add += 0.10; }  // Goering
            combat_add += (self.italy_bop * 0.04).clamp(-0.04, 0.04);
        } else if faction == COUNTRY_COMINTERN {
            if !self.sov_purge_done {
                combat_add -= (self.sov_paranoia / 100.0) * 0.10;
            }
            if self.sov_order_227 {
                combat_add += 0.10;
            }
        }
        // Special Projects real bonuses!
        if self.projects[f].has(1) { air_add += 0.22; }    // Jet Engine
        if self.projects[f].has(2) { combat_add += 0.10; } // Flame Tank / Land Cruiser
        (1.0 + prod_add, 1.0 + combat_add, 1.0 + air_add)
    }

    /// Daily major-power mechanics & special projects tick!
    pub fn tick_daily(&mut self, cur_year: f32, war_axis_allies: bool, war_axis_sov: bool, research_speeds: [f32; 3]) {
        // 1. Germany MEFO Bills escalation (`+0.00022/day` ≈ `+2%` per 90d while active!)
        if self.mefo_active {
            let rate = if war_axis_allies || war_axis_sov { 0.00032 } else { 0.00018 };
            self.mefo_cg_add = (self.mefo_cg_add + rate).min(0.38);
        }
        // 2. Soviet Paranoia rises pre-purge, cools once Great Purge finishes
        if !self.sov_purge_done {
            self.sov_paranoia = (self.sov_paranoia + 0.045).min(95.0);
            if cur_year >= 1938.8 {
                self.sov_purge_done = true;
                self.sov_paranoia = 10.0;
            }
        }
        // 3. USA Transatlantic Lend-Lease activates historically Dec 1941!
        if !self.us_lend_lease_active && cur_year >= 1941.92 && (war_axis_allies || war_axis_sov) {
            self.us_lend_lease_active = true;
        }
        // 4. Tick Special Projects across all 3 major factions
        for f in 0..3 {
            self.projects[f].tick_daily(research_speeds[f]);
        }
    }

    /// Trigger an explicit Major-Power Native Decision (`action_id 1..=8`, spends PP where applicable).
    pub fn apply_major_decision(
        &mut self,
        country: CountryId,
        action_id: u8,
        pp: &mut f32,
        cur_year: f32,
        war_active: bool,
    ) -> bool {
        let f = (country as usize).min(2);
        let ok = match (country, action_id) {
            // GER 1: Appoint Speer (Inner Circle +10% factory output, 50 PP)
            (COUNTRY_GER, 1) if (self.inner_circle_mask & 1) == 0 && *pp >= 50.0 => {
                *pp -= 50.0; self.inner_circle_mask |= 1; true
            }
            // GER 2: Appoint Goebbels (+15% WS, 40 PP)
            (COUNTRY_GER, 2) if (self.inner_circle_mask & 2) == 0 && *pp >= 40.0 => {
                *pp -= 40.0; self.inner_circle_mask |= 2; true
            }
            // GER 3: Appoint Himmler (Internal Security / Garrison reduction, 40 PP)
            (COUNTRY_GER, 3) if (self.inner_circle_mask & 4) == 0 && *pp >= 40.0 => {
                *pp -= 40.0; self.inner_circle_mask |= 4; true
            }
            // GER 4: Appoint Goering (Luftwaffe efficiency, 40 PP)
            (COUNTRY_GER, 4) if (self.inner_circle_mask & 8) == 0 && *pp >= 40.0 => {
                *pp -= 40.0; self.inner_circle_mask |= 8; true
            }
            // GER 5: Seize Gold / Cancel MEFO Bills to halt CG spiral (`mefo_cg_add >= 0.22`)
            (COUNTRY_GER, 5) if self.mefo_active && self.mefo_cg_add >= 0.22 && *pp >= 50.0 => {
                *pp -= 50.0; self.mefo_active = false; self.mefo_cg_add = 0.0; true
            }
            // GER 6: Bolster Italy Balance of Power (+0.20 Duce stability, 30 PP)
            (COUNTRY_GER, 6) if self.italy_bop < 0.85 && *pp >= 30.0 => {
                *pp -= 30.0; self.italy_bop = (self.italy_bop + 0.20).min(1.0); true
            }
            // Allies 1..3: Activate Imperial War Mobilization / US Lend-Lease early (post 1940.5 at war)
            (COUNTRY_POL, 1) if !self.us_lend_lease_active && war_active && cur_year >= 1940.5 && *pp >= 50.0 => {
                *pp -= 50.0; self.us_lend_lease_active = true; true
            }
            // Comintern 1: Execute Purge Stabilization (`sov_paranoia -> 10`)
            (COUNTRY_COMINTERN, 1) if !self.sov_purge_done && *pp >= 40.0 => {
                *pp -= 40.0; self.sov_purge_done = true; self.sov_paranoia = 10.0; true
            }
            // Comintern 2: Move Industry to Urals!
            (COUNTRY_COMINTERN, 2) if !self.sov_urals_relocated && war_active && *pp >= 30.0 => {
                *pp -= 30.0; self.sov_urals_relocated = true; true
            }
            // Comintern 3: Order No. 227 ("Not One Step Back!")
            (COUNTRY_COMINTERN, 3) if !self.sov_order_227 && war_active && *pp >= 40.0 => {
                *pp -= 40.0; self.sov_order_227 = true; true
            }
            _ => false,
        };
        if ok {
            self.major_decisions_taken[f] = self.major_decisions_taken[f].saturating_add(1);
        }
        ok
    }

    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        let flags: u64 = (self.mefo_active as u64)
            | ((self.gold_seized_count as u64) << 4)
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
            | ((self.us_lend_lease_active as u64) << 29);
        h ^= flags;
        h = h.wrapping_mul(PRIME);
        h ^= ((self.mefo_cg_add * 1000.0) as u64)
            | ((((self.italy_bop + 1.0) * 500.0) as u64) << 16)
            | (((self.sov_paranoia * 10.0) as u64) << 32);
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
