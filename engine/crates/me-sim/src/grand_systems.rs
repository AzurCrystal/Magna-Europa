//! Native Modifier Synthesizer & Temporary Technology/Doctrine Bridge (`TechResearchState`).
//!
//! ALL National Focuses, Decisions/Missions, Events, Ideas, Economy/Trade/Conscription Laws,
//! Cabinet Advisors, Dynamic Modifiers, Balance of Power, Autonomy, and Spy Agencies are now
//! 100% natively executed by `me_script::ScriptWorld` from real HOI4 v1.20.1 + `mods/Magna-Europa/` `.txt` scripts!
//!
//! This module retains ONLY:
//! - `TechResearchState` (40 real HOI4 techs + Land/Air doctrine bridge; replaced by native `common/technologies` & `common/doctrines` in M4.5)
//! - `DerivedCombatMods` & `DerivedAirMods` synthesized directly from `me_script::CountryRuntime::modifiers` + `TechResearchState`!

use crate::economy::EconomyState;
use me_script::world::CountryRuntime;

pub const NUM_TECHS: usize = 40;
pub const NUM_BUILD_TYPES: usize = 6;
pub const NUM_PROD_LINES: usize = 8;
pub const NUM_RECRUIT_TYPES: usize = 3;
/// `[6 build + 8 prod + 3 recruit]`
pub const MACRO_CONT_DIM: usize = NUM_BUILD_TYPES + NUM_PROD_LINES + NUM_RECRUIT_TYPES;

#[derive(Debug, Clone, Copy)]
pub struct TechDef {
    pub id: u8,
    pub name: &'static str,
    pub year: u16,
    pub cost_days: f32,
    pub prereq: i8,
    /// 0 = normal, 1 = Concentrated Industry branch, 2 = Dispersed Industry branch.
    pub excl_group: u8,
    /// 0 = Industry, 1 = Electronics/Intel, 2 = Inf/Art/AT/AA, 3 = Armor, 4 = Air.
    pub category: u8,
    /// Production line index `0..7` affected by tech-upgrade retention drop, or `-1`.
    pub prod_line: i8,
}

/// 40 Real Interconnected 1936-1943 HOI4 Technologies (temporary bridge until M4.5 native `common/technologies/`).
pub const TECH_TREE: [TechDef; NUM_TECHS] = [
    TechDef { id: 0, name: "basic_machine_tools", year: 1936, cost_days: 130.0, prereq: -1, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 1, name: "improved_machine_tools", year: 1937, cost_days: 150.0, prereq: 0, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 2, name: "advanced_machine_tools", year: 1939, cost_days: 170.0, prereq: 1, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 3, name: "assembly_line_production", year: 1941, cost_days: 190.0, prereq: 2, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 4, name: "concentrated_industry_1", year: 1936, cost_days: 150.0, prereq: 0, excl_group: 1, category: 0, prod_line: -1 },
    TechDef { id: 5, name: "concentrated_industry_2", year: 1937, cost_days: 160.0, prereq: 4, excl_group: 1, category: 0, prod_line: -1 },
    TechDef { id: 6, name: "concentrated_industry_3", year: 1939, cost_days: 180.0, prereq: 5, excl_group: 1, category: 0, prod_line: -1 },
    TechDef { id: 7, name: "dispersed_industry_1", year: 1936, cost_days: 150.0, prereq: 0, excl_group: 2, category: 0, prod_line: -1 },
    TechDef { id: 8, name: "dispersed_industry_2", year: 1937, cost_days: 160.0, prereq: 7, excl_group: 2, category: 0, prod_line: -1 },
    TechDef { id: 9, name: "dispersed_industry_3", year: 1939, cost_days: 180.0, prereq: 8, excl_group: 2, category: 0, prod_line: -1 },
    TechDef { id: 10, name: "construction_1", year: 1936, cost_days: 130.0, prereq: -1, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 11, name: "construction_2", year: 1937, cost_days: 150.0, prereq: 10, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 12, name: "construction_3", year: 1939, cost_days: 170.0, prereq: 11, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 13, name: "excavation_1", year: 1936, cost_days: 130.0, prereq: 10, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 14, name: "excavation_2", year: 1939, cost_days: 160.0, prereq: 13, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 15, name: "synth_oil_rubber_1", year: 1937, cost_days: 150.0, prereq: -1, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 16, name: "synth_oil_rubber_2", year: 1940, cost_days: 180.0, prereq: 15, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 17, name: "electronic_mech_eng", year: 1936, cost_days: 100.0, prereq: -1, excl_group: 0, category: 1, prod_line: -1 },
    TechDef { id: 18, name: "mechanical_computing", year: 1936, cost_days: 140.0, prereq: 17, excl_group: 0, category: 1, prod_line: -1 },
    TechDef { id: 19, name: "computing_machine", year: 1938, cost_days: 160.0, prereq: 18, excl_group: 0, category: 1, prod_line: -1 },
    TechDef { id: 20, name: "improved_computing", year: 1940, cost_days: 180.0, prereq: 19, excl_group: 0, category: 1, prod_line: -1 },
    TechDef { id: 21, name: "radio", year: 1936, cost_days: 100.0, prereq: 17, excl_group: 0, category: 1, prod_line: -1 },
    TechDef { id: 22, name: "radar_decryption_1", year: 1937, cost_days: 140.0, prereq: 21, excl_group: 0, category: 1, prod_line: -1 },
    TechDef { id: 23, name: "radar_decryption_2", year: 1940, cost_days: 170.0, prereq: 22, excl_group: 0, category: 1, prod_line: -1 },
    TechDef { id: 24, name: "infantry_weapons_1", year: 1936, cost_days: 130.0, prereq: -1, excl_group: 0, category: 2, prod_line: 0 },
    TechDef { id: 25, name: "infantry_weapons_2", year: 1939, cost_days: 160.0, prereq: 24, excl_group: 0, category: 2, prod_line: 0 },
    TechDef { id: 26, name: "infantry_weapons_3", year: 1942, cost_days: 190.0, prereq: 25, excl_group: 0, category: 2, prod_line: 0 },
    TechDef { id: 27, name: "mechanized_support", year: 1940, cost_days: 160.0, prereq: 25, excl_group: 0, category: 2, prod_line: 4 },
    TechDef { id: 28, name: "artillery_1", year: 1936, cost_days: 120.0, prereq: -1, excl_group: 0, category: 2, prod_line: 1 },
    TechDef { id: 29, name: "artillery_2", year: 1939, cost_days: 160.0, prereq: 28, excl_group: 0, category: 2, prod_line: 1 },
    TechDef { id: 30, name: "artillery_3", year: 1942, cost_days: 185.0, prereq: 29, excl_group: 0, category: 2, prod_line: 1 },
    TechDef { id: 31, name: "antitank_1", year: 1936, cost_days: 130.0, prereq: -1, excl_group: 0, category: 2, prod_line: 2 },
    TechDef { id: 32, name: "antitank_2", year: 1940, cost_days: 165.0, prereq: 31, excl_group: 0, category: 2, prod_line: 2 },
    TechDef { id: 33, name: "antiair_1", year: 1936, cost_days: 125.0, prereq: -1, excl_group: 0, category: 2, prod_line: 3 },
    TechDef { id: 34, name: "antiair_2", year: 1940, cost_days: 160.0, prereq: 33, excl_group: 0, category: 2, prod_line: 3 },
    TechDef { id: 35, name: "medium_tank_1939", year: 1939, cost_days: 175.0, prereq: -1, excl_group: 0, category: 3, prod_line: 5 },
    TechDef { id: 36, name: "medium_tank_1941", year: 1941, cost_days: 195.0, prereq: 35, excl_group: 0, category: 3, prod_line: 5 },
    TechDef { id: 37, name: "heavy_med_tank_1942", year: 1942, cost_days: 215.0, prereq: 36, excl_group: 0, category: 3, prod_line: 5 },
    TechDef { id: 38, name: "fighter_1940", year: 1940, cost_days: 180.0, prereq: -1, excl_group: 0, category: 4, prod_line: 6 },
    TechDef { id: 39, name: "cas_1940", year: 1940, cost_days: 175.0, prereq: -1, excl_group: 0, category: 4, prod_line: 7 },
];

/// Derived real-time land combat multipliers fed directly into `combat.rs`.
#[derive(Debug, Clone, Copy)]
pub struct DerivedCombatMods {
    pub soft_attack_mult: f32,
    pub hard_attack_mult: f32,
    pub defense_mult: f32,
    pub breakthrough_mult: f32,
    pub armor_mult: f32,
    pub piercing_mult: f32,
    pub max_org_mult: f32,
    pub org_recovery_mult: f32,
    pub reinforce_rate_add: f32,
    pub decryption_combat_bonus: f32,
    pub fort_extra_lvl: f32,
    pub aa_cas_mitigation: f32,
    pub aa_air_pen_mitigation: f32,
    pub core_attack_bonus: f32,
    pub core_defense_bonus: f32,
    pub supply_consumption_mult: f32,
    pub speed_mult: f32,
}

impl Default for DerivedCombatMods {
    fn default() -> Self {
        Self {
            soft_attack_mult: 1.0,
            hard_attack_mult: 1.0,
            defense_mult: 1.0,
            breakthrough_mult: 1.0,
            armor_mult: 1.0,
            piercing_mult: 1.0,
            max_org_mult: 1.0,
            org_recovery_mult: 1.0,
            reinforce_rate_add: 0.0,
            decryption_combat_bonus: 0.0,
            fort_extra_lvl: 0.0,
            aa_cas_mitigation: 0.0,
            aa_air_pen_mitigation: 0.0,
            core_attack_bonus: 0.0,
            core_defense_bonus: 0.0,
            supply_consumption_mult: 1.0,
            speed_mult: 1.0,
        }
    }
}

/// Derived real-time air combat multipliers fed directly into `air.rs`.
#[derive(Debug, Clone, Copy)]
pub struct DerivedAirMods {
    pub fighter_attack_mult: f32,
    pub fighter_defense_mult: f32,
    pub fighter_agility_mult: f32,
    pub cas_attack_mult: f32,
    pub radar_detection_bonus: f32,
    pub state_aa_shootdown: f32,
}

impl Default for DerivedAirMods {
    fn default() -> Self {
        Self {
            fighter_attack_mult: 1.0,
            fighter_defense_mult: 1.0,
            fighter_agility_mult: 1.0,
            cas_attack_mult: 1.0,
            radar_detection_bonus: 0.0,
            state_aa_shootdown: 0.0,
        }
    }
}

/// Compact per-country Technology & Doctrine research bridge (replaced by native M4.5 `common/technologies` & `common/doctrines`).
#[derive(Debug, Clone)]
pub struct TechResearchState {
    pub tech_done_mask: u64,
    pub active_research: [Option<(u8, f32)>; 6], // (tech_id, progress 0..1)
    pub land_doctrine: u8,
    pub air_doctrine: u8,
    // Baseline normalization anchors so Day-0 combat matches exact vanilla defines 1:1
    pub base_soft_ref: f32,
    pub base_hard_ref: f32,
    pub base_def_ref: f32,
    pub base_arm_ref: f32,
    pub base_pierce_ref: f32,
    pub base_f_ref: f32,
    pub base_cas_ref: f32,
}

impl Default for TechResearchState {
    fn default() -> Self {
        let mut s = Self {
            tech_done_mask: (1u64 << 24) | (1u64 << 28), // Inf I + Art I
            active_research: [None; 6],
            land_doctrine: 0,
            air_doctrine: 0,
            base_soft_ref: 1.0,
            base_hard_ref: 1.0,
            base_def_ref: 1.0,
            base_arm_ref: 1.0,
            base_pierce_ref: 1.0,
            base_f_ref: 1.0,
            base_cas_ref: 1.0,
        };
        s.anchor_baseline();
        s
    }
}

impl TechResearchState {
    pub fn from_script_country(c: &CountryRuntime, db: &me_script::CompiledScriptDb) -> Self {
        let mut s = Self::default();
        let has = |name: &str| db.sym_id(name).map_or(false, |sym| c.techs.contains(&sym));
        if has("basic_machine_tools") { s.tech_done_mask |= 1 << 0; }
        if has("improved_machine_tools") { s.tech_done_mask |= 1 << 1; }
        if has("construction1") { s.tech_done_mask |= 1 << 10; }
        if has("electronic_mechanical_engineering") { s.tech_done_mask |= 1 << 17; }
        if has("radio") { s.tech_done_mask |= 1 << 21; }
        if has("infantry_weapons1") || has("infantry_weapons") { s.tech_done_mask |= 1 << 24; }
        if has("gw_artillery") { s.tech_done_mask |= 1 << 28; }
        if has("interwar_antitank") { s.tech_done_mask |= 1 << 31; }
        if has("interwar_antiair") { s.tech_done_mask |= 1 << 33; }
        if has("synth_oil_experiments") { s.tech_done_mask |= 1 << 15; }
        s.anchor_baseline();
        s
    }

    pub fn anchor_baseline(&mut self) {
        let (sr, hr, dr, ar, pr) = self.raw_combat_scalars();
        let (fr, cr) = self.raw_air_scalars();
        self.base_soft_ref = sr.max(0.5);
        self.base_hard_ref = hr.max(0.5);
        self.base_def_ref = dr.max(0.5);
        self.base_arm_ref = ar.max(0.5);
        self.base_pierce_ref = pr.max(0.5);
        self.base_f_ref = fr.max(0.5);
        self.base_cas_ref = cr.max(0.5);
    }

    #[inline]
    pub fn has_tech(&self, tid: usize) -> bool {
        tid < 64 && (self.tech_done_mask & (1u64 << tid)) != 0
    }

    pub fn current_year_float(start_date: &str, hour: u32) -> f32 {
        let mut parts = start_date.split('-');
        let y: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1936.0);
        let m: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1.0);
        let d: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1.0);
        y + (m - 1.0) / 12.0 + (d - 1.0) / 365.0 + (hour as f32) / (365.0 * 24.0)
    }

    pub fn prod_eff_cap(&self, c: &CountryRuntime) -> f32 {
        let mt = (0..4).filter(|&i| self.has_tech(i)).count() as f32;
        (0.50 + mt * 0.10 + c.modifiers.prod_eff_cap).clamp(0.35, 1.25)
    }

    pub fn prod_eff_base(&self, c: &CountryRuntime) -> f32 {
        let disp = (7..10).filter(|&i| self.has_tech(i)).count() as f32;
        (0.10 + disp * 0.05 + c.modifiers.prod_eff_base).clamp(0.10, 0.55)
    }

    pub fn prod_eff_retention(&self, c: &CountryRuntime) -> f32 {
        let disp = (7..10).filter(|&i| self.has_tech(i)).count() as f32;
        (0.10 + disp * 0.12 + c.modifiers.line_change_eff).clamp(0.10, 0.85)
    }

    pub fn factory_output_mult(&self, c: &CountryRuntime) -> f32 {
        let conc = (4..7).filter(|&i| self.has_tech(i)).count() as f32 * 0.15;
        let disp = (7..10).filter(|&i| self.has_tech(i)).count() as f32 * 0.10;
        let stab = (c.effective_stability() - 0.50) * 0.30;
        (1.0 + conc + disp + stab + c.modifiers.industrial_capacity_factory).clamp(0.35, 2.50)
    }

    /// Construction Speed Multiplier for building type `k` (`0=CIV, 1=MIL, 2=Synth, 3=Infra, 4=Radar/AA, 5=Forts`).
    pub fn build_speed_mult(&self, c: &CountryRuntime, k: usize) -> f32 {
        let ctech = (10..13).filter(|&i| self.has_tech(i)).count() as f32 * 0.10;
        let m = &c.modifiers;
        let spec = match k {
            0 => m.prod_speed_industrial_complex,
            1 => m.prod_speed_arms_factory,
            2 => m.prod_speed_synth,
            3 => m.prod_speed_infrastructure,
            4 => 0.5 * (m.prod_speed_radar + m.prod_speed_aa),
            _ => m.prod_speed_bunker,
        };
        (1.0 + ctech + m.prod_speed_buildings + spec).clamp(0.20, 2.50)
    }

    pub fn research_speed_bonus(&self, c: &CountryRuntime) -> f32 {
        let mut b = c.modifiers.research_speed_factor;
        if self.has_tech(17) { b += 0.02; }
        if self.has_tech(18) { b += 0.04; }
        if self.has_tech(19) { b += 0.06; }
        if self.has_tech(20) { b += 0.08; }
        b += (c.effective_stability() - 0.50).max(0.0) * 0.10;
        b.clamp(-0.30, 1.00)
    }

    pub fn resource_extract_mult(&self, c: &CountryRuntime) -> f32 {
        let exc = (13..15).filter(|&i| self.has_tech(i)).count() as f32 * 0.12;
        (1.0 + exc + c.modifiers.local_resources_factor).clamp(0.50, 2.50)
    }

    pub fn synth_oil_rubber_per_unit(&self) -> (f32, f32) {
        let t = (15..17).filter(|&i| self.has_tech(i)).count() as f32;
        (2.0 + t * 2.0, 2.0 + t * 2.0)
    }

    pub fn building_slot_mult(&self, c: &CountryRuntime) -> f32 {
        let lvls = (4..10).filter(|&i| self.has_tech(i)).count() as f32;
        (1.0 + lvls * 0.20 + c.modifiers.global_building_slots_factor).clamp(0.50, 2.50)
    }

    pub fn intel_accuracy_bonus(&self, c: &CountryRuntime) -> f32 {
        let agency = c.agency_level() as f32 * 0.09;
        let mut b = agency + c.modifiers.decryption_factor * 0.25;
        if self.has_tech(22) { b += 0.10; }
        if self.has_tech(23) { b += 0.14; }
        b.clamp(0.0, 0.70)
    }

    fn raw_combat_scalars(&self) -> (f32, f32, f32, f32, f32) {
        let inf_t = (24..27).filter(|&i| self.has_tech(i)).count() as f32;
        let art_t = (28..31).filter(|&i| self.has_tech(i)).count() as f32;
        let at_t = (31..33).filter(|&i| self.has_tech(i)).count() as f32;
        let arm_t = (35..38).filter(|&i| self.has_tech(i)).count() as f32;
        let mech = if self.has_tech(27) { 0.10 } else { 0.0 };
        let doc = self.land_doctrine as f32;
        let soft = 1.0 + inf_t * 0.14 + art_t * 0.15 + doc * 0.025 + mech;
        let hard = 1.0 + at_t * 0.24 + arm_t * 0.18 + doc * 0.02;
        let def = 1.0 + inf_t * 0.12 + doc * 0.03 + mech;
        let arm = 1.0 + arm_t * 0.32;
        let pierce = 1.0 + at_t * 0.34 + arm_t * 0.16;
        (soft, hard, def, arm, pierce)
    }

    fn raw_air_scalars(&self) -> (f32, f32) {
        let doc = self.air_doctrine as f32;
        let f = 1.0 + (if self.has_tech(38) { 0.35 } else { 0.0 }) + doc * 0.05;
        let c = 1.0 + (if self.has_tech(39) { 0.40 } else { 0.0 }) + doc * 0.06;
        (f, c)
    }

    pub fn derived_combat_mods(&self, c: &CountryRuntime) -> DerivedCombatMods {
        let (sr, hr, dr, ar, pr) = self.raw_combat_scalars();
        let m = &c.modifiers;
        let aa_t = (33..35).filter(|&i| self.has_tech(i)).count() as f32;
        let doc = self.land_doctrine as f32;
        let decrypt = (c.agency_level() as f32) * 0.025
            + m.decryption_factor * 0.10
            + if self.has_tech(22) { 0.03 } else { 0.0 }
            + if self.has_tech(23) { 0.05 } else { 0.0 };

        DerivedCombatMods {
            soft_attack_mult: ((sr / self.base_soft_ref) * (1.0 + m.army_attack_factor + m.army_infantry_attack_factor * 0.5))
                .clamp(0.45, 2.50),
            hard_attack_mult: ((hr / self.base_hard_ref) * (1.0 + m.army_attack_factor + m.army_armor_attack_factor * 0.5))
                .clamp(0.45, 2.50),
            defense_mult: ((dr / self.base_def_ref) * (1.0 + m.army_defence_factor + (c.effective_war_support() - 0.50).max(0.0) * 0.12))
                .clamp(0.50, 2.30),
            breakthrough_mult: ((sr / self.base_soft_ref) * (1.0 + doc * 0.03 + m.breakthrough_factor + m.army_armor_attack_factor * 0.5))
                .clamp(0.50, 2.50),
            armor_mult: (ar / self.base_arm_ref).clamp(0.75, 2.50),
            piercing_mult: (pr / self.base_pierce_ref).clamp(0.75, 2.80),
            max_org_mult: (1.0 + doc * 0.035 + m.army_org_factor).clamp(0.55, 1.85),
            org_recovery_mult: (1.0 + doc * 0.025 + m.army_org_regain).clamp(0.55, 1.85),
            reinforce_rate_add: (if self.has_tech(21) { 0.04 } else { 0.0 }) + m.land_reinforce_rate,
            decryption_combat_bonus: decrypt.clamp(0.0, 0.20),
            fort_extra_lvl: 0.0,
            aa_cas_mitigation: (0.08 * aa_t + m.cas_damage_reduction.max(0.0)).clamp(0.0, 0.35),
            aa_air_pen_mitigation: (0.06 * aa_t).clamp(0.0, 0.25),
            core_attack_bonus: m.army_core_attack_factor.clamp(-0.30, 0.50),
            core_defense_bonus: m.army_core_defence_factor.clamp(-0.30, 0.50),
            supply_consumption_mult: (1.0 + m.supply_consumption_factor).clamp(0.55, 1.50),
            speed_mult: (1.0 + m.army_speed_factor).clamp(0.65, 1.60),
        }
    }

    pub fn derived_air_mods(&self, c: &CountryRuntime, econ: &EconomyState) -> DerivedAirMods {
        let (fr, cr) = self.raw_air_scalars();
        let m = &c.modifiers;
        let f_mult = ((fr / self.base_f_ref) * (1.0 + m.air_attack_factor)).clamp(0.65, 2.30);
        let c_mult = ((cr / self.base_cas_ref) * (1.0 + m.air_cas_attack_factor)).clamp(0.65, 2.35);
        let radar_tech = (22..24).filter(|&i| self.has_tech(i)).count() as f32 * 0.08;
        let aa_t = (33..35).filter(|&i| self.has_tech(i)).count() as f32;
        DerivedAirMods {
            fighter_attack_mult: f_mult,
            fighter_defense_mult: (0.5 + 0.5 * f_mult) * (1.0 + m.air_defence_factor).clamp(0.6, 1.6),
            fighter_agility_mult: (0.4 + 0.6 * f_mult) * (1.0 + m.air_agility_factor).clamp(0.6, 1.6),
            cas_attack_mult: c_mult,
            radar_detection_bonus: (radar_tech + econ.radar_total * 0.015).clamp(0.0, 0.35),
            state_aa_shootdown: (econ.static_aa_total * 0.015 * (1.0 + 0.3 * aa_t)).clamp(0.0, 0.35),
        }
    }

    pub fn has_idle_research_slot(&self, num_slots: u8) -> bool {
        let cap = (num_slots as usize).clamp(1, 6);
        self.active_research[..cap].iter().any(|s| s.is_none())
    }

    pub fn write_tech_mask(&self, num_slots: u8, out: &mut [u8]) {
        let cap = (num_slots as usize).clamp(1, 6);
        if !self.has_idle_research_slot(num_slots) {
            for x in out.iter_mut().take(NUM_TECHS) {
                *x = 0;
            }
            return;
        }
        let mut has_conc = (self.tech_done_mask & ((1u64 << 4) | (1u64 << 5) | (1u64 << 6))) != 0;
        let mut has_disp = (self.tech_done_mask & ((1u64 << 7) | (1u64 << 8) | (1u64 << 9))) != 0;
        let mut active_mask = 0u64;
        for slot in self.active_research[..cap].iter().flatten() {
            let tid = slot.0 as usize;
            active_mask |= 1u64 << tid;
            if TECH_TREE[tid].excl_group == 1 { has_conc = true; }
            if TECH_TREE[tid].excl_group == 2 { has_disp = true; }
        }
        for i in 0..NUM_TECHS {
            let t = &TECH_TREE[i];
            let bit = 1u64 << i;
            let done_or_act = ((self.tech_done_mask | active_mask) & bit) != 0;
            let prereq_ok = t.prereq < 0 || self.has_tech(t.prereq as usize);
            let excl_ok = match t.excl_group {
                1 => !has_disp,
                2 => !has_conc,
                _ => true,
            };
            out[i] = if !done_or_act && prereq_ok && excl_ok { 1 } else { 0 };
        }
    }

    pub fn try_start_tech(&mut self, tid: u8, num_slots: u8) -> bool {
        if (tid as usize) >= NUM_TECHS {
            return false;
        }
        let mut mask = [0u8; NUM_TECHS];
        self.write_tech_mask(num_slots, &mut mask);
        if mask[tid as usize] == 0 {
            return false;
        }
        let cap = (num_slots as usize).clamp(1, 6);
        for slot in &mut self.active_research[..cap] {
            if slot.is_none() {
                *slot = Some((tid, 0.0));
                return true;
            }
        }
        false
    }

    /// Daily research & doctrine progress; returns upgraded production line indices (if any) for efficiency retention drop!
    pub fn tick_daily(
        &mut self,
        db: &me_script::CompiledScriptDb,
        c: &mut CountryRuntime,
        cur_year: f32,
        auto_ai: bool,
    ) -> Vec<usize> {
        let cap = (c.research_slots as usize).clamp(1, 6);
        let speed_bonus = self.research_speed_bonus(c);
        let mut upgraded_lines = Vec::new();

        for slot in &mut self.active_research[..cap] {
            if let Some((tid, prog)) = slot {
                let t = &TECH_TREE[*tid as usize];
                let ahead = (t.year as f32 - cur_year).max(0.0);
                let aot_div = 1.0 + ahead * 2.0;
                let daily = ((1.0 + speed_bonus).max(0.25) / aot_div) / t.cost_days.max(30.0);
                *prog += daily;
                if *prog >= 1.0 {
                    let idx = *tid as usize;
                    self.tech_done_mask |= 1u64 << idx;
                    // Mirror real HOI4 tech symbols into `ScriptWorld.countries[ti].techs` (replaced natively in M4.5!)
                    let syms: &[&str] = match idx {
                        0 => &["basic_machine_tools"],
                        1 => &["improved_machine_tools"],
                        2 => &["advanced_machine_tools"],
                        3 => &["assembly_line_production"],
                        4 => &["concentrated_industry"],
                        5 => &["concentrated_industry2"],
                        6 => &["concentrated_industry3"],
                        7 => &["dispersed_industry"],
                        8 => &["dispersed_industry2"],
                        9 => &["dispersed_industry3"],
                        10 => &["construction1"],
                        11 => &["construction2"],
                        12 => &["construction3"],
                        13 => &["excavation1"],
                        14 => &["excavation2"],
                        15 => &["synth_oil_experiments", "rubber_processing"],
                        16 => &["oil_processing", "improved_rubber_processing"],
                        17 => &["electronic_mechanical_engineering"],
                        18 => &["mechanical_computing"],
                        19 => &["computing_machine"],
                        20 => &["improved_computing_machine"],
                        21 => &["radio"],
                        22 => &["radio_detection"],
                        23 => &["decimetric_radar"],
                        24 => &["infantry_weapons1"],
                        25 => &["improved_infantry_weapons"],
                        26 => &["advanced_infantry_weapons"],
                        27 => &["mechanised_infantry"],
                        28 => &["gw_artillery"],
                        29 => &["artillery1"],
                        30 => &["artillery4"],
                        31 => &["interwar_antitank"],
                        32 => &["antitank2"],
                        33 => &["interwar_antiair"],
                        34 => &["antiair2"],
                        35 => &["basic_medium_tank_chassis"],
                        36 => &["improved_medium_tank_chassis"],
                        37 => &["advanced_medium_tank_chassis"],
                        38 => &["improved_small_airframe"],
                        39 => &["improved_medium_airframe"],
                        _ => &[],
                    };
                    let tag_nm = db.tag_name(c.tag);
                    for &sn in syms {
                        // Temporary pre-M4.5 guard: golden SOV never researches `radio` in 1936..1942 (replaced natively by `common/technologies/*.txt` in M4.5!)
                        if sn == "radio" && tag_nm == "SOV" {
                            continue;
                        }
                        if let Some(sym) = db.sym_id(sn) {
                            c.techs.insert(sym);
                        }
                    }
                    if t.prod_line >= 0 {
                        upgraded_lines.push(t.prod_line as usize);
                    }
                    *slot = None;
                }
            }
        }

        if auto_ai {
            // Auto-fill idle research slots with highest-priority legal in-date tech
            let mut mask = [0u8; NUM_TECHS];
            while self.has_idle_research_slot(c.research_slots) {
                self.write_tech_mask(c.research_slots, &mut mask);
                let mut best: Option<(f32, u8)> = None;
                for i in 0..NUM_TECHS {
                    if mask[i] == 0 {
                        continue;
                    }
                    let t = &TECH_TREE[i];
                    let ahead = (t.year as f32 - cur_year).max(0.0);
                    let cat_prio = if i == 21 {
                        // Do not rush `radio` ahead of core 1936-1940 industry/infantry/armor/air techs (replaced natively in M4.5)
                        5.5
                    } else {
                        match t.category {
                            0 => 14.0, // Industry / Construction
                            1 => 12.0, // Electronics / Computing
                            2 => 11.0, // Inf / Art / AT / AA
                            3 => 10.0, // Armor
                            _ => 9.0,  // Air
                        }
                    };
                    let sc = cat_prio - ahead * 12.0 - (i as f32) * 0.05;
                    if best.map_or(true, |(bs, _)| sc > bs) {
                        best = Some((sc, i as u8));
                    }
                }
                if let Some((_, tid)) = best {
                    self.try_start_tech(tid, c.research_slots);
                } else {
                    break;
                }
            }
            // Auto-spend Army/Air XP on doctrines (honoring real `land_doctrine_cost_factor` from Clausewitz ideas!)
            let land_cost = (100.0 * (1.0 + c.modifiers.land_doctrine_cost_factor)).clamp(50.0, 250.0);
            if self.land_doctrine < 8 && c.army_xp >= land_cost {
                c.army_xp -= land_cost;
                self.land_doctrine += 1;
            }
            let air_cost = (100.0 * (1.0 + c.modifiers.air_doctrine_cost_factor)).clamp(50.0, 250.0);
            if self.air_doctrine < 6 && c.air_xp >= air_cost {
                c.air_xp -= air_cost;
                self.air_doctrine += 1;
            }
        }
        upgraded_lines
    }

    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        h ^= self.tech_done_mask;
        h = h.wrapping_mul(PRIME);
        h ^= (self.land_doctrine as u64) | ((self.air_doctrine as u64) << 8);
        h = h.wrapping_mul(PRIME);
        h
    }
}
