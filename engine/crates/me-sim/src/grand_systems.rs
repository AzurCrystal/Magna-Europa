//! Complete HOI4 v1.20.1 Global Grand Strategy Systems:
//! 1. National Focus Trees (32 real GER/Axis + 32 real SOV/Allies focuses with DAG prerequisites & exclusive branches)
//! 2. Research & Technology Tree (40 real 1936-1943 HOI4 techs, 3-5 concurrent slots, ahead-of-time penalty, focus bonuses)
//! 3. Political Power (PP), Stability, War Support, Economy/Trade/Conscription Laws, Cabinet Advisors,
//!    Intelligence Agency Cryptology, and Land/Air Doctrines (Army XP / Air XP)
//! 4. Coupled Combat, Air, Industrial, Resource, and Fog-of-War Intelligence Modifiers.

use crate::economy::EconomyState;
use me_core::*;

pub const NUM_FOCUSES: usize = 32;
pub const NUM_TECHS: usize = 40;
/// `0 = Save/No-op`, `1..=4 = Economy Laws`, `5..=8 = Trade Laws`, `9..=12 = Conscription Laws`,
/// `13..=15 = Cabinet Advisors`, `16 = Upgrade Intel Agency`, `17 = Land Doctrine`, `18 = Air Doctrine`,
/// `19 = Emergency CIV->MIL Conversion (ONLY legal at war when building slots >=88% full OR acute rifle crisis!)`.
pub const NUM_DECISIONS: usize = 20;

pub const NUM_BUILD_TYPES: usize = 6;
pub const NUM_PROD_LINES: usize = 8;
pub const NUM_RECRUIT_TYPES: usize = 3;
/// `[6 build + 8 prod + 3 recruit]`
pub const MACRO_CONT_DIM: usize = NUM_BUILD_TYPES + NUM_PROD_LINES + NUM_RECRUIT_TYPES;

#[derive(Debug, Clone, Copy)]
pub struct FocusDef {
    pub id: u8,
    pub name: &'static str,
    pub cost_days: u16,
    /// At least one bit in `prereq_any` must be completed (if non-zero).
    pub prereq_any: u32,
    /// All bits in `prereq_all` must be completed.
    pub prereq_all: u32,
    /// None of these bits may be completed or currently active.
    pub exclusive_mask: u32,
    pub require_war: bool,
    /// Minimum year * 10 (e.g. 19375 = 1937.5), or 0 for none.
    pub min_year_tenths: u16,
}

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

/// Real GER / Axis 32-Focus DAG (grounded in Magna Europa `common/national_focus/germany.txt` + live EAI saves).
pub const GER_FOCUSES: [FocusDef; NUM_FOCUSES] = [
    // Economic Branch (mutually exclusive: 1 Four Year Plan vs 2 Prioritize Economic Growth)
    FocusDef { id: 0, name: "GER_remilitarize_rhineland", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 1, name: "GER_four_year_plan", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 1 << 2, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 2, name: "GER_prioritize_econ_growth", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 1 << 1, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 3, name: "GER_reichsautobahn", cost_days: 35, prereq_any: (1 << 1) | (1 << 2), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 4, name: "GER_kdf_wagen_factories", cost_days: 70, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 5, name: "GER_autarky_efforts", cost_days: 70, prereq_any: 0, prereq_all: 1 << 1, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 6, name: "GER_coal_liquefaction", cost_days: 70, prereq_any: 0, prereq_all: 1 << 5, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 7, name: "GER_accelerate_rearmament", cost_days: 70, prereq_any: (1 << 1) | (1 << 2), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 8, name: "GER_concentrated_armament", cost_days: 70, prereq_any: 0, prereq_all: 1 << 7, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 9, name: "GER_rally_industrialists", cost_days: 70, prereq_any: (1 << 4) | (1 << 8), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 10, name: "GER_organization_todt", cost_days: 35, prereq_any: 0, prereq_all: 1 << 7, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    // Political & Inner Circle
    FocusDef { id: 11, name: "GER_fuhrerprinzip", cost_days: 35, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 12, name: "GER_ascension_of_speer", cost_days: 70, prereq_any: 0, prereq_all: 1 << 11, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 13, name: "GER_ascension_of_goebbels", cost_days: 70, prereq_any: 0, prereq_all: 1 << 11, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 14, name: "GER_extra_research_slot", cost_days: 70, prereq_any: (1 << 4) | (1 << 8), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 15, name: "GER_totaler_krieg", cost_days: 70, prereq_any: 0, prereq_all: 1 << 12, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    // Foreign Policy & Territorial Expansion
    FocusDef { id: 16, name: "GER_anschluss", cost_days: 70, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 19372 },
    FocusDef { id: 17, name: "GER_demand_sudetenland", cost_days: 70, prereq_any: 0, prereq_all: 1 << 16, exclusive_mask: 0, require_war: false, min_year_tenths: 19380 },
    FocusDef { id: 18, name: "GER_fate_of_czechoslovakia", cost_days: 70, prereq_any: 0, prereq_all: 1 << 17, exclusive_mask: 0, require_war: false, min_year_tenths: 19385 },
    FocusDef { id: 19, name: "GER_molotov_ribbentrop", cost_days: 35, prereq_any: 0, prereq_all: 1 << 18, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 20, name: "GER_operation_barbarossa", cost_days: 35, prereq_any: 0, prereq_all: 1 << 18, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    // Wehrmacht Armor & Doctrine
    FocusDef { id: 21, name: "GER_reorganize_wehrmacht", cost_days: 35, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 22, name: "GER_modern_maneuver", cost_days: 70, prereq_any: 0, prereq_all: 1 << 21, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 23, name: "GER_new_panzer_doctrine", cost_days: 70, prereq_any: 0, prereq_all: 1 << 22, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 24, name: "GER_advanced_panzer_res", cost_days: 70, prereq_any: 0, prereq_all: 1 << 23, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 25, name: "GER_panzergrenadier", cost_days: 70, prereq_any: 0, prereq_all: 1 << 23, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 26, name: "GER_instill_auftragstaktik", cost_days: 70, prereq_any: 0, prereq_all: 1 << 22, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    // Luftwaffe & Intelligence
    FocusDef { id: 27, name: "GER_expanding_luftwaffe", cost_days: 35, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 28, name: "GER_aeronautical_inst", cost_days: 70, prereq_any: 0, prereq_all: 1 << 27, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 29, name: "GER_form_jagdwaffe", cost_days: 70, prereq_any: 0, prereq_all: 1 << 28, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 30, name: "GER_dive_bombers", cost_days: 70, prereq_any: 0, prereq_all: 1 << 28, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 31, name: "GER_knickebein_abwehr", cost_days: 70, prereq_any: 0, prereq_all: 1 << 27, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
];

/// Real SOV / Allies 32-Focus DAG (grounded in Magna Europa `common/national_focus/soviet.txt` + live EAI saves).
pub const SOV_FOCUSES: [FocusDef; NUM_FOCUSES] = [
    // Economic Branch (mutually exclusive: 1 Heavy Industry vs 2 Light Consumer Boom)
    FocusDef { id: 0, name: "SOV_marxism_leninism", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 1, name: "SOV_heavy_industry", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 1 << 2, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 2, name: "SOV_light_consumer_boom", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 1 << 1, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 3, name: "SOV_finish_five_year_plan", cost_days: 70, prereq_any: (1 << 1) | (1 << 2), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 4, name: "SOV_infrastructure_effort", cost_days: 35, prereq_any: (1 << 1) | (1 << 2), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 5, name: "SOV_foreign_experts", cost_days: 70, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 6, name: "SOV_found_the_pcdi", cost_days: 70, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 7, name: "SOV_develop_the_urals", cost_days: 70, prereq_any: 0, prereq_all: 1 << 4, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 8, name: "SOV_academy_of_sciences", cost_days: 70, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 9, name: "SOV_third_five_year_plan", cost_days: 70, prereq_any: (1 << 6) | (1 << 7), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 10, name: "SOV_move_industry_urals", cost_days: 35, prereq_any: 0, prereq_all: 1 << 7, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    // Political & Purge Stabilization
    FocusDef { id: 11, name: "SOV_the_centre", cost_days: 35, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 12, name: "SOV_stalin_constitution", cost_days: 70, prereq_any: 0, prereq_all: 1 << 11, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 13, name: "SOV_behead_the_snake", cost_days: 70, prereq_any: 0, prereq_all: 1 << 12, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 14, name: "SOV_socialism_one_country", cost_days: 70, prereq_any: 0, prereq_all: 1 << 11, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 15, name: "SOV_claims_baltic_poland", cost_days: 35, prereq_any: 0, prereq_all: 1 << 13, exclusive_mask: 0, require_war: false, min_year_tenths: 19380 },
    // Wartime Mobilization & Tankograd
    FocusDef { id: 16, name: "SOV_steel_casting_ind", cost_days: 70, prereq_any: 0, prereq_all: 1 << 6, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 17, name: "SOV_pc_mech_engineering", cost_days: 70, prereq_any: 0, prereq_all: 1 << 6, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 18, name: "SOV_tankograd", cost_days: 70, prereq_any: 0, prereq_all: 1 << 16, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    FocusDef { id: 19, name: "SOV_merge_tank_plants", cost_days: 70, prereq_any: 0, prereq_all: 1 << 18, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    FocusDef { id: 20, name: "SOV_defense_of_moscow", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    // Red Army Reform & Anti-Panzer Counter
    FocusDef { id: 21, name: "SOV_mobilization_plan", cost_days: 35, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 22, name: "SOV_mil_eng_university", cost_days: 70, prereq_any: 0, prereq_all: 1 << 21, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 23, name: "SOV_red_army_armor_corps", cost_days: 70, prereq_any: 0, prereq_all: 1 << 21, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 24, name: "SOV_deep_battle_doctrine", cost_days: 70, prereq_any: (1 << 22) | (1 << 23), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 25, name: "SOV_desperate_measures", cost_days: 35, prereq_any: 0, prereq_all: 1 << 21, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    FocusDef { id: 26, name: "SOV_rehabilitated_mil", cost_days: 70, prereq_any: 0, prereq_all: 1 << 25, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    // VVS Air Force & NKVD Intelligence
    FocusDef { id: 27, name: "SOV_foster_flying_clubs", cost_days: 35, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 28, name: "SOV_transpolar_flights", cost_days: 70, prereq_any: 0, prereq_all: 1 << 27, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 29, name: "SOV_pilot_training_prog", cost_days: 70, prereq_any: 0, prereq_all: 1 << 28, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 30, name: "SOV_ground_shturmovik", cost_days: 70, prereq_any: 0, prereq_all: 1 << 28, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 31, name: "SOV_nkvd_primacy_intel", cost_days: 70, prereq_any: 0, prereq_all: 1 << 11, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
];

/// 40 Real Interconnected 1936-1943 HOI4 Technologies across ALL 6 branches.
pub const TECH_TREE: [TechDef; NUM_TECHS] = [
    // Industry: Machine Tools (0..3)
    TechDef { id: 0, name: "basic_machine_tools", year: 1936, cost_days: 130.0, prereq: -1, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 1, name: "improved_machine_tools", year: 1937, cost_days: 150.0, prereq: 0, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 2, name: "advanced_machine_tools", year: 1939, cost_days: 170.0, prereq: 1, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 3, name: "assembly_line_production", year: 1941, cost_days: 190.0, prereq: 2, excl_group: 0, category: 0, prod_line: -1 },
    // Concentrated Industry I-III (4..6, exclusive with Dispersed 7..9)
    TechDef { id: 4, name: "concentrated_industry_1", year: 1936, cost_days: 150.0, prereq: 0, excl_group: 1, category: 0, prod_line: -1 },
    TechDef { id: 5, name: "concentrated_industry_2", year: 1937, cost_days: 160.0, prereq: 4, excl_group: 1, category: 0, prod_line: -1 },
    TechDef { id: 6, name: "concentrated_industry_3", year: 1939, cost_days: 180.0, prereq: 5, excl_group: 1, category: 0, prod_line: -1 },
    // Dispersed Industry I-III (7..9, exclusive with Concentrated 4..6)
    TechDef { id: 7, name: "dispersed_industry_1", year: 1936, cost_days: 150.0, prereq: 0, excl_group: 2, category: 0, prod_line: -1 },
    TechDef { id: 8, name: "dispersed_industry_2", year: 1937, cost_days: 160.0, prereq: 7, excl_group: 2, category: 0, prod_line: -1 },
    TechDef { id: 9, name: "dispersed_industry_3", year: 1939, cost_days: 180.0, prereq: 8, excl_group: 2, category: 0, prod_line: -1 },
    // Construction I-III (10..12)
    TechDef { id: 10, name: "construction_1", year: 1936, cost_days: 130.0, prereq: -1, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 11, name: "construction_2", year: 1937, cost_days: 150.0, prereq: 10, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 12, name: "construction_3", year: 1939, cost_days: 170.0, prereq: 11, excl_group: 0, category: 0, prod_line: -1 },
    // Excavation I-II (13..14) & Synthetic Oil/Rubber Processing I-II (15..16)
    TechDef { id: 13, name: "excavation_1", year: 1936, cost_days: 130.0, prereq: 10, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 14, name: "excavation_2", year: 1939, cost_days: 160.0, prereq: 13, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 15, name: "synth_oil_rubber_1", year: 1937, cost_days: 150.0, prereq: -1, excl_group: 0, category: 0, prod_line: -1 },
    TechDef { id: 16, name: "synth_oil_rubber_2", year: 1940, cost_days: 180.0, prereq: 15, excl_group: 0, category: 0, prod_line: -1 },
    // Electronics, Computing, Radio, Radar & Decryption (17..23)
    TechDef { id: 17, name: "electronic_mech_eng", year: 1936, cost_days: 100.0, prereq: -1, excl_group: 0, category: 1, prod_line: -1 },
    TechDef { id: 18, name: "mechanical_computing", year: 1936, cost_days: 140.0, prereq: 17, excl_group: 0, category: 1, prod_line: -1 },
    TechDef { id: 19, name: "computing_machine", year: 1938, cost_days: 160.0, prereq: 18, excl_group: 0, category: 1, prod_line: -1 },
    TechDef { id: 20, name: "improved_computing", year: 1940, cost_days: 180.0, prereq: 19, excl_group: 0, category: 1, prod_line: -1 },
    TechDef { id: 21, name: "radio", year: 1936, cost_days: 100.0, prereq: 17, excl_group: 0, category: 1, prod_line: -1 },
    TechDef { id: 22, name: "radar_decryption_1", year: 1937, cost_days: 140.0, prereq: 21, excl_group: 0, category: 1, prod_line: -1 },
    TechDef { id: 23, name: "radar_decryption_2", year: 1940, cost_days: 170.0, prereq: 22, excl_group: 0, category: 1, prod_line: -1 },
    // Infantry & Support/Mechanized (24..27)
    TechDef { id: 24, name: "infantry_weapons_1", year: 1936, cost_days: 130.0, prereq: -1, excl_group: 0, category: 2, prod_line: 0 },
    TechDef { id: 25, name: "infantry_weapons_2", year: 1939, cost_days: 160.0, prereq: 24, excl_group: 0, category: 2, prod_line: 0 },
    TechDef { id: 26, name: "infantry_weapons_3", year: 1942, cost_days: 190.0, prereq: 25, excl_group: 0, category: 2, prod_line: 0 },
    TechDef { id: 27, name: "mechanized_support", year: 1940, cost_days: 160.0, prereq: 25, excl_group: 0, category: 2, prod_line: 4 },
    // Artillery (28..30)
    TechDef { id: 28, name: "artillery_1", year: 1936, cost_days: 120.0, prereq: -1, excl_group: 0, category: 2, prod_line: 1 },
    TechDef { id: 29, name: "artillery_2", year: 1939, cost_days: 160.0, prereq: 28, excl_group: 0, category: 2, prod_line: 1 },
    TechDef { id: 30, name: "artillery_3", year: 1942, cost_days: 185.0, prereq: 29, excl_group: 0, category: 2, prod_line: 1 },
    // Anti-Tank & Anti-Air Counter Techs (31..34)
    TechDef { id: 31, name: "antitank_1", year: 1936, cost_days: 130.0, prereq: -1, excl_group: 0, category: 2, prod_line: 2 },
    TechDef { id: 32, name: "antitank_2", year: 1940, cost_days: 165.0, prereq: 31, excl_group: 0, category: 2, prod_line: 2 },
    TechDef { id: 33, name: "antiair_1", year: 1936, cost_days: 125.0, prereq: -1, excl_group: 0, category: 2, prod_line: 3 },
    TechDef { id: 34, name: "antiair_2", year: 1940, cost_days: 160.0, prereq: 33, excl_group: 0, category: 2, prod_line: 3 },
    // Armor Techs (35..37)
    TechDef { id: 35, name: "medium_tank_1939", year: 1939, cost_days: 175.0, prereq: -1, excl_group: 0, category: 3, prod_line: 5 },
    TechDef { id: 36, name: "medium_tank_1941", year: 1941, cost_days: 195.0, prereq: 35, excl_group: 0, category: 3, prod_line: 5 },
    TechDef { id: 37, name: "heavy_med_tank_1942", year: 1942, cost_days: 215.0, prereq: 36, excl_group: 0, category: 3, prod_line: 5 },
    // Air Force Techs (38..39)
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

/// Complete per-country HOI4 National Grand Strategy State (Focuses + Research + Laws + Advisors + Agency + Doctrines).
#[derive(Debug, Clone)]
pub struct GrandSystemsState {
    // 1. National Focus Tree
    pub focus_done_mask: u32,
    pub active_focus: Option<u8>,
    pub focus_progress_days: f32,

    // 2. Research & Technology Tree (40 techs, 3..5 concurrent slots)
    pub tech_done_mask: u64,
    pub num_research_slots: u8,
    pub active_research: [Option<(u8, f32)>; 5], // (tech_id, progress 0..1)
    /// One-shot 100% research speed / ahead-of-time reduction bonuses per category `[Ind, Elec, Inf/Art/AT/AA, Armor, Air]`.
    pub research_bonuses: [u8; 5],

    // 3. Political Power, Stability, War Support, Laws, Cabinet, Agency, Doctrines
    pub pp: f32,
    pub stability: f32,    // 0.2..1.0
    pub war_support: f32,  // 0.1..1.0
    pub army_xp: f32,      // 0..500
    pub air_xp: f32,       // 0..500
    pub econ_law: u8,      // 0=Civ, 1=EarlyMob, 2=PartialMob, 3=WarEcon, 4=TotalMob
    pub trade_law: u8,     // 0=FreeTrade, 1=ExportFocus, 2=LimitedExports, 3=Closed
    pub conscription_law: u8, // 0=Volunteer, 1=Limited, 2=Extensive, 3=ServiceByReq, 4=AllAdults
    /// Bit0: Captain of Industry (+10% CIV/Infra/Synth), Bit1: War Industrialist (+10% MIL), Bit2: Silent Workhorse (+15% PP).
    pub advisors_mask: u8,
    /// Intelligence Agency & Cryptology upgrade level `0..=3`.
    pub agency_level: u8,
    /// Land Doctrine progression `0..=8` (costs 100 Army XP each).
    pub land_doctrine: u8,
    /// Air Doctrine progression `0..=6` (costs 100 Air XP each).
    pub air_doctrine: u8,
    /// Soviet Great Purge military debuff level (`3 -> 0` via focuses; `0` for Axis).
    pub purge_level: u8,

    // Focus-granted permanent national spirit modifiers
    pub spirit_factory_output: f32,
    pub spirit_build_speed: f32,
    pub spirit_civ_speed: f32,
    pub spirit_mil_speed: f32,
    pub spirit_cg_delta: f32,
    pub spirit_eff_cap: f32,
    pub spirit_retention: f32,
    pub spirit_res_speed: f32,
    pub spirit_res_extract: f32,
    pub spirit_synth_bonus: f32,
    pub spirit_pp_daily: f32,
    pub spirit_recruit_pop: f32,
    pub spirit_intel_bonus: f32,
    pub spirit_soft_atk: f32,
    pub spirit_armor_atk: f32,
    pub spirit_armor_pierce: f32,
    pub spirit_core_def: f32,
    pub spirit_max_org: f32,
    pub spirit_org_rec: f32,
    pub spirit_reinforce: f32,
    pub spirit_fighter: f32,
    pub spirit_cas: f32,

    // Baseline normalization anchors so starting scenario combat matches vanilla 1:1
    pub base_soft_ref: f32,
    pub base_hard_ref: f32,
    pub base_def_ref: f32,
    pub base_arm_ref: f32,
    pub base_pierce_ref: f32,
    pub base_f_ref: f32,
    pub base_cas_ref: f32,
}

impl Default for GrandSystemsState {
    fn default() -> Self {
        Self {
            focus_done_mask: 0,
            active_focus: None,
            focus_progress_days: 0.0,
            tech_done_mask: (1u64 << 24) | (1u64 << 28), // Inf I + Art I
            num_research_slots: 4,
            active_research: [None; 5],
            research_bonuses: [0; 5],
            pp: 50.0,
            stability: 0.70,
            war_support: 0.50,
            army_xp: 20.0,
            air_xp: 20.0,
            econ_law: 2,
            trade_law: 2,
            conscription_law: 1,
            advisors_mask: 0,
            agency_level: 0,
            land_doctrine: 0,
            air_doctrine: 0,
            purge_level: 0,
            spirit_factory_output: 0.0,
            spirit_build_speed: 0.0,
            spirit_civ_speed: 0.0,
            spirit_mil_speed: 0.0,
            spirit_cg_delta: 0.0,
            spirit_eff_cap: 0.0,
            spirit_retention: 0.0,
            spirit_res_speed: 0.0,
            spirit_res_extract: 0.0,
            spirit_synth_bonus: 0.0,
            spirit_pp_daily: 0.0,
            spirit_recruit_pop: 0.0,
            spirit_intel_bonus: 0.0,
            spirit_soft_atk: 0.0,
            spirit_armor_atk: 0.0,
            spirit_armor_pierce: 0.0,
            spirit_core_def: 0.0,
            spirit_max_org: 0.0,
            spirit_org_rec: 0.0,
            spirit_reinforce: 0.0,
            spirit_fighter: 0.0,
            spirit_cas: 0.0,
            base_soft_ref: 1.0,
            base_hard_ref: 1.0,
            base_def_ref: 1.0,
            base_arm_ref: 1.0,
            base_pierce_ref: 1.0,
            base_f_ref: 1.0,
            base_cas_ref: 1.0,
        }
    }
}

impl GrandSystemsState {
    pub fn focus_tree(country: CountryId) -> &'static [FocusDef; NUM_FOCUSES] {
        if country == COUNTRY_GER {
            &GER_FOCUSES
        } else {
            &SOV_FOCUSES
        }
    }

    pub fn init_for_scenario(country: CountryId, start_date: &str) -> Self {
        let start_year: u16 = start_date
            .split('-')
            .next()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(1939);
        let is_ger = country == COUNTRY_GER;
        let mut g = Self::default();

        if start_year <= 1936 {
            // Historical Feb 1936 start (exact match to eai_1936_02.hoi4!)
            g.tech_done_mask = (1u64 << 24) | (1u64 << 28); // Inf I + Art I
            if is_ger {
                g.focus_done_mask = 1 << 0; // Rhineland
                g.num_research_slots = 4;
                g.pp = 40.0;
                g.stability = 0.70;
                g.war_support = 0.30;
                g.econ_law = 2; // Partial Mobilization
                g.trade_law = 2; // Limited Exports
                g.conscription_law = 1; // Limited Conscription
                g.purge_level = 0;
            } else {
                g.focus_done_mask = 1 << 0; // Path of Marxism-Leninism
                g.num_research_slots = 3; // Earns 4th & 5th via Academy of Sciences + Stalin Constitution!
                g.pp = 20.0;
                g.stability = 0.50;
                g.war_support = 0.30;
                g.econ_law = 0; // Civilian Economy
                g.trade_law = 1; // Export Focus
                g.conscription_law = 0; // Volunteer Only
                g.purge_level = 3; // Great Purge military debuff to clear via focuses!
            }
        } else if start_year <= 1939 {
            // 1939 Poland / Fall Weiss start
            let mut tm = (1u64 << 0) | (1u64 << 1) | (1u64 << 10) | (1u64 << 11) | (1u64 << 13)
                | (1u64 << 17) | (1u64 << 18) | (1u64 << 21) | (1u64 << 22)
                | (1u64 << 24) | (1u64 << 25) | (1u64 << 28) | (1u64 << 29) | (1u64 << 31) | (1u64 << 33);
            if is_ger {
                tm |= (1u64 << 4) | (1u64 << 5) | (1u64 << 35);
                g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 7) | (1 << 11) | (1 << 16) | (1 << 17) | (1 << 18) | (1 << 21) | (1 << 27);
                g.num_research_slots = 4;
                g.econ_law = 3; // War Economy
                g.trade_law = 2;
                g.conscription_law = 2; // Extensive
                g.stability = 0.85;
                g.war_support = 0.85;
                g.land_doctrine = 3;
                g.air_doctrine = 2;
            } else {
                tm |= (1u64 << 7) | (1u64 << 8);
                g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 11) | (1 << 12) | (1 << 21);
                g.num_research_slots = 4;
                g.econ_law = 2;
                g.trade_law = 1;
                g.conscription_law = 1;
                g.stability = 0.65;
                g.war_support = 0.60;
                g.land_doctrine = 2;
                g.air_doctrine = 1;
            }
            g.tech_done_mask = tm;
            g.pp = 80.0;
        } else {
            // 1941 Barbarossa start (exact match to eai_1941_07.hoi4!)
            let mut tm = (1u64 << 0) | (1u64 << 1) | (1u64 << 2)
                | (1u64 << 10) | (1u64 << 11) | (1u64 << 12) | (1u64 << 13) | (1u64 << 15)
                | (1u64 << 17) | (1u64 << 18) | (1u64 << 19) | (1u64 << 21) | (1u64 << 22)
                | (1u64 << 24) | (1u64 << 25) | (1u64 << 28) | (1u64 << 29)
                | (1u64 << 31) | (1u64 << 33) | (1u64 << 35) | (1u64 << 38) | (1u64 << 39);
            if is_ger {
                tm |= (1u64 << 4) | (1u64 << 5);
                g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8)
                    | (1 << 10) | (1 << 11) | (1 << 12) | (1 << 14) | (1 << 16) | (1 << 17) | (1 << 18)
                    | (1 << 21) | (1 << 22) | (1 << 23) | (1 << 27) | (1 << 28);
                g.num_research_slots = 5;
                g.econ_law = 3; // War Economy
                g.trade_law = 2; // Limited Exports
                g.conscription_law = 2; // Extensive
                g.advisors_mask = 0b011; // Captain of Industry + War Industrialist
                g.agency_level = 1;
                g.stability = 0.85;
                g.war_support = 0.88;
                g.land_doctrine = 4;
                g.air_doctrine = 3;
                g.purge_level = 0;
            } else {
                tm |= (1u64 << 7) | (1u64 << 8);
                g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7)
                    | (1 << 8) | (1 << 11) | (1 << 12) | (1 << 13) | (1 << 15) | (1 << 21) | (1 << 27) | (1 << 28);
                g.num_research_slots = 5;
                g.econ_law = 2; // Partial Mob -> can immediately upgrade to War Economy!
                g.trade_law = 2;
                g.conscription_law = 2;
                g.advisors_mask = 0b010;
                g.agency_level = 1;
                g.stability = 0.68;
                g.war_support = 0.55;
                g.land_doctrine = 3;
                g.air_doctrine = 2;
                g.purge_level = 1; // Remaining purge cleared by Desperate Measures -> Rehabilitated Military!
            }
            g.tech_done_mask = tm;
            g.pp = 120.0;
            g.army_xp = 65.0;
            g.air_xp = 65.0;
        }

        // Anchor combat/air references at initial state so baseline tick-0 combat == 1.00 (vanilla parity!)
        let (sr, hr, dr, ar, pr) = g.raw_combat_scalars();
        let (fr, cr) = g.raw_air_scalars();
        g.base_soft_ref = sr.max(0.5);
        g.base_hard_ref = hr.max(0.5);
        g.base_def_ref = dr.max(0.5);
        g.base_arm_ref = ar.max(0.5);
        g.base_pierce_ref = pr.max(0.5);
        g.base_f_ref = fr.max(0.5);
        g.base_cas_ref = cr.max(0.5);
        g
    }

    #[inline]
    pub fn has_tech(&self, tid: usize) -> bool {
        (self.tech_done_mask & (1u64 << tid)) != 0
    }

    #[inline]
    pub fn has_focus(&self, fid: usize) -> bool {
        (self.focus_done_mask & (1u32 << fid)) != 0
    }

    pub fn current_year_float(start_date: &str, hour: u32) -> f32 {
        let mut parts = start_date.split('-');
        let y: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1939.0);
        let m: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1.0);
        let d: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1.0);
        y + (m - 1.0) / 12.0 + (d - 1.0) / 365.0 + (hour as f32) / (365.0 * 24.0)
    }

    /// Exact HOI4 Consumer Goods fraction from Economy Law + Stability + Focus Spirits.
    pub fn consumer_goods_ratio(&self) -> f32 {
        let law_cg = match self.econ_law {
            0 => 0.35, // Civilian Economy
            1 => 0.30, // Early Mobilization
            2 => 0.25, // Partial Mobilization
            3 => 0.20, // War Economy
            _ => 0.15, // Total Mobilization
        };
        let stab_delta = if self.stability >= 0.50 {
            -(self.stability - 0.50) * 0.10 // up to -5% CG at 100% stab
        } else {
            (0.50 - self.stability) * 0.15
        };
        (law_cg + stab_delta + self.spirit_cg_delta).clamp(0.08, 0.50)
    }

    /// Exact HOI4 Trade Law Resource Export Fraction (`Free Trade = 80%`, `Export = 50%`, `Limited = 25%`, `Closed = 0%`).
    pub fn trade_export_ratio(&self) -> f32 {
        match self.trade_law {
            0 => 0.80,
            1 => 0.50,
            2 => 0.25,
            _ => 0.00,
        }
    }

    /// Exact HOI4 Production Efficiency Cap (`50%` base + `10%` per Machine Tools tech + Focus Spirit).
    pub fn prod_eff_cap(&self) -> f32 {
        let mt = (0..4).filter(|&i| self.has_tech(i)).count() as f32;
        (0.50 + mt * 0.10 + self.spirit_eff_cap).clamp(0.50, 1.15)
    }

    /// Exact HOI4 Base Production Efficiency (`10%` base + `5%` per Dispersed Industry level).
    pub fn prod_eff_base(&self) -> f32 {
        let disp = (7..10).filter(|&i| self.has_tech(i)).count() as f32;
        (0.10 + disp * 0.05).clamp(0.10, 0.45)
    }

    /// Exact HOI4 Production Efficiency Retention (`+10%` per Dispersed Industry level + Focus Spirit).
    pub fn prod_eff_retention(&self) -> f32 {
        let disp = (7..10).filter(|&i| self.has_tech(i)).count() as f32;
        (0.10 + disp * 0.12 + self.spirit_retention).clamp(0.10, 0.85)
    }

    /// Exact HOI4 Military Factory Output Multiplier (Industry Tech + Trade Law + Conscription Penalty + Stability + Spirits).
    pub fn factory_output_mult(&self) -> f32 {
        let conc = (4..7).filter(|&i| self.has_tech(i)).count() as f32 * 0.15;
        let disp = (7..10).filter(|&i| self.has_tech(i)).count() as f32 * 0.10;
        let trade = match self.trade_law {
            0 => 0.15,
            1 => 0.10,
            2 => 0.05,
            _ => 0.0,
        };
        let consc = match self.conscription_law {
            3 => -0.10, // Service by Requirement
            4 => -0.30, // All Adults Serve
            _ => 0.0,
        };
        let stab = (self.stability - 0.50) * 0.30; // -15%..+15%
        (1.0 + conc + disp + trade + consc + stab + self.spirit_factory_output).clamp(0.45, 2.40)
    }

    /// Construction Speed Multiplier for building type `k` (`0=CIV, 1=MIL, 2=Synth, 3=Infra, 4=Radar/AA, 5=Forts`).
    pub fn build_speed_mult(&self, k: usize) -> f32 {
        let ctech = (10..13).filter(|&i| self.has_tech(i)).count() as f32 * 0.10;
        let trade = match self.trade_law {
            0 => 0.15,
            1 => 0.10,
            2 => 0.05,
            _ => 0.0,
        };
        let consc = match self.conscription_law {
            3 => -0.10,
            4 => -0.30,
            _ => 0.0,
        };
        let econ_spec = match (self.econ_law, k) {
            (0, 0) | (0, 1) => -0.30,
            (1, 0) | (1, 1) => -0.10,
            (2, 1) => 0.10,
            (3, 1) => 0.20,
            (4, 1) => 0.30,
            _ => 0.0,
        };
        let adv = if k == 0 || k == 2 || k == 3 {
            if (self.advisors_mask & 1) != 0 { 0.10 } else { 0.0 } // Captain of Industry
        } else if k == 1 {
            if (self.advisors_mask & 2) != 0 { 0.10 } else { 0.0 } // War Industrialist
        } else {
            0.0
        };
        let sp = self.spirit_build_speed
            + if k == 0 { self.spirit_civ_speed } else if k == 1 { self.spirit_mil_speed } else { 0.0 };
        (1.0 + ctech + trade + consc + econ_spec + adv + sp).clamp(0.35, 2.30)
    }

    /// Research Speed Bonus (Computing Techs + Free Trade/Export Focus + Stability + Focus Spirits).
    pub fn research_speed_bonus(&self) -> f32 {
        let mut b = self.spirit_res_speed;
        if self.has_tech(17) { b += 0.02; }
        if self.has_tech(18) { b += 0.04; }
        if self.has_tech(19) { b += 0.06; }
        if self.has_tech(20) { b += 0.08; }
        b += match self.trade_law {
            0 => 0.10,
            1 => 0.05,
            _ => 0.0,
        };
        b += (self.stability - 0.50).max(0.0) * 0.10;
        b.clamp(-0.20, 0.85)
    }

    /// Resource Extraction Multiplier (Excavation Techs + Focus Spirits).
    pub fn resource_extract_mult(&self) -> f32 {
        let exc = (13..15).filter(|&i| self.has_tech(i)).count() as f32 * 0.12;
        (1.0 + exc + self.spirit_res_extract).clamp(0.80, 2.0)
    }

    /// Oil & Rubber produced per Synthetic Refinery (base 2 Oil + 2 Rubber, boosted by Synth Techs & Autarky/Coal Liq).
    pub fn synth_oil_rubber_per_unit(&self) -> (f32, f32) {
        let t = (15..17).filter(|&i| self.has_tech(i)).count() as f32;
        let oil = 2.0 + t * 2.0 + self.spirit_synth_bonus;
        let rub = 2.0 + t * 2.0 + self.spirit_synth_bonus;
        (oil, rub)
    }

    /// Recruitable population fraction from Conscription Law + Total Mobilization penalty + Focus Spirit.
    pub fn recruitable_pop_ratio(&self) -> f32 {
        let base = match self.conscription_law {
            0 => 0.015, // Volunteer Only
            1 => 0.025, // Limited Conscription
            2 => 0.050, // Extensive Conscription
            3 => 0.100, // Service by Requirement
            _ => 0.200, // All Adults Serve
        };
        let tm_pen = if self.econ_law == 4 { -0.03 } else { 0.0 };
        (base + tm_pen + self.spirit_recruit_pop).clamp(0.01, 0.25)
    }

    /// Legal Fog-of-War Opponent Intelligence Bonus from Decryption/Radar Techs + Agency + Focuses.
    pub fn intel_accuracy_bonus(&self) -> f32 {
        let mut b = self.spirit_intel_bonus + (self.agency_level as f32) * 0.09;
        if self.has_tech(22) { b += 0.10; }
        if self.has_tech(23) { b += 0.14; }
        b.clamp(0.0, 0.65)
    }

    /// Max state building-slot multiplier from Concentrated / Dispersed Industry techs (`+20%` per level).
    pub fn building_slot_mult(&self) -> f32 {
        let lvls = (4..10).filter(|&i| self.has_tech(i)).count() as f32;
        1.0 + lvls * 0.20
    }

    fn raw_combat_scalars(&self) -> (f32, f32, f32, f32, f32) {
        let inf_t = (24..27).filter(|&i| self.has_tech(i)).count() as f32;
        let art_t = (28..31).filter(|&i| self.has_tech(i)).count() as f32;
        let at_t = (31..33).filter(|&i| self.has_tech(i)).count() as f32;
        let arm_t = (35..38).filter(|&i| self.has_tech(i)).count() as f32;
        let mech = if self.has_tech(27) { 0.10 } else { 0.0 };
        let doc = self.land_doctrine as f32;

        let soft = 1.0 + inf_t * 0.14 + art_t * 0.15 + doc * 0.025 + mech + self.spirit_soft_atk;
        let hard = 1.0 + at_t * 0.24 + arm_t * 0.18 + doc * 0.02 + self.spirit_armor_atk;
        let def = 1.0 + inf_t * 0.12 + doc * 0.03 + mech + self.spirit_core_def;
        let arm = 1.0 + arm_t * 0.32 + self.spirit_armor_pierce;
        let pierce = 1.0 + at_t * 0.34 + arm_t * 0.16 + self.spirit_armor_pierce;
        (soft, hard, def, arm, pierce)
    }

    fn raw_air_scalars(&self) -> (f32, f32) {
        let doc = self.air_doctrine as f32;
        let f = 1.0 + (if self.has_tech(38) { 0.35 } else { 0.0 }) + doc * 0.05 + self.spirit_fighter;
        let c = 1.0 + (if self.has_tech(39) { 0.40 } else { 0.0 }) + doc * 0.06 + self.spirit_cas;
        (f, c)
    }

    /// Compute live coupled combat modifiers combining Focuses + Techs + Doctrines + Purge + Equipment Saturation!
    pub fn derived_combat_mods(&self, econ: &EconomyState) -> DerivedCombatMods {
        let (sr, hr, dr, ar, pr) = self.raw_combat_scalars();
        let purge_pen = (self.purge_level as f32) * 0.06; // up to -18% org & -15% attack until purged!
        let art_sat = econ.art_level; // 0..1 from Artillery production line
        let at_sat = econ.at_level;   // 0..1 from Anti-Tank production line
        let aa_sat = econ.aa_level;   // 0..1 from Anti-Air production line
        let aa_t = (33..35).filter(|&i| self.has_tech(i)).count() as f32;

        let doc = self.land_doctrine as f32;
        let decrypt = (self.agency_level as f32) * 0.025
            + if self.has_tech(22) { 0.03 } else { 0.0 }
            + if self.has_tech(23) { 0.05 } else { 0.0 };

        DerivedCombatMods {
            soft_attack_mult: ((sr / self.base_soft_ref) * (1.0 + 0.25 * art_sat) * (1.0 - purge_pen * 0.8))
                .clamp(0.55, 2.25),
            hard_attack_mult: ((hr / self.base_hard_ref) * (1.0 + 0.55 * at_sat) * (1.0 - purge_pen * 0.8))
                .clamp(0.55, 2.50),
            defense_mult: ((dr / self.base_def_ref) * (1.0 + 0.15 * art_sat + (self.war_support - 0.50).max(0.0) * 0.12))
                .clamp(0.60, 2.15),
            breakthrough_mult: ((sr / self.base_soft_ref) * (1.0 + doc * 0.03 + self.spirit_armor_atk))
                .clamp(0.60, 2.35),
            armor_mult: (ar / self.base_arm_ref).clamp(0.75, 2.40),
            piercing_mult: ((pr / self.base_pierce_ref) * (1.0 + 0.75 * at_sat)).clamp(0.75, 2.80),
            max_org_mult: (1.0 + doc * 0.035 + self.spirit_max_org - purge_pen).clamp(0.70, 1.65),
            org_recovery_mult: (1.0 + doc * 0.025 + self.spirit_org_rec - purge_pen * 0.5).clamp(0.70, 1.65),
            reinforce_rate_add: (if self.has_tech(21) { 0.04 } else { 0.0 }) + self.spirit_reinforce,
            decryption_combat_bonus: decrypt.clamp(0.0, 0.18),
            fort_extra_lvl: (econ.built_forts * 0.15).clamp(0.0, 3.0),
            aa_cas_mitigation: (aa_sat * (0.45 + 0.15 * aa_t)).clamp(0.0, 0.75),
            aa_air_pen_mitigation: (aa_sat * (0.42 + 0.12 * aa_t)).clamp(0.0, 0.70),
        }
    }

    /// Compute live coupled air modifiers combining Fighter/CAS Techs + Air Doctrine + Radar/State-AA!
    pub fn derived_air_mods(&self, econ: &EconomyState) -> DerivedAirMods {
        let (fr, cr) = self.raw_air_scalars();
        let f_mult = (fr / self.base_f_ref).clamp(0.75, 2.20);
        let c_mult = (cr / self.base_cas_ref).clamp(0.75, 2.25);
        let radar_tech = (22..24).filter(|&i| self.has_tech(i)).count() as f32 * 0.08;
        let aa_t = (33..35).filter(|&i| self.has_tech(i)).count() as f32;
        DerivedAirMods {
            fighter_attack_mult: f_mult,
            fighter_defense_mult: 0.5 + 0.5 * f_mult,
            fighter_agility_mult: 0.4 + 0.6 * f_mult,
            cas_attack_mult: c_mult,
            radar_detection_bonus: (radar_tech + econ.built_radar_aa * 0.015).clamp(0.0, 0.35),
            state_aa_shootdown: (econ.built_radar_aa * 0.012 * (1.0 + 0.3 * aa_t)).clamp(0.0, 0.35),
        }
    }

    /// Write legal National Focus action mask (`[NUM_FOCUSES]`, `1` = legal to select right now).
    pub fn write_focus_mask(
        &self,
        country: CountryId,
        war_active: bool,
        cur_year: f32,
        out: &mut [u8],
    ) {
        let tree = Self::focus_tree(country);
        let year_t = (cur_year * 10.0) as u16;
        let busy = self.active_focus.is_some();
        for i in 0..NUM_FOCUSES {
            if busy {
                out[i] = 0;
                continue;
            }
            let f = &tree[i];
            let bit = 1u32 << i;
            let done = (self.focus_done_mask & bit) != 0;
            let excl_hit = (self.focus_done_mask & f.exclusive_mask) != 0;
            let any_ok = f.prereq_any == 0 || (self.focus_done_mask & f.prereq_any) != 0;
            let all_ok = (self.focus_done_mask & f.prereq_all) == f.prereq_all;
            let war_ok = !f.require_war || war_active;
            let yr_ok = f.min_year_tenths == 0 || year_t >= f.min_year_tenths || war_active;
            out[i] = if !done && !excl_hit && any_ok && all_ok && war_ok && yr_ok {
                1
            } else {
                0
            };
        }
    }

    pub fn has_idle_research_slot(&self) -> bool {
        let cap = (self.num_research_slots as usize).min(5);
        self.active_research[..cap].iter().any(|s| s.is_none())
    }

    /// Write legal Technology action mask (`[NUM_TECHS]`, `1` = legal to start in an idle slot right now).
    pub fn write_tech_mask(&self, out: &mut [u8]) {
        let has_slot = self.has_idle_research_slot();
        if !has_slot {
            for x in out.iter_mut().take(NUM_TECHS) {
                *x = 0;
            }
            return;
        }
        // Check if Concentrated (group 1) or Dispersed (group 2) already committed (done or active)
        let mut has_conc = (self.tech_done_mask & ((1u64 << 4) | (1u64 << 5) | (1u64 << 6))) != 0;
        let mut has_disp = (self.tech_done_mask & ((1u64 << 7) | (1u64 << 8) | (1u64 << 9))) != 0;
        let mut active_mask = 0u64;
        let cap = (self.num_research_slots as usize).min(5);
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

    /// Write legal PP Law / Cabinet Advisor / Intel Agency / Doctrine / Slot-Full Conversion mask (`[NUM_DECISIONS]`).
    pub fn write_decision_mask(&self, econ: &EconomyState, war_active: bool, out: &mut [u8]) {
        for x in out.iter_mut().take(NUM_DECISIONS) {
            *x = 0;
        }
        out[0] = 1; // 0 = Save PP / Wait is always legal!

        // 1..=4: Economy Laws (150 PP, strictly higher mobilization or War/Total gated by WS/War)
        if self.pp >= 150.0 {
            if self.econ_law < 1 { out[1] = 1; }
            if self.econ_law < 2 && (war_active || self.war_support >= 0.25) { out[2] = 1; }
            if self.econ_law < 3 && (war_active || self.war_support >= 0.50) { out[3] = 1; }
            if self.econ_law < 4 && war_active && self.war_support >= 0.70 { out[4] = 1; }

            // 5..=8: Trade Laws (150 PP, switch to any different trade law)
            for tl in 0..4u8 {
                if self.trade_law != tl {
                    out[5 + tl as usize] = 1;
                }
            }

            // 9..=12: Conscription Laws (150 PP, strictly higher tiers)
            if self.conscription_law < 1 { out[9] = 1; }
            if self.conscription_law < 2 && (war_active || self.war_support >= 0.30) { out[10] = 1; }
            if self.conscription_law < 3 && war_active { out[11] = 1; }
            if self.conscription_law < 4 && war_active { out[12] = 1; }

            // 13..=15: Cabinet Advisors (150 PP each, one-time hire)
            if (self.advisors_mask & 1) == 0 { out[13] = 1; } // Captain of Industry
            if (self.advisors_mask & 2) == 0 { out[14] = 1; } // War Industrialist
            if (self.advisors_mask & 4) == 0 { out[15] = 1; } // Silent Workhorse
        }

        // 16: Intelligence Agency / Cryptology Upgrade (120 PP, up to level 3)
        if self.pp >= 120.0 && self.agency_level < 3 {
            out[16] = 1;
        }
        // 17: Land Doctrine (100 Army XP, up to level 8)
        if self.army_xp >= 100.0 && self.land_doctrine < 8 {
            out[17] = 1;
        }
        // 18: Air Doctrine (100 Air XP, up to level 6)
        if self.air_xp >= 100.0 && self.air_doctrine < 6 {
            out[18] = 1;
        }
        // 19: Emergency CIV->MIL Conversion (HOI4 veteran rule: ONLY when at war AND either
        //     building slots are nearly maxed >=88% OR frontline equipment is in acute crisis!)
        let used_slots = (econ.civ_factories + econ.mil_factories) as f32 + econ.built_synth;
        let slot_util = used_slots / econ.max_building_slots.max(1.0);
        let acute_crisis = econ.inf_eq_ic < 12_000.0 && econ.mil_factories < 180;
        if war_active && self.pp >= 50.0 && econ.civ_factories >= 25 && econ.built_civ >= 2.0 && (slot_util >= 0.88 || acute_crisis) {
            out[19] = 1;
        }
    }

    pub fn try_select_focus(
        &mut self,
        country: CountryId,
        focus_id: u8,
        war_active: bool,
        cur_year: f32,
    ) -> bool {
        let fid = focus_id as usize;
        if fid >= NUM_FOCUSES || self.active_focus.is_some() {
            return false;
        }
        let mut mask = [0u8; NUM_FOCUSES];
        self.write_focus_mask(country, war_active, cur_year, &mut mask);
        if mask[fid] == 1 {
            self.active_focus = Some(focus_id);
            self.focus_progress_days = 0.0;
            true
        } else {
            false
        }
    }

    pub fn try_select_research(&mut self, tech_id: u8) -> bool {
        let tid = tech_id as usize;
        if tid >= NUM_TECHS {
            return false;
        }
        let mut mask = [0u8; NUM_TECHS];
        self.write_tech_mask(&mut mask);
        if mask[tid] != 1 {
            return false;
        }
        let cap = (self.num_research_slots as usize).min(5);
        for slot in &mut self.active_research[..cap] {
            if slot.is_none() {
                // Consume 100% category bonus if available -> jumpstarts progress by 35%!
                let cat = TECH_TREE[tid].category as usize;
                let boost = if self.research_bonuses[cat] > 0 {
                    self.research_bonuses[cat] -= 1;
                    0.35
                } else {
                    0.0
                };
                *slot = Some((tech_id, boost));
                return true;
            }
        }
        false
    }

    pub fn try_enact_decision(&mut self, econ: &mut EconomyState, decision_id: u8, war_active: bool) -> bool {
        let did = decision_id as usize;
        if did == 0 || did >= NUM_DECISIONS {
            return false;
        }
        let mut mask = [0u8; NUM_DECISIONS];
        self.write_decision_mask(econ, war_active, &mut mask);
        if mask[did] != 1 {
            return false;
        }
        match did {
            1..=4 => { self.pp -= 150.0; self.econ_law = did as u8; }
            5..=8 => { self.pp -= 150.0; self.trade_law = (did - 5) as u8; }
            9..=12 => { self.pp -= 150.0; self.conscription_law = (did - 8) as u8; }
            13 => { self.pp -= 150.0; self.advisors_mask |= 1; }
            14 => { self.pp -= 150.0; self.advisors_mask |= 2; }
            15 => { self.pp -= 150.0; self.advisors_mask |= 4; }
            16 => { self.pp -= 120.0; self.agency_level += 1; }
            17 => { self.army_xp -= 100.0; self.land_doctrine += 1; }
            18 => { self.air_xp -= 100.0; self.air_doctrine += 1; }
            19 => {
                // Emergency CIV->MIL conversion (only reachable when slots >=88% or acute rifle crisis!)
                self.pp -= 50.0;
                econ.built_civ = (econ.built_civ - 2.0).max(0.0);
                econ.built_mil += 2.0;
                econ.civ_factories = econ.civ_factories.saturating_sub(2);
                econ.mil_factories += 2;
            }
            _ => return false,
        }
        true
    }

    /// Daily National Focus, Research Slots, PP, Army XP & Air XP progression!
    pub fn tick_daily(
        &mut self,
        econ: &mut EconomyState,
        country: CountryId,
        cur_year: f32,
        active_combats: usize,
        active_planes: f32,
    ) {
        // 1. Daily Political Power, Army XP & Air XP
        let sw_bonus = if (self.advisors_mask & 4) != 0 { 0.30 } else { 0.0 };
        let focus_cost = if self.active_focus.is_some() { 1.0 } else { 0.0 };
        let stab_pp = 0.85 + 0.25 * self.stability;
        let pp_gain = (2.0 + sw_bonus + self.spirit_pp_daily) * stab_pp - focus_cost;
        self.pp = (self.pp + pp_gain).clamp(-50.0, 800.0);

        let axp_gain = 0.12 + (active_combats as f32 * 0.035).min(0.90);
        let airxp_gain = 0.08 + (active_planes * 0.00025).min(0.85);
        self.army_xp = (self.army_xp + axp_gain).min(500.0);
        self.air_xp = (self.air_xp + airxp_gain).min(500.0);

        // 2. Active National Focus Progression
        if let Some(fid) = self.active_focus {
            let fdef = &Self::focus_tree(country)[fid as usize];
            self.focus_progress_days += 1.0;
            if self.focus_progress_days >= fdef.cost_days as f32 {
                self.focus_done_mask |= 1u32 << (fid as usize);
                self.active_focus = None;
                self.focus_progress_days = 0.0;
                self.apply_focus_reward(econ, country, fid as usize);
            }
        }

        // 3. Active Research Slots Progression (exact HOI4 ahead-of-time penalty `1.0 + 2.0 * ahead_years`!)
        let speed_mult = 1.0 + self.research_speed_bonus();
        let cap = (self.num_research_slots as usize).min(5);
        let retention = self.prod_eff_retention();
        for s_idx in 0..cap {
            if let Some((tid, mut prog)) = self.active_research[s_idx] {
                let tdef = &TECH_TREE[tid as usize];
                let ahead = (tdef.year as f32 - cur_year).max(0.0);
                let ahead_pen = 1.0 + 2.0 * ahead;
                prog += speed_mult / (tdef.cost_days * ahead_pen).max(20.0);
                if prog >= 1.0 {
                    self.tech_done_mask |= 1u64 << (tid as usize);
                    self.active_research[s_idx] = None;
                    // Exact HOI4: upgrading an equipment tech drops that line's efficiency using Dispersed retention!
                    if tdef.prod_line >= 0 {
                        let pl = tdef.prod_line as usize;
                        econ.line_eff[pl] = (econ.line_eff[pl] * (0.35 + 0.65 * retention))
                            .max(self.prod_eff_base());
                    }
                } else {
                    self.active_research[s_idx] = Some((tid, prog));
                }
            }
        }
    }

    fn apply_focus_reward(&mut self, econ: &mut EconomyState, country: CountryId, fid: usize) {
        if country == COUNTRY_GER {
            match fid {
                0 => { self.pp += 120.0; self.war_support = (self.war_support + 0.06).min(1.0); self.army_xp += 15.0; }
                1 => { self.spirit_mil_speed += 0.10; self.spirit_cg_delta += 0.03; self.research_bonuses[0] += 1; }
                2 => { self.spirit_civ_speed += 0.10; self.spirit_cg_delta -= 0.05; self.stability = (self.stability + 0.08).min(1.0); self.spirit_res_extract += 0.12; }
                3 => { econ.built_infra += 8.0; self.spirit_build_speed += 0.05; }
                4 => { econ.built_civ += 6.0; }
                5 => { self.spirit_res_extract += 0.15; econ.built_synth += 2.0; self.research_bonuses[0] += 1; }
                6 => { econ.built_synth += 4.0; self.spirit_synth_bonus += 2.0; }
                7 => { econ.built_mil += 6.0; }
                8 => { econ.built_mil += 6.0; self.spirit_factory_output += 0.05; }
                9 => { econ.built_civ += 4.0; econ.built_mil += 4.0; }
                10 => { self.spirit_build_speed += 0.10; }
                11 => { self.pp += 80.0; self.stability = (self.stability + 0.05).min(1.0); }
                12 => { self.spirit_factory_output += 0.08; self.spirit_eff_cap += 0.08; self.spirit_cg_delta -= 0.03; }
                13 => { self.war_support = (self.war_support + 0.10).min(1.0); self.stability = (self.stability + 0.05).min(1.0); self.spirit_pp_daily += 0.25; }
                14 => { self.num_research_slots = (self.num_research_slots + 1).min(5); self.spirit_res_speed += 0.05; }
                15 => { self.spirit_factory_output += 0.15; self.spirit_cg_delta -= 0.05; self.spirit_recruit_pop += 0.03; }
                16 => { econ.built_civ += 10.0; econ.built_mil += 6.0; econ.manpower_pool += 350_000.0; self.war_support = (self.war_support + 0.05).min(1.0); }
                17 => { econ.built_civ += 6.0; econ.built_mil += 6.0; self.war_support = (self.war_support + 0.05).min(1.0); }
                18 => { econ.built_civ += 6.0; econ.built_mil += 10.0; econ.armor_eq_ic += 16_000.0; }
                19 => { self.pp += 100.0; self.stability = (self.stability + 0.06).min(1.0); }
                20 => { self.spirit_soft_atk += 0.08; self.spirit_armor_atk += 0.10; self.army_xp += 35.0; }
                21 => { self.army_xp += 35.0; self.spirit_max_org += 0.05; }
                22 => { self.army_xp += 45.0; self.spirit_armor_atk += 0.06; }
                23 => { self.research_bonuses[3] += 1; self.spirit_armor_atk += 0.10; }
                24 => { self.research_bonuses[3] += 1; self.spirit_armor_pierce += 0.12; }
                25 => { self.spirit_soft_atk += 0.08; self.spirit_max_org += 0.05; }
                26 => { self.spirit_org_rec += 0.10; self.spirit_reinforce += 0.04; }
                27 => { self.air_xp += 40.0; econ.built_mil += 3.0; }
                28 => { self.research_bonuses[4] += 1; self.spirit_res_speed += 0.04; }
                29 => { self.spirit_fighter += 0.14; }
                30 => { self.spirit_cas += 0.16; }
                31 => { self.spirit_intel_bonus += 0.18; econ.built_radar_aa += 4.0; }
                _ => {}
            }
        } else {
            match fid {
                0 => { self.pp += 120.0; self.stability = (self.stability + 0.05).min(1.0); }
                1 => { econ.built_mil += 8.0; self.spirit_mil_speed += 0.10; self.research_bonuses[0] += 1; }
                2 => { econ.built_civ += 8.0; self.spirit_cg_delta -= 0.06; self.spirit_civ_speed += 0.10; self.stability = (self.stability + 0.06).min(1.0); }
                3 => { econ.built_civ += 6.0; econ.built_mil += 4.0; }
                4 => { econ.built_infra += 8.0; self.spirit_res_extract += 0.12; }
                5 => { self.spirit_cg_delta -= 0.04; self.spirit_factory_output += 0.08; self.spirit_build_speed += 0.05; }
                6 => { econ.built_mil += 6.0; self.spirit_eff_cap += 0.08; }
                7 => { econ.built_civ += 8.0; econ.built_mil += 6.0; self.spirit_res_extract += 0.15; }
                8 => { self.num_research_slots = (self.num_research_slots + 1).min(5); self.spirit_res_speed += 0.08; }
                9 => { econ.built_civ += 8.0; econ.built_mil += 6.0; self.spirit_factory_output += 0.06; }
                10 => { econ.built_mil += 10.0; econ.built_civ += 6.0; self.spirit_retention += 0.15; }
                11 => { self.pp += 80.0; self.stability = (self.stability + 0.06).min(1.0); }
                12 => { self.stability = (self.stability + 0.08).min(1.0); self.num_research_slots = (self.num_research_slots + 1).min(5); self.purge_level = self.purge_level.saturating_sub(1); }
                13 => { self.stability = (self.stability + 0.10).min(1.0); self.war_support = (self.war_support + 0.10).min(1.0); self.purge_level = self.purge_level.saturating_sub(1); }
                14 => { self.spirit_core_def += 0.10; self.spirit_pp_daily += 0.25; }
                15 => { econ.built_civ += 6.0; econ.built_mil += 4.0; self.war_support = (self.war_support + 0.08).min(1.0); econ.manpower_pool += 300_000.0; }
                16 => { self.spirit_res_extract += 0.15; self.spirit_armor_atk += 0.08; }
                17 => { self.spirit_soft_atk += 0.08; self.research_bonuses[2] += 1; }
                18 => { econ.built_mil += 10.0; self.spirit_armor_atk += 0.12; self.research_bonuses[3] += 1; }
                19 => { self.spirit_factory_output += 0.12; self.spirit_eff_cap += 0.10; }
                20 => { self.spirit_core_def += 0.15; self.spirit_org_rec += 0.10; econ.manpower_pool += 500_000.0; }
                21 => { self.army_xp += 35.0; self.spirit_recruit_pop += 0.02; }
                22 => { self.research_bonuses[2] += 1; self.spirit_core_def += 0.10; }
                23 => { self.research_bonuses[3] += 1; self.spirit_armor_pierce += 0.12; }
                24 => { self.army_xp += 50.0; self.spirit_reinforce += 0.05; self.spirit_soft_atk += 0.08; }
                25 => { self.purge_level = self.purge_level.saturating_sub(1); self.spirit_org_rec += 0.10; self.army_xp += 30.0; }
                26 => { self.purge_level = 0; self.spirit_max_org += 0.12; self.spirit_soft_atk += 0.08; self.spirit_core_def += 0.08; }
                27 => { self.air_xp += 40.0; econ.built_mil += 3.0; }
                28 => { self.research_bonuses[4] += 1; self.spirit_fighter += 0.06; }
                29 => { self.spirit_fighter += 0.14; }
                30 => { self.spirit_cas += 0.16; }
                31 => { self.spirit_intel_bonus += 0.20; self.spirit_reinforce += 0.04; }
                _ => {}
            }
        }
    }

    /// Coherent Full-System HOI4 Meta Archetype Bot decision maker (`0=EAI, 1=CIV-Greed, 2=Panzer, 3=Air, 4=MassAT/AA`)!
    pub fn auto_play_archetype(
        &mut self,
        econ: &mut EconomyState,
        country: CountryId,
        archetype: u8,
        war_active: bool,
        cur_year: f32,
    ) {
        let arch = archetype % 5;
        // 1. Pick Focus if idle
        if self.active_focus.is_none() {
            let mut fmask = [0u8; NUM_FOCUSES];
            self.write_focus_mask(country, war_active, cur_year, &mut fmask);
            let prio: &[u8] = if country == COUNTRY_GER {
                match arch {
                    1 => &[0, 2, 3, 4, 14, 11, 12, 16, 17, 18, 9, 7, 8, 10, 15, 20, 21, 22, 23, 27, 28, 29, 31],
                    2 => &[0, 1, 5, 6, 21, 22, 23, 24, 25, 16, 17, 18, 7, 8, 14, 11, 12, 20, 15, 26, 27],
                    3 => &[0, 1, 27, 28, 29, 30, 31, 7, 8, 14, 16, 17, 18, 5, 6, 11, 12, 15, 20, 21],
                    4 => &[0, 1, 7, 8, 10, 3, 4, 14, 11, 12, 16, 17, 18, 21, 22, 26, 15, 20, 31],
                    _ => &[0, 1, 3, 4, 11, 16, 7, 8, 14, 17, 18, 5, 10, 12, 21, 22, 23, 27, 28, 29, 15, 20, 6, 24, 30, 31],
                }
            } else {
                match arch {
                    1 => &[0, 2, 3, 8, 5, 4, 7, 11, 12, 13, 9, 6, 10, 18, 20, 25, 26, 21, 22, 24, 31],
                    2 => &[0, 1, 3, 6, 16, 18, 19, 8, 11, 12, 13, 21, 23, 24, 25, 26, 4, 7, 10, 20],
                    3 => &[0, 1, 3, 8, 27, 28, 29, 30, 11, 12, 13, 4, 7, 6, 10, 20, 25, 26, 31],
                    4 => &[0, 1, 3, 6, 17, 21, 22, 24, 11, 12, 13, 8, 20, 25, 26, 14, 4, 7, 10, 31],
                    _ => &[0, 11, 12, 13, 1, 3, 8, 5, 4, 7, 6, 9, 15, 21, 25, 26, 10, 20, 16, 18, 22, 24, 27, 28, 29, 31],
                }
            };
            let mut picked = None;
            for &fid in prio {
                if fmask[fid as usize] == 1 {
                    picked = Some(fid);
                    break;
                }
            }
            if picked.is_none() {
                picked = (0..NUM_FOCUSES).find(|&i| fmask[i] == 1).map(|i| i as u8);
            }
            if let Some(fid) = picked {
                self.try_select_focus(country, fid, war_active, cur_year);
            }
        }

        // 2. Fill idle Research Slots respecting realistic year-ahead discipline (avoid >2.5yr ahead!)
        while self.has_idle_research_slot() {
            let mut tmask = [0u8; NUM_TECHS];
            self.write_tech_mask(&mut tmask);
            let ind_branch: &[u8] = if country == COUNTRY_GER || arch == 1 {
                &[4, 5, 6] // Concentrated
            } else {
                &[7, 8, 9] // Dispersed
            };
            let mut prio: Vec<u8> = vec![17, 18, 0, 10, 21, 1, 11, 19, 22, 2, 12, 13, 15, 20, 23, 3];
            prio.extend_from_slice(ind_branch);
            match arch {
                2 => prio.extend_from_slice(&[35, 36, 37, 15, 16, 25, 27, 38, 29, 31, 33, 26, 30, 32, 34, 39]),
                3 => prio.extend_from_slice(&[38, 39, 15, 16, 22, 23, 25, 29, 33, 34, 35, 31, 36, 26, 30, 32]),
                4 => prio.extend_from_slice(&[31, 32, 33, 34, 25, 29, 26, 30, 27, 14, 35, 36, 38, 39]),
                _ => prio.extend_from_slice(&[25, 29, 35, 31, 33, 38, 39, 36, 32, 34, 16, 14, 27, 26, 30, 37]),
            }
            let mut picked = None;
            for &tid in &prio {
                let i = tid as usize;
                if tmask[i] == 1 && (TECH_TREE[i].year as f32) <= cur_year + 1.5 {
                    picked = Some(tid);
                    break;
                }
            }
            if picked.is_none() {
                picked = (0..NUM_TECHS).find(|&i| tmask[i] == 1).map(|i| i as u8);
            }
            if let Some(tid) = picked {
                if !self.try_select_research(tid) {
                    break;
                }
            } else {
                break;
            }
        }

        // 3. Enact PP Laws, Advisors, Agency & Doctrines coherently
        let mut dmask = [0u8; NUM_DECISIONS];
        self.write_decision_mask(econ, war_active, &mut dmask);
        let d_prio: &[u8] = if !war_active && arch == 1 {
            // CIV-Greed loves Free Trade + Captain of Industry + Silent Workhorse early!
            &[17, 18, 5, 13, 15, 2, 3, 14, 16, 9, 10]
        } else {
            &[17, 18, 3, 2, 1, 14, 13, 10, 9, 16, 6, 7, 15, 4, 11]
        };
        for &did in d_prio {
            if dmask[did as usize] == 1 {
                // Don't flip trade law back and forth needlessly
                if (5..=8).contains(&did) {
                    let want_tl = if !war_active && arch == 1 { 0 } else if !war_active { 1 } else { 2 };
                    if did - 5 != want_tl {
                        continue;
                    }
                }
                self.try_enact_decision(econ, did, war_active);
                break;
            }
        }
    }
}
