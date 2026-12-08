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

/// Real GER 32-Focus DAG (Götterdämmerung `common/national_focus/germany.txt` + `GER_historical_strategy_plan.txt`).
pub const GER_FOCUSES: [FocusDef; NUM_FOCUSES] = [
    // Economic Branch (mutually exclusive: 1 Four Year Plan vs 2 Prioritize Economic Growth; exact 35d Götterdämmerung!)
    FocusDef { id: 0, name: "GER_remilitarize_the_rhineland", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 1, name: "GER_the_four_year_plan", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 1 << 2, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 2, name: "GER_prioritize_economic_growth", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 1 << 1, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 3, name: "GER_construct_the_reichsautobahn", cost_days: 35, prereq_any: (1 << 1) | (1 << 2), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 4, name: "GER_kdf_wagen_factories", cost_days: 35, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 5, name: "GER_autarky_efforts", cost_days: 35, prereq_any: 0, prereq_all: 1 << 1, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 6, name: "GER_coal_liquefaction", cost_days: 35, prereq_any: 0, prereq_all: 1 << 5, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 7, name: "GER_accelerate_the_rearmament_program", cost_days: 35, prereq_any: (1 << 1) | (1 << 2), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 8, name: "GER_concentrated_armament_program", cost_days: 35, prereq_any: 0, prereq_all: 1 << 7, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 9, name: "GER_establish_the_reichswerke", cost_days: 35, prereq_any: 0, prereq_all: 1 << 5, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 10, name: "GER_develop_heraeus_facilities", cost_days: 70, prereq_any: (1 << 4) | (1 << 8), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    // Political & Götterdämmerung Inner Circle (exact 14d Ascensions!)
    FocusDef { id: 11, name: "GER_fuhrerprinzip", cost_days: 35, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 12, name: "GER_ascension_of_todt_speer", cost_days: 14, prereq_any: 0, prereq_all: 1 << 11, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 13, name: "GER_ascension_of_goebbels", cost_days: 14, prereq_any: 0, prereq_all: 1 << 11, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 14, name: "GER_ascension_of_himmler_bormann", cost_days: 14, prereq_any: 0, prereq_all: 1 << 11, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 15, name: "GER_totaler_krieg", cost_days: 35, prereq_any: 0, prereq_all: 1 << 12, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    // Foreign Policy & Historical War Events (directly trigger real territorial & war-theater events!)
    FocusDef { id: 16, name: "GER_anschluss", cost_days: 70, prereq_any: 0, prereq_all: 1 << 24, exclusive_mask: 0, require_war: false, min_year_tenths: 19375 },
    FocusDef { id: 17, name: "GER_demand_sudetenland", cost_days: 70, prereq_any: 0, prereq_all: 1 << 16, exclusive_mask: 0, require_war: false, min_year_tenths: 19382 },
    FocusDef { id: 18, name: "GER_fate_of_czechoslovakia", cost_days: 70, prereq_any: 0, prereq_all: 1 << 17, exclusive_mask: 0, require_war: false, min_year_tenths: 19388 },
    FocusDef { id: 19, name: "GER_molotov_ribbentrop_pact", cost_days: 35, prereq_any: 0, prereq_all: 1 << 18, exclusive_mask: 0, require_war: false, min_year_tenths: 19393 },
    FocusDef { id: 20, name: "GER_danzig_or_war", cost_days: 35, prereq_any: 0, prereq_all: 1 << 18, exclusive_mask: 0, require_war: false, min_year_tenths: 19395 },
    FocusDef { id: 21, name: "GER_operation_weserubung", cost_days: 35, prereq_any: 0, prereq_all: 1 << 20, exclusive_mask: 0, require_war: true, min_year_tenths: 19400 },
    FocusDef { id: 22, name: "GER_around_maginot", cost_days: 28, prereq_any: 0, prereq_all: 1 << 20, exclusive_mask: 0, require_war: true, min_year_tenths: 19401 },
    FocusDef { id: 23, name: "GER_ussr_war_goal", cost_days: 35, prereq_any: (1 << 19) | (1 << 22), prereq_all: 0, exclusive_mask: 0, require_war: true, min_year_tenths: 19408 },
    // Wehrmacht Armor & Luftwaffe (exact 35d Götterdämmerung costs!)
    FocusDef { id: 24, name: "GER_reorganize_the_wehrmacht", cost_days: 35, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 25, name: "GER_develop_modern_maneuver_warfare", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 26, name: "GER_adopt_new_panzer_doctrine", cost_days: 35, prereq_any: 0, prereq_all: 1 << 25, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 27, name: "GER_advanced_panzer_research", cost_days: 70, prereq_any: 0, prereq_all: 1 << 26, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 28, name: "GER_instill_auftragstaktik", cost_days: 35, prereq_any: 0, prereq_all: 1 << 26, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 29, name: "GER_expanding_the_luftwaffe", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 30, name: "GER_aeronautical_research_institute", cost_days: 35, prereq_any: 0, prereq_all: 1 << 29, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 31, name: "GER_dive_bombers_and_knickebein", cost_days: 35, prereq_any: 0, prereq_all: 1 << 30, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
];

/// Real SOV 32-Focus DAG (No Step Back `common/national_focus/soviet.txt` + `SOV_historical_strategy_plan.txt`).
pub const SOV_FOCUSES: [FocusDef; NUM_FOCUSES] = [
    // Five-Year Plans & Industry (exact NSB 35d/70d costs & realistic factory rewards!)
    FocusDef { id: 0, name: "SOV_the_path_of_marxism_leninism", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 1, name: "SOV_heavy_industry", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 2, name: "SOV_infrastructure_effort_nsb", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 3, name: "SOV_finish_the_five_year_plan", cost_days: 70, prereq_any: 0, prereq_all: (1 << 1) | (1 << 2), exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 4, name: "SOV_found_the_pcdi", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 5, name: "SOV_pc_of_mechanical_engineering", cost_days: 70, prereq_any: 0, prereq_all: 1 << 4, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 6, name: "SOV_foreign_experts", cost_days: 35, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 1 << 7, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 7, name: "SOV_national_specialists", cost_days: 35, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 1 << 6, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 8, name: "SOV_eastern_development", cost_days: 35, prereq_any: (1 << 6) | (1 << 7), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 9, name: "SOV_develop_the_urals", cost_days: 35, prereq_any: (1 << 6) | (1 << 7), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 10, name: "SOV_the_ussr_academy_of_sciences", cost_days: 70, prereq_any: 0, prereq_all: (1 << 8) | (1 << 9), exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 11, name: "SOV_third_five_year_plan", cost_days: 70, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 12, name: "SOV_move_industry_to_the_urals", cost_days: 35, prereq_any: 0, prereq_all: 1 << 9, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    FocusDef { id: 13, name: "SOV_tankograd", cost_days: 70, prereq_any: 0, prereq_all: 1 << 11, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    // The Centre & NSB Great Purge Trial Chain (4 trials -> eliminates Stalin Paranoia!)
    FocusDef { id: 14, name: "SOV_the_centre", cost_days: 35, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 15, name: "SOV_the_stalin_constitution", cost_days: 70, prereq_any: 0, prereq_all: 1 << 14, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 16, name: "SOV_the_zinovyevite_terrorist_center", cost_days: 35, prereq_any: 0, prereq_all: 1 << 15, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 17, name: "SOV_the_anti_soviet_trotskyist_center", cost_days: 35, prereq_any: 0, prereq_all: 1 << 16, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 18, name: "SOV_the_workers_dictatorship", cost_days: 70, prereq_any: 0, prereq_all: 1 << 17, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 19, name: "SOV_the_military_conspiracy", cost_days: 35, prereq_any: 0, prereq_all: 1 << 18, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 20, name: "SOV_the_bloc_of_rights_and_trotskyites", cost_days: 70, prereq_any: 0, prereq_all: 1 << 19, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 21, name: "SOV_socialism_in_one_country", cost_days: 35, prereq_any: 0, prereq_all: 1 << 14, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 22, name: "SOV_claims_in_baltic_and_bessarabia", cost_days: 70, prereq_any: 0, prereq_all: 1 << 14, exclusive_mask: 0, require_war: false, min_year_tenths: 19392 },
    // Red Army Reform, Desperate Measures & VVS
    FocusDef { id: 23, name: "SOV_strengthen_the_mobilization_plan", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 24, name: "SOV_military_engineering_university", cost_days: 70, prereq_any: 0, prereq_all: 1 << 23, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 25, name: "SOV_superior_war_machines", cost_days: 70, prereq_any: 0, prereq_all: 1 << 23, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 26, name: "SOV_deep_battle_doctrine", cost_days: 70, prereq_any: (1 << 24) | (1 << 25), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 27, name: "SOV_desperate_measures", cost_days: 35, prereq_any: 0, prereq_all: 1 << 23, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    FocusDef { id: 28, name: "SOV_rehabilitated_military", cost_days: 70, prereq_any: 0, prereq_all: 1 << 27, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    FocusDef { id: 29, name: "SOV_transpolar_flights", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 30, name: "SOV_expand_the_aviation_institutes", cost_days: 70, prereq_any: 0, prereq_all: 1 << 29, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 31, name: "SOV_nkvd_primacy", cost_days: 35, prereq_any: 0, prereq_all: 1 << 14, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
];

/// Real ITA 32-Focus DAG (By Blood Alone `common/national_focus/italy.txt` + `ITA_historical_strategy_plan.txt`).
pub const ITA_FOCUSES: [FocusDef; NUM_FOCUSES] = [
    FocusDef { id: 0, name: "ITA_ethiopian_war_logistics", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 1, name: "ITA_solid_progress", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 2, name: "ITA_servizio_informazione_militare", cost_days: 70, prereq_any: 0, prereq_all: 1 << 1, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 3, name: "ITA_triumph_in_africa_bba", cost_days: 35, prereq_any: 0, prereq_all: 1 << 2, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 4, name: "ITA_italian_highways_bba", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 5, name: "ITA_fiocchi_munizioni", cost_days: 35, prereq_any: 0, prereq_all: 1 << 4, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 6, name: "ITA_steel_industry_in_terni", cost_days: 70, prereq_any: 0, prereq_all: 1 << 4, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 7, name: "ITA_industria_della_gomma_sintetica", cost_days: 35, prereq_any: 0, prereq_all: 1 << 6, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 8, name: "ITA_railway_innovations", cost_days: 70, prereq_any: 0, prereq_all: 1 << 4, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 9, name: "ITA_regional_development", cost_days: 70, prereq_any: 0, prereq_all: 1 << 4, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 10, name: "ITA_strengthen_northern_industry", cost_days: 70, prereq_any: 0, prereq_all: 1 << 5, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    // Politics, BoP & Historical Diplomacy
    FocusDef { id: 11, name: "ITA_culto_del_duce", cost_days: 70, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 1 << 12, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 12, name: "ITA_convene_the_grand_council", cost_days: 35, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 1 << 11, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 13, name: "ITA_foreign_affairs", cost_days: 35, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 14, name: "ITA_albanian_occupation", cost_days: 35, prereq_any: 0, prereq_all: 1 << 13, exclusive_mask: 0, require_war: false, min_year_tenths: 19388 },
    FocusDef { id: 15, name: "ITA_pact_of_steel", cost_days: 35, prereq_any: 0, prereq_all: 1 << 13, exclusive_mask: 0, require_war: false, min_year_tenths: 19385 },
    FocusDef { id: 16, name: "ITA_war_with_greece", cost_days: 35, prereq_any: 0, prereq_all: 1 << 14, exclusive_mask: 0, require_war: true, min_year_tenths: 19405 },
    // Regia Marina (BBA exact 35d dockyard foci!)
    FocusDef { id: 17, name: "ITA_naval_power_projection", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 18, name: "ITA_oto_naval_guns", cost_days: 35, prereq_any: 0, prereq_all: 1 << 17, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 19, name: "ITA_expand_naval_facilities", cost_days: 35, prereq_any: 0, prereq_all: 1 << 17, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 20, name: "ITA_supermarina", cost_days: 70, prereq_any: 0, prereq_all: 1 << 19, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    // Regio Esercito (clears BBA org penalty via Superesercito!)
    FocusDef { id: 21, name: "ITA_army_primacy_bba", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 22, name: "ITA_superesercito", cost_days: 70, prereq_any: 0, prereq_all: 1 << 21, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 23, name: "ITA_italian_tankettes", cost_days: 70, prereq_any: 0, prereq_all: 1 << 21, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 24, name: "ITA_modernize_artillery", cost_days: 70, prereq_any: 0, prereq_all: 1 << 21, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 25, name: "ITA_alpini_corps", cost_days: 70, prereq_any: 0, prereq_all: 1 << 22, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 26, name: "ITA_vallo_alpino_forts", cost_days: 35, prereq_any: 0, prereq_all: 1 << 21, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    // Regia Aeronautica
    FocusDef { id: 27, name: "ITA_air_innovations_bba", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 28, name: "ITA_citta_dell_aria", cost_days: 70, prereq_any: 0, prereq_all: 1 << 27, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 29, name: "ITA_superaereo", cost_days: 70, prereq_any: 0, prereq_all: 1 << 28, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 30, name: "ITA_german_military_cooperation", cost_days: 35, prereq_any: 0, prereq_all: 1 << 15, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 31, name: "ITA_defense_of_italy", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
];

/// Real ENG 32-Focus DAG (Man the Guns `common/national_focus/uk.txt` + `ENG_historical_strategy_plan.txt`).
pub const ENG_FOCUSES: [FocusDef; NUM_FOCUSES] = [
    FocusDef { id: 0, name: "ENG_limited_rearmament", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 1, name: "ENG_shadow_scheme", cost_days: 70, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 2, name: "ENG_uk_industrial_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 1, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 3, name: "ENG_general_rearmament", cost_days: 70, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 19375 },
    FocusDef { id: 4, name: "ENG_royal_ordnance_factories", cost_days: 70, prereq_any: 0, prereq_all: 1 << 2, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 5, name: "ENG_uk_small_arms_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 4, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 6, name: "ENG_uk_extra_tech_slot", cost_days: 70, prereq_any: 0, prereq_all: 1 << 2, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 7, name: "ENG_uk_empire_focus", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 8, name: "ENG_uk_service_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 7, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 9, name: "ENG_uk_colonial_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 8, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 10, name: "ENG_commonwealth_ties", cost_days: 70, prereq_any: 0, prereq_all: 1 << 9, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    // Political & Removal of `ENG_the_war_to_end_all_wars`
    FocusDef { id: 11, name: "ENG_steady_as_she_goes", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 12, name: "ENG_home_defence", cost_days: 70, prereq_any: 0, prereq_all: 1 << 11, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 13, name: "ENG_issue_gasmasks", cost_days: 70, prereq_any: 0, prereq_all: 1 << 12, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 14, name: "ENG_military_training_act", cost_days: 70, prereq_any: 0, prereq_all: 1 << 13, exclusive_mask: 0, require_war: false, min_year_tenths: 19385 },
    FocusDef { id: 15, name: "ENG_prepare_for_the_inevitable", cost_days: 70, prereq_any: 0, prereq_all: 1 << 12, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 16, name: "ENG_their_finest_hour", cost_days: 35, prereq_any: 0, prereq_all: 1 << 12, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    // Royal Navy & British Army
    FocusDef { id: 17, name: "ENG_naval_rearmament", cost_days: 70, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 18, name: "ENG_uk_destroyer_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 17, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 19, name: "ENG_uk_convoy_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 18, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 20, name: "ENG_uk_amphibious_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 17, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 21, name: "ENG_motorized_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 22, name: "ENG_tank_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 21, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 23, name: "ENG_special_air_service", cost_days: 70, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    FocusDef { id: 24, name: "ENG_chiefs_of_staff_committee", cost_days: 70, prereq_any: 0, prereq_all: (1 << 27) | (1 << 17), exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    // RAF Fighter Command, Chain Home Radar & Ultra!
    FocusDef { id: 25, name: "ENG_air_defense_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 26, name: "ENG_radar_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 25, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 27, name: "ENG_air_rearmament_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 28, name: "ENG_fighter_command_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 27, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 29, name: "ENG_bomber_command_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 27, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 30, name: "ENG_aircraft_production_focus", cost_days: 70, prereq_any: (1 << 28) | (1 << 29), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 31, name: "ENG_tizard_mission_and_ultra", cost_days: 70, prereq_any: 0, prereq_all: 1 << 26, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
];

/// Real FRA 32-Focus DAG (La Résistance `common/national_focus/france.txt` + `FRA_historical_strategy_plan.txt`).
pub const FRA_FOCUSES: [FocusDef; NUM_FOCUSES] = [
    FocusDef { id: 0, name: "FRA_devalue_the_franc", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 1, name: "FRA_begin_rearmament", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 2, name: "FRA_invest_in_the_metropole", cost_days: 70, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 3, name: "FRA_metropolitan_france", cost_days: 70, prereq_any: 0, prereq_all: 1 << 2, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 4, name: "FRA_industrial_expansion", cost_days: 70, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 5, name: "FRA_extra_research_slot", cost_days: 70, prereq_any: 0, prereq_all: 1 << 4, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 6, name: "FRA_invest_in_the_colonies", cost_days: 70, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 7, name: "FRA_colonial_industry", cost_days: 70, prereq_any: 0, prereq_all: 1 << 6, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 8, name: "FRA_extra_research_slot_2", cost_days: 70, prereq_any: 0, prereq_all: 1 << 7, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 9, name: "FRA_nationalize_key_industry", cost_days: 70, prereq_any: 0, prereq_all: 1 << 12, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 10, name: "FRA_form_the_state_arsenals", cost_days: 70, prereq_any: 0, prereq_all: 1 << 9, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    // Political Chain (real 6-focus chain -> removes Disjointed Government ONLY at #16 after 1939.2!)
    FocusDef { id: 11, name: "FRA_form_the_popular_front", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 12, name: "FRA_reform_the_labour_laws", cost_days: 70, prereq_any: 0, prereq_all: 1 << 11, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 13, name: "FRA_review_foreign_policy", cost_days: 70, prereq_any: 0, prereq_all: 1 << 12, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 14, name: "FRA_buy_time", cost_days: 70, prereq_any: 0, prereq_all: 1 << 13, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 15, name: "FRA_strengthen_government_support", cost_days: 70, prereq_any: 0, prereq_all: 1 << 14, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 16, name: "FRA_defensive_stratagems", cost_days: 70, prereq_any: 0, prereq_all: 1 << 15, exclusive_mask: 0, require_war: false, min_year_tenths: 19392 },
    FocusDef { id: 17, name: "FRA_go_with_britain", cost_days: 70, prereq_any: 0, prereq_all: 1 << 14, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 18, name: "FRA_reorganize_aviation_industry", cost_days: 70, prereq_any: 0, prereq_all: 1 << 9, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 19, name: "FRA_extend_the_maginot_line", cost_days: 70, prereq_any: 0, prereq_all: 1 << 21, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 20, name: "FRA_alpine_forts", cost_days: 70, prereq_any: 0, prereq_all: 1 << 21, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    // Army Reform (removes Victors of WWI ONLY at deep #26!)
    FocusDef { id: 21, name: "FRA_defensive_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 1, exclusive_mask: 1 << 22, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 22, name: "FRA_aggressive_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 1, exclusive_mask: 1 << 21, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 23, name: "FRA_firepower_kills", cost_days: 70, prereq_any: 0, prereq_all: 1 << 21, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 24, name: "FRA_infantry_artillery_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 23, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 25, name: "FRA_heavy_armor_focus", cost_days: 70, prereq_any: (1 << 22) | (1 << 24), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 26, name: "FRA_army_reform", cost_days: 70, prereq_any: (1 << 19) | (1 << 25), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    // Armée de l'Air & Marine Nationale
    FocusDef { id: 27, name: "FRA_air_focus", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 28, name: "FRA_fighter_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 27, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 29, name: "FRA_air_doctrine_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 28, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 30, name: "FRA_marine_nationale", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 31, name: "FRA_free_france_appeal", cost_days: 35, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
];

/// Real USA 32-Focus DAG (Man the Guns `common/national_focus/usa.txt` + `USA_historical_strategy_plan.txt`).
pub const USA_FOCUSES: [FocusDef; NUM_FOCUSES] = [
    // New Deal -> Steps down Great Depression 3 -> 2 -> 1 -> 0 (exact 70d MtG costs!)
    FocusDef { id: 0, name: "USA_continue_the_new_deal", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 1, name: "USA_wpa", cost_days: 70, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 2, name: "USA_agricultural_adjustment_act", cost_days: 70, prereq_any: 0, prereq_all: 1 << 1, exclusive_mask: 0, require_war: false, min_year_tenths: 19370 },
    FocusDef { id: 3, name: "USA_fair_labour_standards_act", cost_days: 70, prereq_any: 0, prereq_all: 1 << 2, exclusive_mask: 0, require_war: false, min_year_tenths: 19380 },
    FocusDef { id: 4, name: "USA_federal_housing_act", cost_days: 70, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 0, require_war: false, min_year_tenths: 19390 },
    FocusDef { id: 5, name: "USA_office_of_scientific_research", cost_days: 70, prereq_any: 0, prereq_all: 1 << 1, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    // Neutrality -> Arsenal of Democracy -> The Giant Wakes & Lend-Lease Act!
    FocusDef { id: 6, name: "USA_neutrality_act", cost_days: 70, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 7, name: "USA_arsenal_of_democracy", cost_days: 70, prereq_any: 0, prereq_all: 1 << 6, exclusive_mask: 0, require_war: false, min_year_tenths: 19395 },
    FocusDef { id: 8, name: "USA_military_construction", cost_days: 70, prereq_any: 0, prereq_all: 1 << 7, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 9, name: "USA_USACE_projects", cost_days: 70, prereq_any: 0, prereq_all: 1 << 8, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 10, name: "USA_the_giant_wakes", cost_days: 70, prereq_any: 0, prereq_all: 1 << 7, exclusive_mask: 0, require_war: false, min_year_tenths: 19405 },
    FocusDef { id: 11, name: "USA_lend_lease_act", cost_days: 70, prereq_any: 0, prereq_all: 1 << 6, exclusive_mask: 0, require_war: false, min_year_tenths: 19402 },
    FocusDef { id: 12, name: "USA_scientist_haven", cost_days: 70, prereq_any: 0, prereq_all: 1 << 7, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 13, name: "USA_rubber_reserve_company", cost_days: 70, prereq_any: 0, prereq_all: 1 << 7, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 14, name: "USA_wartime_industry", cost_days: 70, prereq_any: 0, prereq_all: 1 << 10, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    FocusDef { id: 15, name: "USA_manhattan_project", cost_days: 70, prereq_any: 0, prereq_all: 1 << 12, exclusive_mask: 0, require_war: true, min_year_tenths: 19415 },
    // War Department, Two-Ocean Navy & Liberty Ships
    FocusDef { id: 16, name: "USA_war_department", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 17, name: "USA_two_ocean_navy_act", cost_days: 70, prereq_any: 0, prereq_all: 1 << 16, exclusive_mask: 0, require_war: false, min_year_tenths: 19395 },
    FocusDef { id: 18, name: "USA_maritime_commission", cost_days: 70, prereq_any: 0, prereq_all: 1 << 17, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 19, name: "USA_liberty_ships", cost_days: 70, prereq_any: 0, prereq_all: 1 << 18, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 20, name: "USA_escort_effort", cost_days: 70, prereq_any: 0, prereq_all: 1 << 17, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    // War Plans, Selective Training & US Army / USAAF
    FocusDef { id: 21, name: "USA_war_plans_division", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 22, name: "USA_intervention_in_europe", cost_days: 70, prereq_any: 0, prereq_all: 1 << 21, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 23, name: "USA_war_plan_black", cost_days: 70, prereq_any: 0, prereq_all: 1 << 22, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 24, name: "USA_destroyers_for_bases", cost_days: 70, prereq_any: 0, prereq_all: 1 << 23, exclusive_mask: 0, require_war: false, min_year_tenths: 19405 },
    FocusDef { id: 25, name: "USA_selective_training_act", cost_days: 70, prereq_any: 0, prereq_all: 1 << 16, exclusive_mask: 0, require_war: false, min_year_tenths: 19400 },
    FocusDef { id: 26, name: "USA_louisiana_maneuvers", cost_days: 70, prereq_any: 0, prereq_all: 1 << 25, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 27, name: "USA_tank_experiments", cost_days: 70, prereq_any: 0, prereq_all: 1 << 25, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 28, name: "USA_superior_firepower_army", cost_days: 70, prereq_any: 0, prereq_all: 1 << 26, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 29, name: "USA_air_war_plans_division", cost_days: 70, prereq_any: 0, prereq_all: 1 << 16, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 30, name: "USA_strategic_bombing_and_escorts", cost_days: 70, prereq_any: 0, prereq_all: 1 << 29, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 31, name: "USA_combined_bomber_offensive", cost_days: 70, prereq_any: 0, prereq_all: 1 << 30, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
];

/// Exact Vanilla `common/national_focus/generic.txt` 32-Focus DAG for AXM & ALM Coalition Minors (70d standard!).
pub const MINOR_FOCUSES: [FocusDef; NUM_FOCUSES] = [
    FocusDef { id: 0, name: "MIN_industrial_effort", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 1, name: "MIN_construction_effort", cost_days: 70, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 2, name: "MIN_production_effort", cost_days: 70, prereq_any: 0, prereq_all: 1 << 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 3, name: "MIN_construction_effort_2", cost_days: 70, prereq_any: 0, prereq_all: 1 << 1, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 4, name: "MIN_production_effort_2", cost_days: 70, prereq_any: 0, prereq_all: 1 << 2, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 5, name: "MIN_infrastructure_effort", cost_days: 70, prereq_any: 0, prereq_all: 1 << 3, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 6, name: "MIN_infrastructure_effort_2", cost_days: 70, prereq_any: 0, prereq_all: 1 << 5, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 7, name: "MIN_production_effort_3", cost_days: 70, prereq_any: 0, prereq_all: 1 << 4, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 8, name: "MIN_construction_effort_3", cost_days: 70, prereq_any: 0, prereq_all: 1 << 5, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 9, name: "MIN_extra_tech_slot", cost_days: 70, prereq_any: 0, prereq_all: 1 << 6, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 10, name: "MIN_extra_tech_slot_2", cost_days: 70, prereq_any: 0, prereq_all: 1 << 9, exclusive_mask: 0, require_war: false, min_year_tenths: 19395 },
    FocusDef { id: 11, name: "MIN_political_effort", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 12, name: "MIN_collectivist_ethos", cost_days: 70, prereq_any: 0, prereq_all: 1 << 11, exclusive_mask: 1 << 13, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 13, name: "MIN_liberty_ethos", cost_days: 70, prereq_any: 0, prereq_all: 1 << 11, exclusive_mask: 1 << 12, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 14, name: "MIN_militarism", cost_days: 70, prereq_any: 0, prereq_all: 1 << 12, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 15, name: "MIN_deterrence", cost_days: 70, prereq_any: 0, prereq_all: 1 << 13, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 16, name: "MIN_military_youth", cost_days: 70, prereq_any: 0, prereq_all: 1 << 14, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 17, name: "MIN_why_we_fight", cost_days: 70, prereq_any: (1 << 15) | (1 << 16), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 18, name: "MIN_naval_effort", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 19, name: "MIN_secret_weapons", cost_days: 70, prereq_any: 0, prereq_all: 1 << 6, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 20, name: "MIN_ideological_fanaticism", cost_days: 70, prereq_any: 0, prereq_all: 1 << 16, exclusive_mask: 0, require_war: true, min_year_tenths: 0 },
    FocusDef { id: 21, name: "MIN_army_effort", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 22, name: "MIN_equipment_effort", cost_days: 70, prereq_any: 0, prereq_all: 1 << 21, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 23, name: "MIN_doctrine_effort", cost_days: 70, prereq_any: 0, prereq_all: 1 << 21, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 24, name: "MIN_equipment_effort_2", cost_days: 70, prereq_any: 0, prereq_all: 1 << 22, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 25, name: "MIN_armor_effort", cost_days: 70, prereq_any: 0, prereq_all: 1 << 22, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 26, name: "MIN_special_forces", cost_days: 70, prereq_any: 0, prereq_all: 1 << 23, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 27, name: "MIN_aviation_effort", cost_days: 70, prereq_any: 0, prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 28, name: "MIN_fighter_focus", cost_days: 70, prereq_any: 0, prereq_all: 1 << 27, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 29, name: "MIN_cas_effort", cost_days: 70, prereq_any: 0, prereq_all: 1 << 27, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 30, name: "MIN_aviation_effort_2", cost_days: 70, prereq_any: (1 << 28) | (1 << 29), prereq_all: 0, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
    FocusDef { id: 31, name: "MIN_technology_sharing", cost_days: 70, prereq_any: 0, prereq_all: 1 << 17, exclusive_mask: 0, require_war: false, min_year_tenths: 0 },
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
    /// Focus tree selector (`0=GER, 1=SOV, 2=ITA, 3=ENG, 4=FRA, 5=USA, 6=MINOR`).
    pub focus_tree_id: u8,
    /// Cumulative naval dockyards granted by completed national focuses (synced into `NavalState`).
    pub focus_dockyards_granted: f32,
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
    /// HOI4 Economic Isolation (`2 = undisturbed_isolation`, `1 = isolation`, `0 = normal`; USA starts at `2` in 1936!).
    pub isolation_level: u8,
    /// HOI4 USA Great Depression tier (`3 = great_depression`, `2 = _2`, `1 = _3`, `0 = removed` via New Deal!).
    pub great_depression_level: u8,
    /// HOI4 `FRA_disjointed_government` (`-0.80 PP/d`, `-50%` surrender limit -> `30%`; removed ONLY by `FRA_defensive_stratagems`!).
    pub fra_disjointed_gov: bool,
    /// HOI4 `FRA_victors_of_wwi` (`+75%` land doctrine XP cost = `175`, org debuff; removed ONLY by `FRA_army_reform`!).
    pub fra_victors_wwi: bool,
    /// HOI4 multiplicative `conscription_factor` (e.g. ENG `0.70` War to End All Wars, FRA `0.75` Full Employment).
    pub conscription_factor: f32,
    /// Real HOI4 `_generic_decisions.txt` `women_in_the_workforce` (`+3%` recruitable pop when Total Mob active!).
    pub women_in_workforce: bool,
    /// Real HOI4 timed decisions (`war_bonds`: `-15%` CG factor 180d; `improved_worker_conditions`: `+15%` CG factor 180d).
    pub war_bonds_days: u16,
    pub worker_cond_days: u16,
    /// Cooldown timers (in days) for real HOI4 decisions `0..8`.
    pub decision_cd_days: [u16; 8],
    /// One-shot real nation decision flags (prevent duplicate enactment).
    pub guns_before_butter: bool,
    pub westwall_built: bool,
    pub ita_missiolini_done: bool,
    pub usa_arsenal_dec_done: bool,
    pub eng_imperial_conf_done: bool,
    pub fra_us_arms_done: bool,
    /// Track whether ENG removed `ENG_the_war_to_end_all_wars` (focus #14 or war entry).
    pub eng_war_debuff_removed: bool,

    // Focus-granted permanent national spirit modifiers (HOI4 v1.20.1 `spirit_cg_delta` = multiplicative `consumer_goods_factor`!)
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
            focus_tree_id: 0,
            focus_dockyards_granted: 0.0,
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
            isolation_level: 0,
            great_depression_level: 0,
            fra_disjointed_gov: false,
            fra_victors_wwi: false,
            conscription_factor: 1.0,
            women_in_workforce: false,
            war_bonds_days: 0,
            worker_cond_days: 0,
            decision_cd_days: [0; 8],
            guns_before_butter: false,
            westwall_built: false,
            ita_missiolini_done: false,
            usa_arsenal_dec_done: false,
            eng_imperial_conf_done: false,
            fra_us_arms_done: false,
            eng_war_debuff_removed: true,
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

    #[inline]
    pub fn focus_tree_by_id(tree_id: u8) -> &'static [FocusDef; NUM_FOCUSES] {
        match tree_id {
            0 => &GER_FOCUSES,
            1 => &SOV_FOCUSES,
            2 => &ITA_FOCUSES,
            3 => &ENG_FOCUSES,
            4 => &FRA_FOCUSES,
            5 => &USA_FOCUSES,
            _ => &MINOR_FOCUSES,
        }
    }

    #[inline]
    pub fn my_focus_tree(&self) -> &'static [FocusDef; NUM_FOCUSES] {
        Self::focus_tree_by_id(self.focus_tree_id)
    }

    pub fn init_for_scenario(country: CountryId, start_date: &str) -> Self {
        Self::init_for_scenario_v5(country, start_date, false)
    }

    pub fn init_for_scenario_v5(country: CountryId, start_date: &str, is_8nation: bool) -> Self {
        let start_year: u16 = start_date
            .split('-')
            .next()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(1939);
        let tree_id: u8 = if is_8nation {
            match country {
                NATION_GER => 0,
                NATION_ITA => 2,
                NATION_ENG => 3,
                NATION_FRA => 4,
                NATION_USA => 5,
                NATION_SOV => 1,
                _ => 6, // AXM & ALM
            }
        } else if country == COUNTRY_GER {
            0
        } else {
            1
        };
        let _is_ger = tree_id == 0;
        let mut g = Self::default();
        g.focus_tree_id = tree_id;

        if start_year <= 1936 {
            // Exact HOI4 v1.20.1 + Magna Europa Feb 1936 country starts (from `history/countries/*.txt` & `common/ideas/*.txt`!)
            g.tech_done_mask = (1u64 << 24) | (1u64 << 28); // Inf I + Art I
            match tree_id {
                0 => {
                    // GER (`GER - Germany.txt`): 4 slots, stab=0.70, ws=0.30, Partial Mob, Limited Exports, Limited Conscription.
                    // Starts with `GER_army_modifier` (+5% org), `GER_mefo_bills_modifier` (handled in `major_mechanics.rs`).
                    g.focus_done_mask = if is_8nation { 0 } else { 1 << 0 };
                    g.num_research_slots = 4;
                    g.pp = 40.0;
                    g.stability = 0.70;
                    g.war_support = 0.30;
                    g.econ_law = 2; // partial_economic_mobilisation
                    g.trade_law = 2; // limited_exports
                    g.conscription_law = 1; // limited_conscription
                    g.spirit_max_org = 0.05; // GER_army_modifier
                    g.purge_level = 0;
                }
                2 => {
                    // ITA (`ITA - Italy.txt`): 4 slots, stab=0.60, ws=0.65, Partial Mob, Limited Exports, Limited Conscription.
                    // Starts with BBA `ITA_military_industry_dynamic_modifier` (-10% output/-10% eff cap) & `ITA_regio_esercito` (-10% org)!
                    g.focus_done_mask = 0;
                    g.num_research_slots = 4;
                    g.pp = 35.0;
                    g.stability = 0.60;
                    g.war_support = 0.65;
                    g.econ_law = 2;
                    g.trade_law = 2;
                    g.conscription_law = 1;
                    g.spirit_civ_speed = 0.05; // ITA_ricostruzione_industriale
                    g.spirit_factory_output = -0.10; // ITA_military_industry
                    g.spirit_eff_cap = -0.10;
                    g.spirit_max_org = -0.10; // ITA_regio_esercito
                }
                3 => {
                    // ENG (`ENG - Britain.txt`): 4 slots, stab=0.60, ws=0.10, Civilian Econ, Export Focus, Volunteer Only.
                    // Starts with `ENG_the_war_to_end_all_wars` (`conscription_factor = -0.30` -> `0.70`!).
                    g.focus_done_mask = 0;
                    g.num_research_slots = 4;
                    g.pp = 50.0;
                    g.stability = 0.60;
                    g.war_support = 0.10;
                    g.econ_law = 0;
                    g.trade_law = 1;
                    g.conscription_law = 0;
                    g.conscription_factor = 0.70; // ENG_the_war_to_end_all_wars (-30%)
                    g.eng_war_debuff_removed = false;
                }
                4 => {
                    // FRA (`FRA - France.txt`): 3 slots, stab=0.45, ws=0.10, Civilian Econ, Export Focus, Limited Conscription.
                    // Starts with `FRA_disjointed_government` (-0.80 PP/d, 30% surrender limit),
                    // `FRA_victors_of_wwi` (+75% land doctrine cost, -10% org_rec, -6% org), `FRA_full_employment` (-25% conscription_factor)!
                    g.focus_done_mask = 0;
                    g.num_research_slots = 3;
                    g.pp = 20.0;
                    g.stability = 0.45;
                    g.war_support = 0.10;
                    g.econ_law = 0;
                    g.trade_law = 1;
                    g.conscription_law = 1;
                    g.fra_disjointed_gov = true;
                    g.fra_victors_wwi = true;
                    g.conscription_factor = 0.75; // FRA_full_employment (-25%)
                    g.spirit_org_rec = -0.10;
                    g.spirit_max_org = -0.06;
                }
                5 => {
                    // USA (`USA - USA.txt`): 4 slots, stab=0.75, ws=0.0, `undisturbed_isolation` (50% CG, -50% build speed),
                    // `great_depression` (+60% CG factor, -1.0 PP/d, -50% conscription_factor), Free Trade, Volunteer Only!
                    g.focus_done_mask = 0;
                    g.num_research_slots = 4;
                    g.pp = 35.0;
                    g.stability = 0.75;
                    g.war_support = 0.0;
                    g.econ_law = 0;
                    g.trade_law = 0; // Free Trade
                    g.conscription_law = 0;
                    g.isolation_level = 2; // undisturbed_isolation
                    g.great_depression_level = 3; // great_depression
                    g.conscription_factor = 1.0;
                }
                6 => {
                    // AXM / ALM Coalition Minors: 3 research slots, Early Mob, Export Focus, Limited Conscription
                    g.focus_done_mask = 0;
                    g.num_research_slots = 3;
                    g.pp = 30.0;
                    g.stability = 0.60;
                    g.war_support = 0.30;
                    g.econ_law = 1;
                    g.trade_law = 1;
                    g.conscription_law = 1;
                }
                _ => {
                    // SOV (`SOV - Soviet union.txt`): 3 slots, stab=0.50, ws=0.30, Civilian Econ, Export Focus, Limited Conscription,
                    // `SOV_politicized_military` (purge_level=3), `trotskyite_plot_nsb` (-0.15 PP/d), `SOV_second_five_year_plan` (+0.15 CG factor)!
                    g.focus_done_mask = if is_8nation { 0 } else { 1 << 0 };
                    g.num_research_slots = 3;
                    g.pp = 20.0;
                    g.stability = 0.50;
                    g.war_support = 0.30;
                    g.econ_law = 0;
                    g.trade_law = 1;
                    g.conscription_law = 1;
                    g.purge_level = 3;
                    g.spirit_pp_daily = -0.15; // trotskyite_plot_nsb
                    g.spirit_cg_delta = 0.15;  // SOV_second_five_year_plan until finished
                }
            }
        } else if start_year <= 1939 {
            // 1939 Poland / Fall Weiss start
            let mut tm = (1u64 << 0) | (1u64 << 1) | (1u64 << 10) | (1u64 << 11) | (1u64 << 13)
                | (1u64 << 17) | (1u64 << 18) | (1u64 << 21) | (1u64 << 22)
                | (1u64 << 24) | (1u64 << 25) | (1u64 << 28) | (1u64 << 29) | (1u64 << 31) | (1u64 << 33);
            match tree_id {
                0 => {
                    tm |= (1u64 << 4) | (1u64 << 5) | (1u64 << 35);
                    g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 7) | (1 << 11) | (1 << 16) | (1 << 17) | (1 << 18) | (1 << 19) | (1 << 20) | (1 << 24) | (1 << 25) | (1 << 29);
                    g.num_research_slots = 4;
                    g.econ_law = 3;
                    g.trade_law = 2;
                    g.conscription_law = 2;
                    g.stability = 0.85;
                    g.war_support = 0.85;
                    g.land_doctrine = 3;
                    g.air_doctrine = 2;
                }
                2 => {
                    tm |= (1u64 << 7) | (1u64 << 8);
                    g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 13) | (1 << 14) | (1 << 15) | (1 << 17) | (1 << 21);
                    g.num_research_slots = 4;
                    g.econ_law = 2;
                    g.trade_law = 2;
                    g.conscription_law = 1;
                    g.stability = 0.68;
                    g.war_support = 0.70;
                    g.land_doctrine = 2;
                    g.air_doctrine = 1;
                }
                3 => {
                    tm |= (1u64 << 7) | (1u64 << 8);
                    g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 25);
                    g.num_research_slots = 4;
                    g.econ_law = 2;
                    g.trade_law = 1;
                    g.conscription_law = 1;
                    g.stability = 0.72;
                    g.war_support = 0.65;
                    g.land_doctrine = 2;
                    g.air_doctrine = 2;
                }
                4 => {
                    tm |= (1u64 << 7) | (1u64 << 8);
                    g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 21);
                    g.num_research_slots = 4;
                    g.econ_law = 2;
                    g.trade_law = 1;
                    g.conscription_law = 1;
                    g.fra_disjointed_gov = true;
                    g.fra_victors_wwi = true;
                    g.conscription_factor = 0.75;
                    g.stability = 0.50;
                    g.war_support = 0.50;
                    g.land_doctrine = 2;
                    g.air_doctrine = 1;
                }
                5 => {
                    tm |= (1u64 << 7) | (1u64 << 8);
                    g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 6) | (1 << 16);
                    g.num_research_slots = 4;
                    g.econ_law = 0;
                    g.trade_law = 0;
                    g.conscription_law = 0;
                    g.isolation_level = 2;
                    g.great_depression_level = 1;
                    g.stability = 0.78;
                    g.war_support = 0.25;
                    g.land_doctrine = 1;
                    g.air_doctrine = 1;
                }
                6 => {
                    tm |= (1u64 << 7) | (1u64 << 8);
                    g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 2);
                    g.num_research_slots = 3;
                    g.econ_law = 2;
                    g.trade_law = 1;
                    g.conscription_law = 1;
                    g.stability = 0.65;
                    g.war_support = 0.60;
                    g.land_doctrine = 2;
                    g.air_doctrine = 1;
                }
                _ => {
                    tm |= (1u64 << 7) | (1u64 << 8);
                    g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 14) | (1 << 15) | (1 << 16) | (1 << 17) | (1 << 23);
                    g.num_research_slots = 4;
                    g.econ_law = 2;
                    g.trade_law = 1;
                    g.conscription_law = 1;
                    g.purge_level = 1;
                    g.stability = 0.65;
                    g.war_support = 0.60;
                    g.land_doctrine = 2;
                    g.air_doctrine = 1;
                }
            }
            g.tech_done_mask = tm;
            g.pp = 80.0;
        } else {
            // 1941 Barbarossa start (exact per-nation tree_id parity — no Soviet bit leakage onto USA/ENG/ITA/FRA/minors!)
            let mut tm = (1u64 << 0) | (1u64 << 1) | (1u64 << 2)
                | (1u64 << 10) | (1u64 << 11) | (1u64 << 12) | (1u64 << 13) | (1u64 << 15)
                | (1u64 << 17) | (1u64 << 18) | (1u64 << 19) | (1u64 << 21) | (1u64 << 22)
                | (1u64 << 24) | (1u64 << 25) | (1u64 << 28) | (1u64 << 29)
                | (1u64 << 31) | (1u64 << 33) | (1u64 << 35) | (1u64 << 38) | (1u64 << 39);
            match tree_id {
                0 => {
                    // GER 1941
                    tm |= (1u64 << 4) | (1u64 << 5);
                    g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8)
                        | (1 << 10) | (1 << 11) | (1 << 12) | (1 << 13) | (1 << 16) | (1 << 17) | (1 << 18)
                        | (1 << 19) | (1 << 20) | (1 << 21) | (1 << 22) | (1 << 24) | (1 << 25) | (1 << 26)
                        | (1 << 29) | (1 << 30);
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
                }
                2 => {
                    // ITA 1941
                    tm |= (1u64 << 7) | (1u64 << 8);
                    g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 9)
                        | (1 << 10) | (1 << 11) | (1 << 13) | (1 << 14) | (1 << 15) | (1 << 17) | (1 << 19)
                        | (1 << 21) | (1 << 22) | (1 << 27);
                    g.num_research_slots = 5;
                    g.econ_law = 3;
                    g.trade_law = 2;
                    g.conscription_law = 2;
                    g.advisors_mask = 0b010;
                    g.agency_level = 1;
                    g.stability = 0.65;
                    g.war_support = 0.72;
                    g.land_doctrine = 3;
                    g.air_doctrine = 2;
                }
                3 => {
                    // ENG 1941 (Churchill, Shadow Scheme, RAF Fighter Command, Ultra)
                    tm |= (1u64 << 7) | (1u64 << 8);
                    g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 6) | (1 << 11)
                        | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 17) | (1 << 25) | (1 << 26) | (1 << 27) | (1 << 28);
                    g.num_research_slots = 5;
                    g.econ_law = 3;
                    g.trade_law = 2;
                    g.conscription_law = 2;
                    g.advisors_mask = 0b010;
                    g.agency_level = 1;
                    g.stability = 0.75;
                    g.war_support = 0.82;
                    g.land_doctrine = 3;
                    g.air_doctrine = 3;
                }
                4 => {
                    // FRA 1941 (capitulated/Vichy in historical 1941 save)
                    tm |= (1u64 << 7) | (1u64 << 8);
                    g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14) | (1 << 21);
                    g.num_research_slots = 4;
                    g.econ_law = 2;
                    g.trade_law = 2;
                    g.conscription_law = 2;
                    g.stability = 0.50;
                    g.war_support = 0.55;
                    g.land_doctrine = 2;
                    g.air_doctrine = 1;
                }
                5 => {
                    // USA 1941 (pre-Pearl Harbor: Depression lifted, Arsenal & Lend-Lease passed!)
                    tm |= (1u64 << 7) | (1u64 << 8);
                    g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 11) | (1 << 16) | (1 << 17);
                    g.num_research_slots = 5;
                    g.econ_law = 2; // Partial Mob
                    g.isolation_level = 0;
                    g.great_depression_level = 0;
                    g.trade_law = 1;
                    g.conscription_law = 1;
                    g.advisors_mask = 0b001;
                    g.agency_level = 1;
                    g.stability = 0.82;
                    g.war_support = 0.45;
                    g.land_doctrine = 2;
                    g.air_doctrine = 2;
                }
                6 => {
                    // AXM / ALM Coalition Minors 1941
                    tm |= (1u64 << 7) | (1u64 << 8);
                    g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 11) | (1 << 21);
                    g.num_research_slots = 4;
                    g.econ_law = 3;
                    g.trade_law = 2;
                    g.conscription_law = 2;
                    g.advisors_mask = 0b010;
                    g.stability = 0.65;
                    g.war_support = 0.65;
                    g.land_doctrine = 2;
                    g.air_doctrine = 1;
                }
                _ => {
                    // SOV (tree_id == 1) & Legacy non-GER 1941
                    tm |= (1u64 << 7) | (1u64 << 8);
                    g.focus_done_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 6) | (1 << 8)
                        | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 14) | (1 << 15) | (1 << 16) | (1 << 17)
                        | (1 << 18) | (1 << 19) | (1 << 20) | (1 << 22) | (1 << 23) | (1 << 29);
                    g.num_research_slots = 5;
                    g.econ_law = 3;
                    g.trade_law = 2;
                    g.conscription_law = 2;
                    g.advisors_mask = 0b010;
                    g.agency_level = 1;
                    g.stability = 0.68;
                    g.war_support = 0.55;
                    g.land_doctrine = 3;
                    g.air_doctrine = 2;
                    g.purge_level = 1;
                }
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

    /// Exact HOI4 v1.20.1 Consumer Goods expected value from Economy Law / Isolation (`_economic.txt`).
    pub fn consumer_goods_expected(&self) -> f32 {
        if self.isolation_level >= 2 {
            return 0.50; // undisturbed_isolation
        }
        if self.isolation_level == 1 {
            return 0.40; // isolation
        }
        match self.econ_law {
            0 => 0.35, // civilian_economy
            1 => 0.30, // low_economic_mobilisation
            2 => 0.25, // partial_economic_mobilisation
            3 => 0.20, // war_economy
            _ => 0.15, // tot_economic_mobilisation
        }
    }

    pub fn consumer_goods_ratio(&self) -> f32 {
        self.consumer_goods_ratio_with_extra_factor(0.0)
    }

    /// Exact HOI4 v1.20.1 multiplicative Consumer Goods ratio (`expected * (1.0 + sum(cg_factor))`).
    pub fn consumer_goods_ratio_with_extra_factor(&self, extra_cg_factor: f32) -> f32 {
        let base_expected = self.consumer_goods_expected();
        let stab_fac = if self.stability >= 0.50 {
            -(self.stability - 0.50) * 0.40
        } else {
            (0.50 - self.stability) * 0.40
        };
        let dep_fac = match self.great_depression_level {
            3 => 0.60,
            2 => 0.50,
            1 => 0.35,
            _ => 0.0,
        };
        let wb_fac = if self.war_bonds_days > 0 { -0.15 } else { 0.0 };
        let wc_fac = if self.worker_cond_days > 0 { 0.15 } else { 0.0 };
        let total_factor = (1.0 + stab_fac + dep_fac + self.spirit_cg_delta + wb_fac + wc_fac + extra_cg_factor)
            .clamp(0.30, 2.50);
        (base_expected * total_factor).clamp(0.10, 0.90)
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
        (0.50 + mt * 0.10 + self.spirit_eff_cap).clamp(0.40, 1.15)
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
            3 => -0.10,
            4 => -0.30,
            _ => 0.0,
        };
        let stab = (self.stability - 0.50) * 0.30;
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
        let econ_spec = if self.isolation_level >= 2 && (k == 0 || k == 1) {
            -0.50
        } else if self.isolation_level == 1 && (k == 0 || k == 1) {
            -0.40
        } else {
            match (self.econ_law, k) {
                (0, 0) | (0, 1) => -0.30,
                (1, 0) | (1, 1) => -0.10,
                (2, 1) => 0.10,
                (3, 1) => 0.20,
                (4, 1) => 0.30,
                _ => 0.0,
            }
        };
        let adv = if k == 0 || k == 2 || k == 3 {
            if (self.advisors_mask & 1) != 0 { 0.10 } else { 0.0 }
        } else if k == 1 {
            if (self.advisors_mask & 2) != 0 { 0.10 } else { 0.0 }
        } else {
            0.0
        };
        let sp = self.spirit_build_speed
            + if k == 0 { self.spirit_civ_speed } else if k == 1 { self.spirit_mil_speed } else { 0.0 };
        (1.0 + ctech + trade + consc + econ_spec + adv + sp).clamp(0.25, 2.30)
    }

    /// Research Speed Bonus (Computing Techs + Free Trade/Export/Limited + Stability + Focus Spirits).
    pub fn research_speed_bonus(&self) -> f32 {
        let mut b = self.spirit_res_speed;
        if self.has_tech(17) { b += 0.02; }
        if self.has_tech(18) { b += 0.04; }
        if self.has_tech(19) { b += 0.06; }
        if self.has_tech(20) { b += 0.08; }
        b += match self.trade_law {
            0 => 0.10,
            1 => 0.05,
            2 => 0.01,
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

    /// Recruitable population fraction from Conscription Law + Total Mob penalty + Women in Workforce + HOI4 `conscription_factor`!
    pub fn recruitable_pop_ratio(&self) -> f32 {
        let base = match self.conscription_law {
            0 => 0.015,
            1 => 0.025,
            2 => 0.050,
            3 => 0.100,
            _ => 0.200,
        };
        let tm_pen = if self.econ_law == 4 { -0.03 } else { 0.0 };
        let women_add = if self.women_in_workforce && self.econ_law == 4 { 0.03 } else { 0.0 };
        let victors_pen = if self.fra_victors_wwi { -0.003 } else { 0.0 };
        let dep_fac = match self.great_depression_level {
            3 => 0.50,
            2 => 0.60,
            1 => 0.80,
            _ => 1.00,
        };
        let raw = (base + tm_pen + women_add + victors_pen + self.spirit_recruit_pop).max(0.005);
        (raw * self.conscription_factor * dep_fac).clamp(0.004, 0.25)
    }

    #[inline]
    pub fn is_authoritarian(&self, country: CountryId, is_8nation: bool) -> bool {
        if is_8nation {
            matches!(country, NATION_GER | NATION_ITA | NATION_AXM | NATION_SOV)
        } else {
            country == COUNTRY_GER || country == COUNTRY_COMINTERN
        }
    }

    #[inline]
    pub fn land_doctrine_xp_cost(&self) -> f32 {
        if self.fra_victors_wwi { 175.0 } else { 100.0 }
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

    /// Compute live coupled combat modifiers combining Focuses + Techs + Doctrines + Purge (exact HOI4: no global warehouse buffs or global magic forts!).
    pub fn derived_combat_mods(&self, _econ: &EconomyState) -> DerivedCombatMods {
        let (sr, hr, dr, ar, pr) = self.raw_combat_scalars();
        let purge_pen = (self.purge_level as f32) * 0.06; // up to -18% org & -15% attack until purged!
        let aa_t = (33..35).filter(|&i| self.has_tech(i)).count() as f32;

        let doc = self.land_doctrine as f32;
        let decrypt = (self.agency_level as f32) * 0.025
            + if self.has_tech(22) { 0.03 } else { 0.0 }
            + if self.has_tech(23) { 0.05 } else { 0.0 };

        DerivedCombatMods {
            soft_attack_mult: ((sr / self.base_soft_ref) * (1.0 - purge_pen * 0.8))
                .clamp(0.55, 2.25),
            hard_attack_mult: ((hr / self.base_hard_ref) * (1.0 - purge_pen * 0.8))
                .clamp(0.55, 2.50),
            defense_mult: ((dr / self.base_def_ref) * (1.0 + (self.war_support - 0.50).max(0.0) * 0.12))
                .clamp(0.60, 2.15),
            breakthrough_mult: ((sr / self.base_soft_ref) * (1.0 + doc * 0.03 + self.spirit_armor_atk))
                .clamp(0.60, 2.35),
            armor_mult: (ar / self.base_arm_ref).clamp(0.75, 2.40),
            piercing_mult: (pr / self.base_pierce_ref).clamp(0.75, 2.80),
            max_org_mult: (1.0 + doc * 0.035 + self.spirit_max_org - purge_pen).clamp(0.70, 1.65),
            org_recovery_mult: (1.0 + doc * 0.025 + self.spirit_org_rec - purge_pen * 0.5).clamp(0.70, 1.65),
            reinforce_rate_add: (if self.has_tech(21) { 0.04 } else { 0.0 }) + self.spirit_reinforce,
            decryption_combat_bonus: decrypt.clamp(0.0, 0.18),
            // Exact HOI4: forts ONLY apply on the physical province where they are built (read via `buildings.effective_fort(pid)` in `combat.rs`)!
            fort_extra_lvl: 0.0,
            // Tech baseline; real per-division AA power is computed directly from `DynamicTemplate.aa_power` in `combat.rs`!
            aa_cas_mitigation: (0.08 * aa_t).clamp(0.0, 0.25),
            aa_air_pen_mitigation: (0.06 * aa_t).clamp(0.0, 0.20),
        }
    }

    /// Compute live coupled air modifiers combining Fighter/CAS Techs + Air Doctrine + SEPARATED Radar & State-AA!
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
            radar_detection_bonus: (radar_tech + econ.radar_total * 0.015).clamp(0.0, 0.35),
            state_aa_shootdown: (econ.static_aa_total * 0.015 * (1.0 + 0.3 * aa_t)).clamp(0.0, 0.35),
        }
    }

    /// Write legal National Focus action mask (`[NUM_FOCUSES]`, `1` = legal to select right now).
    pub fn write_focus_mask(
        &self,
        _country: CountryId,
        war_active: bool,
        cur_year: f32,
        out: &mut [u8],
    ) {
        let tree = self.my_focus_tree();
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
            let yr_ok = f.min_year_tenths == 0 || year_t >= f.min_year_tenths;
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

    /// Write legal PP Law / Cabinet Advisor / Intel Agency / Doctrine / Emergency Conversion mask (`[NUM_DECISIONS]`).
    /// Exact HOI4 `_economic.txt` & `_manpower.txt` ideology, war-support, isolation & Victors-of-WWI gates!
    pub fn write_decision_mask_v5(
        &self,
        econ: &EconomyState,
        country: CountryId,
        war_active: bool,
        is_8nation: bool,
        out: &mut [u8],
    ) {
        for x in out.iter_mut().take(NUM_DECISIONS) {
            *x = 0;
        }
        out[0] = 1; // 0 = Save PP / Wait is always legal!
        let auth = self.is_authoritarian(country, is_8nation);

        // 1..=4: Economy Laws (150 PP, exact HOI4 `_economic.txt` gates!)
        if self.pp >= 150.0 {
            if self.isolation_level == 0 {
                if self.econ_law < 1 && (war_active || self.war_support >= 0.15) { out[1] = 1; }
                if self.econ_law < 2 && (war_active || self.war_support >= 0.25) { out[2] = 1; }
                if self.econ_law < 3 && self.war_support >= 0.50 && (auth || war_active) { out[3] = 1; }
                if self.econ_law < 4 && war_active && self.war_support >= 0.80 { out[4] = 1; }
            }

            // 5..=8: Trade Laws (150 PP, exact HOI4 `_economic.txt` gates!)
            if self.trade_law != 0 { out[5] = 1; }
            if self.trade_law != 1 { out[6] = 1; }
            if self.trade_law != 2 && (war_active || (auth && self.econ_law >= 2)) { out[7] = 1; }
            if self.trade_law != 3 && war_active && auth && self.econ_law >= 3 { out[8] = 1; }

            // 9..=12: Conscription Laws (150 PP, exact HOI4 `_manpower.txt` gates!)
            if self.conscription_law < 1 && self.isolation_level < 2 && (war_active || self.war_support >= 0.10) {
                out[9] = 1;
            }
            if self.conscription_law < 2 && self.isolation_level == 0 && (auth || war_active) && self.war_support >= 0.20 {
                out[10] = 1;
            }
            if self.conscription_law < 3 && war_active && (self.war_support >= 0.60 || econ.manpower_pool < 250_000.0) {
                out[11] = 1;
            }
            if self.conscription_law < 4 && war_active && (self.war_support >= 0.70 || econ.manpower_pool < 150_000.0) {
                out[12] = 1;
            }

            // 13..=15: Cabinet Advisors (150 PP each, one-time hire)
            if (self.advisors_mask & 1) == 0 { out[13] = 1; }
            if (self.advisors_mask & 2) == 0 { out[14] = 1; }
            if (self.advisors_mask & 4) == 0 { out[15] = 1; }
        }

        // 16: Intelligence Agency / Cryptology Upgrade (120 PP, up to level 3)
        if self.pp >= 120.0 && self.agency_level < 3 {
            out[16] = 1;
        }
        // 17: Land Doctrine (`100` Army XP, or `175` for FRA under `FRA_victors_of_wwi`!)
        if self.army_xp >= self.land_doctrine_xp_cost() && self.land_doctrine < 8 {
            out[17] = 1;
        }
        // 18: Air Doctrine (100 Air XP, up to level 6)
        if self.air_xp >= 100.0 && self.air_doctrine < 6 {
            out[18] = 1;
        }
        // 19: Emergency CIV->MIL Conversion (`emergency_factory_conversion_defensive`)
        let used_slots = (econ.civ_factories + econ.mil_factories) as f32 + econ.built_synth;
        let slot_util = used_slots / econ.max_building_slots.max(1.0);
        let acute_crisis = econ.inf_eq_ic < 12_000.0 && econ.mil_factories < 180;
        if war_active && self.pp >= 50.0 && econ.civ_factories >= 25 && econ.built_civ >= 2.0 && (slot_util >= 0.88 || acute_crisis) {
            out[19] = 1;
        }
    }

    pub fn write_decision_mask(&self, econ: &EconomyState, war_active: bool, out: &mut [u8]) {
        let cid = match self.focus_tree_id {
            0 => NATION_GER,
            2 => NATION_ITA,
            3 => NATION_ENG,
            4 => NATION_FRA,
            5 => NATION_USA,
            1 => NATION_SOV,
            _ => NATION_ALM,
        };
        self.write_decision_mask_v5(econ, cid, war_active, true, out);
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

    pub fn try_enact_decision_v5(
        &mut self,
        econ: &mut EconomyState,
        country: CountryId,
        decision_id: u8,
        war_active: bool,
        is_8nation: bool,
    ) -> bool {
        let did = decision_id as usize;
        if did == 0 || did >= NUM_DECISIONS {
            return false;
        }
        let mut mask = [0u8; NUM_DECISIONS];
        self.write_decision_mask_v5(econ, country, war_active, is_8nation, &mut mask);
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
            17 => { self.army_xp -= self.land_doctrine_xp_cost(); self.land_doctrine += 1; }
            18 => { self.air_xp -= 100.0; self.air_doctrine += 1; }
            19 => {
                self.pp -= 50.0;
                econ.pending_civ_to_mil = econ.pending_civ_to_mil.saturating_add(2);
                econ.built_civ = (econ.built_civ - 2.0).max(0.0);
                econ.built_mil += 2.0;
                econ.civ_factories = econ.civ_factories.saturating_sub(2);
                econ.mil_factories += 2;
            }
            _ => return false,
        }
        true
    }

    pub fn try_enact_decision(&mut self, econ: &mut EconomyState, decision_id: u8, war_active: bool) -> bool {
        let cid = match self.focus_tree_id {
            0 => NATION_GER,
            2 => NATION_ITA,
            3 => NATION_ENG,
            4 => NATION_FRA,
            5 => NATION_USA,
            1 => NATION_SOV,
            _ => NATION_ALM,
        };
        self.try_enact_decision_v5(econ, cid, decision_id, war_active, true)
    }

    /// Daily National Focus, Research Slots, PP, Army XP, Air XP & Timed Decision progression!
    /// Returns `Some(completed_focus_id)` on the exact day a focus completes so `economy.rs` can sync cross-system effects.
    pub fn tick_daily(
        &mut self,
        econ: &mut EconomyState,
        country: CountryId,
        cur_year: f32,
        active_combats: usize,
        active_planes: f32,
        is_8nation: bool,
    ) -> Option<u8> {
        self.war_bonds_days = self.war_bonds_days.saturating_sub(1);
        self.worker_cond_days = self.worker_cond_days.saturating_sub(1);
        for cd in &mut self.decision_cd_days {
            *cd = cd.saturating_sub(1);
        }

        // 1. Daily Political Power (exact HOI4 base 2.0 + Silent Workhorse +15% - active focus 1.0 - Great Depression/Disjointed Gov!)
        let sw_bonus = if (self.advisors_mask & 4) != 0 { 0.30 } else { 0.0 };
        let focus_cost = if self.active_focus.is_some() { 1.0 } else { 0.0 };
        let dep_pp_cost = match self.great_depression_level {
            3 => 1.00,
            2 => 0.65,
            1 => 0.25,
            _ => 0.0,
        };
        let fra_pp_cost = if self.fra_disjointed_gov { 0.80 } else { 0.0 };
        let stab_pp = 0.85 + 0.25 * self.stability;
        let pp_gain = (2.0 + sw_bonus + self.spirit_pp_daily) * stab_pp - focus_cost - dep_pp_cost - fra_pp_cost;
        self.pp = (self.pp + pp_gain).clamp(-50.0, 800.0);

        let axp_gain = 0.12 + (active_combats as f32 * 0.035).min(0.90);
        let airxp_gain = 0.08 + (active_planes * 0.00025).min(0.85);
        self.army_xp = (self.army_xp + axp_gain).min(500.0);
        self.air_xp = (self.air_xp + airxp_gain).min(500.0);

        // 2. Active National Focus Progression
        let mut completed_fid = None;
        if let Some(fid) = self.active_focus {
            let fdef = &self.my_focus_tree()[fid as usize];
            self.focus_progress_days += 1.0;
            if self.focus_progress_days >= fdef.cost_days as f32 {
                self.focus_done_mask |= 1u32 << (fid as usize);
                self.active_focus = None;
                self.focus_progress_days = 0.0;
                self.apply_focus_reward(econ, country, fid as usize, is_8nation);
                completed_fid = Some(fid);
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
        completed_fid
    }

    fn apply_focus_reward(&mut self, econ: &mut EconomyState, _country: CountryId, fid: usize, is_8nation: bool) {
        match self.focus_tree_id {
            0 => match fid {
                // GER (Götterdämmerung exact rewards — total +9 CIV, +6 MIL, +1 SYN, +1 Slot!)
                0 => { self.pp += 75.0; self.war_support = (self.war_support + 0.05).min(1.0); self.army_xp += 5.0; }
                1 => { econ.built_civ += 1.0; self.spirit_mil_speed += 0.10; self.research_bonuses[0] += 1; }
                2 => { econ.built_civ += 2.0; self.spirit_civ_speed += 0.08; self.spirit_cg_delta -= 0.15; self.spirit_res_extract += 0.10; self.stability = (self.stability + 0.05).min(1.0); }
                3 => { econ.built_infra += 4.0; self.spirit_build_speed += 0.05; }
                4 => { econ.built_civ += 4.0; }
                5 => { econ.built_civ += 1.0; self.spirit_res_extract += 0.15; self.research_bonuses[0] += 1; }
                6 => { econ.built_synth += 1.0; self.spirit_synth_bonus += 2.0; self.research_bonuses[0] += 1; }
                7 => { econ.built_mil += 2.0; self.spirit_mil_speed += 0.05; }
                8 => { econ.built_mil += 2.0; self.spirit_factory_output += 0.05; }
                9 => { econ.built_civ += 2.0; self.research_bonuses[0] += 1; }
                10 => { self.num_research_slots = (self.num_research_slots + 1).min(5); self.research_bonuses[1] += 1; }
                11 => { self.pp += 50.0; self.stability = (self.stability + 0.05).min(1.0); }
                12 => { self.spirit_factory_output += 0.10; self.spirit_build_speed += 0.05; self.spirit_eff_cap += 0.05; self.spirit_pp_daily -= 0.15; }
                13 => { self.war_support = (self.war_support + 0.05).min(1.0); self.spirit_pp_daily -= 0.10; }
                14 => { self.spirit_pp_daily += 0.15; }
                15 => { self.spirit_mil_speed += 0.10; self.spirit_factory_output += 0.05; self.spirit_cg_delta -= 0.15; self.spirit_recruit_pop -= 0.02; }
                16 => {
                    if !is_8nation { econ.built_civ += 6.0; econ.built_mil += 3.0; econ.manpower_pool += 300_000.0; }
                    self.pp += 75.0; self.stability = (self.stability + 0.05).min(1.0); self.war_support = (self.war_support + 0.10).min(1.0); self.army_xp += 10.0;
                }
                17 => {
                    if !is_8nation { econ.built_civ += 3.0; econ.built_mil += 3.0; }
                    self.war_support = (self.war_support + 0.05).min(1.0);
                }
                18 => {
                    if !is_8nation { econ.built_civ += 3.0; econ.built_mil += 6.0; econ.armor_eq_ic += 10_000.0; }
                    self.war_support = (self.war_support + 0.05).min(1.0);
                }
                19 => { self.pp += 50.0; self.stability = (self.stability + 0.05).min(1.0); }
                20 => { self.war_support = (self.war_support + 0.05).min(1.0); }
                21 => { self.army_xp += 10.0; }
                22 => { self.army_xp += 15.0; }
                23 => { self.spirit_armor_atk += 0.06; self.spirit_soft_atk += 0.05; self.army_xp += 25.0; }
                24 => { self.pp += 50.0; self.war_support = (self.war_support + 0.05).min(1.0); self.army_xp += 15.0; }
                25 => { self.army_xp += 25.0; self.spirit_org_rec += 0.04; }
                26 => { self.army_xp += 15.0; self.spirit_armor_atk += 0.06; self.research_bonuses[3] += 1; }
                27 => { self.research_bonuses[3] += 1; self.spirit_armor_pierce += 0.08; }
                28 => { self.spirit_max_org += 0.05; self.spirit_org_rec += 0.06; self.spirit_reinforce += 0.03; }
                29 => { self.air_xp += 25.0; }
                30 => { econ.built_mil += 2.0; self.research_bonuses[4] += 1; self.spirit_fighter += 0.08; }
                31 => { self.spirit_cas += 0.10; self.spirit_intel_bonus += 0.12; econ.built_radar_aa += 2.0; }
                _ => {}
            },
            2 => match fid {
                // ITA (BBA exact rewards — total +5 CIV, +10 MIL, +10 DOCK, +2 SYN, +1 Slot!)
                0 => { self.pp += 30.0; econ.built_infra += 2.0; }
                1 => { self.pp += 25.0; self.stability = (self.stability + 0.03).min(1.0); self.war_support = (self.war_support + 0.03).min(1.0); }
                2 => { self.spirit_intel_bonus += 0.12; }
                3 => { self.pp += 50.0; self.stability = (self.stability + 0.05).min(1.0); self.war_support = (self.war_support + 0.05).min(1.0); }
                4 => { econ.built_infra += 4.0; self.spirit_build_speed += 0.05; }
                5 => { econ.built_mil += 4.0; self.spirit_factory_output += 0.05; }
                6 => { econ.built_civ += 2.0; self.spirit_res_extract += 0.10; }
                7 => { econ.built_synth += 2.0; self.spirit_synth_bonus += 1.5; self.research_bonuses[0] += 1; }
                8 => { econ.built_civ += 1.0; econ.built_infra += 2.0; self.research_bonuses[0] += 1; }
                9 => { econ.built_civ += 2.0; self.num_research_slots = (self.num_research_slots + 1).min(5); }
                10 => { self.spirit_factory_output += 0.08; self.spirit_eff_cap += 0.08; }
                11 => { self.war_support = (self.war_support + 0.05).min(1.0); self.spirit_pp_daily += 0.15; }
                12 => { self.stability = (self.stability + 0.08).min(1.0); self.spirit_cg_delta -= 0.10; }
                13 => { self.pp += 50.0; }
                14 => { self.war_support = (self.war_support + 0.05).min(1.0); }
                15 => { self.army_xp += 25.0; self.war_support = (self.war_support + 0.05).min(1.0); self.research_bonuses[3] += 1; }
                16 => { self.war_support = (self.war_support + 0.05).min(1.0); }
                17 => { self.focus_dockyards_granted += 4.0; }
                18 => { self.focus_dockyards_granted += 2.0; self.research_bonuses[0] += 1; }
                19 => { self.focus_dockyards_granted += 4.0; }
                20 => { self.spirit_eff_cap += 0.06; self.spirit_intel_bonus += 0.05; }
                21 => { econ.built_mil += 4.0; self.army_xp += 25.0; }
                22 => { self.spirit_max_org += 0.10; self.spirit_org_rec += 0.06; }
                23 => { self.research_bonuses[3] += 1; self.spirit_armor_atk += 0.06; }
                24 => { self.research_bonuses[2] += 1; self.spirit_soft_atk += 0.06; }
                25 => { self.spirit_core_def += 0.06; self.spirit_org_rec += 0.05; }
                26 => { econ.built_forts += 3.0; }
                27 => { self.air_xp += 25.0; self.research_bonuses[4] += 1; }
                28 => { econ.built_mil += 2.0; self.research_bonuses[4] += 1; }
                29 => { self.spirit_fighter += 0.10; self.spirit_cas += 0.10; }
                30 => { self.spirit_res_speed += 0.05; self.spirit_armor_pierce += 0.05; }
                31 => { self.spirit_core_def += 0.10; self.spirit_org_rec += 0.08; }
                _ => {}
            },
            3 => match fid {
                // ENG (MtG `uk.txt` exact rewards — total +4 CIV, +6 MIL, +6 DOCK, +1 Slot!)
                0 => { econ.built_civ += 4.0; self.war_support = (self.war_support + 0.05).min(1.0); }
                1 => { self.spirit_mil_speed += 0.10; self.spirit_eff_cap += 0.05; }
                2 => { self.research_bonuses[0] += 1; self.spirit_build_speed += 0.05; }
                3 => { self.spirit_cg_delta -= 0.15; self.war_support = (self.war_support + 0.05).min(1.0); }
                4 => { econ.built_mil += 6.0; }
                5 => { self.spirit_factory_output += 0.05; self.spirit_soft_atk += 0.05; }
                6 => { self.num_research_slots = (self.num_research_slots + 1).min(5); }
                7 => { self.stability = (self.stability + 0.10).min(1.0); }
                8 => { self.army_xp += 10.0; self.air_xp += 25.0; self.spirit_res_extract += 0.05; }
                9 => { self.spirit_res_extract += 0.10; econ.built_infra += 2.0; }
                10 => { self.spirit_factory_output += 0.05; self.spirit_recruit_pop += 0.01; }
                11 => { self.pp += 80.0; self.stability = (self.stability + 0.05).min(1.0); }
                12 => { self.war_support = (self.war_support + 0.05).min(1.0); econ.built_forts += 2.0; }
                13 => { self.stability = (self.stability + 0.10).min(1.0); self.war_support = (self.war_support + 0.05).min(1.0); }
                14 => {
                    if !self.eng_war_debuff_removed {
                        self.eng_war_debuff_removed = true;
                        self.conscription_factor = (self.conscription_factor + 0.30).min(1.0);
                    }
                    self.war_support = (self.war_support + 0.05).min(1.0);
                }
                15 => { self.spirit_civ_speed += 0.10; self.spirit_build_speed += 0.05; }
                16 => { self.spirit_core_def += 0.10; self.spirit_fighter += 0.08; self.war_support = (self.war_support + 0.10).min(1.0); }
                17 => { self.focus_dockyards_granted += 3.0; }
                18 => { self.research_bonuses[1] += 1; self.spirit_intel_bonus += 0.05; }
                19 => { self.focus_dockyards_granted += 3.0; self.spirit_retention += 0.05; }
                20 => { self.army_xp += 25.0; self.spirit_max_org += 0.05; }
                21 => { self.research_bonuses[2] += 1; self.spirit_org_rec += 0.06; }
                22 => { self.research_bonuses[3] += 1; self.spirit_armor_atk += 0.08; }
                23 => { self.spirit_soft_atk += 0.06; self.spirit_org_rec += 0.06; }
                24 => { self.army_xp += 15.0; self.air_xp += 15.0; self.spirit_reinforce += 0.04; }
                25 => { self.air_xp += 25.0; econ.built_radar_aa += 2.0; }
                26 => { self.air_xp += 25.0; econ.built_radar_aa += 3.0; self.research_bonuses[1] += 1; }
                27 => { self.air_xp += 25.0; }
                28 => { self.air_xp += 25.0; self.research_bonuses[4] += 1; self.spirit_fighter += 0.10; }
                29 => { self.air_xp += 25.0; self.research_bonuses[4] += 1; self.spirit_cas += 0.10; }
                30 => { self.spirit_fighter += 0.05; self.spirit_cas += 0.05; self.spirit_factory_output += 0.05; }
                31 => { self.spirit_intel_bonus += 0.18; self.spirit_res_speed += 0.05; self.research_bonuses[1] += 1; }
                _ => {}
            },
            4 => match fid {
                // FRA (LaR `france.txt` exact rewards — total +4 CIV, +10 MIL, +3 DOCK, +2 Slots!)
                0 => { self.spirit_cg_delta -= 0.10; self.spirit_civ_speed += 0.05; }
                1 => { econ.built_mil += 4.0; self.war_support = (self.war_support + 0.05).min(1.0); }
                2 => { self.stability = (self.stability + 0.05).min(1.0); econ.built_infra += 2.0; }
                3 => { econ.built_infra += 2.0; self.spirit_build_speed += 0.05; }
                4 => { econ.built_civ += 2.0; }
                5 => { self.num_research_slots = (self.num_research_slots + 1).min(5); }
                6 => { econ.built_infra += 2.0; self.spirit_res_extract += 0.05; }
                7 => { econ.built_civ += 2.0; self.spirit_res_extract += 0.05; }
                8 => { self.num_research_slots = (self.num_research_slots + 1).min(5); }
                9 => { self.spirit_factory_output += 0.05; self.spirit_eff_cap += 0.05; }
                10 => { econ.built_mil += 4.0; }
                11 => { self.pp += 30.0; self.stability = (self.stability + 0.05).min(1.0); }
                12 => { self.stability = (self.stability + 0.05).min(1.0); self.spirit_factory_output -= 0.05; }
                13 => { self.pp += 120.0; }
                14 => { self.stability = (self.stability + 0.05).min(1.0); self.war_support = (self.war_support + 0.05).min(1.0); }
                15 => { self.stability = (self.stability + 0.10).min(1.0); self.spirit_pp_daily += 0.30; }
                16 => {
                    self.fra_disjointed_gov = false;
                    self.stability = (self.stability + 0.10).min(1.0);
                }
                17 => { self.pp += 50.0; self.war_support = (self.war_support + 0.05).min(1.0); }
                18 => { econ.built_mil += 2.0; }
                19 => { econ.built_forts += 3.0; }
                20 => { econ.built_forts += 2.0; }
                21 => { self.spirit_core_def += 0.06; self.army_xp += 10.0; }
                22 => { self.spirit_armor_atk += 0.06; self.army_xp += 10.0; }
                23 => { self.spirit_soft_atk += 0.05; self.army_xp += 10.0; }
                24 => { self.research_bonuses[2] += 1; self.spirit_soft_atk += 0.05; }
                25 => { self.research_bonuses[3] += 1; self.spirit_armor_pierce += 0.08; }
                26 => {
                    self.fra_victors_wwi = false;
                    self.spirit_org_rec = (self.spirit_org_rec + 0.10).max(0.02);
                    self.spirit_max_org = (self.spirit_max_org + 0.06).max(0.02);
                    self.army_xp += 20.0;
                }
                27 => { self.air_xp += 25.0; }
                28 => { self.research_bonuses[4] += 1; self.spirit_fighter += 0.10; }
                29 => { self.air_xp += 25.0; self.spirit_cas += 0.08; }
                30 => { self.focus_dockyards_granted += 3.0; }
                31 => { self.spirit_core_def += 0.10; self.spirit_org_rec += 0.08; }
                _ => {}
            },
            5 => match fid {
                // USA (MtG `usa.txt` exact rewards — total +0 CIV, +14 MIL, +22 DOCK, +1 Slot!)
                0 => { self.pp += 150.0; }
                1 => { self.pp += 150.0; }
                2 => { self.great_depression_level = self.great_depression_level.min(2); }
                3 => { self.great_depression_level = self.great_depression_level.min(1); self.spirit_factory_output += 0.05; }
                4 => { self.great_depression_level = 0; }
                5 => { self.num_research_slots = (self.num_research_slots + 1).min(5); self.spirit_res_speed += 0.05; }
                6 => { self.pp += 200.0; self.war_support = (self.war_support - 0.05).max(0.0); }
                7 => { econ.built_mil += 6.0; self.focus_dockyards_granted += 6.0; self.army_xp += 25.0; self.war_support = (self.war_support + 0.10).min(1.0); }
                8 => { econ.built_mil += 5.0; self.army_xp += 10.0; }
                9 => { econ.built_mil += 3.0; econ.built_infra += 2.0; self.army_xp += 10.0; self.air_xp += 25.0; }
                10 => {
                    self.isolation_level = 0;
                    if self.econ_law < 1 { self.econ_law = 1; }
                    self.pp += 100.0;
                    self.war_support = (self.war_support + 0.15).min(1.0);
                }
                11 => { self.war_support = (self.war_support + 0.10).min(1.0); self.spirit_factory_output += 0.05; }
                12 => { self.spirit_res_speed += 0.05; self.research_bonuses[1] += 1; }
                13 => { econ.built_synth += 3.0; self.spirit_synth_bonus += 2.0; }
                14 => { self.spirit_factory_output += 0.10; self.spirit_eff_cap += 0.08; }
                15 => { self.spirit_res_speed += 0.08; }
                16 => { self.army_xp += 15.0; }
                17 => { self.focus_dockyards_granted += 10.0; }
                18 => { self.focus_dockyards_granted += 2.0; self.spirit_retention += 0.05; }
                19 => { self.focus_dockyards_granted += 4.0; }
                20 => { self.spirit_intel_bonus += 0.10; }
                21 => { self.army_xp += 15.0; }
                22 => { self.war_support = (self.war_support + 0.05).min(1.0); }
                23 => { self.spirit_soft_atk += 0.05; self.war_support = (self.war_support + 0.05).min(1.0); }
                24 => { self.war_support = (self.war_support + 0.05).min(1.0); }
                25 => { self.pp += 150.0; if self.conscription_law < 1 { self.conscription_law = 1; } }
                26 => { self.army_xp += 25.0; self.spirit_max_org += 0.05; }
                27 => { self.research_bonuses[3] += 1; self.spirit_armor_atk += 0.08; }
                28 => { self.research_bonuses[2] += 1; self.spirit_soft_atk += 0.08; self.spirit_armor_pierce += 0.08; }
                29 => { self.air_xp += 25.0; }
                30 => { self.air_xp += 25.0; self.research_bonuses[4] += 1; self.spirit_fighter += 0.10; self.spirit_cas += 0.10; }
                31 => { self.spirit_fighter += 0.08; self.spirit_cas += 0.10; }
                _ => {}
            },
            6 => match fid {
                // AXM / ALM Coalition Minors (exact `generic.txt`: +4 CIV, +3 MIL, +3 DOCK, +2 Slots!)
                0 => { self.research_bonuses[0] += 1; }
                1 => { econ.built_civ += 1.0; }
                2 => { econ.built_mil += 1.0; }
                3 => { econ.built_civ += 1.0; }
                4 => { econ.built_mil += 1.0; }
                5 => { econ.built_infra += 2.0; }
                6 => { econ.built_infra += 2.0; self.spirit_res_extract += 0.10; }
                7 => { econ.built_mil += 1.0; self.spirit_factory_output += 0.05; }
                8 => { econ.built_civ += 2.0; }
                9 => { self.num_research_slots = (self.num_research_slots + 1).min(5); }
                10 => { self.num_research_slots = (self.num_research_slots + 1).min(5); }
                11 => { self.pp += 120.0; }
                12 => { self.war_support = (self.war_support + 0.05).min(1.0); }
                13 => { self.stability = (self.stability + 0.05).min(1.0); }
                14 => { self.spirit_recruit_pop += 0.02; self.war_support = (self.war_support + 0.05).min(1.0); }
                15 => { econ.built_forts += 2.0; self.spirit_core_def += 0.06; }
                16 => { self.spirit_recruit_pop += 0.015; }
                17 => { self.stability = (self.stability + 0.10).min(1.0); self.war_support = (self.war_support + 0.10).min(1.0); }
                18 => { self.focus_dockyards_granted += 3.0; }
                19 => { self.research_bonuses[1] += 1; self.spirit_res_speed += 0.05; }
                20 => { self.spirit_core_def += 0.10; self.spirit_org_rec += 0.08; }
                21 => { self.army_xp += 15.0; }
                22 => { self.research_bonuses[2] += 1; self.spirit_soft_atk += 0.05; }
                23 => { self.army_xp += 25.0; self.spirit_max_org += 0.04; }
                24 => { self.research_bonuses[2] += 1; self.spirit_armor_pierce += 0.06; }
                25 => { self.research_bonuses[3] += 1; self.spirit_armor_atk += 0.06; }
                26 => { self.spirit_org_rec += 0.06; }
                27 => { self.air_xp += 25.0; }
                28 => { self.research_bonuses[4] += 1; self.spirit_fighter += 0.08; }
                29 => { self.spirit_cas += 0.08; }
                30 => { self.air_xp += 25.0; self.spirit_intel_bonus += 0.08; }
                31 => { self.spirit_res_speed += 0.05; }
                _ => {}
            },
            _ => match fid {
                // SOV (NSB `soviet.txt` exact rewards — total +10 CIV, +10 MIL, +2 Slots; real 4-trial Great Purge!)
                0 => { self.pp += 25.0; }
                1 => { econ.built_civ += 4.0; self.spirit_civ_speed += 0.05; }
                2 => { econ.built_infra += 4.0; self.spirit_res_extract += 0.08; }
                3 => { econ.built_civ += 2.0; self.spirit_cg_delta -= 0.15; self.spirit_factory_output += 0.05; }
                4 => { self.spirit_mil_speed += 0.05; self.spirit_eff_cap += 0.05; }
                5 => { econ.built_mil += 1.0; self.research_bonuses[0] += 2; }
                6 => { self.spirit_cg_delta -= 0.10; self.spirit_build_speed += 0.05; self.spirit_factory_output += 0.05; }
                7 => { self.spirit_eff_cap += 0.05; self.spirit_retention += 0.05; self.spirit_res_speed += 0.05; }
                8 => { econ.built_civ += 2.0; }
                9 => { econ.built_civ += 2.0; self.spirit_res_extract += 0.10; }
                10 => { self.num_research_slots = (self.num_research_slots + 1).min(5); self.spirit_res_speed += 0.05; }
                11 => { self.research_bonuses[0] += 2; self.spirit_factory_output += 0.05; }
                12 => { econ.built_mil += 3.0; self.spirit_retention += 0.10; }
                13 => { econ.built_mil += 4.0; self.spirit_armor_atk += 0.08; self.research_bonuses[3] += 1; }
                14 => { self.pp += 25.0; self.stability = (self.stability + 0.05).min(1.0); }
                15 => { self.pp += 50.0; self.stability = (self.stability + 0.05).min(1.0); self.num_research_slots = (self.num_research_slots + 1).min(5); }
                16 => { self.pp += 25.0; self.purge_level = self.purge_level.saturating_sub(1); }
                17 => { self.pp += 25.0; }
                18 => { self.pp += 50.0; self.stability = (self.stability + 0.05).min(1.0); }
                19 => { self.pp += 25.0; self.purge_level = self.purge_level.saturating_sub(1); }
                20 => {
                    self.pp += 25.0;
                    self.stability = (self.stability + 0.10).min(1.0);
                    self.war_support = (self.war_support + 0.05).min(1.0);
                    self.spirit_pp_daily = (self.spirit_pp_daily + 0.15).max(0.0);
                }
                21 => { self.pp += 25.0; self.spirit_core_def += 0.08; self.spirit_pp_daily += 0.15; }
                22 => { self.war_support = (self.war_support + 0.05).min(1.0); }
                23 => { self.army_xp += 20.0; self.spirit_recruit_pop += 0.015; }
                24 => { self.research_bonuses[2] += 1; self.spirit_core_def += 0.06; }
                25 => { self.research_bonuses[3] += 1; self.spirit_armor_pierce += 0.08; }
                26 => { self.army_xp += 35.0; self.spirit_reinforce += 0.05; self.spirit_soft_atk += 0.06; }
                27 => { self.purge_level = self.purge_level.saturating_sub(1); self.spirit_org_rec += 0.10; self.army_xp += 20.0; }
                28 => { self.purge_level = 0; self.spirit_max_org += 0.10; self.spirit_soft_atk += 0.06; self.spirit_core_def += 0.06; }
                29 => { self.air_xp += 50.0; self.research_bonuses[4] += 1; }
                30 => { econ.built_mil += 2.0; self.spirit_fighter += 0.10; self.spirit_cas += 0.10; }
                31 => { self.spirit_intel_bonus += 0.15; self.spirit_reinforce += 0.03; }
                _ => {}
            },
        }
    }

    /// Coherent Full-System HOI4 Meta Archetype Bot decision maker (`0=Historical/EAI, 1=CIV-Greed, 2=Panzer, 3=Air, 4=MassAT/AA`)!
    pub fn auto_play_archetype(
        &mut self,
        econ: &mut EconomyState,
        country: CountryId,
        archetype: u8,
        war_active: bool,
        cur_year: f32,
    ) {
        let is_8n = self.focus_tree_id >= 2 || country >= 3;
        let arch = archetype % 5;
        if self.active_focus.is_none() {
            let mut fmask = [0u8; NUM_FOCUSES];
            self.write_focus_mask(country, war_active, cur_year, &mut fmask);
            let prio: &[u8] = match self.focus_tree_id {
                0 => match arch {
                    1 => &[0, 2, 3, 4, 10, 11, 12, 13, 24, 16, 17, 18, 19, 20, 21, 22, 23, 7, 8, 15, 25, 26, 28, 29, 30, 31],
                    2 => &[0, 1, 5, 6, 24, 25, 26, 27, 28, 16, 17, 18, 19, 20, 21, 22, 23, 7, 8, 10, 11, 12, 15, 29, 30],
                    3 => &[0, 1, 29, 30, 31, 24, 16, 17, 18, 19, 20, 21, 22, 23, 7, 8, 10, 5, 6, 11, 12, 13, 15],
                    4 => &[0, 1, 7, 8, 3, 4, 10, 11, 12, 24, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26, 28, 15, 31],
                    _ => &[0, 1, 3, 5, 11, 12, 13, 7, 4, 24, 25, 26, 6, 16, 17, 18, 19, 20, 21, 22, 23, 8, 9, 10, 29, 30, 31, 14, 15, 27, 28],
                },
                2 => &[4, 1, 2, 3, 5, 21, 17, 27, 13, 14, 15, 11, 19, 6, 7, 9, 10, 22, 16, 28, 29, 23, 24, 20, 30, 31],
                3 => &[0, 1, 2, 6, 3, 4, 11, 12, 13, 14, 25, 26, 27, 28, 30, 17, 18, 19, 16, 31, 21, 22, 5, 7, 8, 9, 10],
                4 => &[1, 11, 12, 13, 14, 0, 2, 3, 4, 5, 9, 10, 15, 16, 21, 23, 24, 25, 26, 18, 19, 17, 27, 28, 29, 31],
                5 => &[0, 1, 16, 29, 2, 6, 3, 5, 4, 7, 11, 10, 17, 8, 9, 25, 26, 27, 28, 18, 19, 30, 14, 31, 21, 22, 23, 24],
                6 => &[0, 1, 2, 3, 4, 5, 6, 9, 7, 8, 11, 12, 14, 16, 21, 22, 23, 24, 25, 10, 27, 28, 29, 18],
                _ => match arch {
                    1 => &[1, 2, 0, 14, 15, 16, 17, 18, 19, 20, 3, 6, 8, 9, 10, 11, 4, 5, 12, 13, 23, 27, 28, 22, 29, 30],
                    2 => &[1, 2, 0, 14, 15, 16, 17, 18, 19, 20, 3, 7, 8, 9, 10, 11, 13, 23, 25, 26, 27, 28, 12, 22, 4, 5],
                    3 => &[1, 2, 0, 14, 15, 16, 17, 18, 19, 20, 29, 30, 3, 6, 8, 9, 10, 23, 27, 28, 12, 22, 31],
                    4 => &[1, 2, 0, 14, 15, 16, 17, 18, 19, 20, 3, 6, 8, 9, 10, 23, 24, 26, 27, 28, 12, 22, 31],
                    _ => &[1, 0, 14, 15, 16, 2, 23, 4, 17, 18, 29, 19, 3, 21, 11, 20, 6, 8, 9, 10, 22, 27, 28, 12, 13, 24, 25, 26, 30, 31, 5],
                },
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

        while self.has_idle_research_slot() {
            let mut tmask = [0u8; NUM_TECHS];
            self.write_tech_mask(&mut tmask);
            let ind_branch: &[u8] = if country == COUNTRY_GER || arch == 1 {
                &[4, 5, 6]
            } else {
                &[7, 8, 9]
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

        let mut dmask = [0u8; NUM_DECISIONS];
        self.write_decision_mask_v5(econ, country, war_active, is_8n, &mut dmask);
        let d_prio: &[u8] = if !war_active && arch == 1 {
            &[17, 18, 5, 13, 15, 2, 3, 14, 16, 9, 10]
        } else {
            &[17, 18, 3, 2, 1, 14, 13, 10, 9, 16, 6, 7, 15, 4, 11]
        };
        for &did in d_prio {
            if dmask[did as usize] == 1 {
                if (5..=8).contains(&did) {
                    let want_tl = if !war_active && arch == 1 { 0 } else if !war_active { 1 } else { 2 };
                    if did - 5 != want_tl {
                        continue;
                    }
                }
                self.try_enact_decision_v5(econ, country, did, war_active, is_8n);
                break;
            }
        }
    }

    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        let bits: u64 = (self.focus_done_mask as u64)
            | ((self.isolation_level as u64) << 32)
            | ((self.great_depression_level as u64) << 35)
            | ((self.fra_disjointed_gov as u64) << 38)
            | ((self.fra_victors_wwi as u64) << 39)
            | ((self.women_in_workforce as u64) << 40)
            | ((self.guns_before_butter as u64) << 41)
            | ((self.westwall_built as u64) << 42)
            | ((self.econ_law as u64) << 44)
            | ((self.trade_law as u64) << 48)
            | ((self.conscription_law as u64) << 52)
            | ((self.purge_level as u64) << 56);
        h ^= bits;
        h = h.wrapping_mul(PRIME);
        h ^= self.tech_done_mask ^ ((self.war_bonds_days as u64) << 16) ^ ((self.worker_cond_days as u64) << 32);
        h.wrapping_mul(PRIME)
    }
}
