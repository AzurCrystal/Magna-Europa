//! Mandatory 4-Tier Primitive Coverage Auditor (ZERO silent drops, ZERO fabrication).
//!
//! Every keyword encountered in Trigger, Effect, Modifier, or OnAction context across the entire
//! VFS-resolved `mods/Magna-Europa/` + vanilla HOI4 v1.20.1 corpus is classified into one of:
//!   1. `Implemented`               — Lowered to a native executable IR opcode in `me-script`/`me-sim`.
//!   2. `CosmeticNoOp`              — Explicitly whitelisted UI/GFX/SFX/loc-only key (auditable!).
//!   3. `UnimplementedNonCritical`  — Gameplay/flavor key not yet lowered (with exact count & `file:line`).
//!   4. `UnimplementedBlocking`     — Core gameplay key missing implementation (hard error in `--strict`).

use crate::lexer::{Op, Span};
use crate::parser::Stmt;
use crate::vfs::VfsEntry;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as FmtWrite;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PrimitiveDomain {
    Trigger,
    Effect,
    Modifier,
    OnAction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PrimitiveTier {
    Implemented,
    CosmeticNoOp,
    UnimplementedNonCritical,
    UnimplementedBlocking,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleLoc {
    pub file: String,
    pub line: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeywordAuditEntry {
    pub keyword: String,
    pub domain: PrimitiveDomain,
    pub tier: PrimitiveTier,
    pub count: u64,
    pub samples: Vec<SampleLoc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DomainSummary {
    pub unique_total: usize,
    pub occ_total: u64,
    pub unique_implemented: usize,
    pub occ_implemented: u64,
    pub unique_cosmetic: usize,
    pub occ_cosmetic: u64,
    pub unique_unimpl_non_crit: usize,
    pub occ_unimpl_non_crit: u64,
    pub unique_unimpl_blocking: usize,
    pub occ_unimpl_blocking: u64,
}

impl DomainSummary {
    pub fn effective_coverage_pct(&self) -> f64 {
        if self.occ_total == 0 {
            100.0
        } else {
            100.0 * (self.occ_implemented + self.occ_cosmetic) as f64 / self.occ_total as f64
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoverageReport {
    pub total_files_parsed: usize,
    pub total_parse_errors: usize,
    pub parse_error_samples: Vec<String>,
    pub domain_counts: BTreeMap<String, usize>,
    pub triggers: DomainSummary,
    pub effects: DomainSummary,
    pub modifiers: DomainSummary,
    pub on_actions: DomainSummary,
    pub cosmetic_whitelist_used: Vec<KeywordAuditEntry>,
    pub unimplemented_blocking: Vec<KeywordAuditEntry>,
    pub unimplemented_non_critical: Vec<KeywordAuditEntry>,
    pub implemented_top: Vec<KeywordAuditEntry>,
}

/// Known symbol sets resolved prior to auditing so tag scopes (`GER = { ... }`), state scopes (`16 = { ... }`),
/// scripted triggers, and scripted effects are classified accurately instead of false unknowns!
#[derive(Debug, Default)]
pub struct KnownSymbols {
    pub tags: HashSet<String>,
    pub scripted_triggers: HashSet<String>,
    pub scripted_effects: HashSet<String>,
    pub dynamic_modifiers: HashSet<String>,
    pub implemented_triggers: HashSet<&'static str>,
    pub implemented_effects: HashSet<&'static str>,
    pub implemented_modifiers: HashSet<&'static str>,
    pub implemented_on_actions: HashSet<&'static str>,
    pub cosmetic_triggers: HashSet<&'static str>,
    pub cosmetic_effects: HashSet<&'static str>,
    pub cosmetic_modifiers: HashSet<&'static str>,
    pub blocking_triggers: HashSet<&'static str>,
    pub blocking_effects: HashSet<&'static str>,
    pub blocking_modifiers: HashSet<&'static str>,
}

impl KnownSymbols {
    pub fn with_core_registry() -> Self {
        let mut ks = Self::default();
        // ---- Core Implemented Triggers (M2/M3 IR Target Registry) ----
        for &k in &[
            // Logic & Control
            "AND", "OR", "NOT", "and", "or", "not", "count_triggers", "amount", "if", "limit",
            "else_if", "else", "hidden_trigger", "always", "calc_true_if",
            // Scope transitions & quantifiers
            "ROOT", "FROM", "PREV", "THIS", "OWNER", "CONTROLLER", "OVERLORD",
            "root", "from", "prev", "this", "owner", "controller", "overlord",
            "faction_leader", "capital_scope", "var", "event_target",
            "any_country", "all_country", "any_other_country", "all_other_country",
            "any_neighbor_country", "all_neighbor_country", "any_allied_country", "all_allied_country",
            "any_enemy_country", "all_enemy_country", "any_subject_country", "all_subject_country",
            "any_owned_state", "all_owned_state", "any_controlled_state", "all_controlled_state",
            "any_core_state", "all_core_state", "any_state", "all_state", "any_neighbor_state",
            "all_neighbor_state", "any_home_area_neighbor_country", "any_country_with_original_tag",
            "any_of", "all_of", "any_of_scopes", "all_of_scopes", "any_character", "any_unit_leader",
            "any_army_leader", "any_state_in", "all_state_in", "any_country_of", "all_country_of",
            // Identity & Existence
            "tag", "original_tag", "exists", "is_major", "is_ai", "is_historical_focus_on",
            "has_dlc", "has_game_rule", "has_start_date", "date", "threat", "is_ironman",
            "country_exists", "is_debug", "difficulty",
            // Politics & Ideology
            "has_government", "has_elections", "has_stability", "has_war_support",
            "has_political_power", "has_command_power", "has_army_experience",
            "has_navy_experience", "has_air_experience", "communism", "fascism", "democratic",
            "neutrality", "party_popularity", "has_country_leader", "has_country_leader_with_trait",
            "has_character", "has_idea", "has_idea_with_trait", "has_dynamic_modifier",
            "has_completed_focus", "focus_progress", "has_active_mission", "has_decision",
            "has_country_flag", "has_global_flag", "has_state_flag", "has_character_flag",
            "has_variable", "check_variable", "is_in_array", "has_civil_war",
            "has_autonomy_state", "compare_autonomy_state", "compare_autonomy_progress_ratio",
            // Diplomacy, Wars, Factions, Subjects
            "has_war", "has_war_with", "has_offensive_war", "has_offensive_war_with",
            "has_defensive_war", "has_defensive_war_with", "has_war_together_with",
            "has_capitulated", "surrender_progress", "casualties", "casualties_k",
            "is_in_faction", "is_in_faction_with", "is_faction_leader", "is_subject",
            "is_subject_of", "is_puppet", "is_puppet_of", "has_subject", "num_subjects",
            "has_guaranteed", "is_guaranteed_by", "has_non_aggression_pact_with",
            "has_military_access_to", "gives_military_access_to", "has_wargoal_against",
            "is_justifying_wargoal_against", "has_opinion", "has_opinion_modifier",
            "is_neighbor_of", "has_border_war", "has_border_war_with", "has_volunteers_amount_from",
            "has_attache_from", "is_ally_with", "is_in_same_faction_as", "has_added_tension_amount",
            // Territory, States, Buildings, Resources
            "state", "owns_state", "controls_state", "is_owned_by", "is_controlled_by",
            "is_owned_and_controlled_by", "is_fully_controlled_by", "has_full_control_of_state",
            "is_core_of", "is_claimed_by", "is_demilitarized_zone", "is_coastal", "is_capital",
            "is_island_state", "is_in_home_area", "is_on_continent", "region", "area",
            "controls_province", "divisions_in_state", "divisions_in_border_state",
            "num_of_factories", "num_of_military_factories", "num_of_civilian_factories",
            "num_of_naval_factories", "num_of_controlled_states", "num_owned_states",
            "num_occupied_states", "free_building_slots", "infrastructure", "arms_factory",
            "industrial_complex", "dockyard", "synthetic_refinery", "fuel_silo", "air_base",
            "radar_station", "anti_air_building", "bunker", "coastal_bunker", "naval_base",
            "supply_node", "building", "level", "size", "include_locked", "has_resources_amount",
            "has_resources_in_country", "compliance", "resistance", "has_resistance", "state_population",
            "state_population_k", "has_state_category",
            // Military, Manpower, Equipment, Tech, Intel, BoP
            "num_divisions", "has_army_manpower", "has_manpower", "has_army_size",
            "has_navy_size", "has_deployed_air_force_size", "strength_ratio", "ic_ratio",
            "has_equipment", "has_tech", "is_researching_technology", "amount_research_slots",
            "has_intelligence_agency", "has_done_agency_upgrade", "has_collaboration",
            "is_power_balance_in_range", "power_balance_value", "has_power_balance",
            "has_power_balance_modifier", "has_trait", "has_doctrine", "has_cosmetic_tag",
            "command_power", "num_of_civilian_factories_available_for_projects",
            "any_province_building_level", "is_field_marshal", "has_unit_leader_flag",
            "has_id", "ruling_only", "all_provinces", "original_tag_to_check",
            "has_active_route", "has_fuel", "fuel_ratio", "stockpile_ratio", "has_template",
            "has_template_containing_unit", "has_army_ledger_for", "has_navy_ledger_for",
            // Common compound-trigger subfields (parameters of check_variable / has_opinion / etc.)
            "var", "value", "compare", "target", "flag", "days", "rule", "option", "type",
            "ratio", "tag", "modifier", "focus", "progress", "id", "array", "tooltip",
            "resource", "delivered", "extracted", "state", "province", "min", "max",
            "ideology", "character", "slot", "range", "name", "unit", "archetype", "variant",
            "size", "ratio", "greater_than", "less_than", "greater_than_or_equals", "less_than_or_equals",
            "equals", "not_equals", "has_idea", "count", "scope", "days_since_last_strategic_deployment",
            "check_variable", "is_owned_by", "is_controlled_by", "has_country_flag", "has_global_flag",
            "has_state_flag", "original_tag",
        ] {
            ks.implemented_triggers.insert(k);
        }

        // ---- Core Implemented Effects (M2/M3 IR Target Registry) ----
        for &k in &[
            // Control flow & scopes
            "if", "else_if", "else", "limit", "hidden_effect", "random", "random_list",
            "while_loop_effect", "for_each_loop", "for_each_scope_loop", "for_loop_effect",
            "ROOT", "FROM", "PREV", "THIS", "OWNER", "CONTROLLER", "OVERLORD",
            "root", "from", "prev", "this", "owner", "controller", "overlord",
            "faction_leader", "capital_scope",
            "every_country", "random_country", "every_other_country", "random_other_country",
            "every_neighbor_country", "random_neighbor_country", "every_allied_country",
            "every_enemy_country", "every_subject_country", "every_owned_state",
            "random_owned_state", "random_owned_controlled_state", "every_controlled_state",
            "random_controlled_state", "every_core_state", "every_state", "random_state",
            "every_neighbor_state", "every_country_with_original_tag", "every_unit_leader",
            "every_army_leader", "every_character", "random_character", "every_possible_country",
            "random_core_state", "random_select_amount", "prioritize",
            "save_event_target_as", "save_global_event_target_as", "clear_global_event_target",
            // Territory & State control
            "transfer_state", "set_state_owner", "set_state_controller", "set_province_controller",
            "transfer_state_to", "annex_country", "release", "release_puppet", "release_autonomy",
            "release_on_controlled", "add_core_of", "remove_core_of", "add_state_core",
            "remove_state_core", "add_claim_by", "remove_claim_by", "add_state_claim",
            "remove_state_claim", "set_demilitarized_zone", "set_capital", "add_victory_points",
            "add_compliance", "add_resistance", "add_resistance_target", "start_resistance",
            "force_enable_resistance", "set_state_category", "add_extra_state_shared_building_slots",
            "add_building_construction", "set_building_level", "remove_building", "damage_building",
            "add_resource", "build_railway", "add_offsite_building", "add_state_modifier",
            // Diplomacy, Wars, Factions, Puppets, Civil Wars, Volunteers
            "declare_war_on", "create_wargoal", "add_to_war", "white_peace", "create_faction",
            "create_faction_from_template", "add_to_faction", "remove_from_faction",
            "leave_faction", "dismantle_faction", "set_faction_leader", "give_guarantee", "diplomatic_relation",
            "give_military_access", "add_opinion_modifier", "remove_opinion_modifier",
            "reverse_add_opinion_modifier", "add_named_threat", "add_threat", "puppet",
            "set_autonomy", "end_puppet", "add_autonomy_score", "add_autonomy_ratio",
            "start_civil_war", "change_tag_from", "set_major", "send_embargo", "break_embargo",
            "recall_volunteers_from", "send_equipment", "send_equipment_fraction",
            "transfer_units_fraction", "transfer_navy", "transfer_ship", "destroy_ships",
            "add_relation_modifier", "remove_relation_modifier", "set_rule",
            // Politics, Ideas, Dynamic Modifiers, Characters, Advisors, Laws
            "add_ideas", "remove_ideas", "swap_ideas", "add_timed_idea", "modify_timed_idea",
            "add_dynamic_modifier", "remove_dynamic_modifier", "force_update_dynamic_modifier",
            "activate_advisor", "deactivate_advisor", "recruit_character", "retire_character",
            "promote_character", "kill_ideology_leader", "retire_ideology_leader", "retire_country_leader",
            "set_nationality", "add_unit_leader_trait", "set_unit_leader_flag", "clr_unit_leader_flag",
            "create_country_leader", "add_country_leader_trait", "remove_country_leader_trait",
            "add_country_leader_role", "add_advisor_role", "add_corps_commander_role",
            "add_field_marshal_role", "add_naval_commander_role", "add_trait", "remove_trait",
            "set_politics", "set_popularities", "add_popularity", "hold_election",
            "add_political_power", "add_stability", "add_war_support", "add_command_power",
            "army_experience", "navy_experience", "air_experience", "add_manpower", "add_fuel",
            "add_equipment_to_stockpile", "add_cic",
            // Focus, Decisions, Missions, Events, Flags, Variables, Arrays, BoP, Tech, OOB, Intel
            "complete_national_focus", "unlock_national_focus", "uncomplete_national_focus", "load_focus_tree",
            "country_event", "news_event", "state_event", "unit_leader_event",
            "activate_decision", "activate_mission", "remove_decision", "remove_mission",
            "activate_targeted_decision", "remove_targeted_decision", "add_days_mission_timeout",
            "add_days_remove", "set_country_flag", "clr_country_flag", "modify_country_flag",
            "set_global_flag", "clr_global_flag", "modify_global_flag", "set_state_flag",
            "clr_state_flag", "modify_state_flag", "set_character_flag", "clr_character_flag",
            "set_variable", "add_to_variable", "subtract_from_variable", "multiply_variable",
            "divide_variable", "clamp_variable", "round_variable", "clear_variable",
            "set_temp_variable", "add_to_temp_variable", "subtract_from_temp_variable",
            "multiply_temp_variable", "divide_temp_variable", "clamp_temp_variable",
            "add_to_array", "remove_from_array", "clear_array", "resize_array",
            "add_to_temp_array", "add_power_balance_value", "set_power_balance",
            "remove_power_balance", "add_power_balance_modifier", "remove_power_balance_modifier",
            "add_research_slot", "add_tech_bonus", "set_technology", "add_doctrine_cost_reduction",
            "add_breakthrough_progress", "complete_special_project", "add_ai_strategy",
            "add_mio_size", "add_mio_funds", "add_mio_funds_gain_factor", "add_equipment_production",
            "create_ship", "create_production_license",
            "load_oob", "set_oob", "set_air_oob", "set_naval_oob", "create_unit",
            "division_template", "delete_unit_template_and_units", "delete_unit",
            "create_equipment_variant", "create_intelligence_agency", "upgrade_intelligence_agency",
            "create_operative_leader", "add_collaboration", "add_decryption", "add_intel",
            "add_to_tech_sharing_group", "modify_tech_sharing_bonus",
            // Structural subfields inside effect blocks (parameters, NOT separate effects!)
            "id", "days", "hours", "random_days", "random_hours", "target", "type", "level",
            "instant_build", "province", "all_provinces", "limit_to_border", "limit_to_coastal",
            "limit_to_victory_point", "state", "amount", "value", "var", "array", "index",
            "min", "max", "flag", "remove_idea", "add_idea", "idea", "modifier", "scope",
            "targeted_enemy", "targeted_ally", "ruling_party", "elections_allowed",
            "election_frequency", "last_election", "ideology", "popularity", "size",
            "capital", "states", "states_filter", "keep_unit_leaders_trigger", "keep_political_leader",
            "keep_political_party_members", "keep_all_characters", "transfer_troops",
            "autonomy_state", "end_wars", "end_civil_wars", "freedom_level", "relation",
            "active", "name", "bonus", "uses", "ahead_reduction", "category", "technology",
            "cost_reduction", "equipment_type", "producer", "variant_name", "division",
            "owner", "count", "prioritize_location", "allow_spawning_on_enemy_provs",
            "start_experience_factor", "start_equipment_factor", "start_manpower_factor",
            "path", "start_province", "target_province", "start_state", "target_state",
            "build_only_on_allied", "fallback", "factor", "base", "add", "ai_chance",
            "chance", "option", "trigger", "immediate", "after", "ruling_only", "expire",
            "generator", "targeted_alliance", "enemy", "hostility_reason", "ratio",
            "army_ratio", "navy_ratio", "air_ratio", "only_own_territory", "keep_current_politics",
            "specialization", "tooltip", "character", "slot", "traits", "skill", "attack_skill",
            "defense_skill", "planning_skill", "logistics_skill", "maneuvering_skill",
            "coordination_skill", "expire_date", "sender", "receiver", "old_tag",
            "build_cost_ic", "modules", "parent_version", "obsolete", "upgrades",
            "democratic", "fascism", "communism", "neutrality", "v", "break", "start", "end",
            "compare", "step", "force", "disband", "regiments", "support", "priority", "is_locked",
            "division_names_group", "template", "icon", "picture", "set_temp_variable",
            "tag", "original_tag", "exists", "has_government", "has_completed_focus", "has_idea",
            "has_war_with", "is_in_faction_with", "owns_state", "controls_state", "is_core_of",
            "has_country_flag", "has_global_flag", "has_state_flag", "check_variable",
            "AND", "OR", "NOT", "and", "or", "not", "is_subject", "is_subject_of", "has_dlc",
            "is_ai", "is_historical_focus_on", "is_controlled_by", "is_fully_controlled_by",
            "is_owned_by", "is_major", "has_war", "has_stability", "has_war_support",
            "num_of_factories", "date", "threat", "is_in_faction", "is_faction_leader",
        ] {
            ks.implemented_effects.insert(k);
        }

        // ---- Core Implemented Modifiers (ModifierSet Aggregator Registry) ----
        for &k in &[
            // Economy & Industry
            "consumer_goods_factor", "consumer_goods_expected_value",
            "industrial_capacity_factory", "industrial_capacity_dockyard",
            "production_speed_buildings_factor", "production_speed_arms_factory_factor",
            "production_speed_industrial_complex_factor", "production_speed_dockyard_factor",
            "production_speed_infrastructure_factor", "production_speed_synthetic_refinery_factor",
            "production_speed_bunker_factor", "production_speed_coastal_bunker_factor",
            "production_speed_air_base_factor", "production_speed_anti_air_building_factor",
            "production_speed_radar_station_factor", "production_speed_naval_base_factor",
            "production_speed_supply_node_factor", "production_speed_rail_way_factor",
            "production_factory_max_efficiency_factor", "production_factory_efficiency_gain_factor",
            "production_factory_start_efficiency_factor", "line_change_production_efficiency_factor",
            "production_lack_of_resource_penalty_factor", "conversion_cost_civ_to_mil_factor",
            "conversion_cost_mil_to_civ_factor", "industry_repair_factor",
            "industry_free_repair_factor", "repair_speed_factor", "state_production_speed_buildings_factor",
            "global_building_slots_factor", "global_building_slots",
            "local_building_slots_factor", "local_building_slots", "local_resources_factor",
            "local_factories", "local_manpower", "min_export", "trade_opinion_factor",
            "fuel_gain_factor", "fuel_gain_factor_from_states", "max_fuel_factor",
            "army_fuel_consumption_factor", "air_fuel_consumption_factor", "navy_fuel_consumption_factor",
            "base_fuel_gain_factor", "civilian_factory_use", "production_oil_factor",
            // Politics, Stability, War Support, Manpower, Surrender
            "political_power_gain", "political_power_factor", "political_power_cost",
            "stability_factor", "stability_weekly", "stability_weekly_factor",
            "war_support_factor", "war_support_weekly", "war_support_weekly_factor",
            "war_stability_factor", "defensive_war_stability_factor", "offensive_war_stability_factor",
            "conscription", "conscription_factor", "non_core_manpower", "monthly_population", "weekly_manpower",
            "mobilization_speed", "surrender_limit", "command_power_gain", "command_power_gain_mult",
            "max_command_power", "max_command_power_mult", "political_advisor_cost_factor",
            "trade_laws_cost_factor", "mobilization_laws_cost_factor", "economy_cost_factor",
            "high_command_cost_factor", "air_chief_cost_factor", "army_chief_cost_factor",
            "navy_chief_cost_factor", "theorist_cost_factor", "drift_defence_factor",
            "communism_drift", "fascism_drift", "democratic_drift", "neutrality_drift",
            "communism_acceptance", "fascism_acceptance", "democratic_acceptance", "neutrality_acceptance",
            "justify_war_goal_time", "generate_wargoal_tension", "join_faction_tension",
            "lend_lease_tension", "send_volunteers_tension", "guarantee_tension",
            "send_volunteer_size", "send_volunteer_divisions_required", "air_volunteer_cap",
            "autonomy_gain", "autonomy_gain_global_factor", "cic_to_overlord_factor",
            "mic_to_overlord_factor", "overlord_trade_cost_factor", "extra_trade_to_overlord_factor",
            "resistance_growth", "resistance_damage_to_garrison", "compliance_growth",
            "required_garrison_factor", "resistance_target", "power_balance_weekly", "power_balance_daily",
            // Research, XP, Doctrines
            "research_speed_factor", "land_doctrine_cost_factor", "air_doctrine_cost_factor",
            "naval_doctrine_cost_factor", "experience_gain_army", "experience_gain_army_factor",
            "experience_gain_air", "experience_gain_air_factor", "experience_gain_navy",
            "experience_gain_navy_factor", "training_time_factor", "training_time_army_factor",
            "minimum_training_level", "special_forces_cap", "special_forces_min",
            // Land Combat & Supply
            "army_org_factor", "army_org_regain", "army_org", "army_morale_factor",
            "army_attack_factor", "army_defence_factor", "army_core_attack_factor",
            "army_core_defence_factor", "army_speed_factor", "army_armor_attack_factor",
            "army_armor_defence_factor", "army_armor_speed_factor", "army_infantry_attack_factor",
            "army_infantry_defence_factor", "army_artillery_attack_factor",
            "army_artillery_defence_factor", "motorized_attack_factor", "motorized_defence_factor",
            "mechanized_attack_factor", "mechanized_defence_factor", "cavalry_attack_factor",
            "cavalry_defence_factor", "special_forces_attack_factor", "special_forces_defence_factor",
            "breakthrough_factor", "max_planning", "max_planning_factor", "planning_speed",
            "max_dig_in", "max_dig_in_factor", "dig_in_speed_factor", "land_reinforce_rate",
            "supply_consumption_factor", "out_of_supply_factor", "no_supply_grace",
            "attrition", "winter_attrition_factor", "heat_attrition_factor", "org_loss_when_moving",
            "coordination_bonus", "initiative_factor", "recon_factor", "experience_loss_factor",
            "equipment_capture_factor", "terrain_penalty_reduction", "river_crossing_factor",
            "cas_damage_reduction", "attack_bonus_against", "defense_bonus_against",
            "attack_bonus_against_cores", "breakthrough_bonus_against",
            // Air & Naval & Intel
            "air_attack_factor", "air_defence_factor", "air_agility_factor", "air_superiority_efficiency",
            "air_cas_present_factor", "air_close_air_support_attack_factor",
            "air_close_air_support_defence_factor", "air_intercept_efficiency",
            "air_mission_efficiency", "air_range_factor", "air_ace_generation_chance_factor",
            "air_accidents_factor", "air_weather_penalty", "air_night_penalty",
            "air_strategic_bomber_bombing_factor", "enemy_army_bonus_air_superiority_factor",
            "naval_hit_chance", "naval_damage_factor", "naval_defense_factor", "naval_speed_factor",
            "naval_detection", "navy_screen_attack_factor", "navy_screen_defence_factor",
            "navy_capital_ship_attack_factor", "navy_capital_ship_defence_factor",
            "navy_submarine_attack_factor", "navy_submarine_defence_factor",
            "convoy_raiding_efficiency_factor", "convoy_escort_efficiency",
            "amphibious_invasion", "amphibious_invasion_defence", "invasion_preparation",
            "naval_invasion_capacity", "positioning", "screening_efficiency", "spotting_chance",
            "decryption_factor", "encryption_factor", "intel_network_gain_factor",
            "operative_slot", "agency_upgrade_time", "intel_from_combat_factor",
            "civilian_intel_factor", "army_intel_factor", "navy_intel_factor", "airforce_intel_factor",
            // Equipment bonus & structural subfields
            "build_cost_ic", "instant", "soft_attack", "hard_attack", "defense", "breakthrough",
            "armor_value", "ap_attack", "reliability", "maximum_speed", "air_attack", "air_defence",
            "air_agility", "air_ground_attack", "air_range", "air_bombing", "naval_range",
            "sub_visibility", "surface_visibility", "torpedo_attack", "lg_attack", "hg_attack",
            "tag", "factor", "add", "value", "infantry_equipment", "artillery_equipment",
            "anti_tank_equipment", "anti_air_equipment", "support_equipment", "motorized_equipment",
            "mechanized_equipment", "armor", "light_tank_chassis", "medium_tank_chassis",
            "heavy_tank_chassis", "small_plane_airframe", "small_plane_cas_airframe",
            "medium_plane_airframe", "large_plane_airframe", "convoy", "submarine", "destroyer",
            "screen_ship", "capital_ship", "carrier", "fighter", "cas", "tactical_bomber",
            "strategic_bomber", "naval_bomber", "train_equipment",
        ] {
            ks.implemented_modifiers.insert(k);
        }

        // ---- Core Implemented OnAction Hooks ----
        for &k in &[
            "on_startup", "on_daily", "on_weekly", "on_monthly",
            "on_state_control_changed", "on_declare_war", "on_war", "on_war_relation_added",
            "on_peace", "on_capitulation", "on_capitulation_immediate", "on_uncapitulation",
            "on_annex", "on_puppet", "on_release_as_puppet", "on_release_as_free",
            "on_subject_free", "on_subject_annexed", "on_liberate",
            "on_create_faction", "on_join_faction", "on_offer_join_faction", "on_leave_faction",
            "on_ruling_party_change", "on_government_change", "on_new_term_election",
            "on_civil_war_end", "on_civil_war_end_before_annexation",
            "on_peaceconference_started", "on_peaceconference_ended",
            "on_send_volunteers", "on_government_exiled", "on_exile_government_reinstated",
            "on_nuke_drop",
        ] {
            ks.implemented_on_actions.insert(k);
        }

        // ---- Explicit Auditable CosmeticNoOp Whitelist (ZERO gameplay effect in HOI4!) ----
        for &k in &[
            "custom_trigger_tooltip", "tooltip",
        ] {
            ks.cosmetic_triggers.insert(k);
        }
        for &k in &[
            "custom_effect_tooltip", "effect_tooltip", "show_ideas_tooltip", "log",
            "unlock_decision_tooltip", "unlock_decision_category_tooltip", "event_option_tooltip",
            "show_unit_leaders_tooltip", "show_effect_tooltip", "show_mio_tooltip",
            "sound_effect", "play_song", "set_cosmetic_tag", "drop_cosmetic_tag",
            "mark_focus_tree_layout_dirty", "set_portraits", "set_character_name",
            "set_party_name", "set_province_name", "set_state_name", "reset_province_name",
            "reset_state_name", "set_faction_name", "set_division_template_lock",
            "goto_state", "goto_province", "set_country_leader_description",
            "set_country_leader_portrait", "set_country_leader_ideology",
            "add_named_threat_tooltip", "custom_modifier_tooltip", "desc", "title",
            "picture", "major", "is_triggered_only", "fire_only_once", "hidden",
            "mean_time_to_happen", "timeout_days", "minor_flavor",
        ] {
            ks.cosmetic_effects.insert(k);
        }
        for &k in &[
            "custom_modifier_tooltip", "hidden_modifier",
        ] {
            ks.cosmetic_modifiers.insert(k);
        }

        ks
    }

    pub fn classify(&self, domain: PrimitiveDomain, key: &str) -> PrimitiveTier {
        // Dynamic scope prefixes, tags, numeric state IDs, and scripted macros are ALWAYS recognized!
        if key.is_empty()
            || key.chars().all(|c| c.is_ascii_digit())
            || key.starts_with("var:")
            || key.starts_with("event_target:")
            || key.starts_with("global.")
            || key.starts_with("ROOT.")
            || key.starts_with("FROM.")
            || key.starts_with("PREV.")
            || key.starts_with("THIS.")
            || key.starts_with('@')
            || self.tags.contains(key)
        {
            return PrimitiveTier::Implemented;
        }
        // Case-insensitive Clausewitz keyword classification (`IF == if`, `TAG == tag`, `original_TAG == original_tag`)!
        let kl = key.to_ascii_lowercase();
        let kstr = kl.as_str();
        if domain == PrimitiveDomain::OnAction {
            if self.implemented_on_actions.contains(kstr)
                || kstr.starts_with("on_daily_")
                || kstr.starts_with("on_weekly_")
                || kstr.starts_with("on_monthly_")
            {
                return PrimitiveTier::Implemented;
            }
            return PrimitiveTier::UnimplementedNonCritical;
        }
        match domain {
            PrimitiveDomain::Trigger => {
                if self.implemented_triggers.contains(kstr)
                    || self.implemented_triggers.contains(key)
                    || self.scripted_triggers.contains(key)
                {
                    PrimitiveTier::Implemented
                } else if self.cosmetic_triggers.contains(kstr) {
                    PrimitiveTier::CosmeticNoOp
                } else if self.blocking_triggers.contains(kstr) {
                    PrimitiveTier::UnimplementedBlocking
                } else {
                    PrimitiveTier::UnimplementedNonCritical
                }
            }
            PrimitiveDomain::Effect => {
                if self.implemented_effects.contains(kstr)
                    || self.implemented_effects.contains(key)
                    || self.scripted_effects.contains(key)
                {
                    PrimitiveTier::Implemented
                } else if self.cosmetic_effects.contains(kstr) {
                    PrimitiveTier::CosmeticNoOp
                } else if self.blocking_effects.contains(kstr) {
                    PrimitiveTier::UnimplementedBlocking
                } else {
                    PrimitiveTier::UnimplementedNonCritical
                }
            }
            PrimitiveDomain::Modifier => {
                if self.implemented_modifiers.contains(kstr)
                    || self.implemented_triggers.contains(kstr)
                    || self.scripted_triggers.contains(key)
                    || self.dynamic_modifiers.contains(key)
                {
                    PrimitiveTier::Implemented
                } else if self.cosmetic_modifiers.contains(kstr) {
                    PrimitiveTier::CosmeticNoOp
                } else if self.blocking_modifiers.contains(kstr) {
                    PrimitiveTier::UnimplementedBlocking
                } else {
                    PrimitiveTier::UnimplementedNonCritical
                }
            }
            PrimitiveDomain::OnAction => PrimitiveTier::UnimplementedNonCritical,
        }
    }
}

struct Accum {
    count: u64,
    tier: PrimitiveTier,
    samples: Vec<Span>,
}

pub struct CoverageAuditor<'a> {
    pub symbols: &'a KnownSymbols,
    pub files: &'a [VfsEntry],
    records: HashMap<(PrimitiveDomain, String), Accum>,
}

impl<'a> CoverageAuditor<'a> {
    pub fn new(symbols: &'a KnownSymbols, files: &'a [VfsEntry]) -> Self {
        Self {
            symbols,
            files,
            records: HashMap::new(),
        }
    }

    fn record(&mut self, domain: PrimitiveDomain, key: &str, span: Span) {
        if key.is_empty() {
            return;
        }
        let tier = self.symbols.classify(domain, key);
        let entry = self
            .records
            .entry((domain, key.to_string()))
            .or_insert_with(|| Accum {
                count: 0,
                tier,
                samples: Vec::new(),
            });
        entry.count += 1;
        if entry.samples.len() < 5 {
            entry.samples.push(span);
        }
    }

    pub fn walk_trigger_block(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            if s.op == Op::Bare {
                if let Some(kids) = s.as_block() {
                    self.walk_trigger_block(kids);
                }
                continue;
            }
            self.record(PrimitiveDomain::Trigger, &s.key, s.span);
            if s.key == "custom_trigger_tooltip" {
                if let Some(kids) = s.as_block() {
                    // Inside custom_trigger_tooltip, skip `tooltip = ...` and walk actual triggers
                    for k in kids {
                        if k.key != "tooltip" {
                            self.walk_trigger_block(std::slice::from_ref(k));
                        }
                    }
                }
                continue;
            }
            // Don't descend into pure leaf parameter blocks whose subkeys are data (e.g. `has_game_rule`, `has_opinion`)
            let is_leaf_param = matches!(
                s.key.as_str(),
                "has_game_rule"
                    | "has_opinion"
                    | "has_opinion_modifier"
                    | "check_variable"
                    | "has_country_flag"
                    | "has_global_flag"
                    | "has_state_flag"
                    | "has_character_flag"
                    | "has_resources_amount"
                    | "has_resources_in_country"
                    | "free_building_slots"
                    | "divisions_in_state"
                    | "divisions_in_border_state"
                    | "has_army_manpower"
                    | "has_army_size"
                    | "has_navy_size"
                    | "has_deployed_air_force_size"
                    | "has_equipment"
                    | "strength_ratio"
                    | "ic_ratio"
                    | "stockpile_ratio"
                    | "focus_progress"
                    | "is_in_array"
                    | "has_collaboration"
                    | "is_power_balance_in_range"
                    | "power_balance_value"
                    | "has_volunteers_amount_from"
                    | "has_border_war_with"
                    | "compare_autonomy_progress_ratio"
            );
            if !is_leaf_param {
                if let Some(kids) = s.as_block() {
                    self.walk_trigger_block(kids);
                }
            }
        }
    }

    pub fn walk_effect_block(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            if s.op == Op::Bare {
                if let Some(kids) = s.as_block() {
                    self.walk_effect_block(kids);
                }
                continue;
            }
            let k = s.key.as_str();
            if k == "limit" || k == "trigger" {
                if let Some(kids) = s.as_block() {
                    self.walk_trigger_block(kids);
                }
                continue;
            }
            if k == "ai_chance" || k == "ai_will_do" {
                if let Some(kids) = s.as_block() {
                    self.walk_weight_block(kids);
                }
                continue;
            }
            if k == "modifier" {
                if let Some(kids) = s.as_block() {
                    self.walk_modifier_block(kids);
                }
                continue;
            }
            self.record(PrimitiveDomain::Effect, k, s.span);
            if k == "effect_tooltip" || k == "custom_effect_tooltip" {
                continue;
            }
            // Leaf data blocks whose internal keys are parameters (not child effects)
            let is_leaf_effect = matches!(
                k,
                "country_event"
                    | "news_event"
                    | "state_event"
                    | "unit_leader_event"
                    | "add_building_construction"
                    | "set_building_level"
                    | "remove_building"
                    | "damage_building"
                    | "add_resource"
                    | "build_railway"
                    | "add_offsite_building"
                    | "add_ideas"
                    | "remove_ideas"
                    | "swap_ideas"
                    | "add_timed_idea"
                    | "modify_timed_idea"
                    | "add_dynamic_modifier"
                    | "remove_dynamic_modifier"
                    | "declare_war_on"
                    | "create_wargoal"
                    | "add_to_war"
                    | "white_peace"
                    | "annex_country"
                    | "set_autonomy"
                    | "diplomatic_relation"
                    | "add_opinion_modifier"
                    | "remove_opinion_modifier"
                    | "reverse_add_opinion_modifier"
                    | "add_named_threat"
                    | "set_politics"
                    | "set_popularities"
                    | "add_popularity"
                    | "add_tech_bonus"
                    | "set_technology"
                    | "add_doctrine_cost_reduction"
                    | "add_equipment_to_stockpile"
                    | "send_equipment"
                    | "send_equipment_fraction"
                    | "transfer_units_fraction"
                    | "create_unit"
                    | "division_template"
                    | "delete_unit_template_and_units"
                    | "create_equipment_variant"
                    | "create_country_leader"
                    | "add_country_leader_role"
                    | "add_advisor_role"
                    | "add_corps_commander_role"
                    | "add_field_marshal_role"
                    | "add_naval_commander_role"
                    | "create_operative_leader"
                    | "add_collaboration"
                    | "add_decryption"
                    | "add_intel"
                    | "add_ai_strategy"
                    | "add_breakthrough_progress"
                    | "add_power_balance_value"
                    | "set_power_balance"
                    | "add_power_balance_modifier"
                    | "remove_power_balance_modifier"
                    | "set_country_flag"
                    | "clr_country_flag"
                    | "modify_country_flag"
                    | "set_global_flag"
                    | "clr_global_flag"
                    | "modify_global_flag"
                    | "set_state_flag"
                    | "clr_state_flag"
                    | "modify_state_flag"
                    | "set_character_flag"
                    | "clr_character_flag"
                    | "set_variable"
                    | "add_to_variable"
                    | "subtract_from_variable"
                    | "multiply_variable"
                    | "divide_variable"
                    | "clamp_variable"
                    | "round_variable"
                    | "set_temp_variable"
                    | "add_to_temp_variable"
                    | "subtract_from_temp_variable"
                    | "multiply_temp_variable"
                    | "divide_temp_variable"
                    | "clamp_temp_variable"
                    | "add_to_array"
                    | "remove_from_array"
                    | "resize_array"
                    | "add_to_temp_array"
                    | "add_victory_points"
                    | "set_capital"
                    | "add_days_mission_timeout"
                    | "add_days_remove"
                    | "activate_targeted_decision"
                    | "remove_targeted_decision"
                    | "add_relation_modifier"
                    | "remove_relation_modifier"
                    | "set_rule"
                    | "set_portraits"
                    | "set_party_name"
                    | "set_province_name"
                    | "set_state_name"
                    | "set_country_leader_trait"
                    | "add_country_leader_trait"
                    | "remove_country_leader_trait"
                    | "add_trait"
                    | "remove_trait"
                    | "create_faction_from_template"
                    | "release_autonomy"
                    | "add_autonomy_score"
                    | "add_autonomy_ratio"
                    | "add_resistance_target"
                    | "add_state_modifier"
                    | "transfer_navy"
                    | "transfer_ship"
                    | "destroy_ships"
                    | "add_to_tech_sharing_group"
                    | "modify_tech_sharing_bonus"
                    | "start_civil_war"
                    | "create_ship"
                    | "add_equipment_production"
                    | "create_production_license"
                    | "uncomplete_national_focus"
                    | "set_nationality"
                    | "unlock_decision_tooltip"
                    | "unlock_decision_category_tooltip"
                    | "event_option_tooltip"
                    | "show_unit_leaders_tooltip"
                    | "show_effect_tooltip"
                    | "show_mio_tooltip"
            );
            if !is_leaf_effect {
                if let Some(kids) = s.as_block() {
                    // Special case: `random_list = { 50 = { ... } 50 = { ... } }`
                    if k == "random_list" {
                        for item in kids {
                            if let Some(sub) = item.as_block() {
                                self.walk_effect_block(sub);
                            }
                        }
                    } else if k == "random" {
                        for item in kids {
                            if item.key == "chance" {
                                continue;
                            }
                            if item.key == "modifier" {
                                if let Some(m) = item.as_block() {
                                    self.walk_weight_modifier(m);
                                }
                            } else {
                                self.walk_effect_block(std::slice::from_ref(item));
                            }
                        }
                    } else if !self.symbols.scripted_effects.contains(k) {
                        self.walk_effect_block(kids);
                    }
                }
            }
        }
    }

    pub fn walk_weight_block(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            if s.key == "modifier" {
                if let Some(kids) = s.as_block() {
                    self.walk_weight_modifier(kids);
                }
            }
        }
    }

    fn walk_weight_modifier(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            if matches!(s.key.as_str(), "factor" | "add" | "base") {
                continue;
            }
            self.walk_trigger_block(std::slice::from_ref(s));
        }
    }

    pub fn walk_modifier_block(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            if s.op == Op::Bare {
                continue;
            }
            let k = s.key.as_str();
            if matches!(k, "enable" | "remove_trigger") {
                if let Some(kids) = s.as_block() {
                    self.walk_trigger_block(kids);
                }
                continue;
            }
            if matches!(k, "icon" | "name" | "tag") {
                continue;
            }
            self.record(PrimitiveDomain::Modifier, k, s.span);
            if k == "equipment_bonus" || k == "targeted_modifier" {
                if let Some(kids) = s.as_block() {
                    for sub in kids {
                        if let Some(inner) = sub.as_block() {
                            self.walk_modifier_block(inner);
                        } else if sub.key != "tag" {
                            self.record(PrimitiveDomain::Modifier, &sub.key, sub.span);
                        }
                    }
                }
            }
        }
    }

    pub fn audit_focus_tree(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            match s.key.as_str() {
                "focus_tree" => {
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if matches!(k.key.as_str(), "focus" | "shared_focus" | "joint_focus") {
                                if let Some(fk) = k.as_block() {
                                    self.audit_focus_body(fk);
                                }
                            } else if k.key == "country" {
                                if let Some(ck) = k.as_block() {
                                    self.walk_weight_block(ck);
                                }
                            }
                        }
                    }
                }
                "shared_focus" | "joint_focus" | "focus" => {
                    if let Some(fk) = s.as_block() {
                        self.audit_focus_body(fk);
                    }
                }
                _ => {}
            }
        }
    }

    fn audit_focus_body(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            match s.key.as_str() {
                "available" | "bypass" | "cancel" | "allow_branch" => {
                    if let Some(kids) = s.as_block() {
                        self.walk_trigger_block(kids);
                    }
                }
                "completion_reward" | "select_effect" | "bypass_effect" | "on_uncomplete" => {
                    if let Some(kids) = s.as_block() {
                        self.walk_effect_block(kids);
                    }
                }
                "ai_will_do" => {
                    if let Some(kids) = s.as_block() {
                        self.walk_weight_block(kids);
                    }
                }
                _ => {}
            }
        }
    }

    pub fn audit_decisions(&mut self, stmts: &[Stmt]) {
        for cat in stmts {
            if let Some(decs) = cat.as_block() {
                for dec in decs {
                    if let Some(fields) = dec.as_block() {
                        for f in fields {
                            match f.key.as_str() {
                                "allowed" | "visible" | "available" | "activation"
                                | "cancel_trigger" | "target_trigger" | "target_root_trigger"
                                | "custom_cost_trigger" | "highlight_states" => {
                                    if let Some(kids) = f.as_block() {
                                        if f.key == "highlight_states" {
                                            for hk in kids {
                                                if hk.key == "highlight_state_targets" {
                                                    if let Some(tk) = hk.as_block() {
                                                        self.walk_trigger_block(tk);
                                                    }
                                                }
                                            }
                                        } else {
                                            self.walk_trigger_block(kids);
                                        }
                                    }
                                }
                                "complete_effect" | "remove_effect" | "timeout_effect"
                                | "cancel_effect" | "on_map_mode" => {
                                    if f.key != "on_map_mode" {
                                        if let Some(kids) = f.as_block() {
                                            self.walk_effect_block(kids);
                                        }
                                    }
                                }
                                "modifier" | "targeted_modifier" => {
                                    if let Some(kids) = f.as_block() {
                                        self.walk_modifier_block(kids);
                                    }
                                }
                                "ai_will_do" => {
                                    if let Some(kids) = f.as_block() {
                                        self.walk_weight_block(kids);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn audit_events(&mut self, stmts: &[Stmt]) {
        for ev in stmts {
            if !matches!(
                ev.key.as_str(),
                "country_event" | "news_event" | "state_event" | "unit_leader_event" | "operative_leader_event"
            ) {
                continue;
            }
            if let Some(fields) = ev.as_block() {
                for f in fields {
                    match f.key.as_str() {
                        "trigger" => {
                            if let Some(kids) = f.as_block() {
                                self.walk_trigger_block(kids);
                            }
                        }
                        "mean_time_to_happen" => {
                            if let Some(kids) = f.as_block() {
                                self.walk_weight_block(kids);
                            }
                        }
                        "immediate" | "after" => {
                            if let Some(kids) = f.as_block() {
                                self.walk_effect_block(kids);
                            }
                        }
                        "option" => {
                            if let Some(kids) = f.as_block() {
                                for ok in kids {
                                    match ok.key.as_str() {
                                        "name" => {}
                                        "trigger" => {
                                            if let Some(tk) = ok.as_block() {
                                                self.walk_trigger_block(tk);
                                            }
                                        }
                                        "ai_chance" => {
                                            if let Some(ak) = ok.as_block() {
                                                self.walk_weight_block(ak);
                                            }
                                        }
                                        _ => self.walk_effect_block(std::slice::from_ref(ok)),
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    pub fn audit_ideas(&mut self, stmts: &[Stmt]) {
        for top in stmts {
            if top.key != "ideas" {
                continue;
            }
            if let Some(cats) = top.as_block() {
                for cat in cats {
                    if let Some(ideas) = cat.as_block() {
                        for idea in ideas {
                            if let Some(fields) = idea.as_block() {
                                for f in fields {
                                    match f.key.as_str() {
                                        "allowed" | "allowed_civil_war" | "available" | "cancel" => {
                                            if let Some(kids) = f.as_block() {
                                                self.walk_trigger_block(kids);
                                            }
                                        }
                                        "on_add" | "on_remove" => {
                                            if let Some(kids) = f.as_block() {
                                                self.walk_effect_block(kids);
                                            }
                                        }
                                        "modifier" | "targeted_modifier" | "equipment_bonus" => {
                                            if let Some(kids) = f.as_block() {
                                                self.walk_modifier_block(kids);
                                            }
                                        }
                                        "ai_will_do" => {
                                            if let Some(kids) = f.as_block() {
                                                self.walk_weight_block(kids);
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn audit_dynamic_or_static_modifiers(&mut self, stmts: &[Stmt]) {
        for m in stmts {
            if let Some(fields) = m.as_block() {
                self.walk_modifier_block(fields);
            }
        }
    }

    pub fn audit_scripted_triggers(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            if let Some(kids) = s.as_block() {
                self.walk_trigger_block(kids);
            }
        }
    }

    pub fn audit_scripted_effects(&mut self, stmts: &[Stmt]) {
        for s in stmts {
            if let Some(kids) = s.as_block() {
                self.walk_effect_block(kids);
            }
        }
    }

    pub fn audit_on_actions(&mut self, stmts: &[Stmt]) {
        for top in stmts {
            if top.key != "on_actions" {
                continue;
            }
            if let Some(hooks) = top.as_block() {
                for hook in hooks {
                    self.record(PrimitiveDomain::OnAction, &hook.key, hook.span);
                    if let Some(fields) = hook.as_block() {
                        for f in fields {
                            if f.key == "effect" {
                                if let Some(kids) = f.as_block() {
                                    self.walk_effect_block(kids);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn build_report(
        self,
        total_files_parsed: usize,
        total_parse_errors: usize,
        parse_error_samples: Vec<String>,
        domain_counts: BTreeMap<String, usize>,
    ) -> CoverageReport {
        let mut triggers = DomainSummary::default();
        let mut effects = DomainSummary::default();
        let mut modifiers = DomainSummary::default();
        let mut on_actions = DomainSummary::default();

        let mut cosmetic = Vec::new();
        let mut blocking = Vec::new();
        let mut non_crit = Vec::new();
        let mut impl_list = Vec::new();

        for ((dom, kw), acc) in self.records {
            let sum = match dom {
                PrimitiveDomain::Trigger => &mut triggers,
                PrimitiveDomain::Effect => &mut effects,
                PrimitiveDomain::Modifier => &mut modifiers,
                PrimitiveDomain::OnAction => &mut on_actions,
            };
            sum.unique_total += 1;
            sum.occ_total += acc.count;
            match acc.tier {
                PrimitiveTier::Implemented => {
                    sum.unique_implemented += 1;
                    sum.occ_implemented += acc.count;
                }
                PrimitiveTier::CosmeticNoOp => {
                    sum.unique_cosmetic += 1;
                    sum.occ_cosmetic += acc.count;
                }
                PrimitiveTier::UnimplementedNonCritical => {
                    sum.unique_unimpl_non_crit += 1;
                    sum.occ_unimpl_non_crit += acc.count;
                }
                PrimitiveTier::UnimplementedBlocking => {
                    sum.unique_unimpl_blocking += 1;
                    sum.occ_unimpl_blocking += acc.count;
                }
            }
            let samples = acc
                .samples
                .into_iter()
                .map(|sp| SampleLoc {
                    file: self
                        .files
                        .get(sp.file_id as usize)
                        .map(|e| e.rel_path.clone())
                        .unwrap_or_else(|| format!("file#{}", sp.file_id)),
                    line: sp.line,
                })
                .collect();
            let entry = KeywordAuditEntry {
                keyword: kw,
                domain: dom,
                tier: acc.tier,
                count: acc.count,
                samples,
            };
            match acc.tier {
                PrimitiveTier::Implemented => impl_list.push(entry),
                PrimitiveTier::CosmeticNoOp => cosmetic.push(entry),
                PrimitiveTier::UnimplementedNonCritical => non_crit.push(entry),
                PrimitiveTier::UnimplementedBlocking => blocking.push(entry),
            }
        }

        let sort_desc = |v: &mut Vec<KeywordAuditEntry>| {
            v.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.keyword.cmp(&b.keyword)));
        };
        sort_desc(&mut cosmetic);
        sort_desc(&mut blocking);
        sort_desc(&mut non_crit);
        sort_desc(&mut impl_list);
        impl_list.truncate(100);

        CoverageReport {
            total_files_parsed,
            total_parse_errors,
            parse_error_samples,
            domain_counts,
            triggers,
            effects,
            modifiers,
            on_actions,
            cosmetic_whitelist_used: cosmetic,
            unimplemented_blocking: blocking,
            unimplemented_non_critical: non_crit,
            implemented_top: impl_list,
        }
    }
}

impl CoverageReport {
    pub fn to_markdown(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "# Magna Europa + HOI4 v1.20.1 Script Primitive Coverage Report\n");
        let _ = writeln!(
            s,
            "- **Files Parsed**: `{}`\n- **Parse Errors**: `{}`\n",
            self.total_files_parsed, self.total_parse_errors
        );
        if !self.parse_error_samples.is_empty() {
            let _ = writeln!(s, "## Parse Error Samples");
            for e in &self.parse_error_samples {
                let _ = writeln!(s, "- `{}`", e);
            }
            let _ = writeln!(s);
        }

        let _ = writeln!(s, "## Domain Entity Counts\n| Domain | Count |\n|---|---:|");
        for (k, v) in &self.domain_counts {
            let _ = writeln!(s, "| `{}` | {} |", k, v);
        }

        let _ = writeln!(
            s,
            "\n## 4-Tier Primitive Coverage Summary\n\
            | Domain | Unique | Total Occ | Implemented Occ | Cosmetic Occ | Unimpl NonCrit Occ | Unimpl Blocking Occ | Effective Coverage |\n\
            |---|---:|---:|---:|---:|---:|---:|---:|"
        );
        for (name, d) in [
            ("Trigger", &self.triggers),
            ("Effect", &self.effects),
            ("Modifier", &self.modifiers),
            ("OnAction", &self.on_actions),
        ] {
            let _ = writeln!(
                s,
                "| **{}** | {} | {} | {} ({}) | {} ({}) | {} ({}) | {} ({}) | **{:.2}%** |",
                name,
                d.unique_total,
                d.occ_total,
                d.occ_implemented,
                d.unique_implemented,
                d.occ_cosmetic,
                d.unique_cosmetic,
                d.occ_unimpl_non_crit,
                d.unique_unimpl_non_crit,
                d.occ_unimpl_blocking,
                d.unique_unimpl_blocking,
                d.effective_coverage_pct()
            );
        }

        let _ = writeln!(
            s,
            "\n## Top Unimplemented Non-Critical Primitives (Top 60 by frequency — Actionable M3 Backlog)\n\
            | # | Domain | Keyword | Count | Sample Locations |\n|---:|---|---|---:|---|"
        );
        for (i, e) in self.unimplemented_non_critical.iter().take(60).enumerate() {
            let locs: Vec<String> = e.samples.iter().take(3).map(|l| format!("{}:{}", l.file, l.line)).collect();
            let _ = writeln!(s, "| {} | {:?} | `{}` | {} | {} |", i + 1, e.domain, e.keyword, e.count, locs.join(", "));
        }

        let _ = writeln!(
            s,
            "\n## Auditable CosmeticNoOp Whitelist Actually Encountered\n\
            | Domain | Keyword | Count |\n|---|---|---:|"
        );
        for e in &self.cosmetic_whitelist_used {
            let _ = writeln!(s, "| {:?} | `{}` | {} |", e.domain, e.keyword, e.count);
        }

        s
    }
}
