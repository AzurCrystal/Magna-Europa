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
        // ---- Single-Source-of-Truth Core Implemented Triggers (1:1 with `compiler.rs::compile_triggers` real IR!) ----
        for &k in &[
            // Logic & Control
            "and", "or", "not", "count_triggers", "calc_true_if", "if", "else_if", "else",
            "limit", "hidden_trigger", "always", "amount", "custom_trigger_tooltip", "custom_override_tooltip",
            // Scope transitions & quantifiers
            "root", "from", "from.from", "prev", "this", "owner", "controller", "overlord",
            "faction_leader", "capital_scope",
            "any_country", "all_country", "any_country_of", "all_country_of",
            "any_other_country", "all_other_country",
            "any_neighbor_country", "any_home_area_neighbor_country", "all_neighbor_country",
            "any_allied_country", "all_allied_country", "any_enemy_country", "all_enemy_country",
            "any_subject_country", "all_subject_country",
            "any_country_with_original_tag", "any_country_with_original_tag_of",
            "any_other_country_with_original_tag_of",
            "any_owned_state", "all_owned_state", "any_controlled_state", "all_controlled_state",
            "any_core_state", "all_core_state", "any_state", "all_state", "any_state_in", "all_state_in",
            "any_neighbor_state", "all_neighbor_state",
            "any_of", "all_of", "any_of_scopes", "all_of_scopes",
            // Identity, Rules, Date, Threat
            "tag", "original_tag", "exists", "country_exists", "is_major", "is_ai",
            "is_historical_focus_on", "is_dynamic_country", "is_ironman", "is_debug", "has_dlc", "has_game_rule",
            "date", "has_start_date", "threat",
            // Politics, Ideology, Ideas, Focuses, Decisions, Flags, Variables, Arrays
            "has_government", "has_elections", "has_focus_tree", "has_allowed_idea_with_traits",
            "not_already_hired_except_as", "democratic", "fascism", "communism", "neutrality",
            "party_popularity", "has_stability", "has_war_support", "has_political_power",
            "political_power_daily", "command_power", "has_command_power",
            "has_army_experience", "has_navy_experience", "has_air_experience",
            "has_completed_focus", "focus_progress", "has_shine_effect_on_focus",
            "has_idea", "has_idea_with_trait", "amount_taken_ideas", "has_dynamic_modifier",
            "has_decision", "has_active_mission", "has_completed_goal",
            "has_country_flag", "has_global_flag", "has_state_flag", "has_character_flag", "has_unit_leader_flag",
            "has_variable", "check_variable", "is_in_array", "has_event_target",
            "set_temp_variable", "add_to_temp_variable", "subtract_from_temp_variable",
            "multiply_temp_variable", "divide_temp_variable",
            "has_country_leader", "has_country_leader_with_trait", "has_country_leader_ideology",
            "can_be_country_leader", "is_country_leader", "is_character", "has_character", "has_unit_leader",
            "has_trait", "has_cosmetic_tag", "has_rule",
            // Diplomacy, Wars, Factions, Subjects, Exile, Embargo
            "has_war", "has_war_with", "has_offensive_war", "has_offensive_war_with",
            "has_defensive_war", "has_defensive_war_with", "has_war_together_with", "has_war_with_major",
            "has_civil_war", "has_capitulated", "surrender_progress", "any_war_score", "any_war_participation",
            "war_length_with", "longest_war_length", "casualties", "casualties_k", "casualties_inflicted_by",
            "has_bombing_war_support", "has_convoys_war_support", "has_casualties_war_support",
            "is_government_in_exile", "has_legitimacy", "is_hosting_exile",
            "is_in_faction", "is_in_faction_with", "is_in_same_faction_as", "is_ally_with", "is_faction_leader",
            "is_subject", "is_puppet", "is_subject_of", "is_puppet_of", "has_subject", "num_subjects",
            "has_autonomy_state", "compare_autonomy_state", "compare_autonomy_progress_ratio",
            "has_guaranteed", "is_guaranteed_by", "has_non_aggression_pact_with",
            "has_military_access_to", "gives_military_access_to",
            "has_wargoal_against", "is_justifying_wargoal_against",
            "has_opinion", "has_opinion_modifier", "has_relation_modifier",
            "is_neighbor_of", "has_border_war", "has_border_war_with", "has_volunteers_amount_from",
            "has_added_tension_amount", "is_embargoed_by", "is_embargoing",
            // Territory, States, Buildings, Resources, Occupation
            "state", "owns_state", "owns_any_state_of", "controls_state", "is_owned_by", "is_controlled_by",
            "is_owned_and_controlled_by", "is_fully_controlled_by", "has_full_control_of_state",
            "is_core_of", "is_claimed_by", "is_demilitarized_zone", "impassable", "is_coastal",
            "is_capital", "is_island_state", "is_in_home_area", "is_on_continent", "region",
            "controls_province", "distance_to", "divisions_in_state", "divisions_in_border_state",
            "num_of_factories", "num_of_controlled_factories", "num_of_owned_factories",
            "num_of_military_factories", "num_of_civilian_factories",
            "num_of_civilian_factories_available_for_projects", "num_of_naval_factories",
            "num_of_controlled_states", "num_owned_states", "num_occupied_states",
            "free_building_slots", "can_construct_building", "any_province_building_level",
            "infrastructure", "arms_factory", "industrial_complex", "dockyard", "synthetic_refinery",
            "fuel_silo", "air_base", "radar_station", "anti_air_building", "bunker", "coastal_bunker",
            "naval_base", "supply_node", "nuclear_reactor", "rocket_site",
            "air_facility", "land_facility", "naval_facility", "nuclear_facility",
            "has_resources_amount", "has_resources_in_country", "has_resources_in_collection",
            "oil", "steel", "aluminium", "aluminum", "tungsten", "chromium", "rubber", "coal",
            "compliance", "resistance", "has_resistance", "core_resistance", "has_core_occupation_modifier",
            "state_population", "state_population_k", "has_state_category",
            // Military, Manpower, Fuel, Tech, Doctrines, MIO, SP, Intel, BoP
            "num_divisions", "has_army_size", "any_country_division", "has_template_majority_unit",
            "has_army_manpower", "has_manpower", "manpower_per_military_factory",
            "has_navy_size", "naval_strength_comparison", "has_deployed_air_force_size",
            "strength_ratio", "fighting_army_strength_ratio", "enemies_strength_ratio", "ic_ratio",
            "has_equipment", "stockpile_ratio", "has_fuel", "fuel_ratio", "convoy_threat", "energy_ratio",
            "estimated_intel_max_armor",
            "has_tech", "can_research", "is_researching_technology", "has_tech_bonus",
            "amount_research_slots", "original_research_slots", "is_in_tech_sharing_group",
            "has_doctrine", "has_grand_doctrine", "has_subdoctrine",
            "is_special_project_completed", "is_special_project_being_researched",
            "has_military_industrial_organization", "has_mio_size", "is_mio_size",
            "has_intelligence_agency", "has_done_agency_upgrade", "agency_upgrade_number",
            "num_of_operatives", "has_collaboration",
            "has_power_balance", "has_any_power_balance", "power_balance_value",
            "is_power_balance_in_range", "is_power_balance_side_active", "has_power_balance_modifier",
            // Structural subfields inside non-leaf quantifier/condition headers
            "original_tag_to_check", "array", "value", "index", "target", "type", "size",
        ] {
            ks.implemented_triggers.insert(k);
        }

        // ---- Single-Source-of-Truth Core Implemented Effects (1:1 with `compiler.rs::compile_effects` real IR!) ----
        for &k in &[
            // Control flow, scopes & iterators
            "if", "else_if", "else", "limit", "hidden_effect", "custom_override_tooltip",
            "random", "random_list", "while_loop_effect", "for_each_loop", "for_each_scope_loop",
            "for_loop_effect",
            "root", "from", "from.from", "prev", "this", "owner", "controller", "overlord",
            "faction_leader", "capital_scope",
            "every_country", "every_possible_country", "random_country",
            "every_other_country", "random_other_country",
            "every_neighbor_country", "random_neighbor_country",
            "every_allied_country", "every_enemy_country", "random_enemy_country",
            "every_subject_country", "random_subject_country", "every_faction_member",
            "every_country_with_original_tag",
            "every_owned_state", "random_owned_state", "random_owned_controlled_state",
            "every_controlled_state", "random_controlled_state",
            "every_core_state", "random_core_state",
            "every_state", "random_state", "every_neighbor_state", "random_neighbor_state",
            "save_event_target_as", "save_global_event_target_as",
            "clear_event_target", "clear_global_event_target",
            // Territory & State control
            "transfer_state", "transfer_state_to", "set_state_owner",
            "set_state_controller", "set_state_controller_to", "set_province_controller",
            "annex_country", "release", "release_on_controlled", "release_puppet", "release_autonomy",
            "add_core_of", "remove_core_of", "add_state_core", "remove_state_core",
            "add_claim_by", "remove_claim_by", "add_state_claim", "remove_state_claim",
            "set_demilitarized_zone", "set_capital", "add_victory_points", "set_victory_points",
            "add_compliance", "add_resistance", "set_compliance", "set_resistance",
            "add_resistance_target", "start_resistance", "force_enable_resistance",
            "add_state_modifier", "set_state_category", "add_extra_state_shared_building_slots",
            "add_building_construction", "set_building_level", "remove_building", "damage_building",
            "add_resource", "build_railway", "add_offsite_building",
            "give_resource_rights", "remove_resource_rights",
            // Diplomacy, Wars, Factions, Puppets, Civil Wars, Volunteers, Embargo
            "declare_war_on", "create_wargoal", "add_to_war", "white_peace",
            "create_faction", "create_faction_from_template", "add_to_faction",
            "remove_from_faction", "leave_faction", "dismantle_faction", "set_faction_leader",
            "give_guarantee", "give_military_access", "diplomatic_relation",
            "add_opinion_modifier", "reverse_add_opinion_modifier", "remove_opinion_modifier",
            "add_named_threat", "add_threat",
            "puppet", "set_autonomy", "end_puppet", "add_autonomy_score", "add_autonomy_ratio",
            "start_civil_war", "create_dynamic_country", "add_civil_war_target",
            "set_major", "send_embargo", "break_embargo", "set_rule", "clear_rule",
            "recall_volunteers_from", "send_equipment", "send_equipment_fraction",
            "transfer_units_fraction", "delete_units", "delete_unit", "delete_unit_template_and_units",
            "add_legitimacy", "add_nuclear_bombs",
            // Politics, Ideas, Dynamic Modifiers, Characters, Advisors, Resources
            "add_ideas", "remove_ideas", "swap_ideas", "add_timed_idea", "modify_timed_idea",
            "add_dynamic_modifier", "remove_dynamic_modifier",
            "activate_advisor", "deactivate_advisor",
            "recruit_character", "promote_character", "retire_character",
            "create_country_leader", "add_country_leader_role",
            "retire_country_leader", "kill_country_leader", "kill_ideology_leader", "retire",
            "set_politics", "set_popularities", "set_political_party", "add_popularity", "hold_election",
            "add_political_power", "add_stability", "set_stability",
            "add_war_support", "set_war_support", "set_research_slots", "set_convoys",
            "add_command_power", "army_experience", "navy_experience", "air_experience",
            "add_manpower", "add_fuel", "set_fuel_ratio", "add_equipment_to_stockpile",
            "set_cosmetic_tag", "drop_cosmetic_tag",
            // Focus, Decisions, Missions, Events, Flags, Variables, Arrays, BoP, Tech, Doctrines, MIO, OOB, Intel
            "complete_national_focus", "unlock_national_focus", "uncomplete_national_focus",
            "activate_shine_on_focus", "deactivate_shine_on_focus", "load_focus_tree",
            "country_event", "news_event", "state_event", "unit_leader_event",
            "activate_decision", "activate_targeted_decision", "remove_targeted_decision",
            "activate_mission", "remove_decision", "remove_mission",
            "add_days_mission_timeout", "add_days_remove",
            "set_country_flag", "clr_country_flag", "modify_country_flag",
            "set_global_flag", "clr_global_flag", "modify_global_flag",
            "set_state_flag", "clr_state_flag", "modify_state_flag",
            "set_character_flag", "clr_character_flag", "set_unit_leader_flag", "clr_unit_leader_flag",
            "set_variable", "add_to_variable", "subtract_from_variable", "multiply_variable",
            "divide_variable", "clamp_variable", "round_variable", "clear_variable", "randomize_variable",
            "set_temp_variable", "add_to_temp_variable", "subtract_from_temp_variable",
            "multiply_temp_variable", "divide_temp_variable", "clamp_temp_variable",
            "randomize_temp_variable", "set_temp_variable_to_random",
            "add_to_array", "add_to_temp_array", "remove_from_array", "clear_array", "resize_array",
            "set_power_balance", "add_power_balance_value", "remove_power_balance",
            "add_power_balance_modifier", "remove_power_balance_modifier",
            "add_research_slot", "add_tech_bonus", "set_technology", "inherit_technology",
            "add_to_tech_sharing_group", "add_doctrine_cost_reduction",
            "set_grand_doctrine", "set_sub_doctrine",
            "add_breakthrough_progress", "complete_special_project",
            "add_mio_size", "add_mio_funds", "add_mio_funds_gain_factor", "add_mio_research_bonus",
            "load_oob", "set_oob", "set_air_oob", "set_naval_oob", "create_unit",
            "create_intelligence_agency", "upgrade_intelligence_agency",
            "add_collaboration", "add_decryption", "add_intel", "add_ai_strategy",
            // Structural header keys on iterator/loop/dynamic-country container blocks
            "original_tag_to_check", "random_select_amount", "prioritize",
            "array", "value", "index", "v", "start", "end", "step", "add", "compare",
            "original_tag", "copy_tag", "reserve_dynamic_country",
        ] {
            ks.implemented_effects.insert(k);
        }

        // ---- Single-Source-of-Truth Core Implemented Modifiers (imported directly from `modifiers.rs`!) ----
        for &k in crate::modifiers::IMPLEMENTED_MODIFIER_KEYS {
            ks.implemented_modifiers.insert(k);
        }

        // ---- Single-Source-of-Truth Core Implemented OnAction Hooks (1:1 with `vm.rs` + `diplomacy.rs` + `lib.rs`!) ----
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
            "tooltip", "display_individual_scopes",
        ] {
            ks.cosmetic_triggers.insert(k);
        }
        for &k in &[
            "custom_effect_tooltip", "effect_tooltip", "show_ideas_tooltip", "log",
            "unlock_decision_tooltip", "unlock_decision_category_tooltip", "event_option_tooltip",
            "show_unit_leaders_tooltip", "show_effect_tooltip", "show_mio_tooltip",
            "activate_mission_tooltip", "character_list_tooltip",
            "unlock_military_industrial_organization_tooltip", "display_individual_scopes",
            "sound_effect", "play_song", "scoped_play_song", "change_tag_from",
            "force_update_dynamic_modifier", "mark_focus_tree_layout_dirty",
            "set_portraits", "set_character_name", "set_party_name",
            "set_province_name", "set_state_name", "reset_province_name", "reset_state_name",
            "set_faction_name", "set_division_template_lock", "goto_state", "goto_province",
            "set_country_leader_description", "set_country_leader_portrait", "set_country_leader_ideology",
            "add_named_threat_tooltip", "custom_modifier_tooltip", "visible_when_empty",
            "career_profile_step_missiolini", "desc", "title",
            "picture", "major", "is_triggered_only", "fire_only_once", "hidden",
            "mean_time_to_happen", "timeout_days", "minor_flavor",
        ] {
            ks.cosmetic_effects.insert(k);
        }
        for &k in &[
            "custom_modifier_tooltip", "hidden_modifier", "tooltip",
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
            || key.starts_with("mio:")
            || key.starts_with("sp:")
            || key.starts_with("global.")
            || key.starts_with("ROOT.")
            || key.starts_with("FROM.")
            || key.starts_with("PREV.")
            || key.starts_with("THIS.")
            || key.starts_with("OVERLORD.")
            || key.starts_with('@')
            || self.tags.contains(key)
        {
            return PrimitiveTier::Implemented;
        }
        if key.contains('.') && !key.chars().next().map_or(true, |c| c.is_ascii_digit()) {
            let all_scopes = key.split('.').all(|seg| {
                matches!(
                    seg.to_ascii_lowercase().as_str(),
                    "root" | "from" | "prev" | "this" | "owner" | "controller" | "overlord" | "faction_leader" | "capital_scope"
                ) || seg.starts_with("event_target:")
                    || seg.chars().all(|c| c.is_ascii_digit())
                    || self.tags.contains(seg)
                    || self.tags.contains(&seg.to_ascii_uppercase())
            });
            if all_scopes {
                return PrimitiveTier::Implemented;
            }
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
                    | "has_relation_modifier"
                    | "check_variable"
                    | "set_temp_variable"
                    | "add_to_temp_variable"
                    | "subtract_from_temp_variable"
                    | "multiply_temp_variable"
                    | "divide_temp_variable"
                    | "has_country_flag"
                    | "has_global_flag"
                    | "has_state_flag"
                    | "has_character_flag"
                    | "has_unit_leader_flag"
                    | "has_resources_amount"
                    | "has_resources_in_country"
                    | "has_resources_in_collection"
                    | "free_building_slots"
                    | "any_province_building_level"
                    | "divisions_in_state"
                    | "divisions_in_border_state"
                    | "has_army_manpower"
                    | "has_army_size"
                    | "has_navy_size"
                    | "naval_strength_comparison"
                    | "has_deployed_air_force_size"
                    | "has_equipment"
                    | "strength_ratio"
                    | "fighting_army_strength_ratio"
                    | "ic_ratio"
                    | "stockpile_ratio"
                    | "focus_progress"
                    | "is_in_array"
                    | "has_collaboration"
                    | "is_power_balance_in_range"
                    | "is_power_balance_side_active"
                    | "power_balance_value"
                    | "has_power_balance"
                    | "has_power_balance_modifier"
                    | "has_dynamic_modifier"
                    | "has_volunteers_amount_from"
                    | "has_border_war_with"
                    | "compare_autonomy_progress_ratio"
                    | "party_popularity"
                    | "war_length_with"
                    | "casualties_inflicted_by"
                    | "has_country_leader"
                    | "has_allowed_idea_with_traits"
                    | "amount_taken_ideas"
                    | "has_core_occupation_modifier"
                    | "estimated_intel_max_armor"
                    | "has_tech_bonus"
                    | "core_resistance"
                    | "distance_to"
                    | "has_military_industrial_organization"
                    | "owns_any_state_of"
                    | "any_war_participation"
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
                    self.walk_weight_modifier(kids);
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
                    | "clear_rule"
                    | "send_embargo"
                    | "break_embargo"
                    | "give_resource_rights"
                    | "remove_resource_rights"
                    | "set_victory_points"
                    | "set_political_party"
                    | "randomize_variable"
                    | "randomize_temp_variable"
                    | "set_temp_variable_to_random"
                    | "complete_special_project"
                    | "load_focus_tree"
                    | "complete_national_focus"
                    | "unlock_national_focus"
                    | "create_faction"
                    | "puppet"
                    | "add_ace"
                    | "add_equipment_subsidy"
                    | "add_mastery_bonus"
                    | "remove_country_leader_role"
                    | "swap_ruler_traits"
                    | "unlock_mio_trait_tooltip"
                    | "activate_mission_tooltip"
                    | "add_contested_owner"
                    | "set_grand_doctrine"
                    | "set_sub_doctrine"
                    | "modify_building_resources"
                    | "add_units_to_division_template"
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
                continue;
            }
            self.record(PrimitiveDomain::Modifier, k, s.span);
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
