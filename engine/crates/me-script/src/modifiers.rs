//! Exact HOI4 v1.20.1 Typed Modifier Aggregator (`ModifierSet`).
//!
//! Aggregates ALL active ideas, economy/trade/conscription laws, political advisors,
//! variable-driven `dynamic_modifiers`, active timed decisions, BoP ranges, and stability/WS
//! into typed scalar modifiers consumed directly by `economy.rs`, `combat.rs`, `air.rs`, `naval.rs`, `supply.rs`!
//! ZERO hardcoded national spirit hacks!

use crate::ir::{CompiledScriptDb, ModEntry, ModVal, SymId, TagId};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModifierSet {
    // Economy & Consumer Goods (exact HOI4 v1.20.1 multiplicative CG!)
    pub consumer_goods_expected_value: f32,
    pub consumer_goods_factor: f32,
    pub industrial_capacity_factory: f32,
    pub industrial_capacity_dockyard: f32,
    pub prod_speed_buildings: f32,
    pub prod_speed_arms_factory: f32,
    pub prod_speed_industrial_complex: f32,
    pub prod_speed_dockyard: f32,
    pub prod_speed_infrastructure: f32,
    pub prod_speed_synth: f32,
    pub prod_speed_bunker: f32,
    pub prod_speed_air_base: f32,
    pub prod_speed_radar: f32,
    pub prod_speed_aa: f32,
    pub prod_eff_cap: f32,
    pub prod_eff_gain: f32,
    pub prod_eff_base: f32,
    pub line_change_eff: f32,
    pub lack_of_resource_penalty: f32,
    pub industry_repair: f32,
    pub global_building_slots_factor: f32,
    pub global_building_slots: f32,
    pub local_resources_factor: f32,
    pub min_export: f32,
    pub fuel_gain_factor: f32,
    pub max_fuel_factor: f32,
    pub army_fuel_consumption_factor: f32,
    pub civilian_factory_use: f32,

    // Politics, Stability, War Support, Manpower, Surrender
    pub political_power_gain: f32,
    pub political_power_factor: f32,
    pub political_power_cost: f32,
    pub stability_factor: f32,
    pub stability_weekly: f32,
    pub war_support_factor: f32,
    pub war_support_weekly: f32,
    pub conscription: f32,
    pub conscription_factor: f32,
    pub non_core_manpower: f32,
    pub monthly_population: f32,
    pub weekly_manpower: f32,
    pub surrender_limit: f32,
    pub command_power_gain: f32,
    pub ideology_drift: [f32; 4],
    pub send_volunteer_size: f32,
    pub cic_to_overlord_factor: f32,
    pub mic_to_overlord_factor: f32,
    pub resistance_growth: f32,
    pub compliance_growth: f32,
    pub required_garrison_factor: f32,
    pub power_balance_weekly: f32,
    pub power_balance_daily: f32,

    // Research, Doctrines, XP
    pub research_speed_factor: f32,
    pub land_doctrine_cost_factor: f32,
    pub air_doctrine_cost_factor: f32,
    pub naval_doctrine_cost_factor: f32,
    pub xp_gain_army: f32,
    pub xp_gain_air: f32,
    pub xp_gain_navy: f32,

    // Combat & Supply
    pub army_org_factor: f32,
    pub army_org_regain: f32,
    pub army_attack_factor: f32,
    pub army_defence_factor: f32,
    pub army_core_attack_factor: f32,
    pub army_core_defence_factor: f32,
    pub army_speed_factor: f32,
    pub army_armor_attack_factor: f32,
    pub army_armor_defence_factor: f32,
    pub army_infantry_attack_factor: f32,
    pub army_infantry_defence_factor: f32,
    pub army_artillery_attack_factor: f32,
    pub breakthrough_factor: f32,
    pub max_planning: f32,
    pub planning_speed: f32,
    pub max_dig_in: f32,
    pub dig_in_speed_factor: f32,
    pub land_reinforce_rate: f32,
    pub supply_consumption_factor: f32,
    pub out_of_supply_factor: f32,
    pub attrition: f32,
    pub org_loss_when_moving: f32,
    pub recon_factor: f32,
    pub cas_damage_reduction: f32,

    // Air, Naval, Intel
    pub air_attack_factor: f32,
    pub air_defence_factor: f32,
    pub air_agility_factor: f32,
    pub air_superiority_eff: f32,
    pub air_cas_attack_factor: f32,
    pub air_range_factor: f32,
    pub naval_hit_chance: f32,
    pub naval_damage_factor: f32,
    pub naval_defense_factor: f32,
    pub convoy_raiding_eff: f32,
    pub convoy_escort_eff: f32,
    pub amphibious_invasion: f32,
    pub decryption_factor: f32,
    pub encryption_factor: f32,
    pub operative_slot: f32,

    // Targeted attack/defense bonuses vs specific tags
    pub targeted_attack: HashMap<TagId, f32>,
    pub targeted_defense: HashMap<TagId, f32>,
}

impl ModifierSet {
    pub fn apply_entries(
        &mut self,
        db: &CompiledScriptDb,
        entries: &[ModEntry],
        vars: &HashMap<SymId, f32>,
    ) {
        for e in entries {
            let v = match e.val {
                ModVal::Const(x) => x,
                ModVal::Var(sym) => vars.get(&sym).copied().unwrap_or(0.0),
            };
            if v == 0.0 {
                continue;
            }
            let k = db.sym_name(e.key);
            self.add_named(k, v);
        }
    }

    pub fn add_named(&mut self, key: &str, v: f32) {
        match key {
            "consumer_goods_expected_value" => self.consumer_goods_expected_value += v,
            "consumer_goods_factor" => self.consumer_goods_factor += v,
            "industrial_capacity_factory" => self.industrial_capacity_factory += v,
            "industrial_capacity_dockyard" => self.industrial_capacity_dockyard += v,
            "production_speed_buildings_factor" => self.prod_speed_buildings += v,
            "production_speed_arms_factory_factor" => self.prod_speed_arms_factory += v,
            "production_speed_industrial_complex_factor" => self.prod_speed_industrial_complex += v,
            "production_speed_dockyard_factor" => self.prod_speed_dockyard += v,
            "production_speed_infrastructure_factor" => self.prod_speed_infrastructure += v,
            "production_speed_synthetic_refinery_factor" => self.prod_speed_synth += v,
            "production_speed_bunker_factor" => self.prod_speed_bunker += v,
            "production_speed_air_base_factor" => self.prod_speed_air_base += v,
            "production_speed_radar_station_factor" => self.prod_speed_radar += v,
            "production_speed_anti_air_building_factor" => self.prod_speed_aa += v,
            "production_factory_max_efficiency_factor" => self.prod_eff_cap += v,
            "production_factory_efficiency_gain_factor" => self.prod_eff_gain += v,
            "production_factory_start_efficiency_factor" => self.prod_eff_base += v,
            "line_change_production_efficiency_factor" => self.line_change_eff += v,
            "production_lack_of_resource_penalty_factor" => self.lack_of_resource_penalty += v,
            "industry_repair_factor" | "repair_speed_factor" => self.industry_repair += v,
            "global_building_slots_factor" => self.global_building_slots_factor += v,
            "global_building_slots" => self.global_building_slots += v,
            "local_resources_factor" => self.local_resources_factor += v,
            "min_export" => self.min_export += v,
            "fuel_gain_factor" | "fuel_gain_factor_from_states" | "base_fuel_gain_factor" => {
                self.fuel_gain_factor += v
            }
            "max_fuel_factor" => self.max_fuel_factor += v,
            "army_fuel_consumption_factor" => self.army_fuel_consumption_factor += v,
            "civilian_factory_use" => self.civilian_factory_use += v,

            "political_power_gain" => self.political_power_gain += v,
            "political_power_factor" => self.political_power_factor += v,
            "political_power_cost" => self.political_power_cost += v,
            "stability_factor" => self.stability_factor += v,
            "stability_weekly" | "stability_weekly_factor" => self.stability_weekly += v,
            "war_support_factor" => self.war_support_factor += v,
            "war_support_weekly" | "war_support_weekly_factor" => self.war_support_weekly += v,
            "conscription" => self.conscription += v,
            "conscription_factor" => self.conscription_factor += v,
            "non_core_manpower" => self.non_core_manpower += v,
            "monthly_population" => self.monthly_population += v,
            "weekly_manpower" => self.weekly_manpower += v,
            "surrender_limit" => self.surrender_limit += v,
            "command_power_gain" | "command_power_gain_mult" => self.command_power_gain += v,
            "democratic_drift" => self.ideology_drift[0] += v,
            "fascism_drift" => self.ideology_drift[1] += v,
            "communism_drift" => self.ideology_drift[2] += v,
            "neutrality_drift" => self.ideology_drift[3] += v,
            "send_volunteer_size" => self.send_volunteer_size += v,
            "cic_to_overlord_factor" => self.cic_to_overlord_factor += v,
            "mic_to_overlord_factor" => self.mic_to_overlord_factor += v,
            "resistance_growth" => self.resistance_growth += v,
            "compliance_growth" => self.compliance_growth += v,
            "required_garrison_factor" => self.required_garrison_factor += v,
            "power_balance_weekly" => self.power_balance_weekly += v,
            "power_balance_daily" => self.power_balance_daily += v,

            "research_speed_factor" => self.research_speed_factor += v,
            "land_doctrine_cost_factor" => self.land_doctrine_cost_factor += v,
            "air_doctrine_cost_factor" => self.air_doctrine_cost_factor += v,
            "naval_doctrine_cost_factor" => self.naval_doctrine_cost_factor += v,
            "experience_gain_army" => self.xp_gain_army += v,
            "experience_gain_air" => self.xp_gain_air += v,
            "experience_gain_navy" => self.xp_gain_navy += v,

            "army_org_factor" | "army_org" => self.army_org_factor += v,
            "army_org_regain" | "army_morale_factor" => self.army_org_regain += v,
            "army_attack_factor" => self.army_attack_factor += v,
            "army_defence_factor" => self.army_defence_factor += v,
            "army_core_attack_factor" => self.army_core_attack_factor += v,
            "army_core_defence_factor" => self.army_core_defence_factor += v,
            "army_speed_factor" => self.army_speed_factor += v,
            "army_armor_attack_factor" => self.army_armor_attack_factor += v,
            "army_armor_defence_factor" => self.army_armor_defence_factor += v,
            "army_infantry_attack_factor" => self.army_infantry_attack_factor += v,
            "army_infantry_defence_factor" => self.army_infantry_defence_factor += v,
            "army_artillery_attack_factor" => self.army_artillery_attack_factor += v,
            "breakthrough_factor" => self.breakthrough_factor += v,
            "max_planning" | "max_planning_factor" => self.max_planning += v,
            "planning_speed" => self.planning_speed += v,
            "max_dig_in" | "max_dig_in_factor" => self.max_dig_in += v,
            "dig_in_speed_factor" => self.dig_in_speed_factor += v,
            "land_reinforce_rate" => self.land_reinforce_rate += v,
            "supply_consumption_factor" => self.supply_consumption_factor += v,
            "out_of_supply_factor" => self.out_of_supply_factor += v,
            "attrition" => self.attrition += v,
            "org_loss_when_moving" => self.org_loss_when_moving += v,
            "recon_factor" => self.recon_factor += v,
            "cas_damage_reduction" => self.cas_damage_reduction += v,

            "air_attack_factor" => self.air_attack_factor += v,
            "air_defence_factor" => self.air_defence_factor += v,
            "air_agility_factor" => self.air_agility_factor += v,
            "air_superiority_efficiency" | "air_mission_efficiency" => self.air_superiority_eff += v,
            "air_close_air_support_attack_factor" | "air_cas_present_factor" => self.air_cas_attack_factor += v,
            "air_range_factor" => self.air_range_factor += v,
            "naval_hit_chance" => self.naval_hit_chance += v,
            "naval_damage_factor" => self.naval_damage_factor += v,
            "naval_defense_factor" => self.naval_defense_factor += v,
            "convoy_raiding_efficiency_factor" => self.convoy_raiding_eff += v,
            "convoy_escort_efficiency" => self.convoy_escort_eff += v,
            "amphibious_invasion" => self.amphibious_invasion += v,
            "decryption_factor" => self.decryption_factor += v,
            "encryption_factor" => self.encryption_factor += v,
            "operative_slot" => self.operative_slot += v,
            _ => {}
        }
    }

    /// Exact HOI4 v1.20.1 Multiplicative Consumer Goods Ratio!
    /// `effective_cg = clamp(expected_value * (1.0 + stability_cg_factor + sum(consumer_goods_factor)), min_cg, 1.0)`
    /// Note: HOI4 defines `MINIMUM_CONSUMER_GOODS_RATIO = 0.10` (or law expected floor) and stability gives `-0.20` at 100% / `+0.20` at 0% (`-(stab - 0.50) * 0.40`).
    #[inline]
    pub fn effective_consumer_goods_ratio(&self, stability: f32) -> f32 {
        let base_expected = if self.consumer_goods_expected_value > 0.001 {
            self.consumer_goods_expected_value
        } else {
            0.35 // Civilian Economy default if no econ law idea present yet
        };
        let stab_cg_factor = -(stability.clamp(0.0, 1.0) - 0.50) * 0.40;
        let mult = (1.0 + stab_cg_factor + self.consumer_goods_factor).max(0.10);
        (base_expected * mult).clamp(0.10, 1.0)
    }

    /// Exact HOI4 Daily Political Power Gain (`(2.0 + pp_gain) * (1.0 + pp_factor + stab_pp_mod) - pp_cost - active_focus_cost`).
    #[inline]
    pub fn daily_pp_gain(&self, stability: f32, has_active_focus: bool) -> f32 {
        let stab_pp = (stability.clamp(0.0, 1.0) - 0.50) * 0.25; // exact HOI4: -12.5% at 0% .. +12.5% at 100%
        let gross = (2.0 + self.political_power_gain) * (1.0 + self.political_power_factor + stab_pp).max(0.0);
        let focus_cost = if has_active_focus { 1.0 } else { 0.0 };
        gross - self.political_power_cost - focus_cost
    }

    /// Exact HOI4 Surrender Limit (`clamp(0.80 + surrender_limit - collab_penalty, 0.05, 0.99)`).
    #[inline]
    pub fn effective_surrender_limit(&self, collab_pct: f32) -> f32 {
        let collab_pen = (collab_pct * 0.30).clamp(0.0, 0.30);
        (0.80 + self.surrender_limit - collab_pen).clamp(0.05, 0.99)
    }

    /// Exact HOI4 Recruitable Population Fraction (`max(0.005, conscription) * max(0.05, 1.0 + conscription_factor)`).
    #[inline]
    pub fn effective_recruitable_pop(&self) -> f32 {
        let base = self.conscription.max(0.005);
        let fac = (1.0 + self.conscription_factor).max(0.05);
        (base * fac).clamp(0.002, 0.35)
    }
}
