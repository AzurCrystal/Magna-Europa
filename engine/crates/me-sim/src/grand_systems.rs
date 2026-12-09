//! 100% Native Clausewitz Modifier & Combat/Air Multiplier Synthesizer.
//!
//! ZERO handwritten tech trees, doctrine counters, or national spirit tables!
//! ALL Technologies (`common/technologies/*.txt`), Doctrines (`common/doctrines/**/*.txt`),
//! Military Industrial Organizations (`common/military_industrial_organization/`),
//! Special Projects (`common/special_projects/`), National Focuses, Decisions/Missions, Events,
//! Ideas, Laws, Advisors, Dynamic Modifiers, BoP, Autonomy, and Landmarks are natively compiled
//! and executed by `me_script::ScriptWorld`.

use crate::economy::EconomyState;
use me_script::world::CountryRuntime;

pub const NUM_BUILD_TYPES: usize = 6;
pub const NUM_PROD_LINES: usize = 8;
pub const NUM_RECRUIT_TYPES: usize = 3;
/// `[6 build + 8 prod + 3 recruit]`
pub const MACRO_CONT_DIM: usize = NUM_BUILD_TYPES + NUM_PROD_LINES + NUM_RECRUIT_TYPES;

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
    pub armor_speed_mult: f32,
    pub terrain_penalty_reduction: f32,
    pub river_crossing_bonus: f32,
    pub no_supply_grace_add: f32,
    pub equipment_capture_factor: f32,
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
            armor_speed_mult: 1.0,
            terrain_penalty_reduction: 0.0,
            river_crossing_bonus: 0.0,
            no_supply_grace_add: 0.0,
            equipment_capture_factor: 0.0,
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
    pub strat_bombing_mult: f32,
    pub intercept_eff_bonus: f32,
    pub night_penalty_mod: f32,
    pub weather_penalty_mod: f32,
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
            strat_bombing_mult: 1.0,
            intercept_eff_bonus: 0.0,
            night_penalty_mod: 0.0,
            weather_penalty_mod: 0.0,
            radar_detection_bonus: 0.0,
            state_aa_shootdown: 0.0,
        }
    }
}

#[inline]
pub fn current_year_float(start_date: &str, hour: u32) -> f32 {
    let mut parts = start_date.split('-');
    let y: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1936.0);
    let m: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let d: f32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1.0);
    y + (m - 1.0) / 12.0 + (d - 1.0) / 365.0 + (hour as f32) / (365.0 * 24.0)
}

#[inline]
pub fn prod_eff_cap(c: &CountryRuntime) -> f32 {
    // Native `c.modifiers.prod_eff_cap` already sums all machine_tools techs + ideas + MIOs!
    (0.50 + c.modifiers.prod_eff_cap).clamp(0.35, 1.25)
}

#[inline]
pub fn prod_eff_base(c: &CountryRuntime) -> f32 {
    (0.10 + c.modifiers.prod_eff_base).clamp(0.10, 0.55)
}

#[inline]
pub fn prod_eff_retention(c: &CountryRuntime) -> f32 {
    (0.10 + c.modifiers.line_change_eff).clamp(0.10, 0.85)
}

#[inline]
pub fn factory_output_mult(c: &CountryRuntime) -> f32 {
    let stab = (c.effective_stability() - 0.50) * 0.30;
    (1.0 + stab + c.modifiers.industrial_capacity_factory).clamp(0.35, 2.50)
}

/// Construction Speed Multiplier for building type `k` (`0=CIV, 1=MIL, 2=Synth, 3=Infra, 4=Radar/AA, 5=Forts`).
#[inline]
pub fn build_speed_mult(c: &CountryRuntime, k: usize) -> f32 {
    let m = &c.modifiers;
    let spec = match k {
        0 => m.prod_speed_industrial_complex,
        1 => m.prod_speed_arms_factory,
        2 => m.prod_speed_synth,
        3 => m.prod_speed_infrastructure + m.prod_speed_rail_way * 0.25 + m.prod_speed_supply_node * 0.15,
        4 => 0.5 * (m.prod_speed_radar + m.prod_speed_aa),
        _ => m.prod_speed_bunker + m.prod_speed_coastal_bunker * 0.25,
    };
    (1.0 + m.prod_speed_buildings + m.state_prod_speed_buildings * 0.25 + spec).clamp(0.20, 2.50)
}

#[inline]
pub fn research_speed_bonus(c: &CountryRuntime) -> f32 {
    let stab_b = (c.effective_stability() - 0.50).max(0.0) * 0.10;
    (c.modifiers.research_speed_factor + stab_b).clamp(-0.30, 1.00)
}

#[inline]
pub fn resource_extract_mult(c: &CountryRuntime) -> f32 {
    (1.0 + c.modifiers.local_resources_factor).clamp(0.50, 2.50)
}

#[inline]
pub fn synth_oil_rubber_per_unit(c: &CountryRuntime) -> (f32, f32) {
    // Base HOI4 synthetic refinery produces 2.0 oil-equiv fuel + 1.0 rubber (+1 per `rubber_processing` tier!)
    (2.0 + c.synth_oil_bonus, 1.0 + c.synth_rubber_bonus)
}

#[inline]
pub fn building_slot_mult(c: &CountryRuntime) -> f32 {
    (1.0 + c.modifiers.global_building_slots_factor + c.modifiers.local_building_slots_factor * 0.25)
        .clamp(0.50, 2.50)
}

#[inline]
pub fn intel_accuracy_bonus(c: &CountryRuntime) -> f32 {
    let agency = c.agency_level() as f32 * 0.09;
    let m = &c.modifiers;
    let b = agency
        + m.decryption_factor * 0.25
        + m.army_intel_factor * 0.20
        + m.intel_network_gain_factor * 0.10
        + m.intel_from_combat_factor * 0.08
        + c.tech_combat_bonuses[9] * 1.25;
    b.clamp(0.0, 0.70)
}

pub fn derived_combat_mods(c: &CountryRuntime) -> DerivedCombatMods {
    let m = &c.modifiers;
    let cb = &c.tech_combat_bonuses;
    let an = &c.base_tech_combat_anchor;
    let sr = (1.0 + cb[0]) / an[0].max(0.5);
    let hr = (1.0 + cb[1]) / an[1].max(0.5);
    let dr = (1.0 + cb[2]) / an[2].max(0.5);
    let br = (1.0 + cb[3]) / an[3].max(0.5);
    let ar = (1.0 + cb[4]) / an[4].max(0.5);
    let pr = (1.0 + cb[5]) / an[5].max(0.5);

    let decrypt = (c.agency_level() as f32) * 0.025 + m.decryption_factor * 0.10 + cb[9] * 0.35;
    let aa_mit = cb[8];

    let arm_sub_atk = m.army_infantry_attack_factor * 0.45
        + m.army_artillery_attack_factor * 0.12
        + m.motorized_attack_factor * 0.06
        + m.mechanized_attack_factor * 0.06
        + m.cavalry_attack_factor * 0.03
        + m.special_forces_attack_factor * 0.05
        + m.eq_soft_attack.clamp(-0.10, 0.15);
    let arm_sub_def = m.army_infantry_defence_factor * 0.45
        + m.army_artillery_defence_factor * 0.12
        + m.motorized_defence_factor * 0.06
        + m.mechanized_defence_factor * 0.06
        + m.cavalry_defence_factor * 0.03
        + m.special_forces_defence_factor * 0.05
        + m.eq_defense.clamp(-0.10, 0.15);

    DerivedCombatMods {
        soft_attack_mult: (sr * (1.0 + m.army_attack_factor + arm_sub_atk)).clamp(0.45, 2.50),
        hard_attack_mult: (hr * (1.0 + m.army_attack_factor + m.army_armor_attack_factor * 0.5 + m.eq_hard_attack.clamp(-0.10, 0.15)))
            .clamp(0.45, 2.50),
        defense_mult: (dr * (1.0 + m.army_defence_factor + arm_sub_def + (c.effective_war_support() - 0.50).max(0.0) * 0.12))
            .clamp(0.50, 2.30),
        breakthrough_mult: (br * (1.0 + m.breakthrough_factor + m.army_armor_attack_factor * 0.5 + m.eq_breakthrough.clamp(-0.10, 0.15)))
            .clamp(0.50, 2.50),
        armor_mult: (ar * (1.0 + m.eq_armor_value.clamp(-0.10, 0.15))).clamp(0.75, 2.50),
        piercing_mult: (pr * (1.0 + m.eq_ap_attack.clamp(-0.10, 0.15))).clamp(0.75, 2.80),
        max_org_mult: (1.0 + m.army_org_factor).clamp(0.55, 1.85),
        org_recovery_mult: (1.0 + m.army_org_regain).clamp(0.55, 1.85),
        reinforce_rate_add: m.land_reinforce_rate + m.initiative_factor * 0.15,
        decryption_combat_bonus: decrypt.clamp(0.0, 0.20),
        fort_extra_lvl: 0.0,
        aa_cas_mitigation: (aa_mit + m.cas_damage_reduction.max(0.0)).clamp(0.0, 0.35),
        aa_air_pen_mitigation: (aa_mit * 0.75 - m.enemy_air_sup_bonus_factor * 0.25).clamp(0.0, 0.35),
        core_attack_bonus: m.army_core_attack_factor.clamp(-0.30, 0.50),
        core_defense_bonus: m.army_core_defence_factor.clamp(-0.30, 0.50),
        supply_consumption_mult: (1.0 + m.supply_consumption_factor).clamp(0.55, 1.50),
        speed_mult: (1.0 + m.army_speed_factor + m.eq_maximum_speed.clamp(-0.15, 0.20)).clamp(0.65, 1.60),
        armor_speed_mult: (1.0 + m.army_armor_speed_factor).clamp(0.70, 1.60),
        terrain_penalty_reduction: m.terrain_penalty_reduction.clamp(-0.25, 0.40),
        river_crossing_bonus: m.river_crossing_factor.clamp(-0.25, 0.40),
        no_supply_grace_add: m.no_supply_grace.clamp(0.0, 144.0),
        equipment_capture_factor: m.equipment_capture_factor.clamp(0.0, 0.30),
    }
}

pub fn derived_air_mods(c: &CountryRuntime, econ: &EconomyState) -> DerivedAirMods {
    let m = &c.modifiers;
    let cb = &c.tech_combat_bonuses;
    let an = &c.base_tech_combat_anchor;
    let fr = (1.0 + cb[6]) / an[6].max(0.5);
    let cr = (1.0 + cb[7]) / an[7].max(0.5);
    let f_mult = (fr * (1.0 + m.air_attack_factor + m.eq_air_attack.clamp(-0.20, 0.30))).clamp(0.65, 2.30);
    let c_mult = (cr * (1.0 + m.air_cas_attack_factor + m.eq_air_ground_attack.clamp(-0.20, 0.30))).clamp(0.65, 2.35);
    let radar_tech = cb[9].clamp(0.0, 0.24);
    let aa_scale = (cb[8] * 3.5).clamp(0.0, 1.0);
    DerivedAirMods {
        fighter_attack_mult: f_mult,
        fighter_defense_mult: (0.5 + 0.5 * f_mult) * (1.0 + m.air_defence_factor + m.eq_air_defence.clamp(-0.20, 0.30)).clamp(0.6, 1.6),
        fighter_agility_mult: (0.4 + 0.6 * f_mult) * (1.0 + m.air_agility_factor + m.eq_air_agility.clamp(-0.20, 0.30)).clamp(0.6, 1.6),
        cas_attack_mult: c_mult,
        strat_bombing_mult: (1.0 + m.air_strat_bombing_factor + m.eq_air_bombing.clamp(-0.20, 0.35)).clamp(0.5, 2.2),
        intercept_eff_bonus: m.air_intercept_eff.clamp(-0.25, 0.50),
        night_penalty_mod: m.air_night_penalty.clamp(-0.50, 0.50),
        weather_penalty_mod: m.air_weather_penalty.clamp(-0.50, 0.50),
        radar_detection_bonus: (radar_tech + econ.radar_total * 0.015).clamp(0.0, 0.35),
        state_aa_shootdown: (econ.static_aa_total * 0.015 * (1.0 + 0.3 * aa_scale)).clamp(0.0, 0.35),
    }
}
