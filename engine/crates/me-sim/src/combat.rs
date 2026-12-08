use crate::tactics::{effective_tactic_mods, roll_combat_tactics};
use crate::{ActiveCombat, Division, SimState};
use me_core::*;
use rand::Rng;

/// Exact HOI4 v1.20.1 (`00_defines.lua`) expected damage scales per hit:
/// - LAND_COMBAT_ORG_DAMAGE_MODIFIER = 0.053, ORG_DICE = 4 -> avg 2.5 * 0.053 = 0.1325
/// - LAND_COMBAT_STR_DAMAGE_MODIFIER = 0.060, STR_DICE = 2 -> avg 1.5 * 0.060 = 0.0900
/// - Armor-on-soft raises org dice 4 -> 6 (avg 3.5 * 0.053 = 0.1855, i.e. exact 1.40x)
pub const HOI4_ORG_DAMAGE_PER_HIT: f32 = 2.5 * 0.053;
pub const HOI4_STR_DAMAGE_PER_HIT: f32 = 1.5 * 0.060;

/// Zero-allocation O(U + C) scratch index for hourly combat spawning, resolution, and movement blocking.
#[derive(Debug, Clone)]
pub struct CombatScratch {
    pub prov_def_mask: Vec<u8>,
    pub prov_has_combat: Vec<u8>,
    pub prov_unit_head: Vec<u16>,
    pub prov_att_head: Vec<u16>,
    pub unit_next_prov: Vec<u16>,
    pub unit_next_att: Vec<u16>,
    pub unit_in_combat: Vec<u8>,
    pub touched_unit_provs: Vec<u16>,
    pub touched_att_provs: Vec<u16>,
    pub touched_combat_provs: Vec<u16>,
}

impl CombatScratch {
    pub fn new(n_prov: usize, n_units: usize) -> Self {
        Self {
            prov_def_mask: vec![0; n_prov],
            prov_has_combat: vec![0; n_prov],
            prov_unit_head: vec![u16::MAX; n_prov],
            prov_att_head: vec![u16::MAX; n_prov],
            unit_next_prov: vec![u16::MAX; n_units],
            unit_next_att: vec![u16::MAX; n_units],
            unit_in_combat: vec![0; n_units],
            touched_unit_provs: Vec::with_capacity(1024),
            touched_att_provs: Vec::with_capacity(512),
            touched_combat_provs: Vec::with_capacity(128),
        }
    }

    pub fn ensure_units(&mut self, n_units: usize) {
        if self.unit_next_prov.len() < n_units {
            self.unit_next_prov.resize(n_units, u16::MAX);
            self.unit_next_att.resize(n_units, u16::MAX);
            self.unit_in_combat.resize(n_units, 0);
        }
    }

    pub fn clear_combat_flags(&mut self) {
        for &p in &self.touched_combat_provs {
            self.prov_has_combat[p as usize] = 0;
        }
        self.touched_combat_provs.clear();
    }

    pub fn mark_active_combats(&mut self, combats: &[ActiveCombat], units: &[Division], is_8nation: bool) {
        self.clear_combat_flags();
        self.ensure_units(units.len());
        for c in combats {
            let dp = c.defender_prov as usize;
            if self.prov_has_combat[dp] == 0 {
                self.prov_has_combat[dp] = 1;
                self.touched_combat_provs.push(c.defender_prov);
            }
        }
        // O(U) fast check for every division using O(1) `prov_has_combat` lookup first (coalition-aware!)
        for (uid, u) in units.iter().enumerate() {
            if !u.alive {
                self.unit_in_combat[uid] = 0;
                continue;
            }
            let at_def = self.prov_has_combat[u.prov as usize] != 0;
            let at_tgt = u.target_prov.map_or(false, |tp| self.prov_has_combat[tp as usize] != 0);
            if !at_def && !at_tgt {
                self.unit_in_combat[uid] = 0;
            } else {
                self.unit_in_combat[uid] = if is_unit_in_combat_coalition(combats, u, is_8nation) { 1 } else { 0 };
            }
        }
    }
}

/// Resolves one hourly tick of all active land battles using HOI4's core combat mechanics:
/// - Terrain combat width + multi-direction flanking support width
/// - Frontline vs reserve + hourly `reinforce_rate` dice rolls (including Reinforce Meme)
/// - Soft/hard attack vs hardness, defense/breakthrough 10% vs 40% hit model
/// - Armor vs Piercing (+40% org damage / -50% damage taken when unpierced)
/// - Terrain, river crossing, entrenchment, planning, fort, supply, and encirclement modifiers
/// - Retreat & instant encirclement pocket destruction when surrounded.
pub fn resolve_combats_hour(state: &mut SimState) {
    if state.combats.is_empty() {
        return;
    }
    let scenario = state.scenario.clone();
    let is_8n = state.is_8nation;
    let mut finished_indices: Vec<usize> = Vec::new();
    let mut retreat_events: Vec<(u16, u16, u8)> = Vec::new(); // (unit_id, defender_prov, attacker_faction)

    // Build O(U) intrusive per-province unit & attacker lists in reverse order so iteration is exact 0..U-1!
    let n_u = state.units.len();
    state.combat_scratch.ensure_units(n_u);
    state.combat_scratch.touched_unit_provs.clear();
    state.combat_scratch.touched_att_provs.clear();
    for uid in (0..n_u).rev() {
        let u = &state.units[uid];
        if !u.alive || u.retreating {
            continue;
        }
        let p = u.prov as usize;
        if state.combat_scratch.prov_unit_head[p] == u16::MAX {
            state.combat_scratch.touched_unit_provs.push(u.prov);
        }
        state.combat_scratch.unit_next_prov[uid] = state.combat_scratch.prov_unit_head[p];
        state.combat_scratch.prov_unit_head[p] = uid as u16;

        if u.org > 0.5 {
            if let Some(tp) = u.target_prov {
                let tpu = tp as usize;
                if state.combat_scratch.prov_att_head[tpu] == u16::MAX {
                    state.combat_scratch.touched_att_provs.push(tp);
                }
                state.combat_scratch.unit_next_att[uid] = state.combat_scratch.prov_att_head[tpu];
                state.combat_scratch.prov_att_head[tpu] = uid as u16;
            }
        }
    }

    let mut att_ids: Vec<u16> = Vec::with_capacity(16);
    let mut def_ids: Vec<u16> = Vec::with_capacity(16);
    let mut att_provs: Vec<u16> = Vec::with_capacity(8);

    // Precompute exact per-nation combat/M3/fuel modifiers ONCE per tick so coalition divisions use their OWN nation's tech & fuel!
    let mut nat_mods = [crate::grand_systems::DerivedCombatMods::default(); MAX_NATIONS];
    let mut nat_m3_cbt = [1.0f32; MAX_NATIONS];
    let mut nat_fuel_mod = [1.0f32; MAX_NATIONS];
    for c in 0..state.num_nations.min(MAX_NATIONS) {
        nat_mods[c] = state.grand[c].derived_combat_mods(&state.economy[c]);
        nat_m3_cbt[c] = state.major_mech.derived_bonus_mults(c as CountryId, is_8n).1;
        nat_fuel_mod[c] = 0.35 + 0.65 * state.economy[c].fuel_ratio;
    }

    for ci in 0..state.combats.len() {
        let def_prov = state.combats[ci].defender_prov;
        let att_country = state.combats[ci].attacker_country;
        let def_country = state.controllers[def_prov as usize];
        if !state.diplomacy.is_at_war(att_country, def_country, state.war_active) {
            finished_indices.push(ci);
            continue;
        }
        let att_fac = (nation_faction(att_country, is_8n) as usize).min(2);
        let def_fac = (nation_faction(def_country, is_8n) as usize).min(2);

        att_ids.clear();
        def_ids.clear();
        att_provs.clear();

        let mut cur_d = state.combat_scratch.prov_unit_head[def_prov as usize];
        while cur_d != u16::MAX {
            let uid = cur_d as usize;
            let u = &state.units[uid];
            if u.alive && !u.retreating && same_faction(u.country, def_country, is_8n) && u.prov == def_prov {
                def_ids.push(cur_d);
            }
            cur_d = state.combat_scratch.unit_next_prov[uid];
        }
        let mut cur_a = state.combat_scratch.prov_att_head[def_prov as usize];
        while cur_a != u16::MAX {
            let uid = cur_a as usize;
            let u = &state.units[uid];
            if u.alive
                && !u.retreating
                && same_faction(u.country, att_country, is_8n)
                && u.target_prov == Some(def_prov)
                && u.org > 0.5
            {
                if scenario.neighbors(u.prov).iter().any(|e| e.to == def_prov) {
                    att_ids.push(cur_a);
                    if !att_provs.contains(&u.prov) {
                        att_provs.push(u.prov);
                    }
                }
            }
            cur_a = state.combat_scratch.unit_next_att[uid];
        }

        if att_ids.is_empty() || def_ids.is_empty() {
            finished_indices.push(ci);
            continue;
        }

        let terrain_type = scenario.provinces[def_prov as usize].terrain;
        let terrain = scenario.terrains[terrain_type as usize];
        let reg_id = scenario.provinces[def_prov as usize].region_local_id as usize;
        let reg_state = state.regions.get(reg_id).cloned().unwrap_or_default();

        // 12-hour HOI4 combat tactic swap (`TACTIC_SWAP_FREQUENCEY = 12`)
        if state.combats[ci].hours_active % 12 == 0 {
            let att_has_armor = att_ids.iter().any(|&id| {
                let u = &state.units[id as usize];
                state.designer[(u.country as usize).min(MAX_NATIONS - 1)].templates[u.template_id as usize].is_armor
            });
            let att_rec = att_ids
                .iter()
                .map(|&id| {
                    let u = &state.units[id as usize];
                    state.designer[(u.country as usize).min(MAX_NATIONS - 1)].templates[u.template_id as usize].recon
                })
                .fold(0.0f32, f32::max);
            let def_rec = def_ids
                .iter()
                .map(|&id| {
                    let u = &state.units[id as usize];
                    state.designer[(u.country as usize).min(MAX_NATIONS - 1)].templates[u.template_id as usize].recon
                })
                .fold(0.0f32, f32::max);
            let (at, dt) =
                roll_combat_tactics(att_has_armor, att_rec, def_rec, terrain_type, &mut state.rng);
            state.combats[ci].att_tactic = at;
            state.combats[ci].def_tactic = dt;
        }
        let (tac_att_mod, tac_def_mod, tac_wid_mod) =
            effective_tactic_mods(state.combats[ci].att_tactic, state.combats[ci].def_tactic);

        let extra_dirs = att_provs.len().saturating_sub(1) as f32;
        let combat_width = ((terrain.combat_width + extra_dirs * terrain.combat_support_width)
            * (1.0 + tac_wid_mod))
            .max(20.0);

        // Partition into engaged (fitting width) vs reserves
        // Keep previously engaged units engaged first; try reinforce rolls for reserves.
        let mut att_engaged: Vec<u16> = Vec::new();
        let mut att_reserves: Vec<u16> = Vec::new();
        let mut def_engaged: Vec<u16> = Vec::new();
        let mut def_reserves: Vec<u16> = Vec::new();

        let prev_att_eng = state.combats[ci].engaged_attackers.clone();
        let prev_def_eng = state.combats[ci].engaged_defenders.clone();

        for &uid in &att_ids {
            if prev_att_eng.contains(&uid) {
                att_engaged.push(uid);
            } else {
                att_reserves.push(uid);
            }
        }
        for &uid in &def_ids {
            if prev_def_eng.contains(&uid) {
                def_engaged.push(uid);
            } else {
                def_reserves.push(uid);
            }
        }

        // Fill initial front if newly started combat (using each division's own nation DynamicTemplate!)
        let att_c = (att_country as usize).min(MAX_NATIONS - 1);
        let def_c = (def_country as usize).min(MAX_NATIONS - 1);
        let mut att_w: f32 = att_engaged
            .iter()
            .map(|&id| {
                let u = &state.units[id as usize];
                state.designer[(u.country as usize).min(MAX_NATIONS - 1)].templates[u.template_id as usize].combat_width
            })
            .sum();
        let mut def_w: f32 = def_engaged
            .iter()
            .map(|&id| {
                let u = &state.units[id as usize];
                state.designer[(u.country as usize).min(MAX_NATIONS - 1)].templates[u.template_id as usize].combat_width
            })
            .sum();

        let att_mods = nat_mods[att_c];
        let def_mods = nat_mods[def_c];

        let is_new = state.combats[ci].hours_active == 0;
        for uid in att_reserves {
            let uc = (state.units[uid as usize].country as usize).min(MAX_NATIONS - 1);
            let tmpl = &state.designer[uc].templates[state.units[uid as usize].template_id as usize];
            let w = tmpl.combat_width;
            if att_w + w <= combat_width * 1.15 || att_engaged.is_empty() {
                let reinforce_chance = if is_new {
                    1.0
                } else {
                    let sup = state.units[uid as usize].supply_ratio;
                    (0.02 + 0.02 * sup + nat_mods[uc].reinforce_rate_add + tmpl.reinforce_bonus).clamp(0.01, 0.30)
                };
                if is_new || state.rng.gen::<f32>() < reinforce_chance {
                    att_engaged.push(uid);
                    att_w += w;
                }
            }
        }
        for uid in def_reserves {
            let uc = (state.units[uid as usize].country as usize).min(MAX_NATIONS - 1);
            let tmpl = &state.designer[uc].templates[state.units[uid as usize].template_id as usize];
            let w = tmpl.combat_width;
            if def_w + w <= combat_width * 1.15 || def_engaged.is_empty() {
                let reinforce_chance = if is_new {
                    1.0
                } else {
                    let sup = state.units[uid as usize].supply_ratio;
                    (0.02 + 0.02 * sup + nat_mods[uc].reinforce_rate_add + tmpl.reinforce_bonus).clamp(0.01, 0.30)
                };
                if is_new || state.rng.gen::<f32>() < reinforce_chance {
                    def_engaged.push(uid);
                    def_w += w;
                }
            }
        }

        if att_engaged.is_empty() || def_engaged.is_empty() {
            finished_indices.push(ci);
            continue;
        }

        // Overstacking penalty: exact HOI4 COMBAT_OVER_WIDTH_PENALTY = -1.0 per %, max -0.33
        let att_over = ((att_w - combat_width).max(0.0) / combat_width).min(0.33);
        let def_over = ((def_w - combat_width).max(0.0) / combat_width).min(0.33);
        // Live mutable physical fort level ONLY (no global magic forts!), with HOI4 multi-direction flanking (-1/extra dir, floor 1)
        let raw_fort_lvl = state.buildings.effective_fort(def_prov as usize);
        let extra_att_dirs = att_provs.len().saturating_sub(1) as f32;
        let fort_lvl = if raw_fort_lvl > 0.01 {
            (raw_fort_lvl - extra_att_dirs).max(1.0)
        } else {
            0.0
        };
        if raw_fort_lvl > 0.01 && !att_engaged.is_empty() {
            state.buildings.damage_fort_in_combat(def_prov as usize, 0.008 * (att_engaged.len() as f32).min(6.0));
        }

        // HOI4 NIntel + Decryption/Intel Agency + M2 Active 30-day Cipher Decryption Surge combat bonus!
        let att_intel_bonus = state.fog[att_fac]
            .combat_intel_bonus(state.fog[def_fac].army_intel)
            + state.fog[att_fac].active_decrypt_combat_bonus()
            + att_mods.decryption_combat_bonus;
        let def_intel_bonus = state.fog[def_fac]
            .combat_intel_bonus(state.fog[att_fac].army_intel)
            + state.fog[def_fac].active_decrypt_combat_bonus()
            + def_mods.decryption_combat_bonus;

        // Record dynamic combat intel gained by both factions (using live DynamicTemplate recon!)
        let att_avg_recon = att_engaged
            .iter()
            .map(|&id| {
                let u = &state.units[id as usize];
                state.designer[(u.country as usize).min(MAX_NATIONS - 1)].templates[u.template_id as usize].recon
            })
            .sum::<f32>()
            / att_engaged.len().max(1) as f32;
        let def_avg_recon = def_engaged
            .iter()
            .map(|&id| {
                let u = &state.units[id as usize];
                state.designer[(u.country as usize).min(MAX_NATIONS - 1)].templates[u.template_id as usize].recon
            })
            .sum::<f32>()
            / def_engaged.len().max(1) as f32;
        state.fog[att_fac].record_combat_intel(def_engaged.len(), att_avg_recon);
        state.fog[def_fac].record_combat_intel(att_engaged.len(), def_avg_recon);

        // Exact HOI4 v1.20.1 4-tier graduated piercing damage multiplier:
        // PIERCING_THRESHOLDS = {1.00, 0.75, 0.50, 0.00} -> {1.00, 0.80, 0.65, 0.50}
        let piercing_mult = |piercing: f32, armor: f32| -> f32 {
            if armor <= 0.01 {
                return 1.0;
            }
            let r = piercing / armor;
            if r >= 1.0 {
                1.00
            } else if r >= 0.75 {
                0.80
            } else if r >= 0.50 {
                0.65
            } else {
                0.50
            }
        };

        // Compute damage dealt by each engaged attacker to a random engaged defender
        let mut org_dmg = vec![0.0f32; state.units.len()];
        let mut hp_dmg = vec![0.0f32; state.units.len()];

        // Day/Night (`BASE_NIGHT_ATTACK_PENALTY = -0.50`) + Weather/Mud + Air Superiority (`-0.35`)
        let is_night = state.is_night_at(def_prov);
        let night_att_pen = if is_night { -0.50 } else { 0.0 };
        let weather_att_pen = match reg_state.weather {
            1 => -0.10, // LightRain
            2 => -0.25, // HeavyRain
            3 => -0.40, // Mud
            _ => 0.0,
        };
        let att_air_sup = match att_fac as u8 {
            FACTION_AXIS => reg_state.ger_air_sup,
            FACTION_COMINTERN => reg_state.comintern_air_sup,
            _ => 1.0 - reg_state.ger_air_sup,
        };
        let def_air_sup = match def_fac as u8 {
            FACTION_AXIS => reg_state.ger_air_sup,
            FACTION_COMINTERN => reg_state.comintern_air_sup,
            _ => 1.0 - reg_state.ger_air_sup,
        };
        // Exact `common/terrain/00_terrain.txt` `enemy_army_bonus_air_superiority_factor` + real per-division `aa_power`!
        let terrain_air_sup_factor = match terrain_type {
            TerrainType::Urban => 0.50,
            TerrainType::Jungle => 0.75,
            TerrainType::Forest | TerrainType::Mountain => 0.90,
            TerrainType::Hills => 0.95,
            _ => 1.00,
        };
        let att_div_aa = att_engaged
            .iter()
            .map(|&id| {
                let u = &state.units[id as usize];
                state.designer[(u.country as usize).min(MAX_NATIONS - 1)].templates[u.template_id as usize].aa_power
            })
            .sum::<f32>()
            / att_engaged.len().max(1) as f32;
        let def_div_aa = def_engaged
            .iter()
            .map(|&id| {
                let u = &state.units[id as usize];
                state.designer[(u.country as usize).min(MAX_NATIONS - 1)].templates[u.template_id as usize].aa_power
            })
            .sum::<f32>()
            / def_engaged.len().max(1) as f32;
        let att_aa_air_mit = (att_mods.aa_air_pen_mitigation + att_div_aa * 0.012).clamp(0.0, 0.75);
        let def_aa_air_mit = (def_mods.aa_air_pen_mitigation + def_div_aa * 0.012).clamp(0.0, 0.75);
        let att_aa_cas_mit = (att_mods.aa_cas_mitigation + att_div_aa * 0.015).clamp(0.0, 0.75);
        let def_aa_cas_mit = (def_mods.aa_cas_mitigation + def_div_aa * 0.015).clamp(0.0, 0.75);

        // Enemy air superiority penalizes defense up to -35% (`ENEMY_AIR_SUPERIORITY_IMPACT = -0.35`),
        // mitigated by Terrain cover + real Divisional AA (`aa_power`) + AA Tech!
        let def_enemy_air_pen =
            -0.35 * ((att_air_sup - 0.5).max(0.0) * 2.0) * terrain_air_sup_factor * (1.0 - def_aa_air_mit);
        let att_enemy_air_pen =
            -0.35 * ((def_air_sup - 0.5).max(0.0) * 2.0) * terrain_air_sup_factor * (1.0 - att_aa_air_mit);

        // Friendly CAS air support bonus (`AIR_SUPPORT_BASE = +0.25`) + direct CAS bombing (`0.035`),
        // reduced by opponent real Divisional AA (`aa_power`) + AA Tech!
        let att_cas_pool = match att_fac as u8 {
            FACTION_AXIS => reg_state.ger_cas_power,
            FACTION_COMINTERN => reg_state.comintern_cas_power,
            _ => reg_state.pol_cas_power,
        };
        let def_cas_pool = match def_fac as u8 {
            FACTION_AXIS => reg_state.ger_cas_power,
            FACTION_COMINTERN => reg_state.comintern_cas_power,
            _ => reg_state.pol_cas_power,
        };
        let max_cas_planes = def_w * 3.0; // `LAND_AIR_COMBAT_MAX_PLANES_PER_ENEMY_WIDTH = 3`
        let att_cas_active = att_cas_pool.min(max_cas_planes * 15.0) * (1.0 - def_aa_cas_mit);
        let def_cas_active = def_cas_pool.min(att_w * 3.0 * 15.0) * (1.0 - att_aa_cas_mit);
        let att_cas_bonus = (att_cas_active / (def_w * 18.0).max(100.0)).min(1.0) * 0.25;
        let def_cas_bonus = (def_cas_active / (att_w * 18.0).max(100.0)).min(1.0) * 0.25;

        // Apply direct hourly CAS Org & HP bombing onto engaged enemy units (`LAND_AIR_COMBAT_* = 0.035`)
        let mut cas_dmg_total = 0.0f32;
        if att_cas_active > 1.0 && !def_engaged.is_empty() {
            let per_def = (att_cas_active * 0.0022) / def_engaged.len() as f32;
            for &did in &def_engaged {
                org_dmg[did as usize] += per_def * 3.0 * 0.035;
                hp_dmg[did as usize] += per_def * 1.5 * 0.035;
                cas_dmg_total += per_def * 3.0 * 0.035;
            }
        }
        if def_cas_active > 1.0 && !att_engaged.is_empty() {
            let per_att = (def_cas_active * 0.0022) / att_engaged.len() as f32;
            for &aid in &att_engaged {
                org_dmg[aid as usize] += per_att * 3.0 * 0.035;
                hp_dmg[aid as usize] += per_att * 1.5 * 0.035;
            }
        }

        // Exact HOI4 v1.20.1 calibrated hit damage scales (`0.1325` org / `0.0900` HP per hit)
        let hourly_org_scale = HOI4_ORG_DAMAGE_PER_HIT;
        let hourly_hp_scale = HOI4_STR_DAMAGE_PER_HIT;

        let corps_cap = scenario.defines.corps_commander_cap;
        let terr_idx = (terrain_type as usize).min(7);
        for &aid in &att_engaged {
            let target_idx = state.rng.gen_range(0..def_engaged.len());
            let did = def_engaged[target_idx];
            let a = &state.units[aid as usize];
            let d = &state.units[did as usize];
            let ta = &state.designer[(a.country as usize).min(MAX_NATIONS - 1)].templates[a.template_id as usize];
            let td = &state.designer[(d.country as usize).min(MAX_NATIONS - 1)].templates[d.template_id as usize];
            let a_cmd = state.command[(a.country as usize).min(MAX_NATIONS - 1)].unit_bonus(a.army_id, ta.is_armor, corps_cap);
            let d_cmd = state.command[(d.country as usize).min(MAX_NATIONS - 1)].unit_bonus(d.army_id, td.is_armor, corps_cap);

            // Edge river penalty + Engineer/Marine template river bonus + Makeshift Bridges CP ability!
            let river_pen = scenario
                .neighbors(a.prov)
                .iter()
                .find(|e| e.to == def_prov)
                .map(|e| match e.river {
                    RiverCrossing::None => 0.0,
                    RiverCrossing::Small => -0.30,
                    RiverCrossing::Large => -0.60,
                })
                .unwrap_or(0.0);
            let eff_river = (river_pen + ta.river_attack + a_cmd.river_bonus).min(0.0);
            let fort_pen = (-(fort_lvl * 0.15).min(0.75) + ta.fort_attack + a_cmd.fort_bonus).min(0.0);
            let tmpl_terr_mod = ta.terrain_attack[terr_idx]
                + if terrain_type == TerrainType::Mountain { a_cmd.mountain_bonus } else { 0.0 };
            let enc_pen = if a.encircled { -0.30 } else { 0.0 };
            let sup_pen = -0.33 * (1.0 - a.supply_ratio);
            let exp_mod = (a.experience - 0.25) * 0.5;
            let plan_mod = a.planning;

            let a_c = (a.country as usize).min(MAX_NATIONS - 1);
            let d_c = (d.country as usize).min(MAX_NATIONS - 1);
            let a_mods = &nat_mods[a_c];
            let d_mods = &nat_mods[d_c];
            let att_mult = ((1.0
                + terrain.attack_modifier
                + tmpl_terr_mod
                + eff_river
                + fort_pen
                + enc_pen
                + sup_pen
                + exp_mod
                + plan_mod
                + att_intel_bonus
                + tac_att_mod
                + night_att_pen
                + weather_att_pen
                + att_cas_bonus
                - att_over)
                * a_cmd.attack_mult * nat_m3_cbt[a_c])
                .max(0.10);

            let def_mult = ((1.0
                + d.entrenchment * 0.02
                + (if d.encircled { -0.30 } else { 0.0 })
                - 0.33 * (1.0 - d.supply_ratio)
                + (d.experience - 0.25) * 0.5
                + def_intel_bonus
                + tac_def_mod
                + def_enemy_air_pen
                - def_over)
                * d_cmd.defense_mult * nat_m3_cbt[d_c])
                .max(0.10);

            // Real per-division strength = min(HP ratio, equipment fill) — no double penalty!
            let str_a = (a.hp / ta.max_hp.max(1.0)).min(a.equip.combat_strength_mult()).clamp(0.10, 1.0);
            let str_d = (d.hp / td.max_hp.max(1.0)).min(d.equip.combat_strength_mult()).clamp(0.10, 1.0);
            let a_fuel = if ta.is_armor || ta.is_motorized { nat_fuel_mod[a_c] } else { 1.0 };
            let d_fuel = if td.is_armor || td.is_motorized { nat_fuel_mod[d_c] } else { 1.0 };
            let raw_att = (ta.soft_attack * a_mods.soft_attack_mult * (1.0 - td.hardness)
                + ta.hard_attack * a_mods.hard_attack_mult * td.hardness)
                * str_a
                * att_mult
                * a_fuel;
            let eff_def = td.defense * d_mods.defense_mult * str_d * def_mult * d_fuel;

            // HOI4 10% defended hits + 40% undefended critical hits
            let defended = raw_att.min(eff_def);
            let crit = (raw_att - eff_def).max(0.0);
            let hits = defended * 0.10 + crit * 0.40;

            // Exact HOI4 Armor vs Piercing scaled by live per-division tank/equipment fill!
            let eff_armor_a = ta.armor * a_mods.armor_mult * a.equip.armor_fill_mult(ta);
            let eff_armor_d = td.armor * d_mods.armor_mult * d.equip.armor_fill_mult(td);
            let eff_piercing_a = ta.piercing * a_mods.piercing_mult * a.equip.equip_ratio;
            let eff_piercing_d = td.piercing * d_mods.piercing_mult * d.equip.equip_ratio;
            let armor_org_bonus = if eff_armor_a > eff_piercing_d { 1.40 } else { 1.0 };
            let pierce_factor = piercing_mult(eff_piercing_a, eff_armor_d);

            // Last Stand CP ability: defender ignores org damage at cost of +25% HP loss!
            if !d_cmd.last_stand {
                org_dmg[did as usize] += hits * hourly_org_scale * armor_org_bonus * pierce_factor;
            }
            hp_dmg[did as usize] += hits * hourly_hp_scale * pierce_factor * if d_cmd.last_stand { 1.25 } else { 1.0 };
        }

        // Defenders fire back against attackers' breakthrough
        for &did in &def_engaged {
            let target_idx = state.rng.gen_range(0..att_engaged.len());
            let aid = att_engaged[target_idx];
            let d = &state.units[did as usize];
            let a = &state.units[aid as usize];
            let td = &state.designer[(d.country as usize).min(MAX_NATIONS - 1)].templates[d.template_id as usize];
            let ta = &state.designer[(a.country as usize).min(MAX_NATIONS - 1)].templates[a.template_id as usize];
            let d_cmd = state.command[(d.country as usize).min(MAX_NATIONS - 1)].unit_bonus(d.army_id, td.is_armor, corps_cap);
            let a_cmd = state.command[(a.country as usize).min(MAX_NATIONS - 1)].unit_bonus(a.army_id, ta.is_armor, corps_cap);

            let d_c = (d.country as usize).min(MAX_NATIONS - 1);
            let a_c = (a.country as usize).min(MAX_NATIONS - 1);
            let d_mods = &nat_mods[d_c];
            let a_mods = &nat_mods[a_c];
            let def_mult = ((1.0
                + d.entrenchment * 0.02
                + (if d.encircled { -0.30 } else { 0.0 })
                - 0.33 * (1.0 - d.supply_ratio)
                + (d.experience - 0.25) * 0.5
                + def_intel_bonus
                + tac_def_mod
                + def_cas_bonus
                - def_over)
                * d_cmd.defense_mult * nat_m3_cbt[d_c])
                .max(0.10);

            let att_brk_mult = ((1.0
                + a.planning
                + att_intel_bonus
                + att_enemy_air_pen
                + (if a.encircled { -0.30 } else { 0.0 })
                - 0.33 * (1.0 - a.supply_ratio)
                - att_over)
                * a_cmd.attack_mult * nat_m3_cbt[a_c])
                .max(0.10);

            let str_d = (d.hp / td.max_hp.max(1.0)).min(d.equip.combat_strength_mult()).clamp(0.10, 1.0);
            let str_a = (a.hp / ta.max_hp.max(1.0)).min(a.equip.combat_strength_mult()).clamp(0.10, 1.0);
            let a_fuel = if ta.is_armor || ta.is_motorized { nat_fuel_mod[a_c] } else { 1.0 };
            let d_fuel = if td.is_armor || td.is_motorized { nat_fuel_mod[d_c] } else { 1.0 };
            let raw_fire = (td.soft_attack * d_mods.soft_attack_mult * (1.0 - ta.hardness)
                + td.hard_attack * d_mods.hard_attack_mult * ta.hardness)
                * str_d
                * def_mult
                * d_fuel;
            let eff_brk = ta.breakthrough * a_mods.breakthrough_mult * str_a * att_brk_mult * a_fuel;

            let blocked = raw_fire.min(eff_brk);
            let crit = (raw_fire - eff_brk).max(0.0);
            let hits = blocked * 0.10 + crit * 0.40;

            let eff_armor_d = td.armor * d_mods.armor_mult * d.equip.armor_fill_mult(td);
            let eff_armor_a = ta.armor * a_mods.armor_mult * a.equip.armor_fill_mult(ta);
            let eff_piercing_d = td.piercing * d_mods.piercing_mult * d.equip.equip_ratio;
            let eff_piercing_a = ta.piercing * a_mods.piercing_mult * a.equip.equip_ratio;
            let armor_org_bonus = if eff_armor_d > eff_piercing_a { 1.40 } else { 1.0 };
            let pierce_factor = piercing_mult(eff_piercing_d, eff_armor_a);

            // Force Attack CP ability: attacker ignores org loss at cost of +25% HP loss!
            if !a_cmd.force_attack {
                org_dmg[aid as usize] += hits * hourly_org_scale * armor_org_bonus * pierce_factor;
            }
            hp_dmg[aid as usize] += hits * hourly_hp_scale * pierce_factor * if a_cmd.force_attack { 1.25 } else { 1.0 };
        }

        // Apply damage & casualties
        let mut att_org_sum = 0.0f32;
        let mut att_max_sum = 0.0f32;
        let mut def_org_sum = 0.0f32;
        let mut def_max_sum = 0.0f32;
        let mut any_def_still_fighting = false;

        for &uid in &att_engaged {
            let u_country = state.units[uid as usize].country;
            let cid = (u_country as usize).min(MAX_NATIONS - 1);
            let tid = state.units[uid as usize].template_id as usize;
            let tmpl = state.designer[cid].templates[tid].clone();
            let u = &mut state.units[uid as usize];
            let d_hp = hp_dmg[uid as usize].min(u.hp - 0.5).max(0.0);
            u.org = (u.org - org_dmg[uid as usize]).max(0.0);
            u.hp = (u.hp - d_hp).max(0.5);
            let plan_decay = if u.used_battleplan { 0.01 / 24.0 } else { 0.03 / 24.0 };
            u.planning = (u.planning - plan_decay).max(0.0);
            if d_hp > 0.0 {
                // Exact HOI4 combat equipment loss (`EQUIPMENT_COMBAT_LOSS_FACTOR = 0.70`)
                u.equip.apply_loss(&tmpl, (d_hp / tmpl.max_hp.max(1.0)) * 0.70, 0.0);
            }
            let lost_mp = ((d_hp / tmpl.max_hp.max(1.0)) * tmpl.manpower as f32) as u32;
            if u.org <= 0.5 {
                // Attacker stops attacking
                u.target_prov = None;
                u.move_progress = 0.0;
            }
            att_org_sum += u.org;
            att_max_sum += tmpl.max_org;
            state.record_combat_casualties(u_country, def_fac as u8, lost_mp);
        }

        for &uid in &def_engaged {
            let u_country = state.units[uid as usize].country;
            let cid = (u_country as usize).min(MAX_NATIONS - 1);
            let tid = state.units[uid as usize].template_id as usize;
            let tmpl = state.designer[cid].templates[tid].clone();
            let u = &mut state.units[uid as usize];
            let d_hp = hp_dmg[uid as usize].min(u.hp - 0.5).max(0.0);
            u.org = (u.org - org_dmg[uid as usize]).max(0.0);
            u.hp = (u.hp - d_hp).max(0.5);
            if d_hp > 0.0 {
                u.equip.apply_loss(&tmpl, (d_hp / tmpl.max_hp.max(1.0)) * 0.70, 0.0);
            }
            let lost_mp = ((d_hp / tmpl.max_hp.max(1.0)) * tmpl.manpower as f32) as u32;
            if u.org <= 0.5 {
                retreat_events.push((uid, def_prov, att_fac as u8));
            } else {
                any_def_still_fighting = true;
            }
            def_org_sum += u.org;
            def_max_sum += tmpl.max_org;
            state.record_combat_casualties(u_country, att_fac as u8, lost_mp);
        }

        // Reinforce meme! If all engaged defenders broke, unengaged reserves in same tile also retreat!
        if !any_def_still_fighting {
            for &uid in &def_ids {
                if !def_engaged.contains(&uid) {
                    retreat_events.push((uid, def_prov, att_fac as u8));
                }
            }
            finished_indices.push(ci);
        }

        let att_ratio = att_org_sum / att_max_sum.max(1.0);
        let def_ratio = def_org_sum / def_max_sum.max(1.0);
        let progress = (att_ratio / (att_ratio + def_ratio + 1e-4)).clamp(0.02, 0.98);

        let c = &mut state.combats[ci];
        c.attacker_provs.clear();
        c.attacker_provs.extend_from_slice(&att_provs);
        c.engaged_attackers = att_engaged;
        c.engaged_defenders = def_engaged;
        c.attacker_count = att_ids.len().min(255) as u8;
        c.defender_count = def_ids.len().min(255) as u8;
        c.width_used_att = att_w;
        c.width_used_def = def_w;
        c.combat_width = combat_width;
        c.progress = progress;
        c.cas_damage_hour = cas_dmg_total;
        c.hours_active += 1;
    }

    // Handle retreats and ENCIRCLEMENT DESTRUCTION (包饺子歼灭 with exact killer-faction attribution!)
    for (uid, from_prov, killer_fac) in retreat_events {
        let country = state.units[uid as usize].country;
        // Find best adjacent same-faction province (allied territory is legal retreat!)
        let mut best_retreat: Option<(f32, u16)> = None;
        for e in scenario.neighbors(from_prov) {
            if same_faction(state.controllers[e.to as usize], country, is_8n) {
                let score = state.prov_supply_cap[e.to as usize]
                    + if state.prov_encircled[e.to as usize] {
                        -10.0
                    } else {
                        5.0
                    };
                if best_retreat.map_or(true, |(bs, _)| score > bs) {
                    best_retreat = Some((score, e.to));
                }
            }
        }

        if let Some((_, dest)) = best_retreat {
            let u = &mut state.units[uid as usize];
            u.retreating = true;
            u.target_prov = Some(dest);
            u.move_progress = 0.0;
            u.entrenchment = 0.0;
            u.planning = 0.0;
        } else {
            // Completely surrounded with zero retreat path -> DESTROYED IN POCKET!
            destroy_unit_encircled_by(state, uid, Some(killer_fac));
        }
    }

    // Reset only touched intrusive list heads in O(U)!
    for &p in &state.combat_scratch.touched_unit_provs {
        state.combat_scratch.prov_unit_head[p as usize] = u16::MAX;
    }
    for &p in &state.combat_scratch.touched_att_provs {
        state.combat_scratch.prov_att_head[p as usize] = u16::MAX;
    }

    // Remove finished combats in reverse order
    finished_indices.sort_unstable();
    finished_indices.dedup();
    for ci in finished_indices.into_iter().rev() {
        state.combats.swap_remove(ci);
    }
}

pub fn destroy_unit_encircled(state: &mut SimState, uid: u16) {
    destroy_unit_encircled_by(state, uid, None);
}

pub fn destroy_unit_encircled_by(state: &mut SimState, uid: u16, killer_fac_opt: Option<u8>) {
    let (u_country, u_prov, rem_mp) = {
        let u = &mut state.units[uid as usize];
        if !u.alive {
            return;
        }
        u.alive = false;
        u.target_prov = None;
        let cid = (u.country as usize).min(MAX_NATIONS - 1);
        let (max_hp, mp) = state
            .designer[cid]
            .templates
            .get(u.template_id as usize)
            .map(|t| (t.max_hp.max(1.0), t.manpower))
            .unwrap_or_else(|| {
                let t = &state.scenario.templates[u.template_id as usize];
                (t.max_hp.max(1.0), t.manpower)
            });
        let rem_mp = ((u.hp / max_hp) * mp as f32) as u32;
        (u.country, u.prov, rem_mp)
    };
    let is_8n = state.is_8nation;
    let victim_fac = nation_faction(u_country, is_8n);
    // Infer killer faction from adjacent warring controllers if not explicitly supplied (e.g. starvation pocket)
    let killer_fac = killer_fac_opt.unwrap_or_else(|| {
        for e in state.scenario.neighbors(u_prov) {
            let nc = state.controllers[e.to as usize];
            let nf = nation_faction(nc, is_8n);
            if nf < 3 && nf != victim_fac && state.diplomacy.factions_at_war(victim_fac, nf, state.war_active) {
                return nf;
            }
        }
        if victim_fac == FACTION_AXIS {
            FACTION_ALLIES
        } else {
            FACTION_AXIS
        }
    });
    state.record_combat_casualties(u_country, killer_fac, rem_mp);
    state.record_encirclement_kill(victim_fac, Some(killer_fac));
}

/// Ensure every active attack into an enemy-held defended province has an ActiveCombat entry (`O(U + C)`!).
pub fn spawn_missing_combats(state: &mut SimState) {
    let is_8n = state.is_8nation;
    state.combat_scratch.touched_unit_provs.clear();
    for u in &state.units {
        if !u.alive || u.retreating {
            continue;
        }
        let fac = nation_faction(u.country, is_8n) as usize;
        if fac >= 3 {
            continue;
        }
        let p = u.prov as usize;
        if state.combat_scratch.prov_def_mask[p] == 0 {
            state.combat_scratch.touched_unit_provs.push(u.prov);
        }
        state.combat_scratch.prov_def_mask[p] |= 1u8 << fac;
    }
    state.combat_scratch.clear_combat_flags();
    for c in &state.combats {
        let dp = c.defender_prov as usize;
        if state.combat_scratch.prov_has_combat[dp] == 0 {
            state.combat_scratch.prov_has_combat[dp] = 1;
            state.combat_scratch.touched_combat_provs.push(c.defender_prov);
        }
    }

    let mut needed: Vec<(u16, CountryId)> = Vec::new();
    for u in &state.units {
        if !u.alive || u.retreating {
            continue;
        }
        let Some(dst) = u.target_prov else {
            continue;
        };
        if same_faction(state.controllers[dst as usize], u.country, is_8n) {
            continue;
        }
        let dmask = state.combat_scratch.prov_def_mask[dst as usize];
        if dmask == 0 || state.combat_scratch.prov_has_combat[dst as usize] != 0 {
            continue;
        }
        let u_fac = nation_faction(u.country, is_8n);
        if u_fac >= 3 {
            continue;
        }
        // Check O(1) faction bitmask if any warring enemy defends `dst`
        let has_def = ((dmask & 1) != 0 && state.diplomacy.factions_at_war(u_fac, FACTION_AXIS, state.war_active))
            || ((dmask & 2) != 0 && state.diplomacy.factions_at_war(u_fac, FACTION_ALLIES, state.war_active))
            || ((dmask & 4) != 0 && state.diplomacy.factions_at_war(u_fac, FACTION_COMINTERN, state.war_active));
        if has_def {
            state.combat_scratch.prov_has_combat[dst as usize] = 1;
            state.combat_scratch.touched_combat_provs.push(dst);
            needed.push((dst, u.country));
        }
    }

    for &p in &state.combat_scratch.touched_unit_provs {
        state.combat_scratch.prov_def_mask[p as usize] = 0;
    }

    for (dst, att_c) in needed {
        state.combats.push(ActiveCombat {
            defender_prov: dst,
            attacker_country: att_c,
            attacker_provs: Vec::new(),
            engaged_attackers: Vec::new(),
            engaged_defenders: Vec::new(),
            attacker_count: 0,
            defender_count: 0,
            progress: 0.5,
            width_used_att: 0.0,
            width_used_def: 0.0,
            combat_width: 70.0,
            att_tactic: crate::tactics::TACTIC_BASIC_ATTACK,
            def_tactic: crate::tactics::TACTIC_BASIC_DEFEND,
            cas_damage_hour: 0.0,
            hours_active: 0,
        });
    }
}

/// Helper to test if a division is currently engaged in an active combat.
pub fn is_unit_in_combat(combats: &[ActiveCombat], _uid: u16, u: &Division) -> bool {
    combats.iter().any(|c| {
        (c.defender_prov == u.prov && u.country != c.attacker_country)
            || (u.target_prov == Some(c.defender_prov) && u.country == c.attacker_country)
    })
}

/// Coalition-aware helper to test if a division is currently engaged in an active combat.
pub fn is_unit_in_combat_coalition(combats: &[ActiveCombat], u: &Division, is_8nation: bool) -> bool {
    combats.iter().any(|c| {
        (c.defender_prov == u.prov && !same_faction(u.country, c.attacker_country, is_8nation))
            || (u.target_prov == Some(c.defender_prov) && same_faction(u.country, c.attacker_country, is_8nation))
    })
}
