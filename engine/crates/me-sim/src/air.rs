//! Native Coalition-Agnostic Air Warfare Engine across ALL 177 Real Land Strategic Regions
//! and ALL 29 Real `*_1936_air_bba.txt` Air OOBs on Single-Track `TagId(u16)`!

use crate::designer::{EQ_TRAIN, EQ_TRUCK};
use crate::SimState;
use me_core::*;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Active air wing instance inside `SimState`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirWing {
    pub id: u16,
    pub country: CountryId,
    pub name: String,
    pub role: AirRole,
    pub mission: AirMission,
    pub home_state_local: u16,
    pub region_local: u16,
    pub count: f32,
    pub max_count: f32,
    pub air_attack: f32,
    pub air_defense: f32,
    pub agility: f32,
    pub speed: f32,
    pub ground_attack: f32,
    pub range_px: f32,
    pub efficiency: f32,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct RegionSideAir {
    pub coalition_id: u16,
    pub air_sup: f32,           // 0.0..=1.0
    pub cas_power: f32,
    pub fighters: u16,
    pub cas: u16,
    pub supply_disruption: f32, // 0.0..=0.50 logistics strike penalty suffered BY this coalition
}

/// Per-strategic-region dynamic air & weather state (works for ANY dynamic set of warring coalitions!).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RegionState {
    pub sides: Vec<RegionSideAir>,
    /// 0=Clear, 1=LightRain, 2=HeavyRain, 3=Mud
    pub weather: u8,
}

impl RegionState {
    #[inline]
    pub fn air_sup_for(&self, coalition_id: u16) -> f32 {
        self.sides
            .iter()
            .find(|s| s.coalition_id == coalition_id)
            .map_or(0.5, |s| s.air_sup)
    }

    #[inline]
    pub fn cas_power_for(&self, coalition_id: u16) -> f32 {
        self.sides
            .iter()
            .find(|s| s.coalition_id == coalition_id)
            .map_or(0.0, |s| s.cas_power)
    }

    #[inline]
    pub fn supply_disruption_for(&self, coalition_id: u16) -> f32 {
        self.sides
            .iter()
            .find(|s| s.coalition_id == coalition_id)
            .map_or(0.0, |s| s.supply_disruption)
    }

    #[inline]
    pub fn fighters_for(&self, coalition_id: u16) -> u16 {
        self.sides
            .iter()
            .find(|s| s.coalition_id == coalition_id)
            .map_or(0, |s| s.fighters)
    }

    #[inline]
    pub fn cas_for(&self, coalition_id: u16) -> u16 {
        self.sides
            .iter()
            .find(|s| s.coalition_id == coalition_id)
            .map_or(0, |s| s.cas)
    }

    fn get_or_insert_side(&mut self, coalition_id: u16) -> &mut RegionSideAir {
        if let Some(pos) = self.sides.iter().position(|s| s.coalition_id == coalition_id) {
            return &mut self.sides[pos];
        }
        self.sides.push(RegionSideAir {
            coalition_id,
            air_sup: 0.5,
            ..Default::default()
        });
        self.sides.last_mut().unwrap()
    }
}

/// Update daily regional weather from Magna Europa `strategicregions/*.txt` probabilities.
pub fn update_daily_weather(state: &mut SimState) {
    let n_reg = state.scenario.regions.len();
    for ri in 0..n_reg {
        let rdef = &state.scenario.regions[ri];
        let roll: f32 = state.rng.gen();
        let prev = state.regions[ri].weather;
        for s in &mut state.regions[ri].sides {
            s.supply_disruption = (s.supply_disruption - 0.08).max(0.0);
        }
        if roll < 0.65 {
            continue;
        }
        let w_roll: f32 = state.rng.gen();
        let next = if w_roll < rdef.rain_heavy_prob * 0.45 {
            2
        } else if w_roll < (rdef.rain_heavy_prob + rdef.rain_light_prob) * 0.45 {
            1
        } else if prev >= 1 && w_roll < 0.55 && rdef.mud_factor > 0.4 {
            3
        } else {
            0
        };
        state.regions[ri].weather = next;
    }
}

/// Compute exact per-state airbase overcrowding efficiency factor (`0.15..=1.0`, HOI4 200 planes/level).
pub fn compute_airbase_crowd_mult(state: &SimState) -> Vec<f32> {
    let ns = state.scenario.states.len();
    let mut planes_at_state = vec![0.0f32; ns];
    for w in &state.air_wings {
        if w.count >= 1.0 && (w.home_state_local as usize) < ns {
            planes_at_state[w.home_state_local as usize] += w.count;
        }
    }
    let mut mult = vec![1.0f32; ns];
    for si in 0..ns {
        if planes_at_state[si] > 1.0 {
            let cap = state.buildings.states[si].airbase_capacity().max(40.0);
            mult[si] = (cap / planes_at_state[si]).clamp(0.15, 1.0);
        }
    }
    mult
}

pub fn avg_airbase_crowd_ratio(state: &SimState, country: CountryId) -> f32 {
    let crowd = compute_airbase_crowd_mult(state);
    let mut sum_w = 0.0f32;
    let mut sum_c = 0.0f32;
    for w in &state.air_wings {
        if w.country == country && w.count >= 1.0 {
            let si = w.home_state_local as usize;
            let c = crowd.get(si).copied().unwrap_or(1.0);
            sum_w += w.count;
            sum_c += w.count * c;
        }
    }
    if sum_w > 1.0 { sum_c / sum_w } else { 1.0 }
}

#[inline]
pub fn range_coverage_factor(sc: &TheaterScenario, home_state_local: u16, region_local: u16, range_px: f32) -> f32 {
    let home = &sc.states[home_state_local as usize];
    let reg = &sc.regions[region_local as usize];
    let dist = (reg.centroid_x - home.centroid_x).hypot(reg.centroid_y - home.centroid_y);
    let eff_r = range_px.max(60.0);
    if dist <= eff_r {
        1.0
    } else if dist <= eff_r * 1.35 {
        (eff_r / dist).clamp(0.15, 1.0)
    } else {
        0.0
    }
}

/// Auto-rebase & retarget air wings to physical friendly/allied airbases near active warring frontlines!
pub fn auto_retarget_air_wings(state: &mut SimState) {
    let n_reg = state.scenario.regions.len();
    let ns = state.scenario.states.len();
    if n_reg == 0 || ns == 0 || state.air_wings.is_empty() {
        return;
    }

    // Score each region per coalition by active combat intensity + hostile frontline density!
    let mut combat_score: BTreeMap<u16, Vec<f32>> = BTreeMap::new();
    for c in &state.combats {
        let ri = state.scenario.provinces[c.defender_prov as usize].region_local_id as usize;
        let intensity = 10.0 + (c.attacker_count as f32 + c.defender_count as f32);
        let ac = state.tag_coalition(c.attacker_country);
        let dc = state.tag_coalition(state.controllers[c.defender_prov as usize]);
        if ac != u16::MAX {
            combat_score.entry(ac).or_insert_with(|| vec![0.0; n_reg])[ri] += intensity;
        }
        if dc != u16::MAX && dc != ac {
            combat_score.entry(dc).or_insert_with(|| vec![0.0; n_reg])[ri] += intensity;
        }
    }
    if state.script.wars.iter().any(|w| w.active) {
        for (i, p) in state.scenario.provinces.iter().enumerate() {
            let ctrl = state.controllers[i];
            if ctrl == TAG_NONE || !state.script.is_at_war(ctrl) {
                continue;
            }
            let cc = state.tag_coalition(ctrl);
            if cc == u16::MAX {
                continue;
            }
            let on_hostile_front = state.scenario.neighbors(i as u16).iter().any(|e| {
                let nc = state.controllers[e.to as usize];
                nc != TAG_NONE && state.script.are_at_war(ctrl, nc)
            });
            if on_hostile_front {
                combat_score.entry(cc).or_insert_with(|| vec![0.0; n_reg])[p.region_local_id as usize] += 0.25;
            }
        }
    }

    if combat_score.is_empty() {
        return;
    }

    let mut state_planes = vec![0.0f32; ns];
    for w in &state.air_wings {
        if w.count >= 1.0 && (w.home_state_local as usize) < ns {
            state_planes[w.home_state_local as usize] += w.count;
        }
    }
    let mut airbase_states: Vec<(usize, CountryId, f32)> = Vec::with_capacity(256);
    for si in 0..ns {
        let cap = state.buildings.states[si].airbase_capacity();
        if cap >= 50.0 {
            let rep = state.state_rep_prov[si] as usize;
            let s_ctrl = state.controllers.get(rep).copied().unwrap_or(COUNTRY_NEUTRAL);
            airbase_states.push((si, s_ctrl, cap));
        }
    }

    let sc = state.scenario.clone();
    let tag_coal = state.tag_coalition_vec.clone();
    let script_ref = &state.script;
    let cslot = &state.country_slot;
    let l2_all = &state.air_region_priority;
    let bld = &state.buildings;
    let controllers = &state.controllers;
    let srep = &state.state_rep_prov;

    for w in &mut state.air_wings {
        if w.count < 1.0 || !script_ref.is_at_war(w.country) {
            continue;
        }
        let wc = tag_coal.get(w.country as usize).copied().unwrap_or(u16::MAX);
        let Some(cscore) = combat_score.get(&wc) else {
            continue;
        };
        let slot = cslot.get(w.country as usize).copied().unwrap_or(u16::MAX);
        let l2_prio = if slot != u16::MAX && (slot as usize) < l2_all.len() {
            l2_all[slot as usize].as_slice()
        } else {
            &[]
        };
        let use_l2 = l2_prio.len() == n_reg && l2_prio.iter().any(|&v| v > 1e-4);

        let cur_si = (w.home_state_local as usize).min(ns - 1);
        let cur_rep = srep[cur_si] as usize;
        let base_ctrl = controllers.get(cur_rep).copied().unwrap_or(COUNTRY_NEUTRAL);
        let base_friendly = script_ref.are_allied(base_ctrl, w.country);
        let cur_cap = bld.states[cur_si].airbase_capacity();
        let cur_overcrowded = cur_cap < 50.0 || state_planes[cur_si] > cur_cap * 1.35;

        let reg_score = |ri: usize| -> f32 {
            if use_l2 {
                l2_prio[ri] * 100.0 + cscore[ri] * 0.25
            } else {
                cscore[ri]
            }
        };
        let mut desired_r = w.region_local;
        let mut best_des_s = reg_score(w.region_local as usize) * 1.15;
        for ri in 0..n_reg {
            let s = reg_score(ri);
            if s > best_des_s {
                best_des_s = s;
                desired_r = ri as u16;
            }
        }

        let cur_cov = range_coverage_factor(&sc, w.home_state_local, desired_r, w.range_px);
        if !base_friendly || cur_overcrowded || cur_cov < 0.65 {
            let target_reg = &sc.regions[desired_r as usize];
            let mut best_si = w.home_state_local;
            let mut best_bscore = -1e9f32;
            for &(si, s_ctrl, cap) in &airbase_states {
                if !script_ref.are_allied(s_ctrl, w.country) {
                    continue;
                }
                let free = cap - state_planes[si];
                let st = &sc.states[si];
                let dist = (target_reg.centroid_x - st.centroid_x).hypot(target_reg.centroid_y - st.centroid_y);
                let cov = if dist <= w.range_px { 1.0 } else if dist <= w.range_px * 1.35 { w.range_px / dist } else { 0.0 };
                let own_pref = if s_ctrl == w.country { 6.0 } else { 0.0 };
                let score = cov * 100.0 + own_pref - dist * 0.05 + if free >= w.count { 25.0 } else { -40.0 };
                if score > best_bscore {
                    best_bscore = score;
                    best_si = si as u16;
                }
            }
            if best_si != w.home_state_local {
                state_planes[cur_si] = (state_planes[cur_si] - w.count).max(0.0);
                w.home_state_local = best_si;
                state_planes[best_si as usize] += w.count;
                w.efficiency = (w.efficiency * 0.60).max(0.20);
            }
        }

        let mut best_r = w.region_local;
        let mut best_s = reg_score(w.region_local as usize)
            * range_coverage_factor(&sc, w.home_state_local, w.region_local, w.range_px)
            * 1.12;
        for ri in 0..n_reg {
            let cov = range_coverage_factor(&sc, w.home_state_local, ri as u16, w.range_px);
            if cov <= 0.0 {
                continue;
            }
            let s = reg_score(ri) * cov;
            if s > best_s {
                best_s = s;
                best_r = ri as u16;
            }
        }
        if best_r != w.region_local {
            w.region_local = best_r;
            w.efficiency = (w.efficiency * 0.55).max(0.20);
        }
    }
}

/// Resolve one 4-hour HOI4 v1.20.1 `NAir` combat & full mission cycle across ALL warring coalitions!
pub fn resolve_air_4h_tick(state: &mut SimState, is_night: bool) {
    let n_reg = state.scenario.regions.len();
    if n_reg == 0 {
        return;
    }

    for w in &mut state.air_wings {
        if w.count >= 1.0 {
            w.efficiency = (w.efficiency + 0.14).min(1.0);
        }
    }

    // Fast path during peacetime (zero active wars -> zero air combat!)
    if state.script.wars.iter().all(|w| !w.active) {
        for r in &mut state.regions {
            r.sides.clear();
        }
        return;
    }

    let base_crowd = compute_airbase_crowd_mult(state);
    let pix_scale = state.scenario.defines.air_region_superiority_pixel_scale;
    let sc = state.scenario.clone();

    // Precompute per-active-slot air mods & per-coalition radar/AA
    let n_slots = state.slot_to_tag.len();
    let mut am_slot = vec![crate::grand_systems::DerivedAirMods::default(); n_slots];
    let mut sp_air_slot = vec![1.0f32; n_slots];
    let mut coal_radar: BTreeMap<u16, f32> = BTreeMap::new();
    let mut coal_aa: BTreeMap<u16, f32> = BTreeMap::new();
    let mut coal_mag: BTreeMap<u16, bool> = BTreeMap::new();
    let mut coal_night: BTreeMap<u16, f32> = BTreeMap::new();

    for si in 0..n_slots {
        let tid = state.slot_to_tag[si];
        let c = &state.script.countries[tid as usize];
        if !c.exists || c.capitulated {
            continue;
        }
        let am = crate::grand_systems::derived_air_mods(c, &state.economy[si]);
        am_slot[si] = am;
        let (sp_radar, _, sp_air, _) = c.sp_bonus_mults(&state.script_db);
        sp_air_slot[si] = sp_air;
        let cid = state.tag_coalition(tid);
        if cid != u16::MAX {
            let e = coal_radar.entry(cid).or_insert(0.0);
            *e = e.max(am.radar_detection_bonus);
            let e2 = coal_aa.entry(cid).or_insert(0.0);
            *e2 = e2.max(am.state_aa_shootdown);
            let e3 = coal_night.entry(cid).or_insert(0.0);
            *e3 = e3.min(am.night_penalty_mod);
            if sp_radar > 0.01 {
                coal_mag.insert(cid, true);
            }
        }
    }

    // Group active wings by region for O(W) processing instead of O(R * W)!
    let mut wings_by_reg: Vec<Vec<usize>> = vec![Vec::new(); n_reg];
    for (wi, w) in state.air_wings.iter().enumerate() {
        if w.count >= 1.0 && (w.region_local as usize) < n_reg && state.script.is_at_war(w.country) {
            if !state.script.countries[w.country as usize].capitulated {
                wings_by_reg[w.region_local as usize].push(wi);
            }
        }
    }

    // Dominant target nation per (region, coalition) for Logistics/Strategic bombing
    let mut reg_coal_lead_tag: Vec<BTreeMap<u16, (TagId, u16)>> = vec![BTreeMap::new(); n_reg];
    for (pid, p) in sc.provinces.iter().enumerate() {
        let ctrl = state.controllers[pid];
        if ctrl == TAG_NONE || !state.script.is_at_war(ctrl) {
            continue;
        }
        let cid = state.tag_coalition(ctrl);
        if cid == u16::MAX {
            continue;
        }
        let ri = p.region_local_id as usize;
        if wings_by_reg[ri].is_empty() {
            continue;
        }
        let ent = reg_coal_lead_tag[ri].entry(cid).or_insert((ctrl, 0));
        if ent.0 == ctrl {
            ent.1 = ent.1.saturating_add(1);
        } else if ent.1 == 0 {
            *ent = (ctrl, 1);
        }
    }

    #[derive(Default, Clone)]
    struct SideAccum {
        cid: u16,
        rep_tag: TagId,
        f_cnt: f32,
        f_att: f32,
        f_def: f32,
        f_agi: f32,
        f_spd: f32,
        cas_cnt: f32,
        cas_pwr: f32,
        log_dmg: f32,
        strat_dmg: f32,
        log_lead_tag: TagId,
        log_lead_val: f32,
        strat_lead_tag: TagId,
        strat_lead_val: f32,
        losses: f32,
    }

    let night_det = if is_night { -0.20 } else { 0.0 };

    for ri in 0..n_reg {
        if wings_by_reg[ri].is_empty() {
            state.regions[ri].sides.retain(|s| s.supply_disruption > 0.001);
            for s in &mut state.regions[ri].sides {
                s.air_sup = 0.5;
                s.cas_power = 0.0;
                s.fighters = 0;
                s.cas = 0;
            }
            continue;
        }

        let weather_eff = match state.regions[ri].weather {
            0 => 1.0,
            1 => 0.88,
            2 => 0.65,
            _ => 0.92,
        };

        let mut accs: Vec<SideAccum> = Vec::with_capacity(4);
        let mut active_fighters: Vec<(usize, usize, f32)> = Vec::new(); // (wing_idx, acc_idx, eff_n)

        for &wi in &wings_by_reg[ri] {
            let w = &state.air_wings[wi];
            let cid = state.tag_coalition(w.country);
            if cid == u16::MAX {
                continue;
            }
            let Some(slot) = state.tag_slot(w.country) else { continue };
            let cov = range_coverage_factor(&sc, w.home_state_local, ri as u16, w.range_px);
            if cov <= 0.0 {
                continue;
            }
            let crowd = base_crowd.get(w.home_state_local as usize).copied().unwrap_or(1.0);
            let fuel_eff = 0.25 + 0.75 * state.economy[slot].fuel_ratio;
            let am = am_slot[slot];
            let adj_weather_eff = (1.0 - (1.0 - weather_eff) * (1.0 + am.weather_penalty_mod).clamp(0.25, 1.75)).clamp(0.35, 1.0);
            let eff_n = w.count * w.efficiency * adj_weather_eff * fuel_eff * cov * crowd;
            let m3 = sp_air_slot[slot];

            let ai = if let Some(p) = accs.iter().position(|a| a.cid == cid) {
                p
            } else {
                accs.push(SideAccum {
                    cid,
                    rep_tag: w.country,
                    log_lead_tag: w.country,
                    strat_lead_tag: w.country,
                    ..Default::default()
                });
                accs.len() - 1
            };
            let s = &mut accs[ai];
            match w.role {
                AirRole::Fighter => {
                    let int_def = if w.mission == AirMission::Interception {
                        (1.25 + am.intercept_eff_bonus).clamp(0.85, 2.0)
                    } else {
                        1.0
                    };
                    s.f_cnt += eff_n;
                    s.f_att += eff_n * w.air_attack * am.fighter_attack_mult * m3;
                    s.f_def += eff_n * w.air_defense * am.fighter_defense_mult * int_def;
                    s.f_agi += eff_n * w.agility * am.fighter_agility_mult * m3;
                    s.f_spd += eff_n * w.speed * m3;
                    active_fighters.push((wi, ai, eff_n));
                }
                AirRole::Cas => {
                    s.cas_cnt += eff_n;
                    let ld = if w.mission == AirMission::LogisticsStrike {
                        eff_n * w.ground_attack * am.cas_attack_mult * 0.85
                    } else {
                        s.cas_pwr += eff_n * w.ground_attack * am.cas_attack_mult * 0.85;
                        eff_n * w.ground_attack * am.cas_attack_mult * 0.15
                    };
                    s.log_dmg += ld;
                    if ld > s.log_lead_val {
                        s.log_lead_val = ld;
                        s.log_lead_tag = w.country;
                    }
                }
                AirRole::TacBomber => {
                    s.cas_cnt += eff_n * 0.5;
                    if w.mission == AirMission::StrategicBombing {
                        let sd = eff_n * w.ground_attack * 0.85 * am.strat_bombing_mult;
                        s.strat_dmg += sd;
                        if sd > s.strat_lead_val {
                            s.strat_lead_val = sd;
                            s.strat_lead_tag = w.country;
                        }
                    } else {
                        s.cas_pwr += eff_n * w.ground_attack * am.cas_attack_mult * 0.45;
                        let ld = eff_n * w.ground_attack * am.cas_attack_mult * 0.40;
                        let sd = eff_n * w.ground_attack * 0.15;
                        s.log_dmg += ld;
                        s.strat_dmg += sd;
                        if ld > s.log_lead_val { s.log_lead_val = ld; s.log_lead_tag = w.country; }
                        if sd > s.strat_lead_val { s.strat_lead_val = sd; s.strat_lead_tag = w.country; }
                    }
                }
                AirRole::Recon => {}
            }
        }

        // Fighter-vs-Fighter combat between warring coalitions
        let nsides = accs.len();
        let det: Vec<f32> = accs
            .iter()
            .map(|a| {
                let rad = coal_radar.get(&a.cid).copied().unwrap_or(0.0);
                let mag = if coal_mag.get(&a.cid).copied().unwrap_or(false) { 0.15 } else { 0.0 };
                let nmod = coal_night.get(&a.cid).copied().unwrap_or(0.0);
                let adj_night = if is_night {
                    (night_det * (1.0 + nmod).clamp(0.25, 1.75)).clamp(-0.35, -0.02)
                } else {
                    0.0
                };
                (0.15 + 0.80 * (a.f_cnt / 3000.0).min(1.0) + rad + mag + adj_night).clamp(0.05, 0.96)
            })
            .collect();

        for a in 0..nsides {
            for b in (a + 1)..nsides {
                if !state.script.are_at_war(accs[a].rep_tag, accs[b].rep_tag) {
                    continue;
                }
                if accs[a].f_cnt <= 1.0 || accs[b].f_cnt <= 1.0 {
                    continue;
                }
                let aa = accs[a].f_att / accs[a].f_cnt;
                let ad = (accs[a].f_def / accs[a].f_cnt).max(1.0);
                let aagi = (accs[a].f_agi / accs[a].f_cnt).max(1.0);
                let aspd = (accs[a].f_spd / accs[a].f_cnt).max(100.0);

                let ba = accs[b].f_att / accs[b].f_cnt;
                let bd = (accs[b].f_def / accs[b].f_cnt).max(1.0);
                let bagi = (accs[b].f_agi / accs[b].f_cnt).max(1.0);
                let bspd = (accs[b].f_spd / accs[b].f_cnt).max(100.0);

                let a_eng = accs[a].f_cnt.min(accs[b].f_cnt * 3.0) * det[a];
                let b_eng = accs[b].f_cnt.min(accs[a].f_cnt * 3.0) * det[b];

                let a_agi_red = 1.0 - 0.45 * ((bagi / aagi - 1.0).clamp(0.0, 3.0) / 3.0);
                let a_spd_bon = 1.0 + 0.65 * ((aspd / bspd - 1.0).clamp(0.0, 2.5) / 2.5);
                let b_agi_red = 1.0 - 0.45 * ((aagi / bagi - 1.0).clamp(0.0, 3.0) / 3.0);
                let b_spd_bon = 1.0 + 0.65 * ((bspd / aspd - 1.0).clamp(0.0, 2.5) / 2.5);

                accs[b].losses += (a_eng * (aa / bd) * a_agi_red * a_spd_bon * 0.2 * 0.015).min(accs[b].f_cnt * 0.12);
                accs[a].losses += (b_eng * (ba / ad) * b_agi_red * b_spd_bon * 0.2 * 0.015).min(accs[a].f_cnt * 0.12);
            }
        }

        for &(wi, ai, eff_n) in &active_fighters {
            let loss = accs[ai].losses;
            if loss > 0.0 && accs[ai].f_cnt > 0.0 {
                let w = &mut state.air_wings[wi];
                w.count = (w.count - loss * (eff_n / accs[ai].f_cnt)).max(0.0);
            }
        }

        // Air Superiority & Logistics/Strategic Bombing
        let area_denom = (sc.regions[ri].pixel_area as f32 * pix_scale).max(40.0);
        let sup_pts: Vec<f32> = accs.iter().map(|a| (a.f_cnt + a.cas_cnt * 0.5) / area_denom).collect();

        for a in 0..nsides {
            let my_sup = sup_pts[a];
            let enemy_sup: f32 = (0..nsides)
                .filter(|&b| b != a && state.script.are_at_war(accs[a].rep_tag, accs[b].rep_tag))
                .map(|b| sup_pts[b])
                .sum();
            let ratio = if my_sup + enemy_sup > 1e-4 {
                (my_sup / (my_sup + enemy_sup)).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let side = state.regions[ri].get_or_insert_side(accs[a].cid);
            side.air_sup = ratio;
            side.cas_power = accs[a].cas_pwr;
            side.fighters = accs[a].f_cnt.round().min(65535.0) as u16;
            side.cas = accs[a].cas_cnt.round().min(65535.0) as u16;

            // Apply Logistics Strike & Strategic Bombing against warring enemy coalitions in this region!
            if accs[a].log_dmg > 10.0 || accs[a].strat_dmg > 10.0 {
                for (&ecid, &(etag, _)) in &reg_coal_lead_tag[ri] {
                    if ecid == accs[a].cid || !state.script.are_at_war(accs[a].rep_tag, etag) {
                        continue;
                    }
                    let aa_mit = (1.0 - coal_aa.get(&ecid).copied().unwrap_or(0.0)).clamp(0.40, 1.0);
                    if accs[a].log_dmg > 10.0 {
                        let pen = (accs[a].log_dmg * 0.00018 * ratio * aa_mit).min(0.12);
                        let eside = state.regions[ri].get_or_insert_side(ecid);
                        eside.supply_disruption = (eside.supply_disruption + pen).min(0.50);
                        if let Some(eslot) = state.tag_slot(etag) {
                            let train_loss = (accs[a].log_dmg * 0.012 * ratio * aa_mit).min(state.sticky_prod[eslot].stockpiles_ic[EQ_TRAIN] * 0.04);
                            let truck_loss = (accs[a].log_dmg * 0.025 * ratio * aa_mit).min(state.sticky_prod[eslot].stockpiles_ic[EQ_TRUCK] * 0.04);
                            state.sticky_prod[eslot].stockpiles_ic[EQ_TRAIN] = (state.sticky_prod[eslot].stockpiles_ic[EQ_TRAIN] - train_loss).max(0.0);
                            state.sticky_prod[eslot].stockpiles_ic[EQ_TRUCK] = (state.sticky_prod[eslot].stockpiles_ic[EQ_TRUCK] - truck_loss).max(0.0);
                        }
                        if state.buildings.apply_logistics_rail_damage(
                            &sc,
                            &state.controllers,
                            accs[a].log_lead_tag,
                            etag,
                            ri as u16,
                            accs[a].log_dmg * 0.0006 * ratio * aa_mit,
                        ) > 0
                        {
                            state.supply_dirty = true;
                        }
                    }
                    if accs[a].strat_dmg > 10.0 {
                        state.buildings.apply_strategic_bombing_damage(
                            &sc,
                            &state.controllers,
                            &state.state_rep_prov,
                            accs[a].strat_lead_tag,
                            etag,
                            ri as u16,
                            accs[a].strat_dmg * 0.0008 * ratio * aa_mit,
                        );
                    }
                }
            }
        }
    }
}
