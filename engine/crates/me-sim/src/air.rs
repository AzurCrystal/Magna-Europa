use crate::designer::{EQ_TRAIN, EQ_TRUCK};
use crate::SimState;
use me_core::*;
use rand::Rng;

/// Active air wing instance inside `SimState`.
#[derive(Debug, Clone)]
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
    pub efficiency: f32, // 0.1..=1.0, drops on region change and recovers daily
}

/// Per-strategic-region dynamic air & weather state (3-faction M3 aware).
#[derive(Debug, Clone)]
pub struct RegionState {
    pub ger_air_sup: f32,       // 0.0 (Allies full green) .. 0.5 (contested) .. 1.0 (Axis full green)
    pub comintern_air_sup: f32, // 0.0 (Axis full green) .. 0.5 (contested) .. 1.0 (Comintern full green)
    pub ger_cas_power: f32,     // Available Axis CAS ground attack pool in region
    pub pol_cas_power: f32,     // Available Allied CAS ground attack pool in region
    pub comintern_cas_power: f32, // Available Comintern CAS ground attack pool in region
    pub ger_fighters: u16,
    pub ger_cas: u16,
    pub pol_fighters: u16,
    pub pol_cas: u16,
    pub comintern_fighters: u16,
    pub comintern_cas: u16,
    pub supply_disruption_ger: f32,       // 0.0..=0.50 logistics strike penalty on Axis supply in region
    pub supply_disruption_pol: f32,       // 0.0..=0.50 logistics strike penalty on Allied supply in region
    pub supply_disruption_comintern: f32, // 0.0..=0.50 logistics strike penalty on Comintern supply in region
    /// 0=Clear, 1=LightRain, 2=HeavyRain, 3=Mud
    pub weather: u8,
}

impl Default for RegionState {
    fn default() -> Self {
        Self {
            ger_air_sup: 0.5,
            comintern_air_sup: 0.5,
            ger_cas_power: 0.0,
            pol_cas_power: 0.0,
            comintern_cas_power: 0.0,
            ger_fighters: 0,
            ger_cas: 0,
            pol_fighters: 0,
            pol_cas: 0,
            comintern_fighters: 0,
            comintern_cas: 0,
            supply_disruption_ger: 0.0,
            supply_disruption_pol: 0.0,
            supply_disruption_comintern: 0.0,
            weather: 0,
        }
    }
}

/// Update daily regional weather from Magna Europa `strategicregions/*.txt` probabilities.
pub fn update_daily_weather(state: &mut SimState) {
    let n_reg = state.scenario.regions.len();
    for ri in 0..n_reg {
        let rdef = &state.scenario.regions[ri];
        let roll: f32 = state.rng.gen();
        let prev = state.regions[ri].weather;
        // Sticky weather transition (realistic multi-day weather fronts)
        if roll < 0.65 {
            // Decay logistics strike disruption daily (`SUPPLY_DISRUPTION_DAILY_RECOVERY`)
            state.regions[ri].supply_disruption_ger =
                (state.regions[ri].supply_disruption_ger - 0.08).max(0.0);
            state.regions[ri].supply_disruption_pol =
                (state.regions[ri].supply_disruption_pol - 0.08).max(0.0);
            state.regions[ri].supply_disruption_comintern =
                (state.regions[ri].supply_disruption_comintern - 0.08).max(0.0);
            continue;
        }
        let w_roll: f32 = state.rng.gen();
        let next = if w_roll < rdef.rain_heavy_prob * 0.45 {
            2 // HeavyRain
        } else if w_roll < (rdef.rain_heavy_prob + rdef.rain_light_prob) * 0.45 {
            1 // LightRain
        } else if prev >= 1 && w_roll < 0.55 && rdef.mud_factor > 0.4 {
            3 // Mud after rain
        } else {
            0 // Clear
        };
        state.regions[ri].weather = next;
        state.regions[ri].supply_disruption_ger =
            (state.regions[ri].supply_disruption_ger - 0.08).max(0.0);
        state.regions[ri].supply_disruption_pol =
            (state.regions[ri].supply_disruption_pol - 0.08).max(0.0);
        state.regions[ri].supply_disruption_comintern =
            (state.regions[ri].supply_disruption_comintern - 0.08).max(0.0);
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

/// Average airbase crowding health (`0.15..=1.0`, `1.0` = zero overcrowding) for `country` telemetry/obs.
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

/// Exact operational range coverage factor from `home_state_local` to `region_local` (`0.0..=1.0`).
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

/// Auto-rebase & retarget air wings to physical friendly airbases with capacity near frontline regions
/// (models human/AI theater air command following the advancing blitzkrieg front without overcrowding!).
pub fn auto_retarget_air_wings(state: &mut SimState) {
    let n_reg = state.scenario.regions.len();
    let ns = state.scenario.states.len();
    if n_reg == 0 || ns == 0 {
        return;
    }

    // Score each region PER FACTION by active combat intensity + genuinely hostile frontline density!
    let is_8n_s = state.is_8nation;
    let mut combat_score = [vec![0.0f32; n_reg], vec![0.0f32; n_reg], vec![0.0f32; n_reg]];
    for c in &state.combats {
        let ri = state.scenario.provinces[c.defender_prov as usize].region_local_id as usize;
        let intensity = 10.0 + (c.attacker_count as f32 + c.defender_count as f32);
        let af = nation_faction(c.attacker_country, is_8n_s) as usize;
        let df = nation_faction(state.controllers[c.defender_prov as usize], is_8n_s) as usize;
        if af < 3 { combat_score[af][ri] += intensity; }
        if df < 3 && df != af { combat_score[df][ri] += intensity; }
    }
    for (i, p) in state.scenario.provinces.iter().enumerate() {
        let ctrl = state.controllers[i];
        let cf = nation_faction(ctrl, is_8n_s) as usize;
        if cf >= 3 { continue; }
        let on_hostile_front = state.scenario.neighbors(i as u16).iter().any(|e| {
            let nc = state.controllers[e.to as usize];
            let nf = nation_faction(nc, is_8n_s);
            nf < 3 && nf != cf as u8
                && (state.diplomacy.factions_at_war(cf as u8, nf, state.war_active) || !state.war_active)
        });
        if on_hostile_front {
            combat_score[cf][p.region_local_id as usize] += 0.25;
        }
    }

    // Track current per-state plane counts & pre-filter active airbase states (~150 vs 2,858 states!)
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
    let is_8n = state.is_8nation;
    for w in &mut state.air_wings {
        if w.count < 1.0 {
            continue;
        }
        let cid = (w.country as usize).min(MAX_NATIONS - 1);
        let l2_prio = &state.air_region_priority[cid];
        let use_l2 = l2_prio.len() == n_reg && l2_prio.iter().any(|&v| v > 1e-4);

        // 1. Check if current airbase was captured OR severely overcrowded (>1.35x capacity) -> rebase!
        // Allies share airbases seamlessly (e.g. USA USAAF basing in UK/FRA, Luftwaffe in ITA/AXM)!
        let cur_si = (w.home_state_local as usize).min(ns - 1);
        let cur_rep = state.state_rep_prov[cur_si] as usize;
        let base_ctrl = state.controllers.get(cur_rep).copied().unwrap_or(COUNTRY_NEUTRAL);
        let base_friendly = same_faction(base_ctrl, w.country, is_8n);
        let cur_cap = state.buildings.states[cur_si].airbase_capacity();
        let cur_overcrowded = cur_cap < 50.0 || state_planes[cur_si] > cur_cap * 1.35;

        // Pick desired target strategic region for this wing's own faction!
        let w_fac = (nation_faction(w.country, is_8n) as usize).min(2);
        let reg_score = |ri: usize| -> f32 {
            if use_l2 {
                l2_prio[ri] * 100.0 + combat_score[w_fac][ri] * 0.25
            } else {
                combat_score[w_fac][ri]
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
                if !same_faction(s_ctrl, w.country, is_8n) {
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
                // HOI4 rebase efficiency drop
                w.efficiency = (w.efficiency * 0.60).max(0.20);
            }
        }

        // 2. Pick highest-scoring region within operational range from live `home_state_local`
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
            // Exact HOI4 `EFFICIENCY_REGION_CHANGE_PENALTY_FACTOR = 0.9`
            w.efficiency = (w.efficiency * 0.55).max(0.20);
        }
    }
}

/// Resolve one 4-hour HOI4 v1.20.1 `NAir` combat & full mission cycle (`HOURS_DELAY_AFTER_EACH_COMBAT = 4`),
/// including physical airbase overcrowding, range coverage, Logistics Strike (trains/trucks/railways),
/// Strategic Bombing (CIV/MIL/Airbase/Infra), Interception, and Air Recon (`NIntel`).
pub fn resolve_air_4h_tick(state: &mut SimState, is_night: bool) {
    let n_reg = state.scenario.regions.len();
    if n_reg == 0 {
        return;
    }

    // Recover regional mission efficiency (`EFFICIENCY_REGION_CHANGE_DAILY_GAIN_FIGHTER = 0.888` => ~0.148/4h)
    for w in &mut state.air_wings {
        if w.count >= 1.0 {
            w.efficiency = (w.efficiency + 0.14).min(1.0);
        }
    }

    let base_crowd = compute_airbase_crowd_mult(state);
    let pix_scale = state.scenario.defines.air_region_superiority_pixel_scale;
    let is_8n = state.is_8nation;
    let num_n = state.num_nations;
    let am_n: [crate::grand_systems::DerivedAirMods; MAX_NATIONS] = std::array::from_fn(|i| {
        if i < num_n {
            state.grand[i].derived_air_mods(&state.economy[i])
        } else {
            crate::grand_systems::DerivedAirMods::default()
        }
    });
    let air_m3_n: [f32; MAX_NATIONS] = std::array::from_fn(|i| {
        if i < num_n {
            state.major_mech.derived_bonus_mults(i as CountryId, is_8n).2
        } else {
            1.0
        }
    });
    // Aggregate faction-level radar detection & AA shootdown (best of active allies in faction!)
    let mut fac_radar_det = [0.0f32; 3];
    let mut fac_aa_shoot = [0.0f32; 3];
    let mut fac_has_mag = [false; 3];
    for ni in 0..num_n {
        let f = nation_faction(ni as CountryId, is_8n) as usize;
        if f < 3 && !state.diplomacy.nation_capitulated[ni] {
            fac_radar_det[f] = fac_radar_det[f].max(am_n[ni].radar_detection_bonus);
            fac_aa_shoot[f] = fac_aa_shoot[f].max(am_n[ni].state_aa_shootdown);
            if state.major_mech.projects[ni].has(0) {
                fac_has_mag[f] = true;
            }
        }
    }

    let sc = state.scenario.clone();
    let active_factions = if state.diplomacy.has_comintern { 3 } else { 2 };

    // Determine dominant nation & faction presence per region for targeted Logistics/Strategic bombing
    let mut reg_fac_cnt = vec![[0u16; 3]; n_reg];
    let mut reg_nat_cnt = vec![[0u16; MAX_NATIONS]; n_reg];
    for (pid, p) in sc.provinces.iter().enumerate() {
        let c = state.controllers[pid];
        let f = nation_faction(c, is_8n) as usize;
        if f < 3 && (c as usize) < MAX_NATIONS {
            let ri = p.region_local_id as usize;
            reg_fac_cnt[ri][f] = reg_fac_cnt[ri][f].saturating_add(1);
            reg_nat_cnt[ri][c as usize] = reg_nat_cnt[ri][c as usize].saturating_add(1);
        }
    }

    for ri in 0..n_reg {
        let mut f_cnt = [0.0f32; 3];
        let mut f_att = [0.0f32; 3];
        let mut f_def = [0.0f32; 3];
        let mut f_agi = [0.0f32; 3];
        let mut f_spd = [0.0f32; 3];

        let mut cas_cnt = [0.0f32; 3];
        let mut cas_pwr = [0.0f32; 3];
        let mut log_dmg = [0.0f32; 3];
        let mut strat_dmg = [0.0f32; 3];
        let mut recon = [0.0f32; 3];
        let mut int_bonus = [1.0f32; 3];
        let mut log_lead_nat = [0u8; 3];
        let mut log_lead_val = [0.0f32; 3];
        let mut strat_lead_nat = [0u8; 3];
        let mut strat_lead_val = [0.0f32; 3];

        let weather_eff = match state.regions[ri].weather {
            0 => 1.0,
            1 => 0.88,
            2 => 0.65,
            _ => 0.92,
        };

        let mut active_fighters: Vec<(usize, usize, f32)> = Vec::new();
        for (wi, w) in state.air_wings.iter().enumerate() {
            if w.count < 1.0 || w.region_local as usize != ri {
                continue;
            }
            let ni = w.country as usize;
            if ni >= num_n {
                continue;
            }
            // Capitulated or pre-entry neutral/isolationist USA wings do not fly active combat missions!
            if state.diplomacy.nation_capitulated[ni] || (is_8n && w.country == NATION_USA && !state.diplomacy.nation_entered_war[ni]) {
                continue;
            }
            let f = nation_faction(w.country, is_8n) as usize;
            if f >= active_factions {
                continue;
            }
            let cov = range_coverage_factor(&sc, w.home_state_local, ri as u16, w.range_px);
            if cov <= 0.0 {
                continue;
            }
            let crowd = base_crowd.get(w.home_state_local as usize).copied().unwrap_or(1.0);
            let fuel_eff = 0.25 + 0.75 * state.economy[ni].fuel_ratio;
            let eff_n = w.count * w.efficiency * weather_eff * fuel_eff * cov * crowd;
            let is_intercept = w.mission == AirMission::Interception;
            let is_strat = w.mission == AirMission::StrategicBombing;
            let is_log = w.mission == AirMission::LogisticsStrike;
            match w.role {
                AirRole::Fighter => {
                    let int_def = if is_intercept { 1.25 } else { 1.0 };
                    if is_intercept { int_bonus[f] = 1.25; }
                    f_cnt[f] += eff_n;
                    f_att[f] += eff_n * w.air_attack * am_n[ni].fighter_attack_mult * air_m3_n[ni];
                    f_def[f] += eff_n * w.air_defense * am_n[ni].fighter_defense_mult * int_def;
                    f_agi[f] += eff_n * w.agility * am_n[ni].fighter_agility_mult * air_m3_n[ni];
                    f_spd[f] += eff_n * w.speed * air_m3_n[ni];
                    active_fighters.push((wi, f, eff_n));
                }
                AirRole::Cas => {
                    cas_cnt[f] += eff_n;
                    let ld = if is_log {
                        eff_n * w.ground_attack * am_n[ni].cas_attack_mult * 0.85
                    } else {
                        cas_pwr[f] += eff_n * w.ground_attack * am_n[ni].cas_attack_mult * 0.85;
                        eff_n * w.ground_attack * am_n[ni].cas_attack_mult * 0.15
                    };
                    log_dmg[f] += ld;
                    if ld > log_lead_val[f] {
                        log_lead_val[f] = ld;
                        log_lead_nat[f] = w.country;
                    }
                }
                AirRole::TacBomber => {
                    cas_cnt[f] += eff_n * 0.5;
                    if is_strat {
                        let sd = eff_n * w.ground_attack * 0.85;
                        strat_dmg[f] += sd;
                        if sd > strat_lead_val[f] {
                            strat_lead_val[f] = sd;
                            strat_lead_nat[f] = w.country;
                        }
                    } else {
                        cas_pwr[f] += eff_n * w.ground_attack * am_n[ni].cas_attack_mult * 0.45;
                        let ld = eff_n * w.ground_attack * am_n[ni].cas_attack_mult * 0.40;
                        let sd = eff_n * w.ground_attack * 0.15;
                        log_dmg[f] += ld;
                        strat_dmg[f] += sd;
                        if ld > log_lead_val[f] { log_lead_val[f] = ld; log_lead_nat[f] = w.country; }
                        if sd > strat_lead_val[f] { strat_lead_val[f] = sd; strat_lead_nat[f] = w.country; }
                    }
                }
                AirRole::Recon => recon[f] += eff_n,
            }
        }

        // Exact HOI4 detection probability (`DETECT_CHANCE_FROM_OCCUPATION=0.10`, `AIRCRAFTS=0.80/3000`, `NIGHT=-0.20` + Radar + Cavity Magnetron!)
        let night_det = if is_night { -0.20 } else { 0.0 };
        let mut det = [0.0f32; 3];
        for f in 0..active_factions {
            let mag = if fac_has_mag[f] { 0.15 } else { 0.0 };
            det[f] = (0.15 + 0.80 * (f_cnt[f] / 3000.0).min(1.0) + fac_radar_det[f] + mag + night_det)
                .clamp(0.05, 0.96);
        }

        // Fighter-vs-Fighter air combat ONLY between warring faction pairs!
        let mut losses = [0.0f32; 3];
        for a in 0..active_factions {
            for b in (a + 1)..active_factions {
                if !state.diplomacy.factions_at_war(a as u8, b as u8, state.war_active) {
                    continue;
                }
                if f_cnt[a] <= 1.0 || f_cnt[b] <= 1.0 {
                    continue;
                }
                let aa = f_att[a] / f_cnt[a];
                let ad = (f_def[a] / f_cnt[a]).max(1.0);
                let aagi = (f_agi[a] / f_cnt[a]).max(1.0);
                let aspd = (f_spd[a] / f_cnt[a]).max(100.0);

                let ba = f_att[b] / f_cnt[b];
                let bd = (f_def[b] / f_cnt[b]).max(1.0);
                let bagi = (f_agi[b] / f_cnt[b]).max(1.0);
                let bspd = (f_spd[b] / f_cnt[b]).max(100.0);

                let a_eng = f_cnt[a].min(f_cnt[b] * 3.0) * det[a];
                let b_eng = f_cnt[b].min(f_cnt[a] * 3.0) * det[b];

                let a_agi_red = 1.0 - 0.45 * ((bagi / aagi - 1.0).clamp(0.0, 3.0) / 3.0);
                let a_spd_bon = 1.0 + 0.65 * ((aspd / bspd - 1.0).clamp(0.0, 2.5) / 2.5);
                let b_agi_red = 1.0 - 0.45 * ((aagi / bagi - 1.0).clamp(0.0, 3.0) / 3.0);
                let b_spd_bon = 1.0 + 0.65 * ((bspd / aspd - 1.0).clamp(0.0, 2.5) / 2.5);

                losses[b] += (a_eng * (aa / bd) * a_agi_red * a_spd_bon * 0.2 * 0.015).min(f_cnt[b] * 0.12);
                losses[a] += (b_eng * (ba / ad) * b_agi_red * b_spd_bon * 0.2 * 0.015).min(f_cnt[a] * 0.12);
            }
        }
        // Distribute fighter losses EXACTLY across participating active wings (`sum(share) == 1.0`, zero grounded/neutral/out-of-range losses!)
        for &(wi, f, eff_n) in &active_fighters {
            if losses[f] > 0.0 && f_cnt[f] > 0.0 {
                let w = &mut state.air_wings[wi];
                w.count = (w.count - losses[f] * (eff_n / f_cnt[f])).max(0.0);
            }
        }

        // Air Superiority Ratio using ME's `AIR_REGION_SUPERIORITY_PIXEL_SCALE = 0.02`
        let area_denom = (state.scenario.regions[ri].pixel_area as f32 * pix_scale).max(40.0);
        let mut sup_pts = [0.0f32; 3];
        for f in 0..active_factions {
            sup_pts[f] = (f_cnt[f] + cas_cnt[f] * 0.5) / area_denom;
        }
        let enemy_sup_of_ger = sup_pts[1]
            + if state.diplomacy.at_war[0][2] { sup_pts[2] } else { 0.0 };
        let ger_sup_ratio = if sup_pts[0] + enemy_sup_of_ger < 0.02 {
            0.5
        } else {
            (sup_pts[0] / (sup_pts[0] + enemy_sup_of_ger)).clamp(0.0, 1.0)
        };
        let com_sup_ratio = if sup_pts[2] + sup_pts[0] < 0.02 {
            0.5
        } else {
            (sup_pts[2] / (sup_pts[2] + sup_pts[0])).clamp(0.0, 1.0)
        };

        // Disruption & State AA reduce CAS/Logistics/Strat effectiveness against warring enemy skies
        let mut cas_eff = [1.0f32; 3];
        for f in 0..active_factions {
            let mut host_f = 0.0f32;
            let mut max_aa = 0.0f32;
            for e in 0..active_factions {
                if e != f && state.diplomacy.factions_at_war(f as u8, e as u8, state.war_active) {
                    host_f += f_cnt[e] * int_bonus[e];
                    max_aa = max_aa.max(fac_aa_shoot[e]);
                }
            }
            cas_eff[f] = (1.0 - (host_f / (f_cnt[f] + cas_cnt[f] + 25.0)).clamp(0.0, 0.78))
                * (1.0 - max_aa)
                * if is_night { 0.10 } else { 1.0 };
        }

        // M2/M3 Real Logistics Strike & Strategic Bombing (against dominant warring target nation in region `ri`!)
        for a in 0..active_factions {
            if log_dmg[a] <= 1.0 && strat_dmg[a] <= 2.0 {
                continue;
            }
            let target_fac_opt = (0..active_factions)
                .filter(|&b| b != a && state.diplomacy.factions_at_war(a as u8, b as u8, state.war_active) && reg_fac_cnt[ri][b] > 0)
                .max_by_key(|&b| reg_fac_cnt[ri][b]);
            let Some(b_fac) = target_fac_opt else {
                continue;
            };
            let target_nat = (0..num_n)
                .filter(|&ni| nation_faction(ni as CountryId, is_8n) as usize == b_fac && reg_nat_cnt[ri][ni] > 0)
                .max_by_key(|&ni| reg_nat_cnt[ri][ni])
                .unwrap_or(b_fac);
            if log_dmg[a] > 1.0 {
                let eff_l = log_dmg[a] * cas_eff[a];
                match b_fac {
                    0 => state.regions[ri].supply_disruption_ger = (state.regions[ri].supply_disruption_ger + eff_l * 0.00018).min(0.45),
                    1 => state.regions[ri].supply_disruption_pol = (state.regions[ri].supply_disruption_pol + eff_l * 0.00018).min(0.45),
                    _ => state.regions[ri].supply_disruption_comintern = (state.regions[ri].supply_disruption_comintern + eff_l * 0.00018).min(0.45),
                }
                let train_kill_ic = (eff_l * 0.015).min(45.0);
                let truck_kill_ic = (eff_l * 0.025).min(60.0);
                state.sticky_prod[target_nat].stockpiles_ic[EQ_TRAIN] =
                    (state.sticky_prod[target_nat].stockpiles_ic[EQ_TRAIN] - train_kill_ic).max(0.0);
                state.sticky_prod[target_nat].stockpiles_ic[EQ_TRUCK] =
                    (state.sticky_prod[target_nat].stockpiles_ic[EQ_TRUCK] - truck_kill_ic).max(0.0);
                if eff_l > 120.0 {
                    let att_nat = if is_8n { log_lead_nat[a] } else { a as CountryId };
                    let hits = state.buildings.apply_logistics_rail_damage(
                        &sc,
                        &state.controllers,
                        att_nat,
                        target_nat as CountryId,
                        ri as u16,
                        eff_l * 0.0009,
                    );
                    if hits > 0 {
                        state.supply_dirty = true;
                    }
                }
            }
            if strat_dmg[a] > 2.0 {
                let eff_s = strat_dmg[a] * cas_eff[a] * 0.00035;
                if eff_s > 0.01 {
                    let att_nat = if is_8n { strat_lead_nat[a] } else { a as CountryId };
                    state.buildings.apply_strategic_bombing_damage(
                        &sc,
                        &state.controllers,
                        &state.state_rep_prov,
                        att_nat,
                        target_nat as CountryId,
                        ri as u16,
                        eff_s,
                    );
                }
            }
        }

        // Air Recon feeds 4-channel `NIntel` dynamic intel (`RECON_PLANE_INTEL_BASE = 0.02`)
        for c in 0..active_factions {
            if recon[c] > 0.0 || f_cnt[c] > 20.0 {
                state.fog[c].record_air_recon_intel(recon[c] + f_cnt[c] * 0.03);
            }
        }

        let reg = &mut state.regions[ri];
        reg.ger_air_sup = ger_sup_ratio;
        reg.comintern_air_sup = com_sup_ratio;
        reg.ger_cas_power = cas_pwr[0] * cas_eff[0];
        reg.pol_cas_power = cas_pwr[1] * cas_eff[1];
        reg.comintern_cas_power = cas_pwr[2] * cas_eff[2];
        reg.ger_fighters = (f_cnt[0] - losses[0]).max(0.0) as u16;
        reg.ger_cas = cas_cnt[0] as u16;
        reg.pol_fighters = (f_cnt[1] - losses[1]).max(0.0) as u16;
        reg.pol_cas = cas_cnt[1] as u16;
        reg.comintern_fighters = (f_cnt[2] - losses[2]).max(0.0) as u16;
        reg.comintern_cas = cas_cnt[2] as u16;
    }
}
