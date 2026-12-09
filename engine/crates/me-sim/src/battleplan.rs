use crate::SimState;
use me_core::*;
use serde::{Deserialize, Serialize};

/// Spatial Operational Directive issued by Layer 2 (Theater Chief of Staff).
/// Supports BOTH `16x24` (`384` cells) and `24x36` (`864` cells) with optional
/// role-specialized Schwerpunkt maps (`armor_map` for Panzers, `spec_map` for Mountaineers/Marines)!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TheaterDirective {
    pub grid_h: usize,
    pub grid_w: usize,
    pub offensive_map: Vec<f32>,
    pub defensive_map: Vec<f32>,
    pub armor_map: Vec<f32>,
    pub spec_map: Vec<f32>,
}

impl Default for TheaterDirective {
    fn default() -> Self {
        Self {
            grid_h: 16,
            grid_w: 24,
            offensive_map: vec![0.5; 16 * 24],
            defensive_map: vec![0.5; 16 * 24],
            armor_map: Vec::new(),
            spec_map: Vec::new(),
        }
    }
}

impl TheaterDirective {
    #[inline]
    pub fn sample(&self, cell: usize) -> (f32, f32) {
        if cell < self.offensive_map.len() && cell < self.defensive_map.len() {
            (self.offensive_map[cell], self.defensive_map[cell])
        } else {
            (0.5, 0.5)
        }
    }

    #[inline]
    pub fn sample_for_role(&self, cell: usize, role: u8) -> (f32, f32) {
        let def = self.defensive_map.get(cell).copied().unwrap_or(0.5);
        let off = if role == 1 && cell < self.armor_map.len() {
            self.armor_map[cell]
        } else if (role == 2 || role == 3) && cell < self.spec_map.len() {
            self.spec_map[cell]
        } else {
            self.offensive_map.get(cell).copied().unwrap_or(0.5)
        };
        (off, def)
    }
}

/// HOI4-faithful Frontline Battleplan Executor on Single-Track `TagId(u16)` + Native `ScriptWorld`.
pub fn compute_battleplan_slot_for_unit(
    state: &SimState,
    uid: usize,
    country: CountryId,
    dir: &TheaterDirective,
    prov_cells: &[u16],
) -> (u8, bool) {
    let u = &state.units[uid];
    if !u.alive || u.country != country || u.retreating {
        return (0, false);
    }
    let Some(slot) = state.tag_slot(country) else {
        return (0, false);
    };
    let scenario = &state.scenario;
    let fog_opt = state.fog_for_tag(country);
    let dt = &state.designer[slot].templates[u.template_id as usize];
    let max_org = dt.max_org;
    let max_hp = dt.max_hp;
    let soft_a = dt.soft_attack;
    let brk_a = dt.breakthrough;
    let is_arm = dt.is_armor;
    let role = dt.role;
    let org_ratio = u.org / max_org.max(1.0);

    let known_ctrl = |p: u16| -> CountryId {
        fog_opt
            .and_then(|f| f.known_controller.get(p as usize).copied())
            .unwrap_or_else(|| state.controllers[p as usize])
    };
    let est_enemy_at = |p: u16| -> f32 {
        fog_opt
            .and_then(|f| f.belief_enemy_strength.get(p as usize).copied())
            .unwrap_or(0.0)
    };

    let nbs = scenario.neighbors(u.prov);
    if let Some(tp) = u.target_prov {
        let tc = state.controllers[tp as usize];
        if org_ratio > 0.25 && (state.script.are_allied(country, tc) || state.script.are_at_war(country, tc)) {
            if let Some(k) = nbs.iter().position(|e| e.to == tp) {
                return ((k + 1) as u8, u.strat_redeploy);
            }
        }
        if org_ratio < 0.16 {
            return (0, false);
        }
    }

    let cur_cell = prov_cells.get(u.prov as usize).copied().unwrap_or(0) as usize;
    let (cur_off, cur_def) = dir.sample_for_role(cur_cell, role);

    let mut is_front = false;
    let mut best_attack: Option<(f32, u8)> = None;
    let mut best_slide: Option<(f32, u8)> = None;
    let own_pwr = (soft_a + brk_a * 0.5) * (u.hp / max_hp.max(1.0)) * u.equip.combat_strength_mult() * org_ratio;

    for (k, e) in nbs.iter().enumerate() {
        let nb = e.to;
        let nb_kc = known_ctrl(nb);
        if nb_kc == COUNTRY_NEUTRAL {
            continue;
        }
        let nb_cell = prov_cells.get(nb as usize).copied().unwrap_or(0) as usize;
        let (nb_off, nb_def) = dir.sample_for_role(nb_cell, role);

        if state.script.are_at_war(country, nb_kc) {
            is_front = true;
            let est_e = est_enemy_at(nb);
            let nb_p = &scenario.provinces[nb as usize];
            let river_pen = match e.river {
                RiverCrossing::None => 0.0,
                RiverCrossing::Small => 12.0,
                RiverCrossing::Large => 28.0,
            };
            if est_e < 1.0 && org_ratio > 0.28 {
                let sc = 45.0 + nb_off * 35.0 + nb_p.vp as f32 * 1.2 + if nb_p.is_supply_hub { 20.0 } else { 0.0 };
                if best_attack.map_or(true, |(bs, _)| sc > bs) {
                    best_attack = Some((sc, (k + 1) as u8));
                }
            } else if org_ratio > 0.45 && nb_off >= nb_def * 0.85 {
                let ratio = own_pwr / (est_e + 45.0);
                let threshold = if is_arm { 0.72 } else { 0.95 };
                if ratio >= threshold {
                    let live_fort = state.buildings.effective_fort(nb as usize);
                    let terr_bonus = dt.terrain_attack[(nb_p.terrain as usize).min(7)] * 25.0;
                    let sc = ratio * 25.0 + nb_off * 40.0 + nb_p.vp as f32 * 0.8 + terr_bonus - river_pen - live_fort * 8.0;
                    if best_attack.map_or(true, |(bs, _)| sc > bs) {
                        best_attack = Some((sc, (k + 1) as u8));
                    }
                }
            }
        } else if state.script.are_allied(nb_kc, country) {
            let nb_prio = nb_off.max(nb_def);
            let cur_prio = cur_off.max(cur_def);
            if nb_prio > cur_prio + 0.05 {
                let sc = (nb_prio - cur_prio) * 20.0 + if e.railway_level > 0 { 3.0 } else { 0.0 };
                if best_slide.map_or(true, |(bs, _)| sc > bs) {
                    best_slide = Some((sc, (k + 1) as u8));
                }
            }
        }
    }

    if let Some((_, slot_k)) = best_attack {
        return (slot_k, false);
    }
    if is_front {
        return (0, false);
    }

    // Rear unit: move toward nearest actively warring enemy capital!
    let cur_p = &scenario.provinces[u.prov as usize];
    let mut best_cap: Option<(f32, u16)> = None;
    for w in &state.script.wars {
        if !w.active {
            continue;
        }
        let enemies = if w.attackers.contains(&country) {
            &w.defenders
        } else if w.defenders.contains(&country) {
            &w.attackers
        } else {
            continue;
        };
        for &et in enemies {
            let c = &state.script.countries[et as usize];
            if !c.exists || c.capitulated {
                continue;
            }
            let cap = state.live_capital_prov(et);
            if cap != u16::MAX {
                let cp = &scenario.provinces[cap as usize];
                let d = (cur_p.centroid_x - cp.centroid_x).hypot(cur_p.centroid_y - cp.centroid_y);
                if best_cap.map_or(true, |(bd, _)| d < bd) {
                    best_cap = Some((d, cap));
                }
            }
        }
    }
    let Some((cur_d, target_cap)) = best_cap else {
        return if let Some((_, s)) = best_slide { (s, false) } else { (0, false) };
    };
    let tx = scenario.provinces[target_cap as usize].centroid_x;
    let ty = scenario.provinces[target_cap as usize].centroid_y;

    let mut best_march: Option<(f32, u8, bool)> = None;
    for (k, e) in nbs.iter().enumerate() {
        let nb = e.to;
        if !state.script.are_allied(known_ctrl(nb), country) {
            continue;
        }
        let np = &scenario.provinces[nb as usize];
        let nd = (np.centroid_x - tx).hypot(np.centroid_y - ty);
        let nb_cell = prov_cells.get(nb as usize).copied().unwrap_or(0) as usize;
        let (nb_off, nb_def) = dir.sample(nb_cell);
        let progress = (cur_d - nd) * 0.25 + (nb_off + nb_def) * 8.0 + if e.railway_level > 0 { 2.5 } else { 0.0 };
        if progress > 0.5 && best_march.map_or(true, |(bs, _, _)| progress > bs) {
            let use_sr = cur_d > 140.0 && e.railway_level > 0 && org_ratio > 0.35;
            best_march = Some((progress, (k + 1) as u8, use_sr));
        }
    }
    if let Some((_, s, sr)) = best_march {
        return (s, sr);
    }
    if let Some((_, s)) = best_slide {
        return (s, false);
    }
    (0, false)
}
