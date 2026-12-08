use crate::SimState;
use me_core::*;

/// Spatial Operational Directive issued by Layer 2 (Theater Chief of Staff).
/// Supports BOTH legacy `16x24` (`384` cells) and M1 `mega_v4` `24x36` (`864` cells) with optional
/// role-specialized Schwerpunkt maps (`armor_map` for Panzers, `spec_map` for Mountaineers/Marines)!
#[derive(Debug, Clone)]
pub struct TheaterDirective {
    pub grid_h: usize,
    pub grid_w: usize,
    /// General / Infantry Offensive Schwerpunkt intensity (`0.0..1.0`) per cell.
    pub offensive_map: Vec<f32>,
    /// Defensive hold line priority (`0.0..1.0`) per cell.
    pub defensive_map: Vec<f32>,
    /// Specialized Armor Spearhead offensive priority (`0.0..1.0`, empty => uses `offensive_map`).
    pub armor_map: Vec<f32>,
    /// Specialized Mountain/Marine/Fortress assault priority (`0.0..1.0`, empty => uses `offensive_map`).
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

    /// Sample role-specific `(offensive, defensive)` priority for Panzer (`role==1`) or Specialist (`role==2|3`) divisions!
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

/// HOI4-faithful Frontline Battleplan Executor for "大脑版 / Commander Mode".
///
/// Executes routine divisions cleanly according to Layer 2's spatial `(offensive, defensive)`
/// directive map under strict Fog of War, while respecting human-fair APM budgets:
/// - High `offensive_map` cells trigger coordinated advances & opportunistic VP/hub captures;
/// - High `defensive_map` cells dig in and plug gaps;
/// - Rear units advance smoothly toward active frontlines (using Strategic Redeployment if >5 hops away!).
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
    let scenario = &state.scenario;
    let is_8n = state.is_8nation;
    let cid = (country as usize).min(MAX_NATIONS - 1);
    let fac = (nation_faction(country, is_8n) as usize).min(2);
    let fog = &state.fog[fac];
    let dt = &state.designer[cid].templates[u.template_id as usize];
    let max_org = dt.max_org;
    let max_hp = dt.max_hp;
    let soft_a = dt.soft_attack;
    let brk_a = dt.breakthrough;
    let is_arm = dt.is_armor;
    let role = dt.role;
    let org_ratio = u.org / max_org.max(1.0);

    // Keep current move if still healthy & not ordered onto neutral territory
    let nbs = scenario.neighbors(u.prov);
    if let Some(tp) = u.target_prov {
        if org_ratio > 0.25 && state.controllers[tp as usize] != COUNTRY_NEUTRAL {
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

    // Check adjacent enemy provinces (frontline behavior)
    let mut is_front = false;
    let mut best_attack: Option<(f32, u8)> = None;
    let mut best_slide: Option<(f32, u8)> = None;
    let own_pwr = (soft_a + brk_a * 0.5) * (u.hp / max_hp.max(1.0)) * u.equip.combat_strength_mult() * org_ratio;

    for (k, e) in nbs.iter().enumerate() {
        let nb = e.to;
        if state.controllers[nb as usize] == COUNTRY_NEUTRAL {
            continue;
        }
        let nb_kc = fog.known_controller[nb as usize];
        let nb_cell = prov_cells.get(nb as usize).copied().unwrap_or(0) as usize;
        let (nb_off, nb_def) = dir.sample_for_role(nb_cell, role);

        if state.diplomacy.is_at_war(country, nb_kc, state.war_active) {
            is_front = true;
            let est_e = fog.belief_enemy_strength[nb as usize];
            let nb_p = &scenario.provinces[nb as usize];
            let river_pen = match e.river {
                RiverCrossing::None => 0.0,
                RiverCrossing::Small => 12.0,
                RiverCrossing::Large => 28.0,
            };
            // Always grab undefended enemy tiles if healthy; otherwise obey Layer 2 offensive Schwerpunkt!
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
        } else if same_faction(nb_kc, country, is_8n) {
            // Friendly/allied slide toward higher Layer 2 priority cells (offensive staging or defensive line)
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

    if let Some((_, slot)) = best_attack {
        return (slot, false);
    }
    if is_front {
        // Hold defensive line & dig in
        return (0, false);
    }

    // Rear unit: move toward nearest actively warring enemy capital (with allied coalition transit!)
    let cur_p = &scenario.provinces[u.prov as usize];
    let target_cap = if fac == FACTION_AXIS as usize {
        let mut cands: [Option<u16>; 4] = [None; 4];
        let mut nc = 0usize;
        if state.diplomacy.at_war[0][1] {
            if !state.diplomacy.capitulated[0] {
                if let Some(p) = state.diplomacy.cap_provs[0] { cands[nc] = Some(p); nc += 1; }
            }
            if !state.diplomacy.capitulated[1] {
                if let Some(p) = state.diplomacy.cap_provs[1] { cands[nc] = Some(p); nc += 1; }
            }
            if !state.diplomacy.capitulated[4] {
                if let Some(p) = state.diplomacy.cap_provs[4] { cands[nc] = Some(p); nc += 1; }
            }
        }
        if state.diplomacy.has_comintern && state.diplomacy.at_war[0][2] && !state.diplomacy.capitulated[3] {
            cands[nc] = Some(state.comintern_capital_prov);
            nc += 1;
        }
        let mut best_c = scenario.pol_capital_prov;
        let mut best_d = f32::MAX;
        for cap_p in cands[..nc].iter().flatten() {
            let cp = &scenario.provinces[*cap_p as usize];
            let d = (cur_p.centroid_x - cp.centroid_x).hypot(cur_p.centroid_y - cp.centroid_y);
            if d < best_d {
                best_d = d;
                best_c = *cap_p;
            }
        }
        best_c
    } else {
        scenario.ger_capital_prov
    };
    let tx = scenario.provinces[target_cap as usize].centroid_x;
    let ty = scenario.provinces[target_cap as usize].centroid_y;
    let cur_d = (cur_p.centroid_x - tx).hypot(cur_p.centroid_y - ty);

    let mut best_march: Option<(f32, u8, bool)> = None;
    for (k, e) in nbs.iter().enumerate() {
        let nb = e.to;
        if !same_faction(fog.known_controller[nb as usize], country, is_8n) {
            continue;
        }
        let np = &scenario.provinces[nb as usize];
        let nd = (np.centroid_x - tx).hypot(np.centroid_y - ty);
        let nb_cell = prov_cells.get(nb as usize).copied().unwrap_or(0) as usize;
        let (nb_off, nb_def) = dir.sample(nb_cell);
        let progress = (cur_d - nd) * 0.25 + (nb_off + nb_def) * 8.0 + if e.railway_level > 0 { 2.5 } else { 0.0 };
        if progress > 0.5 && best_march.map_or(true, |(bs, _, _)| progress > bs) {
            // Use Strategic Redeployment if well behind front (>120 px) on railway!
            let use_sr = cur_d > 140.0 && e.railway_level > 0 && org_ratio > 0.35;
            best_march = Some((progress, (k + 1) as u8, use_sr));
        }
    }
    if let Some((_, slot, sr)) = best_march {
        return (slot, sr);
    }
    if let Some((_, slot)) = best_slide {
        return (slot, false);
    }
    (0, false)
}
