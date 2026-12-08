//! Strict-Fog-of-War Coalition-Cached Tactical Heuristic Bot on Single-Track `TagId(u16)` + Native `ScriptWorld`.
//!
//! Runs natively for EVERY warring country (major or minor, historical WWII or ahistorical civil war!)
//! sharing a single 24h BFS distance cache per active warring coalition (`coalition_id`).

use crate::SimState;
use me_core::protocol::PlayerCommand;
use me_core::*;

/// Reusable coalition-shared BFS scratch cache for strict-FoW heuristic bots.
#[derive(Debug, Clone)]
pub struct BotBfsCache {
    pub last_hour: u32,
    pub last_war_hash: u64,
    pub dist_to_front: Vec<u16>,
    pub dist_to_obj: Vec<u16>,
    pub friendly_cnt: Vec<u16>,
    pub touched_friendly: Vec<u16>,
    pub queue: Vec<u16>,
}

impl BotBfsCache {
    pub fn new(n_prov: usize) -> Self {
        Self {
            last_hour: u32::MAX,
            last_war_hash: 0,
            dist_to_front: vec![255; n_prov],
            dist_to_obj: vec![255; n_prov],
            friendly_cnt: vec![0; n_prov],
            touched_friendly: Vec::with_capacity(1024),
            queue: Vec::with_capacity(n_prov),
        }
    }

    pub fn invalidate(&mut self) {
        self.last_hour = u32::MAX;
    }
}

/// Fast coalition-cached tactical bot for any independent tag currently at war!
pub fn compute_heuristic_commands_cached(state: &mut SimState, country: CountryId) -> Vec<PlayerCommand> {
    if !state.script.is_at_war(country) {
        return Vec::new();
    }
    let cid = state.tag_coalition(country);
    if cid == u16::MAX {
        return Vec::new();
    }
    let scenario = state.scenario.clone();
    let n = scenario.provinces.len();

    // Compute compact hash of active enemy set for this country
    let mut war_hash = 0x9E37_79B9u64;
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
            war_hash = war_hash.wrapping_mul(0x100000001B3) ^ (et as u64);
        }
    }

    let need_bfs = match state.bot_bfs_cache.get(&cid) {
        None => true,
        Some(c) => {
            c.last_hour == u32::MAX
                || c.last_war_hash != war_hash
                || state.hour.saturating_sub(c.last_hour) >= 24
        }
    };

    if need_bfs {
        let nt = state.script.countries.len();
        let mut rival_lut = vec![false; nt];
        let mut enemy_caps: Vec<u16> = Vec::new();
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
                if (et as usize) < nt {
                    rival_lut[et as usize] = true;
                    let c = &state.script.countries[et as usize];
                    if c.exists && !c.capitulated {
                        let cap = state.live_capital_prov(et);
                        if cap != u16::MAX {
                            enemy_caps.push(cap);
                        }
                    }
                }
            }
        }
        let known_ctrl: Vec<CountryId> = state
            .fog_for_tag(country)
            .map(|f| f.known_controller.clone())
            .unwrap_or_else(|| state.controllers.clone());

        let cache = state
            .bot_bfs_cache
            .entry(cid)
            .or_insert_with(|| BotBfsCache::new(n));
        cache.dist_to_front.fill(255);
        cache.queue.clear();
        for i in 0..n {
            let kc = known_ctrl[i] as usize;
            if kc < nt && rival_lut[kc] {
                cache.dist_to_front[i] = 0;
            }
        }
        for i in 0..n {
            if cache.dist_to_front[i] == 0 {
                for e in scenario.neighbors(i as u16) {
                    let v = e.to as usize;
                    if cache.dist_to_front[v] == 255 {
                        cache.dist_to_front[v] = 1;
                        cache.queue.push(e.to);
                    }
                }
            }
        }
        let mut qh = 0usize;
        while qh < cache.queue.len() {
            let u = cache.queue[qh];
            qh += 1;
            let d = cache.dist_to_front[u as usize];
            if d > 25 {
                continue;
            }
            for e in scenario.neighbors(u) {
                let v = e.to as usize;
                if cache.dist_to_front[v] == 255 {
                    cache.dist_to_front[v] = d + 1;
                    cache.queue.push(e.to);
                }
            }
        }

        cache.dist_to_obj.fill(255);
        cache.queue.clear();
        for &cap in &enemy_caps {
            if (cap as usize) < n && cache.dist_to_obj[cap as usize] == 255 {
                cache.dist_to_obj[cap as usize] = 0;
                cache.queue.push(cap);
            }
        }
        for p in &scenario.provinces {
            let kc = known_ctrl[p.local_id as usize] as usize;
            if (p.vp >= 30 || p.is_supply_hub) && kc < nt && rival_lut[kc] {
                if cache.dist_to_obj[p.local_id as usize] == 255 {
                    cache.dist_to_obj[p.local_id as usize] = 1;
                    cache.queue.push(p.local_id);
                }
            }
        }
        let mut qh2 = 0usize;
        while qh2 < cache.queue.len() {
            let u = cache.queue[qh2];
            qh2 += 1;
            let d = cache.dist_to_obj[u as usize];
            if d > 40 {
                continue;
            }
            for e in scenario.neighbors(u) {
                let v = e.to as usize;
                if cache.dist_to_obj[v] == 255 {
                    cache.dist_to_obj[v] = d + 1;
                    cache.queue.push(e.to);
                }
            }
        }
        cache.last_hour = state.hour;
        cache.last_war_hash = war_hash;
    }

    // Refresh coalition friendly unit counts in O(U)
    let unit_provs: Vec<u16> = state
        .units
        .iter()
        .filter(|u| u.alive && state.script.are_allied(u.country, country))
        .map(|u| u.prov)
        .collect();
    if let Some(cache) = state.bot_bfs_cache.get_mut(&cid) {
        for &p in &cache.touched_friendly {
            cache.friendly_cnt[p as usize] = 0;
        }
        cache.touched_friendly.clear();
        for p in unit_provs {
            let pu = p as usize;
            if cache.friendly_cnt[pu] == 0 {
                cache.touched_friendly.push(p);
            }
            cache.friendly_cnt[pu] += 1;
        }
    }

    let Some(cache) = state.bot_bfs_cache.get(&cid) else {
        return Vec::new();
    };
    compute_heuristic_commands_with_dists(
        state,
        country,
        &cache.dist_to_front,
        &cache.dist_to_obj,
        &cache.friendly_cnt,
    )
}

fn compute_heuristic_commands_with_dists(
    state: &SimState,
    country: CountryId,
    dist_to_front: &[u16],
    dist_to_obj: &[u16],
    friendly_cnt: &[u16],
) -> Vec<PlayerCommand> {
    let Some(slot) = state.tag_slot(country) else {
        return Vec::new();
    };
    let scenario = &state.scenario;
    let fog_opt = state.fog_for_tag(country);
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

    let mut cmds = Vec::new();
    let is_major_aggressor = matches!(scenario.tag_name(country), "GER" | "ITA" | "SOV");

    for (uid, u) in state.units.iter().enumerate() {
        if !u.alive || u.country != country || u.retreating {
            continue;
        }
        let t = &state.designer[slot].templates[u.template_id as usize];
        let org_ratio = u.org / t.max_org.max(1.0);

        if let Some(tp) = u.target_prov {
            if org_ratio > 0.25 && state.script.are_at_war(country, known_ctrl(tp)) {
                continue;
            }
            if org_ratio < 0.15 {
                cmds.push(PlayerCommand::HaltUnit { unit_id: uid as u16 });
                continue;
            }
        }

        let cur = u.prov;
        let cur_df = dist_to_front[cur as usize];

        if cur_df > 1 {
            let mut best: Option<(f32, u16)> = None;
            for e in scenario.neighbors(cur) {
                let nb = e.to;
                if !state.script.are_allied(known_ctrl(nb), country) {
                    continue;
                }
                let nd = dist_to_front[nb as usize];
                if nd < cur_df {
                    let score = (cur_df - nd) as f32 * 5.0
                        - friendly_cnt[nb as usize] as f32 * 0.8
                        - dist_to_obj[nb as usize] as f32 * 0.05;
                    if best.map_or(true, |(bs, _)| score > bs) {
                        best = Some((score, nb));
                    }
                }
            }
            if let Some((_, dst)) = best {
                cmds.push(PlayerCommand::MoveUnit {
                    unit_id: uid as u16,
                    target_prov: dst,
                });
            }
            continue;
        }

        // Frontline!
        let mut best_attack: Option<(f32, u16)> = None;
        let own_power = (t.soft_attack + t.breakthrough * 0.5) * (u.hp / t.max_hp) * org_ratio;

        for e in scenario.neighbors(cur) {
            let nb = e.to;
            if !state.script.are_at_war(country, known_ctrl(nb)) {
                continue;
            }
            let est_enemy = est_enemy_at(nb);
            let nb_p = &scenario.provinces[nb as usize];

            if est_enemy < 1.0 && org_ratio > 0.25 {
                let score = 50.0
                    + nb_p.vp as f32 * 1.5
                    + if nb_p.is_supply_hub { 25.0 } else { 0.0 }
                    + if e.railway_level > 0 { 8.0 } else { 0.0 }
                    - dist_to_obj[nb as usize] as f32 * 0.6;
                if best_attack.map_or(true, |(bs, _)| score > bs) {
                    best_attack = Some((score, nb));
                }
                continue;
            }

            let min_ratio = if is_major_aggressor {
                if t.is_armor { 0.58 } else { 0.92 }
            } else {
                1.25
            };
            let local_friendly_boost = (friendly_cnt[cur as usize] as f32).min(4.0);
            if org_ratio > 0.45 && own_power * local_friendly_boost > est_enemy * min_ratio {
                let terrain_pen = scenario.terrains[nb_p.terrain as usize].attack_modifier;
                let river_pen = match e.river {
                    RiverCrossing::None => 0.0,
                    RiverCrossing::Small => -0.25,
                    RiverCrossing::Large => -0.55,
                };
                let score = (own_power * local_friendly_boost - est_enemy) * 0.08
                    + terrain_pen * 15.0
                    + river_pen * 15.0
                    + nb_p.vp as f32 * 0.4
                    + if nb_p.is_supply_hub { 18.0 } else { 0.0 }
                    + if t.is_armor && nb_p.terrain == TerrainType::Plains { 12.0 } else { 0.0 }
                    - dist_to_obj[nb as usize] as f32 * 0.4;
                if score > 1.0 && best_attack.map_or(true, |(bs, _)| score > bs) {
                    best_attack = Some((score, nb));
                }
            }
        }

        if let Some((_, dst)) = best_attack {
            cmds.push(PlayerCommand::MoveUnit {
                unit_id: uid as u16,
                target_prov: dst,
            });
        } else if state.prov_encircled[cur as usize] {
            if let Some(e) = scenario
                .neighbors(cur)
                .iter()
                .min_by_key(|e| dist_to_obj[e.to as usize])
            {
                cmds.push(PlayerCommand::MoveUnit {
                    unit_id: uid as u16,
                    target_prov: e.to,
                });
            }
        } else if friendly_cnt[cur as usize] > 2 {
            let mut spread: Option<(f32, u16)> = None;
            for e in scenario.neighbors(cur) {
                let nb = e.to;
                if state.script.are_allied(known_ctrl(nb), country)
                    && dist_to_front[nb as usize] == 1
                    && friendly_cnt[nb as usize] == 0
                {
                    let nb_p = &scenario.provinces[nb as usize];
                    let score = 10.0 + nb_p.vp as f32 + if nb_p.is_supply_hub { 10.0 } else { 0.0 };
                    if spread.map_or(true, |(bs, _)| score > bs) {
                        spread = Some((score, nb));
                    }
                }
            }
            if let Some((_, dst)) = spread {
                cmds.push(PlayerCommand::MoveUnit {
                    unit_id: uid as u16,
                    target_prov: dst,
                });
            }
        }
    }

    cmds
}
