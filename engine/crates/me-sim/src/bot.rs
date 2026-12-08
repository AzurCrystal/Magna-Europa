use crate::SimState;
use me_core::protocol::PlayerCommand;
use me_core::*;
use std::collections::VecDeque;

/// Reusable faction-shared BFS scratch cache for strict-FoW heuristic bots (eliminates 19k-prov
/// heap allocs & redundant same-faction BFS across GER/ITA/AXM and ENG/FRA/ALM/USA!).
#[derive(Debug, Clone)]
pub struct BotBfsCache {
    pub last_hour: u32,
    pub last_war_bits: u8,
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
            last_war_bits: 0,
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

/// Fast zero-alloc cached strict-FoW heuristic bot sharing faction-level 24h BFS distance fields!
pub fn compute_heuristic_commands_cached(state: &mut SimState, country: CountryId) -> Vec<PlayerCommand> {
    let scenario = state.scenario.clone();
    let is_8n = state.is_8nation;
    let fac = (nation_faction(country, is_8n) as usize).min(2);
    let war_bits: u8 = (state.war_active as u8)
        | ((state.diplomacy.at_war[0][1] as u8) << 1)
        | ((state.diplomacy.at_war[0][2] as u8) << 2)
        | ((state.diplomacy.at_war[1][2] as u8) << 3);
    let need_bfs = state.bot_bfs_cache[fac].last_hour == u32::MAX
        || state.bot_bfs_cache[fac].last_war_bits != war_bits
        || state.hour.saturating_sub(state.bot_bfs_cache[fac].last_hour) >= 24;

    let n = scenario.provinces.len();
    if need_bfs {
        let fog = &state.fog[fac];
        // Precompute O(1) rival LUT once (eliminates 60,000 diplomacy queries inside BFS!)
        let mut rival_lut = [false; 32];
        for o in 0..32u8 {
            rival_lut[o as usize] = if state.war_active {
                state.diplomacy.is_at_war(country, o, state.war_active)
            } else {
                o != COUNTRY_NEUTRAL && !same_faction(country, o, is_8n)
            };
        }
        let is_rival = |other: CountryId| -> bool {
            let idx = other as usize;
            idx < 32 && rival_lut[idx]
        };
        let target_cap = if fac == FACTION_AXIS as usize {
            if state.diplomacy.has_comintern && state.diplomacy.at_war[0][2] && (state.diplomacy.capitulated[0] || state.diplomacy.capitulated[1]) {
                state.comintern_capital_prov
            } else if is_8n && !state.diplomacy.nation_capitulated[NATION_FRA as usize] {
                state.diplomacy.nation_cap_prov[NATION_FRA as usize].unwrap_or(scenario.pol_capital_prov)
            } else {
                scenario.pol_capital_prov
            }
        } else {
            scenario.ger_capital_prov
        };

        let cache = &mut state.bot_bfs_cache[fac];
        cache.dist_to_front.fill(255);
        cache.queue.clear();
        // Border-only seeding: mark all rival tiles d=0, enqueue ONLY border-adjacent non-rival tiles at d=1!
        // 100% bit-exact to enqueuing all 10,000 interior rival tiles while skipping ~10,000 wasted pops!
        for i in 0..n {
            if is_rival(fog.known_controller[i]) {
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
        cache.dist_to_obj[target_cap as usize] = 0;
        cache.queue.push(target_cap);
        for p in &scenario.provinces {
            if (p.vp >= 30 || p.is_supply_hub) && is_rival(fog.known_controller[p.local_id as usize]) {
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
        cache.last_war_bits = war_bits;
    }

    // Refresh friendly unit counts in O(U) without scanning/clearing all 19,340 provinces!
    let cache = &mut state.bot_bfs_cache[fac];
    for &p in &cache.touched_friendly {
        cache.friendly_cnt[p as usize] = 0;
    }
    cache.touched_friendly.clear();
    for u in &state.units {
        if u.alive && same_faction(u.country, country, is_8n) {
            let pu = u.prov as usize;
            if cache.friendly_cnt[pu] == 0 {
                cache.touched_friendly.push(u.prov);
            }
            cache.friendly_cnt[pu] += 1;
        }
    }
    compute_heuristic_commands_with_dists(
        state,
        country,
        &state.bot_bfs_cache[fac].dist_to_front,
        &state.bot_bfs_cache[fac].dist_to_obj,
        &state.bot_bfs_cache[fac].friendly_cnt,
    )
}

/// Strict-Fog-of-War tactical heuristic baseline bot.
/// Used for:
/// 1) Immediate playable opponent / demo before RL finishes training,
/// 2) Early curriculum sparring partner for PPO,
/// 3) Automated throughput & sanity benchmarks.
///
/// Respects Fog of War strictly: reads ONLY `state.fog[country]` and own units.
pub fn compute_heuristic_commands(state: &SimState, country: CountryId) -> Vec<PlayerCommand> {
    let scenario = &state.scenario;
    let is_8n = state.is_8nation;
    let fac = (nation_faction(country, is_8n) as usize).min(2);
    let fog = &state.fog[fac];
    let n = scenario.provinces.len();
    let is_hostile = |other: CountryId| -> bool {
        state.diplomacy.is_at_war(country, other, state.war_active)
    };
    let is_rival_border = |other: CountryId| -> bool {
        if state.war_active {
            is_hostile(other)
        } else {
            other != COUNTRY_NEUTRAL && !same_faction(country, other, is_8n)
        }
    };

    // Multi-source BFS distance from known enemy territory & high-value enemy VPs / hubs
    let mut dist_to_front = vec![255u16; n];
    let mut q = VecDeque::with_capacity(n);
    for i in 0..n {
        if is_rival_border(fog.known_controller[i]) {
            dist_to_front[i] = 0;
            q.push_back(i as u16);
        }
    }
    while let Some(u) = q.pop_front() {
        let d = dist_to_front[u as usize];
        if d > 25 {
            continue;
        }
        for e in scenario.neighbors(u) {
            let v = e.to as usize;
            if dist_to_front[v] == 255 {
                dist_to_front[v] = d + 1;
                q.push_back(e.to);
            }
        }
    }

    // Also BFS distance to key objective (enemy capital / major VPs)
    let target_cap = if fac == FACTION_AXIS as usize {
        if state.diplomacy.has_comintern && state.diplomacy.at_war[0][2] && (state.diplomacy.capitulated[0] || state.diplomacy.capitulated[1]) {
            state.comintern_capital_prov
        } else if is_8n && !state.diplomacy.nation_capitulated[NATION_FRA as usize] {
            state.diplomacy.nation_cap_prov[NATION_FRA as usize].unwrap_or(scenario.pol_capital_prov)
        } else {
            scenario.pol_capital_prov
        }
    } else {
        scenario.ger_capital_prov
    };
    let mut dist_to_obj = vec![255u16; n];
    q.clear();
    dist_to_obj[target_cap as usize] = 0;
    q.push_back(target_cap);
    for p in &scenario.provinces {
        if is_rival_border(fog.known_controller[p.local_id as usize]) && (p.vp >= 30 || p.is_supply_hub) {
            if dist_to_obj[p.local_id as usize] == 255 {
                dist_to_obj[p.local_id as usize] = 1;
                q.push_back(p.local_id);
            }
        }
    }
    while let Some(u) = q.pop_front() {
        let d = dist_to_obj[u as usize];
        if d > 40 {
            continue;
        }
        for e in scenario.neighbors(u) {
            let v = e.to as usize;
            if dist_to_obj[v] == 255 {
                dist_to_obj[v] = d + 1;
                q.push_back(e.to);
            }
        }
    }

    // Count friendly/allied units already on each province or heading there
    let mut friendly_cnt = vec![0u16; n];
    for u in &state.units {
        if u.alive && same_faction(u.country, country, is_8n) {
            friendly_cnt[u.prov as usize] += 1;
        }
    }

    compute_heuristic_commands_with_dists(state, country, &dist_to_front, &dist_to_obj, &friendly_cnt)
}

fn compute_heuristic_commands_with_dists(
    state: &SimState,
    country: CountryId,
    dist_to_front: &[u16],
    dist_to_obj: &[u16],
    friendly_cnt: &[u16],
) -> Vec<PlayerCommand> {
    let scenario = &state.scenario;
    let is_8n = state.is_8nation;
    let fac = (nation_faction(country, is_8n) as usize).min(2);
    let fog = &state.fog[fac];
    let is_hostile = |other: CountryId| -> bool {
        state.diplomacy.is_at_war(country, other, state.war_active)
    };

    let mut cmds = Vec::new();
    let is_germany = fac == FACTION_AXIS as usize;
    let cid = (country as usize).min(MAX_NATIONS - 1);
    let hist_mode = state.doctrine_mode[cid] == 1;

    for (uid, u) in state.units.iter().enumerate() {
        if !u.alive || u.country != country || u.retreating {
            continue;
        }
        let t = &state.designer[cid].templates[u.template_id as usize];
        let org_ratio = u.org / t.max_org.max(1.0);

        // Keep moving if already mid-advance and healthy
        if let Some(tp) = u.target_prov {
            if org_ratio > 0.25 && !same_faction(fog.known_controller[tp as usize], country, is_8n) {
                continue;
            }
            if org_ratio < 0.15 {
                cmds.push(PlayerCommand::HaltUnit { unit_id: uid as u16 });
                continue;
            }
        }

        let cur = u.prov;
        let cur_df = dist_to_front[cur as usize];

        // If well behind front, march toward front / thinly held front tiles (via friendly or allied territory!)
        if cur_df > 1 {
            let mut best: Option<(f32, u16)> = None;
            for e in scenario.neighbors(cur) {
                let nb = e.to;
                if !same_faction(fog.known_controller[nb as usize], country, is_8n) {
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

        // On the frontline!
        let mut best_attack: Option<(f32, u16)> = None;
        let own_power =
            (t.soft_attack + t.breakthrough * 0.5) * (u.hp / t.max_hp) * org_ratio;

        for e in scenario.neighbors(cur) {
            let nb = e.to;
            if !is_hostile(fog.known_controller[nb as usize]) {
                continue;
            }
            let est_enemy = fog.belief_enemy_strength[nb as usize];
            let nb_p = &scenario.provinces[nb as usize];

            // Free undefended enemy tile -> grab immediately!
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

            // Evaluate offensive attack
            let min_ratio = if is_germany {
                if t.is_armor {
                    0.55
                } else {
                    0.90
                }
            } else if hist_mode && state.hour < 120 {
                // Historical Poland holds border & launches local counterattacks
                1.10
            } else {
                1.35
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
                    + if t.is_armor && nb_p.terrain == TerrainType::Plains {
                        12.0
                    } else {
                        0.0
                    }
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
        } else if !is_germany && !hist_mode && state.prov_encircled[cur as usize] {
            // Tryhard Poland tries to break out if encircled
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
            // Spread out along adjacent undefended friendly front tiles
            let mut spread: Option<(f32, u16)> = None;
            for e in scenario.neighbors(cur) {
                let nb = e.to;
                if same_faction(fog.known_controller[nb as usize], country, is_8n)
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
