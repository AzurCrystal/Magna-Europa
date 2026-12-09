//! Strict-Fog-of-War Coalition-Cached Tactical Heuristic Bot on Single-Track `TagId(u16)` + Native `ScriptWorld`.
//!
//! Runs natively for EVERY warring country (major or minor, historical WWII or ahistorical civil war!)
//! sharing a single 24h BFS distance cache per active warring coalition (`coalition_id`).

use crate::SimState;
use me_core::protocol::PlayerCommand;
use me_core::*;
use me_script::ir::{EffectNode, TagRef};

/// Extract upcoming war-preparation target tags from active wargoals & active focus `completion_reward`
/// (authentic HOI4 `prepare_for_war` border staging: e.g., `GER_around_maginot` -> BEL/HOL/LUX, `GER_war_with_the_ussr` -> SOV!).
fn collect_effect_war_targets(nodes: &[EffectNode], out: &mut Vec<CountryId>) {
    for n in nodes {
        match n {
            EffectNode::CreateWargoal { target: TagRef::Fixed(t), .. }
            | EffectNode::DeclareWarOn { target: TagRef::Fixed(t), .. } => {
                if !out.contains(t) {
                    out.push(*t);
                }
            }
            EffectNode::If { then_body, else_body, .. } => {
                collect_effect_war_targets(then_body, out);
                collect_effect_war_targets(else_body, out);
            }
            EffectNode::Scope(_, body) => {
                collect_effect_war_targets(body, out);
            }
            _ => {}
        }
    }
}

pub fn collect_staging_targets(state: &SimState, country: CountryId) -> Vec<CountryId> {
    let mut targets = Vec::new();
    let Some(c) = state.script.countries.get(country as usize) else {
        return targets;
    };
    for wg in &c.wargoals {
        if wg.expires_day > state.script.day && !targets.contains(&wg.target) {
            targets.push(wg.target);
        }
    }
    if let Some(fid) = c.active_focus {
        if let Some(f) = state.script_db.focuses.get(fid as usize) {
            collect_effect_war_targets(&f.completion_reward, &mut targets);
        }
    }
    // Authentic HOI4 `prepare_for_war` strategic lookahead: when at war or >= 1939 in historical mode,
    // also stage along targets of the next 3 uncompleted focuses in `ai_national_focuses`
    // (e.g., GER stages along BEL/HOL/LUX right after Poland falls, and along SOV in Spring 1941!).
    if state.script.is_historical() && (state.script.is_at_war(country) || state.script.date.year >= 1939) {
        if let Some(pid) = c.ai_plan_id {
            let mut peeked = 0usize;
            for &fsym in &state.script_db.ai_plans[pid as usize].ai_national_focuses {
                if c.completed_focuses.contains(&fsym) {
                    continue;
                }
                if let Some(&fid) = state.script_db.focus_sym_to_id.get(&fsym) {
                    if let Some(f) = state.script_db.focuses.get(fid as usize) {
                        collect_effect_war_targets(&f.completion_reward, &mut targets);
                    }
                }
                peeked += 1;
                if peeked >= 3 {
                    break;
                }
            }
        }
    }
    targets.retain(|&t| {
        t != country
            && state.script.countries.get(t as usize).map_or(false, |tc| tc.exists && !tc.capitulated)
            && !state.script.are_allied(country, t)
            && !state.script.are_at_war(country, t)
    });
    targets
}

/// Reusable coalition-shared BFS scratch cache for strict-FoW heuristic bots.
#[derive(Debug, Clone)]
pub struct BotBfsCache {
    pub last_hour: u32,
    pub last_war_hash: u64,
    pub dist_to_front: Vec<u16>,
    pub dist_to_obj: Vec<u16>,
    pub dist_to_open: Vec<u16>,
    pub friendly_cnt: Vec<u16>,
    pub touched_friendly: Vec<u16>,
    pub queue: Vec<u16>,
}

impl BotBfsCache {
    pub fn new(n_prov: usize) -> Self {
        Self {
            last_hour: u32::MAX,
            last_war_hash: 0,
            dist_to_front: vec![u16::MAX; n_prov],
            dist_to_obj: vec![u16::MAX; n_prov],
            dist_to_open: vec![u16::MAX; n_prov],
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

        let allied_lut: Vec<bool> = (0..nt)
            .map(|t| state.script.are_allied(t as CountryId, country))
            .collect();
        let cache = state
            .bot_bfs_cache
            .entry(cid)
            .or_insert_with(|| BotBfsCache::new(n));
        cache.dist_to_front.fill(u16::MAX);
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
                    let vc = known_ctrl[v] as usize;
                    if cache.dist_to_front[v] == u16::MAX && vc < nt && allied_lut[vc] {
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
            for e in scenario.neighbors(u) {
                let v = e.to as usize;
                let vc = known_ctrl[v] as usize;
                if cache.dist_to_front[v] == u16::MAX && vc < nt && allied_lut[vc] {
                    cache.dist_to_front[v] = d + 1;
                    cache.queue.push(e.to);
                }
            }
        }

        cache.dist_to_obj.fill(u16::MAX);
        cache.queue.clear();
        for &cap in &enemy_caps {
            if (cap as usize) < n && cache.dist_to_obj[cap as usize] == u16::MAX {
                cache.dist_to_obj[cap as usize] = 0;
                cache.queue.push(cap);
            }
        }
        for p in &scenario.provinces {
            let kc = known_ctrl[p.local_id as usize] as usize;
            if (p.vp >= 30 || p.is_supply_hub) && kc < nt && rival_lut[kc] {
                if cache.dist_to_obj[p.local_id as usize] == u16::MAX {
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
            if d > 120 {
                continue;
            }
            for e in scenario.neighbors(u) {
                let v = e.to as usize;
                let vc = known_ctrl[v] as usize;
                if cache.dist_to_obj[v] == u16::MAX && vc < nt && (rival_lut[vc] || allied_lut[vc]) {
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
    let staging_targets = collect_staging_targets(state, country);
    let nt_all = state.script.countries.len();
    let mut staging_lut = vec![false; nt_all];
    for &st in &staging_targets {
        if (st as usize) < nt_all {
            staging_lut[st as usize] = true;
        }
    }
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
        // Unbounded allied-only BFS from:
        // 1) UNGUARDED frontline provinces (`dist_to_front == 1 && friendly_cnt == 0`)
        // 2) Under-garrisoned OPEN (non-fort) frontline provinces (`dist_to_front == 1 && friendly_cnt < 2` facing fort < 4!)
        // 3) Authentic HOI4 `prepare_for_war` staging borders (e.g. BEL/HOL/LUX during `GER_around_maginot`, SOV during `GER_war_with_the_ussr`)!
        let allied_lut_o: Vec<bool> = (0..nt_all)
            .map(|t| state.script.are_allied(t as CountryId, country))
            .collect();
        cache.dist_to_open.fill(u16::MAX);
        cache.queue.clear();
        for p in 0..n {
            if cache.dist_to_front[p] == 1 {
                if cache.friendly_cnt[p] == 0 {
                    cache.dist_to_open[p] = 0;
                    cache.queue.push(p as u16);
                } else if cache.friendly_cnt[p] < 2 {
                    let faces_open_enemy = scenario.neighbors(p as u16).iter().any(|e| {
                        let nb = e.to as usize;
                        cache.dist_to_front[nb] == 0
                            && state.buildings.provs.get(nb).map_or(scenario.provinces[nb].fort_level, |pb| pb.fort) < 4
                    });
                    if faces_open_enemy {
                        cache.dist_to_open[p] = 0;
                        cache.queue.push(p as u16);
                    }
                }
            } else if !staging_targets.is_empty() && state.controllers[p] == country && cache.friendly_cnt[p] < 3 {
                let faces_staging = scenario.neighbors(p as u16).iter().any(|e| {
                    let nc = state.controllers[e.to as usize] as usize;
                    nc < nt_all && staging_lut[nc]
                });
                if faces_staging {
                    cache.dist_to_open[p] = 0;
                    cache.queue.push(p as u16);
                }
            }
        }
        let mut qho = 0usize;
        while qho < cache.queue.len() {
            let u = cache.queue[qho];
            qho += 1;
            let d = cache.dist_to_open[u as usize];
            for e in scenario.neighbors(u) {
                let v = e.to as usize;
                let vc = state.controllers[v] as usize;
                if cache.dist_to_open[v] == u16::MAX && vc < nt_all && allied_lut_o[vc] {
                    cache.dist_to_open[v] = d + 1;
                    cache.queue.push(e.to);
                }
            }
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
        &cache.dist_to_open,
        &cache.friendly_cnt,
    )
}

fn compute_heuristic_commands_with_dists(
    state: &SimState,
    country: CountryId,
    dist_to_front: &[u16],
    dist_to_obj: &[u16],
    dist_to_open: &[u16],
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
    let mut live_cnt: Vec<u16> = friendly_cnt.to_vec();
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
            let cur_open = dist_to_open[cur as usize];
            // CRITICAL: if already standing on a staging border tile (`cur_open == 0`, e.g. BEL/HOL/DEN/SOV border!),
            // HOLD POSITION instead of oscillating back toward `dist_to_front` (Maginot) and draining org to 0!
            if cur_open == 0 && live_cnt[cur as usize] <= 3 {
                continue;
            }
            let mut best: Option<(f32, u16)> = None;
            let use_open = cur_open < u16::MAX && cur_open > 0;
            for e in scenario.neighbors(cur) {
                let nb = e.to;
                if !state.script.are_allied(known_ctrl(nb), country) {
                    continue;
                }
                let nd = dist_to_front[nb as usize];
                let no = dist_to_open[nb as usize];
                let improves_open = use_open && no < cur_open;
                let improves_front = !use_open && cur_df < u16::MAX && nd < cur_df;
                if improves_open || improves_front {
                    let nb_cnt = live_cnt[nb as usize];
                    let crowd_pen = if nb_cnt >= 3 { (nb_cnt - 2) as f32 * 18.0 } else { 0.0 };
                    let score = if improves_open { 40.0 + (cur_open - no) as f32 * 6.0 } else { 0.0 }
                        + if improves_front { (cur_df - nd) as f32 * 5.0 } else { 0.0 }
                        - nb_cnt as f32 * 2.5
                        - crowd_pen
                        - (dist_to_obj[nb as usize].min(255) as f32) * 0.05;
                    if best.map_or(true, |(bs, _)| score > bs) {
                        best = Some((score, nb));
                    }
                }
            }
            if let Some((_, dst)) = best {
                // Only use Strategic Redeployment far behind BOTH active and staging fronts (`> 24` hops)
                // and when org > 0.35 so divisions rail fast without infinite 10%-org thrashing!
                if cur_df > 24 && cur_open > 24 && org_ratio > 0.35 {
                    cmds.push(PlayerCommand::StratRedeployUnit {
                        unit_id: uid as u16,
                        target_prov: dst,
                    });
                } else {
                    cmds.push(PlayerCommand::MoveUnit {
                        unit_id: uid as u16,
                        target_prov: dst,
                    });
                }
                live_cnt[cur as usize] = live_cnt[cur as usize].saturating_sub(1);
                live_cnt[dst as usize] = live_cnt[dst as usize].saturating_add(1);
            }
            continue;
        }

        // Frontline!
        // Authentic HOI4 defensive line hold: non-aggressors (FRA/FIN/POL/BEL/HOL/GRE) hold border tiles
        // unless heavily stacked (`live_cnt > 2`), and aggressors hold heavy forts (`fort >= 6`).
        let cur_fort = state
            .buildings
            .provs
            .get(cur as usize)
            .map_or(scenario.provinces[cur as usize].fort_level, |pb| pb.fort) as f32;
        let cur_cnt = live_cnt[cur as usize];
        let hold_line = if is_major_aggressor {
            cur_fort >= 6.0 && cur_cnt <= 2
        } else {
            (cur_fort >= 2.0 && cur_cnt <= 3) || cur_cnt <= 2
        };
        if hold_line && !state.prov_encircled[cur as usize] {
            continue;
        }
        let mut best_attack: Option<(f32, u16)> = None;
        let own_power = (t.soft_attack + t.breakthrough * 0.5) * (u.hp / t.max_hp) * org_ratio;

        for e in scenario.neighbors(cur) {
            let nb = e.to;
            if !state.script.are_at_war(country, known_ctrl(nb)) {
                continue;
            }
            let est_enemy = est_enemy_at(nb);
            let nb_p = &scenario.provinces[nb as usize];
            let fort_lvl = state.buildings.provs.get(nb as usize).map_or(nb_p.fort_level, |pb| pb.fort) as f32;

            // Authentic HOI4 fort avoidance: NEVER launch a frontal assault into Level-6..10 fort lines (e.g. Maginot Line)
            // when any defender is present (`est_enemy >= 0.25`) — wait for flanking breakthrough via Benelux!
            if fort_lvl >= 6.0 && est_enemy >= 0.25 {
                continue;
            }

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
            let mut fort_mult = if fort_lvl >= 4.0 { 1.0 + fort_lvl * 0.45 } else { 1.0 + fort_lvl * 0.20 };
            if matches!(nb_p.terrain, TerrainType::Mountain | TerrainType::Forest | TerrainType::Marsh) && fort_lvl >= 2.0 {
                fort_mult *= 2.5;
            }
            let local_friendly_boost = (cur_cnt as f32).min(4.0);
            if org_ratio > 0.45 && own_power * local_friendly_boost > est_enemy * min_ratio * fort_mult {
                let terrain_pen = scenario.terrains[nb_p.terrain as usize].attack_modifier;
                let river_pen = match e.river {
                    RiverCrossing::None => 0.0,
                    RiverCrossing::Small => -0.25,
                    RiverCrossing::Large => -0.55,
                };
                let score = (own_power * local_friendly_boost - est_enemy) * 0.08
                    + terrain_pen * 15.0
                    + river_pen * 15.0
                    - if fort_lvl >= 4.0 { fort_lvl * 14.0 } else { fort_lvl * 2.5 }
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
            live_cnt[cur as usize] = live_cnt[cur as usize].saturating_sub(1);
            live_cnt[dst as usize] = live_cnt[dst as usize].saturating_add(1);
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
        } else if cur_cnt > 2 && org_ratio > 0.35 {
            let mut spread: Option<(f32, u16)> = None;
            let cur_open = dist_to_open[cur as usize];
            for e in scenario.neighbors(cur) {
                let nb = e.to;
                if !state.script.are_allied(known_ctrl(nb), country) || live_cnt[nb as usize] >= 2 {
                    continue;
                }
                if dist_to_front[nb as usize] == 1 && live_cnt[nb as usize] == 0 {
                    let nb_p = &scenario.provinces[nb as usize];
                    let score = 100.0 + nb_p.vp as f32 + if nb_p.is_supply_hub { 10.0 } else { 0.0 };
                    if spread.map_or(true, |(bs, _)| score > bs) {
                        spread = Some((score, nb));
                    }
                } else if cur_open < u16::MAX && dist_to_open[nb as usize] < cur_open {
                    // Multi-hop redeployment from stacked frontline tiles (e.g. Maginot) toward unguarded frontlines (e.g. HOL/BEL)!
                    let score = 50.0 - dist_to_open[nb as usize] as f32 - live_cnt[nb as usize] as f32 * 4.0;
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
                live_cnt[cur as usize] = live_cnt[cur as usize].saturating_sub(1);
                live_cnt[dst as usize] = live_cnt[dst as usize].saturating_add(1);
            }
        }
    }

    cmds
}

/// Peacetime border-garrisoning AI (HOI4 exact frontline preparation):
/// Before war breaks out, majors & countries with wargoals march idle interior divisions onto non-allied
/// land borders (max 3 divs/tile to avoid OOS stacking), preventing undefended Westwall/Eastern borders on Day 1!
pub fn compute_peacetime_garrison_commands(state: &SimState, country: CountryId) -> Vec<PlayerCommand> {
    if state.script.is_at_war(country) {
        return Vec::new();
    }
    let scenario = &state.scenario;
    let n = scenario.provinces.len();
    let mut dist = vec![u16::MAX; n];
    let mut queue = Vec::with_capacity(512);
    let mut friendly_cnt = vec![0u16; n];
    for u in &state.units {
        if u.alive && u.country == country {
            friendly_cnt[u.prov as usize] = friendly_cnt[u.prov as usize].saturating_add(1);
        }
    }
    let has_wg = collect_staging_targets(state, country);
    let mut is_border_tile = vec![false; n];
    // Seed 0: friendly border provinces touching rival / non-allied countries (prioritizing wargoal/focus & major borders!)
    for pid in 0..n {
        if state.controllers[pid] != country {
            continue;
        }
        let mut is_border = false;
        let mut is_priority = false;
        let mut is_staging = false;
        for e in scenario.neighbors(pid as u16) {
            let nc = state.controllers[e.to as usize];
            if nc != COUNTRY_NEUTRAL && !state.script.are_allied(country, nc) {
                is_border = true;
                if has_wg.contains(&nc) {
                    is_staging = true;
                    is_priority = true;
                } else if state.script.countries.get(nc as usize).map_or(false, |c| c.is_major) {
                    is_priority = true;
                }
            }
        }
        let p_fort = state
            .buildings
            .provs
            .get(pid)
            .map_or(scenario.provinces[pid].fort_level, |pb| pb.fort);
        if is_border && p_fort >= 2 {
            is_priority = true;
        }
        if is_border {
            is_border_tile[pid] = true;
            let cap_divs = if is_staging { 4 } else if is_priority { 3 } else { 2 };
            if friendly_cnt[pid] < cap_divs {
                dist[pid] = if is_priority { 0 } else { 1 };
                queue.push(pid as u16);
            }
        }
    }
    if queue.is_empty() {
        return Vec::new();
    }
    let mut qh = 0usize;
    while qh < queue.len() {
        let u = queue[qh];
        qh += 1;
        let d = dist[u as usize];
        for e in scenario.neighbors(u) {
            let v = e.to as usize;
            if state.controllers[v] == country && dist[v] > d + 1 {
                dist[v] = d + 1;
                queue.push(e.to);
            }
        }
    }
    let mut cmds = Vec::new();
    for (uid, u) in state.units.iter().enumerate() {
        if !u.alive || u.country != country || u.retreating || u.target_prov.is_some() {
            continue;
        }
        let cur = u.prov as usize;
        let cd = dist[cur];
        if is_border_tile[cur] || cd == u16::MAX {
            continue;
        }
        let mut best: Option<(u16, u16)> = None;
        for e in scenario.neighbors(u.prov) {
            let nb = e.to as usize;
            if state.controllers[nb] == country && dist[nb] < cd && friendly_cnt[nb] < 4 {
                let key = dist[nb] * 4 + friendly_cnt[nb];
                if best.map_or(true, |(bk, _)| key < bk) {
                    best = Some((key, e.to));
                }
            }
        }
        if let Some((_, dst)) = best {
            cmds.push(PlayerCommand::MoveUnit {
                unit_id: uid as u16,
                target_prov: dst,
            });
            friendly_cnt[dst as usize] += 1;
            friendly_cnt[cur] = friendly_cnt[cur].saturating_sub(1);
        }
    }
    cmds
}
