use crate::SimState;
use me_core::protocol::PlayerCommand;
use me_core::*;
use std::collections::VecDeque;

/// Strict-Fog-of-War tactical heuristic baseline bot.
/// Used for:
/// 1) Immediate playable opponent / demo before RL finishes training,
/// 2) Early curriculum sparring partner for PPO,
/// 3) Automated throughput & sanity benchmarks.
///
/// Respects Fog of War strictly: reads ONLY `state.fog[country]` and own units.
pub fn compute_heuristic_commands(state: &SimState, country: CountryId) -> Vec<PlayerCommand> {
    let scenario = &state.scenario;
    let fog = &state.fog[(country as usize).min(2)];
    let n = scenario.provinces.len();
    let is_hostile = |other: CountryId| -> bool {
        state.diplomacy.is_at_war(country, other, state.war_active)
    };
    let is_rival_border = |other: CountryId| -> bool {
        if state.war_active {
            is_hostile(other)
        } else {
            other != country && other != COUNTRY_NEUTRAL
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
    let target_cap = if country == COUNTRY_GER {
        if state.diplomacy.has_comintern && state.diplomacy.at_war[0][2] && state.diplomacy.capitulated[0] {
            state.comintern_capital_prov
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

    // Count friendly units already on each province or heading there
    let mut friendly_cnt = vec![0u16; n];
    for u in &state.units {
        if u.alive && u.country == country {
            friendly_cnt[u.prov as usize] += 1;
        }
    }

    let mut cmds = Vec::new();
    let is_germany = country == COUNTRY_GER;
    let hist_mode = state.doctrine_mode[(country as usize).min(2)] == 1;

    for (uid, u) in state.units.iter().enumerate() {
        if !u.alive || u.country != country || u.retreating {
            continue;
        }
        let t = &scenario.templates[u.template_id as usize];
        let org_ratio = u.org / t.max_org;

        // Keep moving if already mid-advance and healthy
        if let Some(tp) = u.target_prov {
            if org_ratio > 0.25 && fog.known_controller[tp as usize] != country {
                continue;
            }
            if org_ratio < 0.15 {
                cmds.push(PlayerCommand::HaltUnit { unit_id: uid as u16 });
                continue;
            }
        }

        let cur = u.prov;
        let cur_df = dist_to_front[cur as usize];

        // If well behind front, march toward front / thinly held front tiles
        if cur_df > 1 {
            let mut best: Option<(f32, u16)> = None;
            for e in scenario.neighbors(cur) {
                let nb = e.to;
                if fog.known_controller[nb as usize] != country {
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
                if fog.known_controller[nb as usize] == country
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
