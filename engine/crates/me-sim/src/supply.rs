use crate::buildings::MapBuildingsState;
use me_core::*;
use std::collections::VecDeque;

/// Recomputes Magna Europa's railway-and-hub supply capacity and encirclement flags for both sides.
/// Designed for zero allocations by reusing scratch buffers inside `SupplyScratch`.
#[derive(Debug, Clone)]
pub struct SupplyScratch {
    pub rail_level_reached: Vec<u8>,
    pub reachable_from_capital: Vec<bool>,
    pub dist_hops: Vec<u8>,
    pub queue: VecDeque<u16>,
    pub touched: Vec<u16>,
    pub prov_demand: Vec<f32>,
}

impl SupplyScratch {
    pub fn new(n_prov: usize) -> Self {
        Self {
            rail_level_reached: vec![0; n_prov],
            reachable_from_capital: vec![false; n_prov],
            dist_hops: vec![255; n_prov],
            queue: VecDeque::with_capacity(n_prov),
            touched: Vec::with_capacity(128),
            prov_demand: vec![0.0; n_prov],
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn recompute_supply(
    scenario: &TheaterScenario,
    controllers: &[CountryId],
    buildings: &MapBuildingsState,
    hub_motorization: &[u8],
    hub_cooldown_days: &[u8],
    comintern_capital_prov: Option<u16>,
    convoy_efficiency: &[f32; 3],
    naval_enabled: bool,
    dirty_factions_mask: u8,
    prov_supply_cap: &mut [f32],
    prov_encircled: &mut [bool],
    scratch: &mut SupplyScratch,
) {
    let n = scenario.provinces.len();
    let def = &scenario.defines;
    if dirty_factions_mask == 0b111 {
        prov_supply_cap.fill(0.0);
        prov_encircled.fill(true);
    }

    let active_factions: &[CountryId] = if comintern_capital_prov.is_some() {
        &[COUNTRY_GER, COUNTRY_POL, COUNTRY_COMINTERN]
    } else {
        &[COUNTRY_GER, COUNTRY_POL]
    };

    for &country in active_factions {
        let cf = (country as usize).min(2);
        if (dirty_factions_mask & (1u8 << cf)) == 0 {
            continue;
        }
        let sea_supply_ok = naval_enabled && convoy_efficiency[cf] >= 0.25;
        // 1. Connectivity from friendly capital/port supply sources through friendly territory (encirclement check)
        scratch.reachable_from_capital.fill(false);
        scratch.queue.clear();

        for p in &scenario.provinces {
            let is_port_source = sea_supply_ok && p.is_coastal && (p.is_supply_hub || p.vp >= 5);
            let is_source = match country {
                COUNTRY_GER => p.is_capital_ger || is_port_source,
                COUNTRY_POL => p.is_capital_pol || is_port_source,
                COUNTRY_COMINTERN => {
                    Some(p.local_id) == comintern_capital_prov
                        || (p.initial_owner == COUNTRY_COMINTERN && p.is_supply_hub && p.vp >= 30)
                        || is_port_source
                }
                _ => false,
            };
            if is_source && controllers[p.local_id as usize] == country {
                scratch.reachable_from_capital[p.local_id as usize] = true;
                scratch.queue.push_back(p.local_id);
            }
        }
        while let Some(u) = scratch.queue.pop_front() {
            for e in scenario.neighbors(u) {
                let v = e.to as usize;
                if !scratch.reachable_from_capital[v] && controllers[v] == country {
                    scratch.reachable_from_capital[v] = true;
                    scratch.queue.push_back(e.to);
                }
            }
        }
        for i in 0..n {
            if controllers[i] == country {
                prov_encircled[i] = !scratch.reachable_from_capital[i];
                // Minimal organic local supply using live map state infra (Magna Europa intentionally keeps this small)
                let p = &scenario.provinces[i];
                let live_infra = buildings
                    .states
                    .get(p.state_local_id as usize)
                    .map_or(p.infra as f32, |sb| sb.effective_infra());
                let local = live_infra * def.infra_to_supply * 0.25
                    + p.vp as f32 * def.vp_to_supply_bonus;
                prov_supply_cap[i] = local.max(0.15);
            }
        }

        // 2. Railway bottleneck BFS from capital/port sources -> hub railway capacity
        scratch.rail_level_reached.fill(0);
        scratch.queue.clear();
        for p in &scenario.provinces {
            let is_port_source = sea_supply_ok && p.is_coastal && (p.is_supply_hub || p.vp >= 5);
            let is_cap_source = match country {
                COUNTRY_GER => p.is_capital_ger,
                COUNTRY_POL => p.is_capital_pol,
                COUNTRY_COMINTERN => {
                    Some(p.local_id) == comintern_capital_prov
                        || (p.initial_owner == COUNTRY_COMINTERN && p.is_supply_hub && p.vp >= 30)
                }
                _ => false,
            };
            if (is_cap_source || is_port_source) && controllers[p.local_id as usize] == country {
                let start_lvl = if is_cap_source {
                    5
                } else {
                    (3.0 * convoy_efficiency[cf]).round().clamp(1.0, 4.0) as u8
                };
                if start_lvl > scratch.rail_level_reached[p.local_id as usize] {
                    scratch.rail_level_reached[p.local_id as usize] = start_lvl;
                    scratch.queue.push_back(p.local_id);
                }
            }
        }
        while let Some(u) = scratch.queue.pop_front() {
            let cur_lvl = scratch.rail_level_reached[u as usize];
            let up = &scenario.provinces[u as usize];
            let estart = up.edge_start as usize;
            let elen = up.edge_len as usize;
            for k in 0..elen {
                let ei = estart + k;
                let e = &scenario.edges[ei];
                let live_rail = buildings.effective_edge_rail(ei);
                // Exact HOI4 NSupply: RIVER_RAILWAY_LEVEL = 1 (rivers act as virtual level-1 supply railways!)
                let eff_rail = if live_rail > 0 {
                    live_rail
                } else if e.river != RiverCrossing::None {
                    1
                } else {
                    0
                };
                if eff_rail == 0 {
                    continue;
                }
                let v = e.to as usize;
                if controllers[v] != country {
                    continue;
                }
                let next_lvl = cur_lvl.min(eff_rail);
                if next_lvl > scratch.rail_level_reached[v] {
                    scratch.rail_level_reached[v] = next_lvl;
                    scratch.queue.push_back(e.to);
                }
            }
        }

        // 3. Diffuse supply from each active connected hub across surrounding friendly provinces
        for (hi, hub) in scenario.supply_hubs.iter().enumerate() {
            let hp = hub.prov as usize;
            if controllers[hp] != country {
                continue;
            }
            if hub_cooldown_days[hi] > 0 {
                // Captured hub still converting railways
                continue;
            }
            let rail_lvl = scratch.rail_level_reached[hp];
            if rail_lvl == 0 && !hub.is_capital {
                continue;
            }

            let motor = hub_motorization[hi].min(2);
            let max_hops: u8 = 3 + motor * 2; // 3 (horse), 5 (truck), 7 (full truck)
            // Exact HOI4 railway hub capacity: RAILWAY_BASE_FLOW=10 + 5*rail_lvl scaled to ME node flow
            let base_flow = if hub.is_capital {
                def.capital_supply_base + def.capital_initial_supply_flow + 15.0
            } else {
                def.node_initial_supply_flow + (10.0 + (rail_lvl as f32) * 5.0) * 0.34
            };
            let start_pen = if hub.is_capital {
                def.capital_starting_penalty_per_prov
            } else {
                def.node_starting_penalty_per_prov
            };
            let add_pen = if hub.is_capital {
                def.capital_added_penalty_per_prov
            } else {
                def.node_added_penalty_per_prov
            };
            let motor_attenuation = match motor {
                0 => 1.0,
                1 => 0.65,
                _ => 0.45,
            };

            // Local bounded BFS (typically touches 15-80 tiles per hub, zero allocation!)
            scratch.queue.clear();
            scratch.touched.clear();
            scratch.dist_hops[hp] = 0;
            scratch.queue.push_back(hub.prov);
            scratch.touched.push(hub.prov);

            while let Some(u) = scratch.queue.pop_front() {
                let d = scratch.dist_hops[u as usize];
                let terrain_pen = scenario.terrains[scenario.provinces[u as usize].terrain as usize]
                    .supply_flow_penalty
                    .max(0.0);
                let penalty = if d == 0 {
                    0.0
                } else {
                    (start_pen + (d as f32 - 1.0) * add_pen + terrain_pen * d as f32)
                        * motor_attenuation
                };
                let delivered = (base_flow - penalty).max(0.0);
                if delivered > prov_supply_cap[u as usize] {
                    prov_supply_cap[u as usize] = delivered;
                }
                if d < max_hops && delivered > 0.2 {
                    for e in scenario.neighbors(u) {
                        let v = e.to as usize;
                        if controllers[v] == country && scratch.dist_hops[v] == 255 {
                            scratch.dist_hops[v] = d + 1;
                            scratch.touched.push(e.to);
                            scratch.queue.push_back(e.to);
                        }
                    }
                }
            }
            for &t in &scratch.touched {
                scratch.dist_hops[t as usize] = 255;
            }
        }

        // 3b. Also diffuse supply from any newly constructed physical Supply Hubs (`buildings.built_hub_provs`)!
        for &pid_u16 in &buildings.built_hub_provs {
            let pid = pid_u16 as usize;
            if controllers[pid] != country {
                continue;
            }
            let rail_lvl = scratch.rail_level_reached[pid];
            if rail_lvl == 0 {
                continue;
            }
            let base_flow = def.node_initial_supply_flow + (10.0 + (rail_lvl as f32) * 5.0) * 0.34;
            scratch.queue.clear();
            scratch.touched.clear();
            scratch.dist_hops[pid] = 0;
            scratch.queue.push_back(pid_u16);
            scratch.touched.push(pid_u16);
            while let Some(u) = scratch.queue.pop_front() {
                let d = scratch.dist_hops[u as usize];
                let terrain_pen = scenario.terrains[scenario.provinces[u as usize].terrain as usize]
                    .supply_flow_penalty
                    .max(0.0);
                let penalty = if d == 0 {
                    0.0
                } else {
                    (def.node_starting_penalty_per_prov + (d as f32 - 1.0) * def.node_added_penalty_per_prov + terrain_pen * d as f32) * 0.65
                };
                let delivered = (base_flow - penalty).max(0.0);
                if delivered > prov_supply_cap[u as usize] {
                    prov_supply_cap[u as usize] = delivered;
                }
                if d < 5 && delivered > 0.2 {
                    for e in scenario.neighbors(u) {
                        let v = e.to as usize;
                        if controllers[v] == country && scratch.dist_hops[v] == 255 {
                            scratch.dist_hops[v] = d + 1;
                            scratch.touched.push(e.to);
                            scratch.queue.push_back(e.to);
                        }
                    }
                }
            }
            for &t in &scratch.touched {
                scratch.dist_hops[t as usize] = 255;
            }
        }
    }
}
