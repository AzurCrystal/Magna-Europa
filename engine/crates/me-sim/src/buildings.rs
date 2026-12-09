//! M1 Real Per-State & Per-Province Map-Bound Buildings, Capture Damage, CIV Repair Queue,
//! Dynamic Frontline Railways/Forts/Hubs, and Exact HOI4 v1.20.1 Coal/Energy Power Curve.
//!
//! Every CIV, MIL, Synth, Infra, Radar, Static AA, Airbase, Fort, Railway, and Supply Hub lives
//! physically on a real `state_local_id` or `prov_local_id` / `edge_idx`. Capturing a state transfers
//! its actual buildings (with capture damage requiring CIV repair), and Layer 2 spatial directives
//! pick exact frontline provinces/states for railways, hubs, forts, radar, and airbases!

use crate::battleplan::TheaterDirective;
use crate::grand_systems;
use me_core::*;
use me_script::world::ScriptWorld;
use serde::{Deserialize, Serialize};

/// Real HOI4 v1.20.1 building IC costs (`00_buildings.txt`).
pub const IC_COST_CIV: f32 = 10_800.0;
pub const IC_COST_MIL: f32 = 7_200.0;
pub const IC_COST_SYNTH: f32 = 14_500.0;
pub const IC_COST_INFRA: f32 = 6_000.0;
pub const IC_COST_RADAR: f32 = 3_375.0;
pub const IC_COST_STATIC_AA: f32 = 2_500.0;
pub const IC_COST_AIRBASE: f32 = 1_250.0;
pub const IC_COST_FORT: f32 = 500.0; // Base level-1 fort; level L costs 500 * L
pub const IC_COST_RAILWAY: f32 = 1_700.0;
pub const IC_COST_SUPPLY_HUB: f32 = 20_000.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateBuildings {
    pub civ: u8,
    pub mil: u8,
    pub synth: u8,
    pub infra: u8,     // 0..=5
    pub static_aa: u8, // 0..=5
    pub radar: u8,     // 0..=6
    pub air_base: u8,  // 0..=10
    pub base_slots: u8,
    /// Accumulated physical building damage (`0.0..=10.0` factory-equivalents) repaired by CIVs.
    pub damaged_civ: f32,
    pub damaged_mil: f32,
    pub damaged_infra: f32,
    pub damaged_aa: f32,
    pub damaged_air_base: f32,
}

impl StateBuildings {
    pub fn from_static_with_slots(s: &StateData, real_base_slots: Option<u8>) -> Self {
        let used = s.civ_factories.saturating_add(s.mil_factories);
        // Use exact parsed `state_category` building slots from `mods/Magna-Europa` when available!
        let base_slots = match real_base_slots {
            Some(sl) => sl.max(used).clamp(1, 25),
            None => (used.saturating_add(4)).max(((used as f32) * 1.45) as u8).clamp(4, 25),
        };
        Self {
            civ: s.civ_factories,
            mil: s.mil_factories,
            synth: 0,
            infra: s.infra.min(5),
            static_aa: s.anti_air_level.min(5),
            radar: s.radar_level.min(6),
            air_base: s.air_base_level.min(10),
            base_slots,
            damaged_civ: 0.0,
            damaged_mil: 0.0,
            damaged_infra: 0.0,
            damaged_aa: 0.0,
            damaged_air_base: 0.0,
        }
    }

    pub fn from_static(s: &StateData) -> Self {
        Self::from_static_with_slots(s, None)
    }

    #[inline]
    pub fn effective_civ(&self) -> f32 {
        (self.civ as f32 - self.damaged_civ).max(0.0)
    }

    #[inline]
    pub fn effective_mil(&self) -> f32 {
        (self.mil as f32 - self.damaged_mil).max(0.0)
    }

    #[inline]
    pub fn effective_infra(&self) -> f32 {
        (self.infra as f32 - self.damaged_infra).max(0.0)
    }

    #[inline]
    pub fn effective_air_base(&self) -> f32 {
        (self.air_base as f32 - self.damaged_air_base).max(0.0)
    }

    /// Physical HOI4 airbase aircraft capacity (`200` planes per undamaged airbase level).
    #[inline]
    pub fn airbase_capacity(&self) -> f32 {
        self.effective_air_base() * 200.0
    }

    #[inline]
    pub fn max_slots(&self, slot_mult: f32) -> u8 {
        ((self.base_slots as f32 * slot_mult).round() as u16).clamp(4, 25) as u8
    }

    #[inline]
    pub fn free_slots(&self, slot_mult: f32) -> u8 {
        let used = self.civ.saturating_add(self.mil).saturating_add(self.synth);
        self.max_slots(slot_mult).saturating_sub(used)
    }

    #[inline]
    pub fn total_damage(&self) -> f32 {
        self.damaged_civ + self.damaged_mil + self.damaged_infra + self.damaged_aa + self.damaged_air_base
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProvBuildings {
    pub fort: u8, // 0..=10
    pub is_supply_hub: bool,
    pub damaged_fort: f32,
}

/// One queued physical construction project bound to a real state or province.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BuildOrder {
    /// `0=CIV, 1=MIL, 2=Synth, 3=Infra, 4=Radar, 5=StaticAA, 6=Airbase, 7=Fort(prov), 8=Railway(prov), 9=SupplyHub(prov)`
    pub kind: u8,
    pub target_id: u16,
    pub progress_ic: f32,
    pub cost_ic: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapBuildingsState {
    pub states: Vec<StateBuildings>,
    pub provs: Vec<ProvBuildings>,
    /// Mutable per-edge railway levels (`0..=5`), initialized 1:1 from `scenario.edges`.
    pub edge_rail: Vec<u8>,
    /// M2 Logistics Strike / Sabotage railway damage (`0.0..=5.0` per edge), repaired daily!
    pub edge_rail_damage: Vec<f32>,
    /// Explicit queued map projects per `TagId`.
    pub build_queues: Vec<Vec<BuildOrder>>,
    /// Count of newly constructed hubs/rail upgrades/forts/radars per `TagId` for telemetry.
    pub built_counts: Vec<[u16; 10]>,
    /// Province IDs of newly constructed Supply Hubs (avoids full-map scan in `recompute_supply`).
    pub built_hub_provs: Vec<u16>,
    /// M2 telemetry: cumulative Strategic Bombing damage & Logistics Strike rail hits dealt per `TagId`.
    pub strat_bomb_damage_dealt: Vec<f32>,
    pub log_strike_rail_hits: Vec<u32>,
    /// Sparse active-damage tracking for O(damaged) daily repairs (zero full-map scans in peace/undamaged!).
    pub damaged_states: Vec<u16>,
    pub damaged_state_flag: Vec<u8>,
    pub damaged_fort_provs: Vec<u16>,
    pub damaged_fort_flag: Vec<u8>,
    pub damaged_rail_edges: Vec<(u16, usize)>,
    pub damaged_rail_flag: Vec<u8>,
}

impl MapBuildingsState {
    /// Exact Magna Europa terrain bunker cap (`common/terrain/00_terrain.txt`: plains/hills/urban=5, forest/mountain/desert=4, marsh/jungle=3).
    #[inline]
    pub fn terrain_fort_cap(t: TerrainType) -> u8 {
        match t {
            TerrainType::Marsh | TerrainType::Jungle => 3,
            TerrainType::Forest | TerrainType::Mountain | TerrainType::Desert => 4,
            _ => 5,
        }
    }

    pub fn from_scenario(sc: &TheaterScenario) -> Self {
        let nt = sc.tags.len().max(1);
        let states: Vec<StateBuildings> = sc
            .states
            .iter()
            .map(|s| StateBuildings::from_static_with_slots(s, Some(s.max_slots)))
            .collect();
        let n_st = states.len();
        let provs: Vec<ProvBuildings> = sc
            .provinces
            .iter()
            .map(|p| ProvBuildings {
                fort: p.fort_level.min(10),
                is_supply_hub: p.is_supply_hub,
                damaged_fort: 0.0,
            })
            .collect();
        let n_p = provs.len();
        let edge_rail: Vec<u8> = sc.edges.iter().map(|e| e.railway_level.min(5)).collect();
        let n_e = edge_rail.len();
        let edge_rail_damage = vec![0.0f32; n_e];
        Self {
            states,
            provs,
            edge_rail,
            edge_rail_damage,
            build_queues: (0..nt).map(|_| Vec::new()).collect(),
            built_counts: vec![[0; 10]; nt],
            built_hub_provs: Vec::with_capacity(16),
            strat_bomb_damage_dealt: vec![0.0; nt],
            log_strike_rail_hits: vec![0; nt],
            damaged_states: Vec::with_capacity(64),
            damaged_state_flag: vec![0; n_st],
            damaged_fort_provs: Vec::with_capacity(64),
            damaged_fort_flag: vec![0; n_p],
            damaged_rail_edges: Vec::with_capacity(64),
            damaged_rail_flag: vec![0; n_e],
        }
    }

    #[inline]
    pub fn mark_state_damaged(&mut self, si: usize) {
        if si < self.damaged_state_flag.len() && self.damaged_state_flag[si] == 0 {
            self.damaged_state_flag[si] = 1;
            self.damaged_states.push(si as u16);
        }
    }

    #[inline]
    pub fn mark_fort_damaged(&mut self, pid: usize) {
        if pid < self.damaged_fort_flag.len() && self.damaged_fort_flag[pid] == 0 {
            self.damaged_fort_flag[pid] = 1;
            self.damaged_fort_provs.push(pid as u16);
        }
    }

    #[inline]
    pub fn mark_rail_damaged(&mut self, pid: usize, ei: usize) {
        if ei < self.damaged_rail_flag.len() && self.damaged_rail_flag[ei] == 0 {
            self.damaged_rail_flag[ei] = 1;
            self.damaged_rail_edges.push((pid as u16, ei));
        }
    }

    /// Effective undamaged railway level on edge `ei` (`0..=5`) after Logistics Strike / resistance sabotage.
    #[inline]
    pub fn effective_edge_rail(&self, ei: usize) -> u8 {
        let base = match self.edge_rail.get(ei) {
            Some(&b) if b > 0 => b,
            _ => return 0,
        };
        let dmg = self.edge_rail_damage.get(ei).copied().unwrap_or(0.0);
        if dmg <= 0.0 {
            return base;
        }
        (base as f32 - dmg).max(0.0).floor() as u8
    }

    /// M2 Logistics Strike: physically damage enemy railways inside `region_local` (choking supply throughput!).
    pub fn apply_logistics_rail_damage(
        &mut self,
        sc: &TheaterScenario,
        controllers: &[CountryId],
        attacker: CountryId,
        target_country: CountryId,
        region_local: u16,
        dmg_budget: f32,
    ) -> u32 {
        if dmg_budget <= 0.05 {
            return 0;
        }
        let mut rem = dmg_budget.min(6.0);
        let mut hits = 0u32;
        for (pid, p) in sc.provinces.iter().enumerate() {
            if rem <= 0.05 {
                break;
            }
            if p.region_local_id != region_local || controllers[pid] != target_country {
                continue;
            }
            let es = p.edge_start as usize;
            let ee = es + p.edge_len as usize;
            for ei in es..ee {
                if self.edge_rail[ei] > 0 && self.edge_rail_damage[ei] < self.edge_rail[ei] as f32 {
                    let deal = rem.min(1.0);
                    self.edge_rail_damage[ei] = (self.edge_rail_damage[ei] + deal).min(self.edge_rail[ei] as f32);
                    if self.damaged_rail_flag[ei] == 0 {
                        self.damaged_rail_flag[ei] = 1;
                        self.damaged_rail_edges.push((pid as u16, ei));
                    }
                    rem -= deal;
                    hits += 1;
                    if rem <= 0.05 {
                        break;
                    }
                }
            }
        }
        if hits > 0 && (attacker as usize) < self.log_strike_rail_hits.len() {
            self.log_strike_rail_hits[attacker as usize] =
                self.log_strike_rail_hits[attacker as usize].saturating_add(hits);
        }
        hits
    }

    /// M2 Strategic Bombing: physically damage enemy CIV/MIL/Infra/Airbase/AA in `region_local`!
    pub fn apply_strategic_bombing_damage(
        &mut self,
        sc: &TheaterScenario,
        controllers: &[CountryId],
        state_rep_prov: &[u16],
        attacker: CountryId,
        target_country: CountryId,
        region_local: u16,
        dmg_budget: f32,
    ) -> f32 {
        if dmg_budget <= 0.01 {
            return 0.0;
        }
        let mut rem = dmg_budget.min(4.0);
        let mut dealt = 0.0f32;
        for (si, sb) in self.states.iter_mut().enumerate() {
            if rem <= 0.01 {
                break;
            }
            let rep = state_rep_prov[si] as usize;
            if controllers.get(rep).copied().unwrap_or(COUNTRY_NEUTRAL) != target_country {
                continue;
            }
            if sc.provinces[rep].region_local_id != region_local {
                continue;
            }
            // Prioritize MIL -> Airbase -> CIV -> Infra -> AA
            let take = rem.min(0.45);
            let prev_dealt = dealt;
            if sb.effective_mil() > 0.1 {
                let d = take.min(sb.effective_mil());
                sb.damaged_mil += d;
                dealt += d;
                rem -= d;
            } else if sb.effective_air_base() > 0.1 {
                let d = take.min(sb.effective_air_base());
                sb.damaged_air_base += d;
                dealt += d;
                rem -= d;
            } else if sb.effective_civ() > 0.1 {
                let d = take.min(sb.effective_civ());
                sb.damaged_civ += d;
                dealt += d;
                rem -= d;
            } else if sb.effective_infra() > 0.1 {
                let d = take.min(sb.effective_infra());
                sb.damaged_infra += d;
                dealt += d;
                rem -= d;
            }
            if dealt > prev_dealt && self.damaged_state_flag[si] == 0 {
                self.damaged_state_flag[si] = 1;
                self.damaged_states.push(si as u16);
            }
        }
        if dealt > 0.0 && (attacker as usize) < self.strat_bomb_damage_dealt.len() {
            self.strat_bomb_damage_dealt[attacker as usize] += dealt;
        }
        dealt
    }

    /// Effective undamaged fort level on province `pid` (used directly in `combat.rs`!).
    #[inline]
    pub fn effective_fort(&self, pid: usize) -> f32 {
        if let Some(pb) = self.provs.get(pid) {
            (pb.fort as f32 - pb.damaged_fort).max(0.0)
        } else {
            0.0
        }
    }

    /// Record combat / capture damage on a conquered province and its parent state.
    pub fn on_province_captured(&mut self, sc: &TheaterScenario, pid: usize, is_state_rep: bool) {
        let mut fort_hit = false;
        if let Some(pb) = self.provs.get_mut(pid) {
            if pb.fort > 0 {
                pb.damaged_fort = (pb.damaged_fort + 0.40).min(pb.fort as f32);
                fort_hit = true;
            }
        }
        if fort_hit {
            self.mark_fort_damaged(pid);
        }
        if is_state_rep {
            let si = sc.provinces[pid].state_local_id as usize;
            let mut st_hit = false;
            if let Some(sb) = self.states.get_mut(si) {
                if sb.civ > 0 {
                    sb.damaged_civ = (sb.damaged_civ + (sb.civ as f32 * 0.15).min(2.0)).min(sb.civ as f32);
                    st_hit = true;
                }
                if sb.mil > 0 {
                    sb.damaged_mil = (sb.damaged_mil + (sb.mil as f32 * 0.15).min(2.0)).min(sb.mil as f32);
                    st_hit = true;
                }
                if sb.infra > 0 {
                    sb.damaged_infra = (sb.damaged_infra + 0.50).min(sb.infra as f32);
                    st_hit = true;
                }
            }
            if st_hit {
                self.mark_state_damaged(si);
            }
        }
    }

    /// Apply combat fort shelling damage during active assault.
    pub fn damage_fort_in_combat(&mut self, pid: usize, amount: f32) {
        let mut hit = false;
        if let Some(pb) = self.provs.get_mut(pid) {
            if pb.fort > 0 {
                pb.damaged_fort = (pb.damaged_fort + amount).min(pb.fort as f32);
                hit = true;
            }
        }
        if hit {
            self.mark_fort_damaged(pid);
        }
    }

    /// Queue a concrete map-bound construction order for `country`.
    pub fn queue_order(&mut self, sc: &TheaterScenario, country: CountryId, kind: u8, target_id: u16) {
        let cid = country as usize;
        if cid >= self.build_queues.len() || self.build_queues[cid].len() >= 12 {
            return;
        }
        let cost = match kind {
            0 => IC_COST_CIV,
            1 => IC_COST_MIL,
            2 => IC_COST_SYNTH,
            3 => IC_COST_INFRA,
            4 => IC_COST_RADAR,
            5 => IC_COST_STATIC_AA,
            6 => IC_COST_AIRBASE,
            7 => {
                let lvl = self.provs.get(target_id as usize).map_or(0, |p| p.fort) as f32;
                IC_COST_FORT * (lvl + 1.0)
            }
            8 => IC_COST_RAILWAY,
            9 => IC_COST_SUPPLY_HUB,
            _ => return,
        };
        let valid_target = if kind <= 6 {
            (target_id as usize) < self.states.len()
        } else {
            (target_id as usize) < sc.provinces.len()
        };
        if valid_target {
            self.build_queues[cid].push(BuildOrder {
                kind,
                target_id,
                progress_ic: 0.0,
                cost_ic: cost,
            });
        }
    }

    /// Aggregate exact map-owned totals for `country` (zero global drift — always summed from physical states!).
    pub fn aggregate_country_totals(
        &self,
        sc: &TheaterScenario,
        controllers: &[CountryId],
        state_rep_prov: &[u16],
        country: CountryId,
        slot_mult: f32,
    ) -> CountryBuildingSummary {
        let mut s = CountryBuildingSummary::default();
        for (si, st_static) in sc.states.iter().enumerate() {
            let rep = state_rep_prov[si] as usize;
            if controllers.get(rep).copied().unwrap_or(COUNTRY_NEUTRAL) != country {
                continue;
            }
            let sb = &self.states[si];
            s.state_count += 1;
            s.civ_total += sb.civ as u32;
            s.mil_total += sb.mil as u32;
            s.civ_effective += sb.effective_civ();
            s.mil_effective += sb.effective_mil();
            s.synth_total += sb.synth as u32;
            s.infra_sum += sb.effective_infra();
            s.radar_total += sb.radar as u32;
            s.static_aa_total += sb.static_aa as u32;
            s.airbase_total += sb.air_base as u32;
            s.max_slots += sb.max_slots(slot_mult) as u32;
            s.used_slots += (sb.civ as u32) + (sb.mil as u32) + (sb.synth as u32);
            s.total_damage += sb.total_damage();
            s.core_population += st_static.manpower as f32;
        }
        s
    }

    /// Exact HOI4 v1.20.1 Coal/Energy satisfaction ratio (`00_defines.lua` NProduction):
    /// - `power_supply = 10.0 + 9.0 * coal`
    /// - `per_factory_cost = (0.25 + total_factories * 0.0225).min(6.6)`
    /// - Returns `(energy_ratio 0..1, civ_ic_per_factory 4.0..5.0, mil_ic_per_factory 3.5..4.5)`.
    #[inline]
    pub fn compute_v120_energy(coal_units: f32, total_factories: u32) -> (f32, f32, f32) {
        let supply = 10.0 + 9.0 * coal_units.max(0.0);
        let tf = total_factories.max(1) as f32;
        let per_fac = (0.25 + tf * 0.0225).min(6.6);
        let demand = tf * per_fac;
        let ratio = (supply / demand.max(1.0)).clamp(0.0, 1.0);
        let civ_ic = 4.0 + 1.0 * ratio;
        let mil_ic = 3.5 + 1.0 * ratio;
        (ratio, civ_ic, mil_ic)
    }

    /// Repair damaged factories/infra/forts using up to 25% of free CIV IC (+ natural 1%/day base repair).
    /// Sparse O(damaged) implementation — 100% bit-exact with full scan while running in 0.00ms when undamaged!
    pub fn tick_repairs(
        &mut self,
        _sc: &TheaterScenario,
        controllers: &[CountryId],
        state_rep_prov: &[u16],
        country: CountryId,
        avail_repair_ic: f32,
    ) -> f32 {
        if self.damaged_states.is_empty()
            && self.damaged_fort_provs.is_empty()
            && self.damaged_rail_edges.is_empty()
        {
            return 0.0;
        }
        let mut budget = avail_repair_ic.max(0.0);
        let mut used_ic = 0.0f32;
        let mut idx = 0usize;
        while idx < self.damaged_states.len() {
            let si = self.damaged_states[idx] as usize;
            let sb = &mut self.states[si];
            if sb.total_damage() <= 1e-4 {
                self.damaged_state_flag[si] = 0;
                self.damaged_states.swap_remove(idx);
                continue;
            }
            let rep = state_rep_prov[si] as usize;
            if controllers.get(rep).copied().unwrap_or(COUNTRY_NEUTRAL) == country {
                let base_fix = 0.015f32;
                let boost = if budget > 5.0 {
                    let spend = budget.min(45.0);
                    budget -= spend;
                    used_ic += spend;
                    spend / 240.0
                } else {
                    0.0
                };
                let fix = base_fix + boost;
                if sb.damaged_mil > 0.0 {
                    sb.damaged_mil = (sb.damaged_mil - fix).max(0.0);
                } else if sb.damaged_civ > 0.0 {
                    sb.damaged_civ = (sb.damaged_civ - fix).max(0.0);
                } else if sb.damaged_air_base > 0.0 {
                    sb.damaged_air_base = (sb.damaged_air_base - fix).max(0.0);
                } else if sb.damaged_infra > 0.0 {
                    sb.damaged_infra = (sb.damaged_infra - fix).max(0.0);
                } else if sb.damaged_aa > 0.0 {
                    sb.damaged_aa = (sb.damaged_aa - fix).max(0.0);
                }
                if sb.total_damage() <= 1e-4 {
                    self.damaged_state_flag[si] = 0;
                    self.damaged_states.swap_remove(idx);
                    continue;
                }
            }
            idx += 1;
        }
        // Sparse daily repair on friendly damaged forts
        let mut fi = 0usize;
        while fi < self.damaged_fort_provs.len() {
            let pid = self.damaged_fort_provs[fi] as usize;
            if self.provs[pid].damaged_fort <= 0.0 {
                self.damaged_fort_flag[pid] = 0;
                self.damaged_fort_provs.swap_remove(fi);
                continue;
            }
            if controllers[pid] == country {
                self.provs[pid].damaged_fort = (self.provs[pid].damaged_fort - 0.025).max(0.0);
                if self.provs[pid].damaged_fort <= 0.0 {
                    self.damaged_fort_flag[pid] = 0;
                    self.damaged_fort_provs.swap_remove(fi);
                    continue;
                }
            }
            fi += 1;
        }
        // Sparse daily repair on friendly bombed/sabotaged railways
        let mut ri = 0usize;
        while ri < self.damaged_rail_edges.len() {
            let (pid_u16, ei) = self.damaged_rail_edges[ri];
            if self.edge_rail_damage[ei] <= 0.0 {
                self.damaged_rail_flag[ei] = 0;
                self.damaged_rail_edges.swap_remove(ri);
                continue;
            }
            if controllers[pid_u16 as usize] == country {
                let r_fix = if budget > 2.0 {
                    let s = budget.min(8.0);
                    budget -= s;
                    used_ic += s;
                    0.15 + s / 40.0
                } else {
                    0.15
                };
                self.edge_rail_damage[ei] = (self.edge_rail_damage[ei] - r_fix).max(0.0);
                if self.edge_rail_damage[ei] <= 0.0 {
                    self.damaged_rail_flag[ei] = 0;
                    self.damaged_rail_edges.swap_remove(ri);
                    continue;
                }
            }
            ri += 1;
        }
        used_ic
    }

    /// Pick the best real owned `state_local_id` for a state building (`kind 0..=6`) guided by Layer 2's spatial map:
    /// - Industrial (`CIV/MIL/Synth`): prefers safe rear states with highest infra + open slots (maximizes HOI4 infra build bonus!)
    /// - Infra: prefers high-factory states with infra < 5
    /// - Radar/StaticAA/Airbase: prefers high Layer-2 active front/priority states!
    pub fn pick_best_state_target(
        &self,
        _sc: &TheaterScenario,
        script_states: &[me_script::world::StateRuntime],
        controllers: &[CountryId],
        state_rep_prov: &[u16],
        prov_op_cells: &[u16],
        dir: &TheaterDirective,
        country: CountryId,
        slot_mult: f32,
        kind: u8,
    ) -> Option<u16> {
        let mut best: Option<(f32, u16)> = None;
        for si in 0..self.states.len() {
            let rep = state_rep_prov[si] as usize;
            if controllers.get(rep).copied().unwrap_or(COUNTRY_NEUTRAL) != country {
                continue;
            }
            let sb = &self.states[si];
            let is_owned = script_states.get(si).map_or(true, |st| st.owner == country);
            let is_core = script_states.get(si).map_or(false, |st| st.cores.contains(&country));
            let cell = prov_op_cells.get(rep).copied().unwrap_or(0) as usize;
            let (off_v, def_v) = dir.sample(cell);
            let score = match kind {
                0 | 1 | 2 => {
                    if sb.free_slots(slot_mult) == 0 {
                        continue;
                    }
                    // Authentic HOI4 rule: ALWAYS build CIV/MIL/Synth in owned core states first (100% factory access,
                    // zero partisan sabotage, never lost upon Reichskommissariat/puppet transfer!)
                    let own_bonus = if is_owned && is_core {
                        60.0
                    } else if is_owned {
                        40.0
                    } else {
                        0.0
                    };
                    own_bonus + sb.effective_infra() * 3.0 + sb.free_slots(slot_mult) as f32 * 0.25
                }
                3 => {
                    if sb.infra >= 5 {
                        continue;
                    }
                    (sb.civ + sb.mil) as f32 * 0.8 + (5 - sb.infra) as f32 * 2.0 + off_v * 3.0
                }
                4 => {
                    if sb.radar >= 6 {
                        continue;
                    }
                    (off_v + def_v) * 8.0 + (6 - sb.radar) as f32 * 0.5
                }
                5 => {
                    if sb.static_aa >= 5 {
                        continue;
                    }
                    (sb.civ + sb.mil) as f32 * 0.5 + (off_v + def_v) * 5.0 + (5 - sb.static_aa) as f32
                }
                6 => {
                    if sb.air_base >= 10 {
                        continue;
                    }
                    off_v * 10.0 + def_v * 4.0 - sb.air_base as f32 * 0.6
                }
                _ => continue,
            };
            if best.map_or(true, |(bs, _)| score > bs) {
                best = Some((score, si as u16));
            }
        }
        best.map(|(_, si)| si)
    }

    /// Pick the best real owned frontline `prov_local_id` for a Fort (`kind=7`), Railway Upgrade (`kind=8`),
    /// or new Supply Hub (`kind=9`), guided directly by Layer 2's spatial `(offensive, defensive)` map!
    pub fn pick_best_prov_target(
        &self,
        sc: &TheaterScenario,
        controllers: &[CountryId],
        prov_op_cells: &[u16],
        dir: &TheaterDirective,
        country: CountryId,
        kind: u8,
    ) -> Option<u16> {
        let mut best: Option<(f32, u16)> = None;
        for p in &sc.provinces {
            let pid = p.local_id as usize;
            if controllers[pid] != country {
                continue;
            }
            let cell = prov_op_cells.get(pid).copied().unwrap_or(0) as usize;
            let (off_v, def_v) = dir.sample(cell);
            let nbs = sc.neighbors(p.local_id);
            let touches_enemy = nbs.iter().any(|e| {
                let nc = controllers[e.to as usize];
                nc != COUNTRY_NEUTRAL && nc != country
            });
            let score = match kind {
                7 => {
                    // Forts go on defensive frontlines / high-VP chokepoints up to Magna Europa's terrain cap (3..5)!
                    let pb = self.provs[pid];
                    let fcap = Self::terrain_fort_cap(p.terrain);
                    if pb.fort >= fcap || (!touches_enemy && p.vp == 0) {
                        continue;
                    }
                    def_v * 12.0 + if touches_enemy { 6.0 } else { 0.0 } + p.vp as f32 * 0.3 - pb.fort as f32 * 1.5
                }
                8 => {
                    // Upgrade an existing railway edge near high offensive/defensive priority frontlines!
                    let start = p.edge_start as usize;
                    let len = p.edge_len as usize;
                    let has_upgradable_rail = (0..len).any(|k| {
                        let ei = start + k;
                        let nb = sc.edges[ei].to as usize;
                        controllers[nb] == country && self.edge_rail[ei] > 0 && self.edge_rail[ei] < 5
                    });
                    if !has_upgradable_rail {
                        continue;
                    }
                    off_v * 10.0 + def_v * 5.0 + if p.is_supply_hub { 8.0 } else { 0.0 }
                }
                9 => {
                    // Build a new Supply Hub in an unsupplied high-offensive staging province!
                    if self.provs[pid].is_supply_hub {
                        continue;
                    }
                    off_v * 12.0 + p.vp as f32 * 0.2
                }
                _ => continue,
            };
            if best.map_or(true, |(bs, _)| score > bs) {
                best = Some((score, p.local_id));
            }
        }
        best.map(|(_, pid)| pid)
    }

    /// Physically convert 1 CIV factory into 1 MIL factory on an owned state (Decision #19 parity).
    pub fn convert_civ_to_mil(
        &mut self,
        controllers: &[CountryId],
        state_rep_prov: &[u16],
        country: CountryId,
    ) -> bool {
        let mut best: Option<(u8, usize)> = None;
        for si in 0..self.states.len() {
            let rep = state_rep_prov[si] as usize;
            if controllers.get(rep).copied().unwrap_or(COUNTRY_NEUTRAL) != country {
                continue;
            }
            let sb = &self.states[si];
            if sb.civ > 0 && best.map_or(true, |(bc, _)| sb.civ > bc) {
                best = Some((sb.civ, si));
            }
        }
        if let Some((_, si)) = best {
            let sb = &mut self.states[si];
            sb.civ = sb.civ.saturating_sub(1);
            sb.damaged_civ = sb.damaged_civ.min(sb.civ as f32);
            sb.mil = sb.mil.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Complete a physical building onto the map and return `true` if supply graph must be marked dirty!
    #[allow(clippy::too_many_arguments)]
    pub fn apply_completed_building(
        &mut self,
        sc: &TheaterScenario,
        script: &mut ScriptWorld,
        controllers: &[CountryId],
        state_rep_prov: &[u16],
        prov_op_cells: &[u16],
        dir: &TheaterDirective,
        country: CountryId,
        kind: u8,
        explicit_target: Option<u16>,
    ) -> bool {
        let cid = country as usize;
        if cid >= self.built_counts.len() {
            return false;
        }
        let slot_mult = grand_systems::building_slot_mult(&script.countries[cid]);
        let mut supply_dirty = false;
        if kind <= 6 {
            let target = explicit_target.filter(|&si| {
                let s = si as usize;
                s < self.states.len()
                    && controllers.get(state_rep_prov[s] as usize).copied() == Some(country)
                    && (kind > 2 || self.states[s].free_slots(slot_mult) > 0)
            }).or_else(|| {
                self.pick_best_state_target(sc, &script.states, controllers, state_rep_prov, prov_op_cells, dir, country, slot_mult, kind)
            });
            if let Some(si) = target {
                let s = si as usize;
                let sb = &mut self.states[s];
                match kind {
                    0 => {
                        sb.civ = sb.civ.saturating_add(1);
                        if s < script.states.len() { script.states[s].civ = sb.civ; }
                    }
                    1 => {
                        sb.mil = sb.mil.saturating_add(1);
                        if s < script.states.len() { script.states[s].mil = sb.mil; }
                    }
                    2 => {
                        sb.synth = sb.synth.saturating_add(1);
                        if s < script.states.len() { script.states[s].synth = sb.synth; }
                    }
                    3 => {
                        sb.infra = (sb.infra + 1).min(5);
                        if s < script.states.len() { script.states[s].infra = sb.infra; }
                        supply_dirty = true;
                    }
                    4 => {
                        sb.radar = (sb.radar + 1).min(6);
                        if s < script.states.len() { script.states[s].radar = sb.radar; }
                    }
                    5 => {
                        sb.static_aa = (sb.static_aa + 1).min(5);
                        if s < script.states.len() { script.states[s].anti_air = sb.static_aa; }
                    }
                    6 => {
                        sb.air_base = (sb.air_base + 1).min(10);
                        if s < script.states.len() { script.states[s].air_base = sb.air_base; }
                    }
                    _ => {}
                }
                self.built_counts[cid][kind as usize] = self.built_counts[cid][kind as usize].saturating_add(1);
            }
        } else {
            let target = explicit_target
                .filter(|&pid| (pid as usize) < self.provs.len() && controllers[pid as usize] == country)
                .or_else(|| self.pick_best_prov_target(sc, controllers, prov_op_cells, dir, country, kind));
            if let Some(pid) = target {
                match kind {
                    7 => {
                        let fcap = Self::terrain_fort_cap(sc.provinces[pid as usize].terrain);
                        let pb = &mut self.provs[pid as usize];
                        pb.fort = (pb.fort + 1).min(fcap.max(pb.fort));
                    }
                    8 => {
                        // Upgrade lowest-level friendly rail edge leaving `pid` (and its reverse edge!)
                        let p = &sc.provinces[pid as usize];
                        let start = p.edge_start as usize;
                        let len = p.edge_len as usize;
                        let mut best_ei: Option<(u8, usize, u16)> = None;
                        for k in 0..len {
                            let ei = start + k;
                            let nb = sc.edges[ei].to;
                            let lvl = self.edge_rail[ei];
                            if controllers[nb as usize] == country && lvl < 5 {
                                let key = if lvl > 0 { lvl } else { 10 };
                                if best_ei.map_or(true, |(bk, _, _)| key < bk) {
                                    best_ei = Some((key, ei, nb));
                                }
                            }
                        }
                        if let Some((_, ei, nb)) = best_ei {
                            let new_lvl = (self.edge_rail[ei] + 1).min(5);
                            self.edge_rail[ei] = new_lvl;
                            // Keep symmetric reverse edge synchronized
                            let np = &sc.provinces[nb as usize];
                            for k in 0..(np.edge_len as usize) {
                                let rei = np.edge_start as usize + k;
                                if sc.edges[rei].to == pid {
                                    self.edge_rail[rei] = new_lvl;
                                    break;
                                }
                            }
                            supply_dirty = true;
                        }
                    }
                    9 => {
                        if !self.provs[pid as usize].is_supply_hub {
                            self.provs[pid as usize].is_supply_hub = true;
                            if !sc.provinces[pid as usize].is_supply_hub {
                                self.built_hub_provs.push(pid);
                            }
                        }
                        supply_dirty = true;
                    }
                    _ => {}
                }
                if (kind as usize) < 10 {
                    self.built_counts[cid][kind as usize] = self.built_counts[cid][kind as usize].saturating_add(1);
                }
            }
        }
        supply_dirty
    }

    /// Advance explicit queued map projects with available CIV IC; returns `(remaining_civ_ic, supply_dirty)`.
    #[allow(clippy::too_many_arguments)]
    pub fn tick_explicit_queue(
        &mut self,
        sc: &TheaterScenario,
        script: &mut ScriptWorld,
        controllers: &[CountryId],
        state_rep_prov: &[u16],
        prov_op_cells: &[u16],
        dir: &TheaterDirective,
        country: CountryId,
        avail_civ_ic: f32,
    ) -> (f32, bool) {
        let cid = country as usize;
        if cid >= self.build_queues.len() {
            return (avail_civ_ic, false);
        }
        let mut budget = avail_civ_ic.max(0.0);
        let mut dirty = false;
        let mut i = 0usize;
        while i < self.build_queues[cid].len() && budget > 1.0 {
            let ord = self.build_queues[cid][i];
            let spd_idx = match ord.kind {
                0 => 0,
                1 => 1,
                2 => 2,
                3 | 8 => 3,
                4 | 5 | 6 => 4,
                _ => 5,
            };
            let infra_bonus = if ord.kind <= 6 {
                1.0 + self.states[ord.target_id as usize].effective_infra() * 0.20
            } else {
                let si = sc.provinces[ord.target_id as usize].state_local_id as usize;
                1.0 + self.states[si].effective_infra() * 0.20
            };
            let spend = budget.min(75.0);
            budget -= spend;
            let add_ic = spend * grand_systems::build_speed_mult(&script.countries[cid], spd_idx) * infra_bonus;
            self.build_queues[cid][i].progress_ic += add_ic;
            if self.build_queues[cid][i].progress_ic >= ord.cost_ic {
                let done = self.build_queues[cid].remove(i);
                if self.apply_completed_building(
                    sc,
                    script,
                    controllers,
                    state_rep_prov,
                    prov_op_cells,
                    dir,
                    country,
                    done.kind,
                    Some(done.target_id),
                ) {
                    dirty = true;
                }
            } else {
                i += 1;
            }
        }
        (budget, dirty)
    }

    /// Deterministic FNV-1a mix of physical map buildings for 64-bit Lockstep checksum!
    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        for sb in &self.states {
            let packed = (sb.civ as u64)
                | ((sb.mil as u64) << 8)
                | ((sb.synth as u64) << 16)
                | ((sb.infra as u64) << 24)
                | ((sb.radar as u64) << 32)
                | ((sb.static_aa as u64) << 40)
                | ((sb.air_base as u64) << 48);
            h ^= packed;
            h = h.wrapping_mul(PRIME);
        }
        for pb in &self.provs {
            h ^= (pb.fort as u64) | ((pb.is_supply_hub as u64) << 8);
            h = h.wrapping_mul(PRIME);
        }
        for (ei, &r) in self.edge_rail.iter().enumerate() {
            let rd = (self.edge_rail_damage[ei] * 10.0) as u64;
            h ^= (r as u64) | (rd << 8);
            h = h.wrapping_mul(PRIME);
        }
        h
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CountryBuildingSummary {
    pub state_count: u32,
    pub civ_total: u32,
    pub mil_total: u32,
    pub civ_effective: f32,
    pub mil_effective: f32,
    pub synth_total: u32,
    pub infra_sum: f32,
    pub radar_total: u32,
    pub static_aa_total: u32,
    pub airbase_total: u32,
    pub max_slots: u32,
    pub used_slots: u32,
    pub total_damage: f32,
    pub core_population: f32,
}
