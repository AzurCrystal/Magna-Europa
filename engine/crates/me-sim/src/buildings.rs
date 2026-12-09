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
pub const IC_COST_FORT: f32 = 500.0; // Base level-1 fort; level L costs 500 * L (`per_level_extra_cost = 500`)
pub const IC_COST_RAILWAY: f32 = 170.0; // Exact `00_buildings.txt`: `base_cost = 170`
pub const IC_COST_RAILWAY_PER_LEVEL: f32 = 130.0; // Exact `00_buildings.txt`: `per_level_extra_cost = 130`
pub const IC_COST_SUPPLY_HUB: f32 = 20_000.0;

/// Exact HOI4 v1.20.1 `00_defines.lua` NProduction construction & repair constants.
pub const MAX_CIV_FACTORIES_PER_LINE: f32 = 15.0;
pub const INITIAL_ALLOWED_FACTORY_RATIO_FOR_REPAIRS: f32 = 1.0;
/// `BASE_FACTORY_REPAIR = 1.0` -> 1%/day (0.01 level/day) free repair even with 0 CIVs.
pub const BASE_FACTORY_REPAIR_RATE: f32 = 0.01;
/// `BASE_FACTORY_REPAIR_FACTOR = 2.0` -> CIV factory speed multiplier when repairing.
pub const BASE_FACTORY_REPAIR_FACTOR: f32 = 2.0;
pub const MAX_BUILD_QUEUE_LEN: usize = 64;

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
    /// Manually promoted above engine auto-repairs (default `false`: auto-repairs sit at top of queue, matching HOI4).
    #[serde(default)]
    pub above_repairs: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapBuildingsState {
    pub states: Vec<StateBuildings>,
    pub provs: Vec<ProvBuildings>,
    /// Mutable per-edge railway levels (`0..=5`), initialized 1:1 from `scenario.edges`.
    pub edge_rail: Vec<u8>,
    /// M2 Logistics Strike / Sabotage railway damage (`0.0..=5.0` per edge), repaired daily!
    pub edge_rail_damage: Vec<f32>,
    /// Explicit queued map projects per `TagId` (ordered top-to-bottom like HOI4 Construction UI).
    pub build_queues: Vec<Vec<BuildOrder>>,
    /// Per-country auto-repair top-scheduling toggle (vanilla default `true`: repairs run before non-promoted builds).
    #[serde(default)]
    pub repair_priority_top: Vec<bool>,
    /// Per-country max fraction of free CIVs allowed for auto-repairs (`00_defines.lua`: `INITIAL_ALLOWED_FACTORY_RATIO_FOR_REPAIRS = 1.0`).
    #[serde(default)]
    pub repair_civ_ratio: Vec<f32>,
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
            repair_priority_top: vec![true; nt],
            repair_civ_ratio: vec![INITIAL_ALLOWED_FACTORY_RATIO_FOR_REPAIRS; nt],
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

    /// Exact `00_buildings.txt` IC cost for a queued construction order of `kind` at `target_id`.
    #[inline]
    pub fn order_cost_ic(&self, sc: &TheaterScenario, kind: u8, target_id: u16) -> Option<f32> {
        match kind {
            0 => Some(IC_COST_CIV),
            1 => Some(IC_COST_MIL),
            2 => Some(IC_COST_SYNTH),
            3 => Some(IC_COST_INFRA),
            4 => Some(IC_COST_RADAR),
            5 => Some(IC_COST_STATIC_AA),
            6 => Some(IC_COST_AIRBASE),
            7 => {
                let lvl = self.provs.get(target_id as usize).map_or(0, |p| p.fort) as f32;
                Some(IC_COST_FORT * (lvl + 1.0))
            }
            8 => {
                // Next railway level cost: `base_cost (170) + per_level_extra_cost (130) * current_level`
                let cur_lvl = sc
                    .provinces
                    .get(target_id as usize)
                    .map(|p| {
                        let es = p.edge_start as usize;
                        let el = p.edge_len as usize;
                        (0..el)
                            .map(|k| self.edge_rail.get(es + k).copied().unwrap_or(0))
                            .filter(|&l| l > 0 && l < 5)
                            .min()
                            .unwrap_or(0)
                    })
                    .unwrap_or(0) as f32;
                Some(IC_COST_RAILWAY + IC_COST_RAILWAY_PER_LEVEL * cur_lvl)
            }
            9 => Some(IC_COST_SUPPLY_HUB),
            _ => None,
        }
    }

    /// Queue a concrete map-bound construction order for `country` (below auto-repairs, matching HOI4 default).
    pub fn queue_order(&mut self, sc: &TheaterScenario, country: CountryId, kind: u8, target_id: u16) {
        self.queue_order_with_priority(sc, country, kind, target_id, false);
    }

    /// Queue a concrete map-bound construction order with explicit priority relative to auto-repairs.
    pub fn queue_order_with_priority(
        &mut self,
        sc: &TheaterScenario,
        country: CountryId,
        kind: u8,
        target_id: u16,
        above_repairs: bool,
    ) -> bool {
        let cid = country as usize;
        if cid >= self.build_queues.len() || self.build_queues[cid].len() >= MAX_BUILD_QUEUE_LEN {
            return false;
        }
        let Some(cost) = self.order_cost_ic(sc, kind, target_id) else {
            return false;
        };
        let valid_target = if kind <= 6 {
            (target_id as usize) < self.states.len()
        } else {
            (target_id as usize) < sc.provinces.len()
        };
        if !valid_target {
            return false;
        }
        let ord = BuildOrder {
            kind,
            target_id,
            progress_ic: 0.0,
            cost_ic: cost,
            above_repairs,
        };
        let q = &mut self.build_queues[cid];
        if above_repairs {
            let pos = q.iter().take_while(|o| o.above_repairs).count();
            q.insert(pos, ord);
        } else {
            q.push(ord);
        }
        true
    }

    /// Human-identical Construction UI drag/reorder: move queued order `from_idx` to `to_idx`.
    pub fn reorder_queue(&mut self, country: CountryId, from_idx: usize, to_idx: usize) -> bool {
        let cid = country as usize;
        let Some(q) = self.build_queues.get_mut(cid) else {
            return false;
        };
        if from_idx >= q.len() {
            return false;
        }
        let clamped_to = to_idx.min(q.len().saturating_sub(1));
        if from_idx == clamped_to {
            return true;
        }
        let item = q.remove(from_idx);
        q.insert(clamped_to, item);
        true
    }

    /// Human-identical Construction UI priority toggle: manually promote a queued order ABOVE auto-repairs
    /// (`above_repairs = true`) or demote it back below auto-repairs (`above_repairs = false`),
    /// keeping promoted orders grouped cleanly at the top of the queue just like HOI4's unified Construction UI!
    pub fn set_order_above_repairs(
        &mut self,
        country: CountryId,
        idx: usize,
        above_repairs: bool,
    ) -> bool {
        let cid = country as usize;
        let Some(q) = self.build_queues.get_mut(cid) else {
            return false;
        };
        if idx >= q.len() {
            return false;
        }
        let mut item = q.remove(idx);
        item.above_repairs = above_repairs;
        let boundary = q.iter().take_while(|o| o.above_repairs).count();
        q.insert(boundary, item);
        true
    }

    /// Human-identical Construction UI cancellation: remove queued building at `idx`.
    pub fn cancel_order(&mut self, country: CountryId, idx: usize) -> bool {
        let cid = country as usize;
        let Some(q) = self.build_queues.get_mut(cid) else {
            return false;
        };
        if idx >= q.len() {
            return false;
        }
        q.remove(idx);
        true
    }

    /// Human-identical Construction UI repair policy control:
    /// - `prioritize_repairs`: `true` = engine auto-schedules repairs at top of queue (vanilla HOI4 default);
    ///   `false` = explicit construction queue runs before auto-repairs.
    /// - `repair_civ_ratio`: max fraction of free CIVs allowed on auto-repairs (`0.0..=1.0`, vanilla default `1.0`).
    pub fn set_repair_policy(
        &mut self,
        country: CountryId,
        prioritize_repairs: bool,
        repair_civ_ratio: f32,
    ) {
        let cid = country as usize;
        if cid >= self.repair_priority_top.len() {
            self.repair_priority_top.resize(cid + 1, true);
        }
        if cid >= self.repair_civ_ratio.len() {
            self.repair_civ_ratio
                .resize(cid + 1, INITIAL_ALLOWED_FACTORY_RATIO_FOR_REPAIRS);
        }
        self.repair_priority_top[cid] = prioritize_repairs;
        self.repair_civ_ratio[cid] = repair_civ_ratio.clamp(0.0, 1.0);
    }

    /// Sparse O(damaged) sum of all currently damaged state buildings, forts, and railways controlled by `country`.
    pub fn total_damage_for_country(
        &self,
        controllers: &[CountryId],
        state_rep_prov: &[u16],
        country: CountryId,
    ) -> f32 {
        let mut tot = 0.0f32;
        for &si in &self.damaged_states {
            let rep = state_rep_prov[si as usize] as usize;
            if controllers.get(rep).copied().unwrap_or(COUNTRY_NEUTRAL) == country {
                tot += self.states[si as usize].total_damage();
            }
        }
        for &pid in &self.damaged_fort_provs {
            if controllers.get(pid as usize).copied().unwrap_or(COUNTRY_NEUTRAL) == country {
                tot += self.provs[pid as usize].damaged_fort;
            }
        }
        for &(pid, ei) in &self.damaged_rail_edges {
            if controllers.get(pid as usize).copied().unwrap_or(COUNTRY_NEUTRAL) == country {
                tot += self.edge_rail_damage[ei];
            }
        }
        tot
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

    /// Exact HOI4 v1.20.1 `00_defines.lua` + `00_buildings.txt` daily repair queue:
    /// - Free repair on EVERY damaged building: `BASE_FACTORY_REPAIR (1%/day) * (1 + industry_free_repair_factor)`
    /// - CIV-accelerated repair (up to `MAX_CIV_FACTORIES_PER_LINE = 15` CIVs per damaged building):
    ///   `factory_fix = (spend_ic * BASE_FACTORY_REPAIR_FACTOR (2.0) * (1 + industry_repair_factor)) / building_cost_ic`
    /// - Exact `00_buildings.txt` costs: `MIL=7200`, `CIV=10800`, `AirBase=1250`, `Infra=6000`, `StaticAA=2500`,
    ///   `Fort=500*lvl`, `Railway=170+130*(lvl-1)`.
    /// Sparse O(damaged) implementation — 0.00ms when undamaged!
    #[allow(clippy::too_many_arguments)]
    pub fn tick_repairs(
        &mut self,
        _sc: &TheaterScenario,
        controllers: &[CountryId],
        state_rep_prov: &[u16],
        country: CountryId,
        avail_repair_ic: f32,
        civ_ic_unit: f32,
        free_repair_mod: f32,
        repair_speed_mod: f32,
    ) -> f32 {
        if self.damaged_states.is_empty()
            && self.damaged_fort_provs.is_empty()
            && self.damaged_rail_edges.is_empty()
        {
            return 0.0;
        }
        let max_line_ic = MAX_CIV_FACTORIES_PER_LINE * civ_ic_unit.max(1.0);
        let free_fix = (BASE_FACTORY_REPAIR_RATE * (1.0 + free_repair_mod)).max(0.0);
        let repair_mult = (BASE_FACTORY_REPAIR_FACTOR * (1.0 + repair_speed_mod)).max(0.10);
        let mut budget = avail_repair_ic.max(0.0);
        let mut used_ic = 0.0f32;

        #[inline]
        fn repair_one(
            dmg: &mut f32,
            cost_ic: f32,
            free_fix: f32,
            repair_mult: f32,
            max_line_ic: f32,
            budget: &mut f32,
            used_ic: &mut f32,
        ) {
            if *dmg <= 1e-5 {
                *dmg = 0.0;
                return;
            }
            let rem_after_free = (*dmg - free_fix).max(0.0);
            let mut fac_fix = 0.0f32;
            if rem_after_free > 1e-5 && *budget > 1e-4 {
                let ic_needed = (rem_after_free * cost_ic) / repair_mult;
                let spend = (*budget).min(max_line_ic).min(ic_needed);
                *budget -= spend;
                *used_ic += spend;
                fac_fix = (spend * repair_mult) / cost_ic;
            }
            *dmg = (*dmg - free_fix - fac_fix).max(0.0);
        }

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
                repair_one(&mut sb.damaged_mil, IC_COST_MIL, free_fix, repair_mult, max_line_ic, &mut budget, &mut used_ic);
                repair_one(&mut sb.damaged_civ, IC_COST_CIV, free_fix, repair_mult, max_line_ic, &mut budget, &mut used_ic);
                repair_one(&mut sb.damaged_air_base, IC_COST_AIRBASE, free_fix, repair_mult, max_line_ic, &mut budget, &mut used_ic);
                repair_one(&mut sb.damaged_infra, IC_COST_INFRA, free_fix, repair_mult, max_line_ic, &mut budget, &mut used_ic);
                repair_one(&mut sb.damaged_aa, IC_COST_STATIC_AA, free_fix, repair_mult, max_line_ic, &mut budget, &mut used_ic);
                if sb.total_damage() <= 1e-4 {
                    self.damaged_state_flag[si] = 0;
                    self.damaged_states.swap_remove(idx);
                    continue;
                }
            }
            idx += 1;
        }
        // Sparse daily repair on friendly damaged forts (`bunker`: `500 * level`)
        let mut fi = 0usize;
        while fi < self.damaged_fort_provs.len() {
            let pid = self.damaged_fort_provs[fi] as usize;
            if self.provs[pid].damaged_fort <= 1e-5 {
                self.provs[pid].damaged_fort = 0.0;
                self.damaged_fort_flag[pid] = 0;
                self.damaged_fort_provs.swap_remove(fi);
                continue;
            }
            if controllers[pid] == country {
                let fort_cost = IC_COST_FORT * (self.provs[pid].fort.max(1) as f32);
                repair_one(
                    &mut self.provs[pid].damaged_fort,
                    fort_cost,
                    free_fix,
                    repair_mult,
                    max_line_ic,
                    &mut budget,
                    &mut used_ic,
                );
                if self.provs[pid].damaged_fort <= 1e-5 {
                    self.provs[pid].damaged_fort = 0.0;
                    self.damaged_fort_flag[pid] = 0;
                    self.damaged_fort_provs.swap_remove(fi);
                    continue;
                }
            }
            fi += 1;
        }
        // Sparse daily repair on friendly bombed/sabotaged railways (`rail_way`: `170 + 130 * (lvl - 1)`)
        let mut ri = 0usize;
        while ri < self.damaged_rail_edges.len() {
            let (pid_u16, ei) = self.damaged_rail_edges[ri];
            if self.edge_rail_damage[ei] <= 1e-5 {
                self.edge_rail_damage[ei] = 0.0;
                self.damaged_rail_flag[ei] = 0;
                self.damaged_rail_edges.swap_remove(ri);
                continue;
            }
            if controllers[pid_u16 as usize] == country {
                let rail_lvl = self.edge_rail[ei].max(1) as f32;
                let rail_cost = IC_COST_RAILWAY + IC_COST_RAILWAY_PER_LEVEL * (rail_lvl - 1.0);
                repair_one(
                    &mut self.edge_rail_damage[ei],
                    rail_cost,
                    free_fix,
                    repair_mult,
                    max_line_ic,
                    &mut budget,
                    &mut used_ic,
                );
                if self.edge_rail_damage[ei] <= 1e-5 {
                    self.edge_rail_damage[ei] = 0.0;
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

    /// Advance explicit queued map projects with available CIV IC (respecting `MAX_CIV_FACTORIES_PER_LINE = 15`);
    /// `filter_above_repairs`:
    /// - `Some(true)`: process ONLY orders manually promoted above auto-repairs
    /// - `Some(false)`: process ONLY normal orders sitting below auto-repairs
    /// - `None`: process ALL queued orders in strict queue order (when global `repair_priority_top == false`)
    /// Returns `(remaining_civ_ic, supply_dirty)`.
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
        civ_ic_unit: f32,
        filter_above_repairs: Option<bool>,
    ) -> (f32, bool) {
        let cid = country as usize;
        if cid >= self.build_queues.len() {
            return (avail_civ_ic, false);
        }
        let max_line_ic = MAX_CIV_FACTORIES_PER_LINE * civ_ic_unit.max(1.0);
        let mut budget = avail_civ_ic.max(0.0);
        let mut dirty = false;
        let mut i = 0usize;
        while i < self.build_queues[cid].len() && budget > 1e-3 {
            let ord = self.build_queues[cid][i];
            if let Some(want_above) = filter_above_repairs {
                if ord.above_repairs != want_above {
                    i += 1;
                    continue;
                }
            }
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
            let speed = (grand_systems::build_speed_mult(&script.countries[cid], spd_idx) * infra_bonus).max(0.05);
            let rem_cost = (ord.cost_ic - ord.progress_ic).max(0.0);
            let need_ic = rem_cost / speed;
            let spend = budget.min(max_line_ic).min(need_ic);
            budget -= spend;
            let add_ic = spend * speed;
            self.build_queues[cid][i].progress_ic += add_ic;
            if self.build_queues[cid][i].progress_ic + 1e-3 >= ord.cost_ic {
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
        for (cid, q) in self.build_queues.iter().enumerate() {
            let pr = self.repair_priority_top.get(cid).copied().unwrap_or(true) as u64;
            let rr = (self.repair_civ_ratio.get(cid).copied().unwrap_or(1.0) * 1000.0) as u64;
            h ^= pr | (rr << 1) | ((q.len() as u64) << 16);
            h = h.wrapping_mul(PRIME);
            for ord in q {
                let op = (ord.kind as u64)
                    | ((ord.target_id as u64) << 8)
                    | ((ord.above_repairs as u64) << 24)
                    | (((ord.progress_ic as u64) & 0xFFFF) << 32);
                h ^= op;
                h = h.wrapping_mul(PRIME);
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn minimal_scenario() -> TheaterScenario {
        let mut tag_to_id = HashMap::new();
        tag_to_id.insert("GER".to_string(), 0);
        tag_to_id.insert("FRA".to_string(), 1);
        TheaterScenario {
            name: "test".to_string(),
            start_date: "1936.1.1".to_string(),
            max_days: 365,
            defines: SimDefines::default(),
            terrains: Vec::new(),
            tags: vec!["GER".to_string(), "FRA".to_string()],
            tag_to_id,
            tag_capital_prov: vec![0, 0],
            provinces: vec![ProvinceData {
                local_id: 0,
                mod_prov_id: 1,
                state_id: 1,
                state_local_id: 0,
                region_local_id: 0,
                initial_owner: 0,
                terrain: TerrainType::Plains,
                vp: 50,
                infra: 5,
                fort_level: 4,
                coastal_bunker: 0,
                naval_base: 0,
                is_supply_hub: true,
                is_coastal: false,
                adjacent_sea_zone: u16::MAX,
                centroid_x: 0.0,
                centroid_y: 0.0,
                pixel_count: 100,
                edge_start: 0,
                edge_len: 1,
            }],
            edges: vec![ProvinceEdge {
                to: 0,
                distance_km: 20.0,
                river: RiverCrossing::None,
                railway_level: 3,
                is_strait: false,
                border_pixels: 10,
            }],
            max_degree: 1,
            states: vec![StateData {
                local_id: 0,
                mod_state_id: 1,
                name: "Brandenburg".to_string(),
                initial_owner: 0,
                manpower: 1_000_000,
                max_slots: 20,
                infra: 5,
                civ_factories: 10,
                mil_factories: 10,
                dockyards: 0,
                air_base_level: 2,
                radar_level: 0,
                anti_air_level: 1,
                resources: [0.0; 7],
                total_vp: 50,
                centroid_x: 0.0,
                centroid_y: 0.0,
            }],
            state_cores: vec![vec![0]],
            state_neighbors: vec![Vec::new()],
            regions: Vec::new(),
            sea_zones: Vec::new(),
            supply_hubs: Vec::new(),
            railways: Vec::new(),
            templates: Vec::new(),
            initial_units: Vec::new(),
            initial_air_wings: Vec::new(),
            initial_ships: Vec::new(),
            raster: MapRaster {
                width: 1,
                height: 1,
                crop_x0: 0,
                crop_y0: 0,
                scale_div: 1,
                prov_grid: vec![0],
                overlay_flags: vec![0],
            },
        }
    }

    #[test]
    fn exact_vanilla_00_defines_repair_physics() {
        let sc = minimal_scenario();
        let mut b = MapBuildingsState::from_scenario(&sc);
        let ctrls = vec![0u16];
        let rep = vec![0u16];

        // Damage 1.0 MIL factory (`IC_COST_MIL = 7200`)
        b.states[0].damaged_mil = 1.0;
        b.mark_state_damaged(0);

        // Case 1: 0 CIV budget -> exact `BASE_FACTORY_REPAIR = 1.0` (0.01/day) free repair!
        let used0 = b.tick_repairs(&sc, &ctrls, &rep, 0, 0.0, 5.0, 0.0, 0.0);
        assert_eq!(used0, 0.0);
        assert!((b.states[0].damaged_mil - 0.99).abs() < 1e-6);

        // Case 2: 200 IC available (40 CIVs) -> capped at `MAX_CIV_FACTORIES_PER_LINE = 15` (`75 IC/day`)!
        // Daily fix = `0.01 + (75.0 * 2.0) / 7200.0 = 0.030833333...`
        let used1 = b.tick_repairs(&sc, &ctrls, &rep, 0, 200.0, 5.0, 0.0, 0.0);
        assert!((used1 - 75.0).abs() < 1e-4, "expected 75.0 IC cap, got {}", used1);
        let expected_dmg = 0.99 - (0.01 + (75.0 * 2.0) / 7200.0);
        assert!((b.states[0].damaged_mil - expected_dmg).abs() < 1e-5);

        // Case 3: Tiny remaining damage (0.015) -> free repair covers 0.01, CIVs spend only `(0.005 * 7200) / 2.0 = 18.0 IC`!
        b.states[0].damaged_mil = 0.015;
        let used2 = b.tick_repairs(&sc, &ctrls, &rep, 0, 200.0, 5.0, 0.0, 0.0);
        assert!((used2 - 18.0).abs() < 1e-3, "expected exact 18.0 IC, got {}", used2);
        assert!(b.states[0].damaged_mil <= 1e-5);

        // Case 4: Damaged Level-3 Railway (`170 + 130 * 2 = 430 IC`) + Level-4 Fort (`500 * 4 = 2000 IC`)
        b.provs[0].damaged_fort = 0.5;
        b.mark_fort_damaged(0);
        b.edge_rail_damage[0] = 0.5;
        b.mark_rail_damaged(0, 0);
        let used3 = b.tick_repairs(&sc, &ctrls, &rep, 0, 200.0, 5.0, 0.0, 0.0);
        assert!((used3 - 150.0).abs() < 1e-3, "15 CIVs fort + 15 CIVs rail = 150 IC, got {}", used3);
        let exp_fort = 0.5 - (0.01 + (75.0 * 2.0) / 2000.0);
        let exp_rail = 0.5 - (0.01 + (75.0 * 2.0) / 430.0);
        assert!((b.provs[0].damaged_fort - exp_fort).abs() < 1e-5);
        assert!((b.edge_rail_damage[0] - exp_rail).abs() < 1e-5);
    }

    #[test]
    fn human_identical_queue_reorder_promote_and_cancel() {
        let sc = minimal_scenario();
        let mut b = MapBuildingsState::from_scenario(&sc);

        // Queue 3 projects (default: below auto-repairs)
        assert!(b.queue_order_with_priority(&sc, 0, 0, 0, false)); // CIV
        assert!(b.queue_order_with_priority(&sc, 0, 1, 0, false)); // MIL
        assert!(b.queue_order_with_priority(&sc, 0, 6, 0, false)); // Airbase
        assert_eq!(b.build_queues[0].len(), 3);
        assert_eq!(b.build_queues[0].iter().map(|o| o.kind).collect::<Vec<_>>(), vec![0, 1, 6]);

        // Reorder: drag Airbase (idx 2) to top (idx 0)
        assert!(b.reorder_queue(0, 2, 0));
        assert_eq!(b.build_queues[0].iter().map(|o| o.kind).collect::<Vec<_>>(), vec![6, 0, 1]);

        // Manually promote MIL (idx 2) ABOVE auto-repairs -> moves into top promoted band
        assert!(b.set_order_above_repairs(0, 2, true));
        assert_eq!(b.build_queues[0][0].kind, 1);
        assert!(b.build_queues[0][0].above_repairs);
        assert!(!b.build_queues[0][1].above_repairs);

        // Demote MIL (idx 0) back below auto-repairs
        assert!(b.set_order_above_repairs(0, 0, false));
        assert!(!b.build_queues[0][0].above_repairs);

        // Cancel middle item
        assert!(b.cancel_order(0, 1));
        assert_eq!(b.build_queues[0].len(), 2);

        // Repair policy toggle & clamp
        assert!(b.repair_priority_top[0]);
        assert_eq!(b.repair_civ_ratio[0], 1.0);
        b.set_repair_policy(0, false, 0.35);
        assert!(!b.repair_priority_top[0]);
        assert!((b.repair_civ_ratio[0] - 0.35).abs() < 1e-6);
    }
}
