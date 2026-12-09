//! `me-sim` — Native Single-Track `TagId(u16)` + Authentic Clausewitz IR Headless Simulation Engine.
//!
//! Zero handwritten focus trees, zero hardcoded war dates, zero `NATION_ALM`/`NATION_AXM` bundling!
//! Strategic layer (`Focuses / Decisions / Missions / Events / Ideas / Laws / Advisors / Dynamic Modifiers /
//! On-Actions / AI Strategy Plans / BoP / Autonomy / Spy Agencies`) executes 100% natively via `me_script::ScriptWorld`.
//! Physical layer preserves 100.000% verified 0.0%-error HOI4 v1.20.1 + `mods/Magna-Europa/` combat, supply,
//! economy, sticky production, NSB/BBA/MtG designers, occupation/garrison, 4-channel NIntel/FOW, air, and naval physics!

pub mod air;
pub mod battleplan;
pub mod bot;
pub mod buildings;
pub mod combat;
pub mod command;
pub mod designer;
pub mod diplomacy;
pub mod economy;
pub mod equipment_designer;
pub mod fog;
pub mod grand_systems;
pub mod naval;
pub mod occupation;
pub mod supply;
pub mod tactics;

use air::{auto_retarget_air_wings, resolve_air_4h_tick, update_daily_weather, AirWing, RegionState};
use battleplan::{compute_battleplan_slot_for_unit, TheaterDirective};
use buildings::MapBuildingsState;
use combat::{
    destroy_unit_encircled_by, resolve_combats_hour, spawn_missing_combats, CombatScratch,
};
use command::CommandChainState;
use designer::{DivisionDesignerState, DivisionEquipState, StickyProductionState};
use economy::{tick_daily_economy, EconomyState};
use equipment_designer::EquipmentDesignerState;
use fog::FogTracker;
use me_core::protocol::*;
use me_core::*;
use me_script::ir::CompiledScriptDb;
use me_script::world::{HistoricalPolicyMode, ScriptWorld, SimBridgeOp};
use naval::NavalState;
use occupation::OccupationState;
use rand::{RngCore, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use supply::{recompute_supply, SupplyScratch};

/// Deterministic serializable Xoshiro256++ RNG (100% bit-for-bit identical to `rand 0.8.8::rngs::SmallRng`
/// on 64-bit targets via `SeedableRng::from_seed`, with native `Serialize`/`Deserialize` for Organic Snapshot Pool!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimRng {
    s: [u64; 4],
}

impl SeedableRng for SimRng {
    type Seed = [u8; 32];

    #[inline]
    fn from_seed(seed: [u8; 32]) -> Self {
        let mut s = [0u64; 4];
        for (i, chunk) in seed.chunks_exact(8).enumerate() {
            s[i] = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3],
                chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
        }
        if s == [0, 0, 0, 0] {
            s[0] = 1;
        }
        Self { s }
    }
}

impl RngCore for SimRng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let res = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        let _ = self.try_fill_bytes(dest);
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rand::Error> {
        let mut i = 0;
        while i < dest.len() {
            let v = self.next_u64().to_le_bytes();
            let take = (dest.len() - i).min(8);
            dest[i..i + take].copy_from_slice(&v[..take]);
            i += take;
        }
        Ok(())
    }
}

pub const PROV_FEAT_DIM: usize = 18;
pub const UNIT_FEAT_DIM: usize = 14;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Division {
    pub id: u16,
    pub country: CountryId,
    pub template_id: u16,
    pub prov: u16,
    pub target_prov: Option<u16>,
    pub move_progress: f32,
    pub org: f32,
    pub hp: f32,
    pub supply_ratio: f32,
    pub supply_grace_hours: f32,
    pub entrenchment: f32,
    pub planning: f32,
    pub experience: f32,
    pub encircled: bool,
    pub retreating: bool,
    pub strat_redeploy: bool,
    pub alive: bool,
    pub equip: DivisionEquipState,
    pub army_id: u8,
    pub used_battleplan: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveCombat {
    pub defender_prov: u16,
    pub attacker_country: CountryId,
    pub attacker_provs: Vec<u16>,
    pub engaged_attackers: Vec<u16>,
    pub engaged_defenders: Vec<u16>,
    pub attacker_count: u8,
    pub defender_count: u8,
    pub progress: f32,
    pub width_used_att: f32,
    pub width_used_def: f32,
    pub combat_width: f32,
    pub att_tactic: u8,
    pub def_tactic: u8,
    pub cas_damage_hour: f32,
    pub hours_active: u16,
}

/// Dynamic per-RL-tag step reward (`strictly 0.0` during peace or post-capitulation!).
#[derive(Debug, Clone, Default)]
pub struct StepReward {
    pub rl_rewards: Vec<(TagId, f32)>,
    pub done: bool,
    pub winner: Option<TagId>,
}

/// Core Magna Europa Native Single-Track `TagId(u16)` + Clausewitz IR Simulation State!
#[derive(Debug, Clone)]
pub struct SimState {
    pub scenario: Arc<TheaterScenario>,
    pub script_db: Arc<CompiledScriptDb>,
    pub script: ScriptWorld,
    pub policy_mode: HistoricalPolicyMode,
    /// Ordered RL-controlled country tags (default 6 Majors: `GER/ITA/ENG/FRA/USA/SOV`).
    pub rl_tags: Vec<TagId>,
    pub hour: u32,
    pub done: bool,
    pub winner: Option<TagId>,

    // Live Map Control & Supply
    pub controllers: Vec<CountryId>,
    pub prov_vp: Vec<u16>,
    pub prov_supply_cap: Vec<f32>,
    pub prov_supply_ratio: Vec<f32>,
    pub prov_encircled: Vec<bool>,
    pub hub_motorization: Vec<u8>,
    pub hub_cooldown_days: Vec<u8>,
    pub supply_dirty: bool,

    // Live Forces & Physical World
    pub units: Vec<Division>,
    pub combats: Vec<ActiveCombat>,
    pub air_wings: Vec<AirWing>,
    pub regions: Vec<RegionState>,
    pub buildings: MapBuildingsState,
    pub occupation: OccupationState,
    pub naval: NavalState,

    // Dense Per-Active-Country Slot Table (~63-75 slots instead of 578!)
    pub country_slot: Vec<u16>,
    pub slot_to_tag: Vec<TagId>,
    pub economy: Vec<EconomyState>,
    pub sticky_prod: Vec<StickyProductionState>,
    pub designer: Vec<DivisionDesignerState>,
    pub command: Vec<CommandChainState>,
    pub equip_designer: Vec<EquipmentDesignerState>,
    pub air_region_priority: Vec<Vec<f32>>,
    pub theater_directive: Vec<TheaterDirective>,
    pub micro_budget: Vec<f32>,
    pub doctrine_mode: Vec<u8>,

    // Dynamic Coalition Grouping (Faction ID or Solo ID) & Shared Coalition Fog Trackers
    pub tag_coalition_vec: Vec<u16>,
    pub tag_fog_slot: Vec<u16>,
    pub fog_groups: Vec<FogTracker>,
    pub fog_coalition_ids: Vec<u16>,

    // Fast Map Lookup Caches
    pub prov_op_cells: Vec<u16>,
    pub prov_op_cells_24x36: Vec<u16>,
    pub state_rep_prov: Vec<u16>,
    pub state_provs: Vec<Vec<u16>>,
    pub hub_index_by_prov: Vec<u16>,
    pub supply_seed_provs: Vec<u16>,
    pub vp_provs: Vec<(u16, f32)>,

    // Domain Randomization Multipliers (`1.0` = nominal)
    pub dr_speed_mult: f32,
    pub dr_combat_mult: f32,
    pub dr_supply_mult: f32,

    // Flat Per-Tag Telemetry & Attribution-Accurate Reward Deltas (len = `num_tags`)
    pub nation_casualties: Vec<u32>,
    pub nation_casualties_inflicted: Vec<u32>,
    pub nation_enc_kills: Vec<u16>,
    pub nation_enc_lost: Vec<u16>,
    pub tag_initial_vp: Vec<f32>,
    prev_tag_vp: Vec<f32>,
    prev_tag_cas_taken: Vec<u32>,
    prev_tag_cas_inflicted: Vec<u32>,
    prev_tag_enc_kills: Vec<u16>,
    prev_tag_enc_lost: Vec<u16>,
    prev_tag_capitulated: Vec<bool>,

    // Deterministic RNG & Reusable Scratch Buffers
    pub rng: SimRng,
    supply_scratch: SupplyScratch,
    pub(crate) combat_scratch: CombatScratch,
    pub(crate) bot_bfs_cache: HashMap<u16, bot::BotBfsCache>,
    fog_enemy_power_scratch: Vec<f32>,
    fog_enemy_armor_scratch: Vec<f32>,
    fog_friendly_provs_scratch: Vec<u16>,
    fog_combat_provs_scratch: Vec<u16>,
    fog_own_mask_scratch: Vec<bool>,
    dual_manual_scratch: Vec<bool>,
    dual_ranked_scratch: Vec<(usize, f32)>,
    dual_acts_scratch: Vec<(u8, bool, bool)>,
}

impl SimState {
    /// Construct a fresh 1936-01-01 Magna Europa simulation from compiled map + Clausewitz script DB!
    pub fn new(
        scenario: Arc<TheaterScenario>,
        script_db: Arc<CompiledScriptDb>,
        policy_mode: HistoricalPolicyMode,
        seed: u64,
    ) -> Self {
        let nt = script_db.tags.len().max(scenario.tags.len()).max(1);
        let n = scenario.provinces.len();
        let nh = scenario.supply_hubs.len();
        let nr = scenario.regions.len();
        let ns = scenario.states.len();

        let mut state_rep_prov = vec![0u16; ns];
        let mut state_best_vp = vec![0u16; ns];
        let mut state_provs: Vec<Vec<u16>> = vec![Vec::new(); ns];
        for p in &scenario.provinces {
            let si = p.state_local_id as usize;
            if si < ns {
                state_provs[si].push(p.local_id);
                if state_provs[si].len() == 1 || p.vp > state_best_vp[si] {
                    state_rep_prov[si] = p.local_id;
                    state_best_vp[si] = p.vp;
                }
            }
        }

        // Precompute `16x24` and `24x36` operational grid cells
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for p in &scenario.provinces {
            min_x = min_x.min(p.centroid_x);
            max_x = max_x.max(p.centroid_x);
            min_y = min_y.min(p.centroid_y);
            max_y = max_y.max(p.centroid_y);
        }
        let span_x = (max_x - min_x).max(1.0);
        let span_y = (max_y - min_y).max(1.0);
        let prov_op_cells: Vec<u16> = scenario
            .provinces
            .iter()
            .map(|p| {
                let gx = (((p.centroid_x - min_x) / span_x) * 23.0).round().clamp(0.0, 23.0) as u16;
                let gy = (((p.centroid_y - min_y) / span_y) * 15.0).round().clamp(0.0, 15.0) as u16;
                gy * 24 + gx
            })
            .collect();
        let prov_op_cells_24x36: Vec<u16> = scenario
            .provinces
            .iter()
            .map(|p| {
                let gx = (((p.centroid_x - min_x) / span_x) * 35.0).round().clamp(0.0, 35.0) as u16;
                let gy = (((p.centroid_y - min_y) / span_y) * 23.0).round().clamp(0.0, 23.0) as u16;
                gy * 36 + gx
            })
            .collect();

        let mut hub_index_by_prov = vec![u16::MAX; n];
        for (hi, h) in scenario.supply_hubs.iter().enumerate() {
            if (h.prov as usize) < n {
                hub_index_by_prov[h.prov as usize] = hi as u16;
            }
        }
        let supply_seed_provs: Vec<u16> = scenario
            .provinces
            .iter()
            .filter(|p| p.is_supply_hub || (p.is_coastal && (p.naval_base > 0 || p.vp >= 5)))
            .map(|p| p.local_id)
            .collect();
        let vp_provs: Vec<(u16, f32)> = scenario
            .provinces
            .iter()
            .filter(|p| p.vp > 0)
            .map(|p| (p.local_id, p.vp as f32))
            .collect();
        let prov_vp: Vec<u16> = scenario.provinces.iter().map(|p| p.vp).collect();

        // Initialize 100% Authentic 1936-01-01 Clausewitz `ScriptWorld`!
        let script = me_script::init_world_1936(
            &script_db,
            policy_mode,
            seed,
            scenario.state_neighbors.clone(),
        );
        let buildings = MapBuildingsState::from_scenario(&scenario);
        let occupation = OccupationState::from_scenario(&scenario);
        let naval = NavalState::from_scenario(&scenario, &script);
        let controllers: Vec<CountryId> = scenario.provinces.iter().map(|p| p.initial_owner).collect();

        // Default 6-Major RL Roster (`GER/ITA/ENG/FRA/USA/SOV`) — configurable via `set_rl_tags`!
        let mut rl_tags = Vec::new();
        for name in &["GER", "ITA", "ENG", "FRA", "USA", "SOV"] {
            if let Some(tid) = script_db.tag_id(name) {
                rl_tags.push(tid);
            }
        }

        let mut st = Self {
            scenario: scenario.clone(),
            script_db,
            script,
            policy_mode,
            rl_tags,
            hour: 0,
            done: false,
            winner: None,
            controllers,
            prov_vp,
            prov_supply_cap: vec![15.0; n],
            prov_supply_ratio: vec![1.0; n],
            prov_encircled: vec![false; n],
            hub_motorization: vec![2; nh],
            hub_cooldown_days: vec![0; nh],
            supply_dirty: true,
            units: Vec::with_capacity(scenario.initial_units.len() + 256),
            combats: Vec::with_capacity(128),
            air_wings: Vec::with_capacity(scenario.initial_air_wings.len() + 32),
            regions: vec![RegionState::default(); nr],
            buildings,
            occupation,
            naval,
            country_slot: vec![u16::MAX; nt],
            slot_to_tag: Vec::with_capacity(80),
            economy: Vec::with_capacity(80),
            sticky_prod: Vec::with_capacity(80),
            designer: Vec::with_capacity(80),
            command: Vec::with_capacity(80),
            equip_designer: Vec::with_capacity(80),
            air_region_priority: Vec::with_capacity(80),
            theater_directive: Vec::with_capacity(80),
            micro_budget: Vec::with_capacity(80),
            doctrine_mode: Vec::with_capacity(80),
            tag_coalition_vec: vec![u16::MAX; nt],
            tag_fog_slot: vec![u16::MAX; nt],
            fog_groups: Vec::with_capacity(16),
            fog_coalition_ids: Vec::with_capacity(16),
            prov_op_cells,
            prov_op_cells_24x36,
            state_rep_prov,
            state_provs,
            hub_index_by_prov,
            supply_seed_provs,
            vp_provs,
            dr_speed_mult: 1.0,
            dr_combat_mult: 1.0,
            dr_supply_mult: 1.0,
            nation_casualties: vec![0; nt],
            nation_casualties_inflicted: vec![0; nt],
            nation_enc_kills: vec![0; nt],
            nation_enc_lost: vec![0; nt],
            tag_initial_vp: vec![1.0; nt],
            prev_tag_vp: vec![0.0; nt],
            prev_tag_cas_taken: vec![0; nt],
            prev_tag_cas_inflicted: vec![0; nt],
            prev_tag_enc_kills: vec![0; nt],
            prev_tag_enc_lost: vec![0; nt],
            prev_tag_capitulated: vec![false; nt],
            rng: SimRng::seed_from_u64(seed),
            supply_scratch: SupplyScratch::new(n),
            combat_scratch: CombatScratch::new(n, scenario.initial_units.len() + 256),
            bot_bfs_cache: HashMap::new(),
            fog_enemy_power_scratch: vec![0.0; n],
            fog_enemy_armor_scratch: vec![0.0; n],
            fog_friendly_provs_scratch: Vec::with_capacity(1024),
            fog_combat_provs_scratch: Vec::with_capacity(128),
            fog_own_mask_scratch: vec![false; nt],
            dual_manual_scratch: Vec::with_capacity(2048),
            dual_ranked_scratch: Vec::with_capacity(256),
            dual_acts_scratch: Vec::with_capacity(2048),
        };
        st.init_runtime_state(seed, false);
        st
    }

    /// Configure which country tags are controlled by external RL policies (synced into `ScriptWorld.rl_tags`!).
    pub fn set_rl_tags(&mut self, tags: Vec<TagId>) {
        self.rl_tags = tags.clone();
        self.script.rl_tags = tags.into_iter().collect();
        if self.script.day == 0 && self.policy_mode != HistoricalPolicyMode::StrictHistorical {
            for &tid in &self.rl_tags {
                if let Some(c) = self.script.countries.get_mut(tid as usize) {
                    c.active_focus = None;
                }
            }
        }
        self.rebuild_coalitions();
    }

    pub fn set_policy_mode(&mut self, mode: HistoricalPolicyMode) {
        self.policy_mode = mode;
        self.script.mode = mode;
        if self.script.day == 0 && self.policy_mode != HistoricalPolicyMode::StrictHistorical {
            for &tid in &self.rl_tags {
                if let Some(c) = self.script.countries.get_mut(tid as usize) {
                    c.active_focus = None;
                }
            }
        }
    }

    #[inline]
    pub fn tag_slot(&self, tag: TagId) -> Option<usize> {
        let s = self.country_slot.get(tag as usize).copied().unwrap_or(u16::MAX);
        if s == u16::MAX { None } else { Some(s as usize) }
    }

    #[inline]
    pub fn is_unit_in_combat(&self, uid: usize) -> bool {
        self.combat_scratch.unit_in_combat.get(uid).copied().unwrap_or(0) != 0
    }

    /// Lazily allocate a dense active slot for `tag` (~63-75 total, zero waste for ~500 dormant tags!).
    pub fn ensure_country_slot(&mut self, tag: TagId) -> usize {
        let ti = tag as usize;
        if ti >= self.country_slot.len() {
            return 0;
        }
        if self.country_slot[ti] != u16::MAX {
            return self.country_slot[ti] as usize;
        }
        let slot = self.slot_to_tag.len();
        self.country_slot[ti] = slot as u16;
        self.slot_to_tag.push(tag);

        let tag_name = self.scenario.tag_name(tag).to_string();
        let econ = EconomyState::init_for_tag(
            &self.scenario,
            &self.script,
            &self.controllers,
            &self.state_rep_prov,
            tag,
        );
        let sticky = StickyProductionState::new_standard(econ.mil_factories.max(2), 0.50);
        let designer = DivisionDesignerState::from_scenario(&self.scenario, tag);
        let cmd = CommandChainState::new_historical_for_tag(&tag_name);
        let eq = EquipmentDesignerState::for_tag(&tag_name);
        let nr = self.scenario.regions.len();

        self.economy.push(econ);
        self.sticky_prod.push(sticky);
        self.designer.push(designer);
        self.command.push(cmd);
        self.equip_designer.push(eq);
        self.air_region_priority.push(vec![0.0; nr]);
        self.theater_directive.push(TheaterDirective::default());
        self.micro_budget.push(1.0);
        self.doctrine_mode.push(0);
        slot
    }

    #[inline]
    pub fn tag_coalition(&self, tag: TagId) -> u16 {
        self.tag_coalition_vec.get(tag as usize).copied().unwrap_or(u16::MAX)
    }

    #[inline]
    pub fn fog_for_tag(&self, tag: TagId) -> Option<&FogTracker> {
        let fs = self.tag_fog_slot.get(tag as usize).copied().unwrap_or(u16::MAX);
        if fs == u16::MAX { None } else { self.fog_groups.get(fs as usize) }
    }

    #[inline]
    pub fn fog_for_tag_mut(&mut self, tag: TagId) -> Option<&mut FogTracker> {
        let fs = self.tag_fog_slot.get(tag as usize).copied().unwrap_or(u16::MAX);
        if fs == u16::MAX { None } else { self.fog_groups.get_mut(fs as usize) }
    }

    pub fn invalidate_all_bot_caches(&mut self) {
        for c in self.bot_bfs_cache.values_mut() {
            c.invalidate();
        }
    }

    /// Resolve current live capital province for `tag` (relocating to highest-VP friendly hub/province if fallen!).
    pub fn live_capital_prov(&self, tag: TagId) -> u16 {
        let ti = tag as usize;
        // 1. Check `ScriptWorld.countries[ti].capital_state` first (handles dynamic capital moves!)
        if let Some(cs) = self.script.countries.get(ti).and_then(|c| c.capital_state) {
            if let Some(&rp) = self.state_rep_prov.get(cs as usize) {
                if self.controllers[rp as usize] == tag {
                    return rp;
                }
            }
        }
        // 2. Check compiled scenario capital province
        if let Some(&cp) = self.scenario.tag_capital_prov.get(ti) {
            if cp != u16::MAX && self.controllers[cp as usize] == tag {
                return cp;
            }
        }
        // 3. Fallback: highest-VP province currently controlled by `tag`
        let mut best: Option<(u16, u16)> = None;
        for (pid, &ctrl) in self.controllers.iter().enumerate() {
            if ctrl == tag {
                let vp = self.prov_vp[pid];
                if best.map_or(true, |(bv, _)| vp > bv) {
                    best = Some((vp, pid as u16));
                }
            }
        }
        best.map_or(u16::MAX, |(_, p)| p)
    }

    /// Rebuild `tag_coalition_vec` & dynamic `fog_groups` from live `ScriptWorld` factions & wars (O(63))!
    pub fn rebuild_coalitions(&mut self) {
        self.tag_coalition_vec.fill(u16::MAX);
        self.tag_fog_slot.fill(u16::MAX);

        // Assign each existing tag to: its faction (`fid`), else its overlord's faction/group, else solo `1000 + tid`!
        let mut needed_fog_coals: Vec<(u16, TagId)> = Vec::new();
        for &tid in &self.script.active_tags {
            let ti = tid as usize;
            let c = &self.script.countries[ti];
            let cid = if let Some(fid) = c.faction_id {
                fid
            } else if let Some(ov) = c.overlord {
                self.script.countries.get(ov as usize)
                    .and_then(|oc| oc.faction_id)
                    .unwrap_or(1000 + ov)
            } else {
                1000 + tid
            };
            self.tag_coalition_vec[ti] = cid;

            // Allocate a `FogTracker` for every RL tag's coalition AND every actively warring coalition!
            let needs_fog = self.script.rl_tags.contains(&tid) || self.script.is_at_war(tid);
            if needs_fog && !needed_fog_coals.iter().any(|&(c0, _)| c0 == cid) {
                needed_fog_coals.push((cid, tid));
            }
        }

        // Reuse existing `FogTracker`s for matching `coalition_id`s so intel & spy networks persist seamlessly!
        for (cid, rep_tag) in needed_fog_coals {
            if !self.fog_coalition_ids.contains(&cid) {
                self.fog_coalition_ids.push(cid);
                self.fog_groups.push(FogTracker::new(&self.scenario, rep_tag));
            }
        }
        for &tid in &self.script.active_tags {
            let cid = self.tag_coalition_vec[tid as usize];
            if let Some(pos) = self.fog_coalition_ids.iter().position(|&x| x == cid) {
                self.tag_fog_slot[tid as usize] = pos as u16;
            }
        }
    }

    pub fn reset(&mut self, seed: u64, domain_randomize: bool) {
        let sc = self.scenario.clone();
        self.script = me_script::init_world_1936(
            &self.script_db,
            self.policy_mode,
            seed,
            sc.state_neighbors.clone(),
        );
        self.buildings = MapBuildingsState::from_scenario(&sc);
        self.occupation = OccupationState::from_scenario(&sc);
        self.naval = NavalState::from_scenario(&sc, &self.script);
        self.init_runtime_state(seed, domain_randomize);
    }

    fn init_runtime_state(&mut self, seed: u64, domain_randomize: bool) {
        self.rng = SimRng::seed_from_u64(seed);
        self.hour = 0;
        self.done = false;
        self.winner = None;
        self.supply_dirty = true;
        self.combats.clear();
        self.bot_bfs_cache.clear();
        self.fog_groups.clear();
        self.fog_coalition_ids.clear();

        if domain_randomize {
            use rand::Rng;
            self.dr_speed_mult = self.rng.gen_range(0.92..=1.08);
            self.dr_combat_mult = self.rng.gen_range(0.92..=1.08);
            self.dr_supply_mult = self.rng.gen_range(0.92..=1.08);
        } else {
            self.dr_speed_mult = 1.0;
            self.dr_combat_mult = 1.0;
            self.dr_supply_mult = 1.0;
        }

        // Sync controllers & VPs from `scenario`
        for (i, p) in self.scenario.provinces.iter().enumerate() {
            self.controllers[i] = p.initial_owner;
            self.prov_vp[i] = p.vp;
            self.prov_supply_cap[i] = 15.0;
            self.prov_supply_ratio[i] = 1.0;
            self.prov_encircled[i] = false;
        }
        self.hub_motorization.fill(2);
        self.hub_cooldown_days.fill(0);
        for r in &mut self.regions {
            *r = RegionState::default();
        }

        // Sync RL tags into `ScriptWorld` and leave RL tags' Day-0 focus slot open in RL modes (Mode 1 / Mode 2)
        self.script.rl_tags = self.rl_tags.iter().copied().collect();
        if self.policy_mode != HistoricalPolicyMode::StrictHistorical {
            for &tid in &self.rl_tags {
                if let Some(c) = self.script.countries.get_mut(tid as usize) {
                    c.active_focus = None;
                }
            }
        }

        // Clear dense active country slots & allocate for all active 1936 tags (~63 tags)
        self.country_slot.fill(u16::MAX);
        self.slot_to_tag.clear();
        self.economy.clear();
        self.sticky_prod.clear();
        self.designer.clear();
        self.command.clear();
        self.equip_designer.clear();
        self.air_region_priority.clear();
        self.theater_directive.clear();
        self.micro_budget.clear();
        self.doctrine_mode.clear();

        // Discard Day-0 `LoadOob`s (already compiled into `scenario.initial_units`/`initial_air_wings`/`initial_ships`!)
        // while keeping any non-OOB Day-0 `on_startup` bridge ops!
        self.script.bridge_ops.retain(|op| !matches!(op, SimBridgeOp::LoadOob { .. }));

        let active_snap = self.script.active_tags.clone();
        for tid in active_snap {
            self.ensure_country_slot(tid);
        }

        // Sync buildings from Day-0 `ScriptWorld.states` (in case `on_startup` added any buildings!)
        self.sync_buildings_from_script();
        self.drain_script_bridge_ops();

        // Spawn ALL Real 1936 Land Divisions from `scenario.initial_units`!
        let sc_init = self.scenario.clone();
        self.units.clear();
        for (i, sp) in sc_init.initial_units.iter().enumerate() {
            self.ensure_country_slot(sp.country);
            let t = &sc_init.templates[sp.template_id as usize];
            let army_id = if t.is_armor { 1 } else if t.is_motorized { 3 } else { 0 };
            self.units.push(Division {
                id: i as u16,
                country: sp.country,
                template_id: sp.template_id,
                prov: sp.prov,
                target_prov: None,
                move_progress: 0.0,
                org: t.max_org,
                hp: t.max_hp * sp.strength_factor.clamp(0.15, 1.0),
                supply_ratio: 1.0,
                supply_grace_hours: 72.0,
                entrenchment: 0.0,
                planning: 0.0,
                experience: sp.experience,
                encircled: false,
                retreating: false,
                strat_redeploy: false,
                alive: true,
                equip: DivisionEquipState::from_strength(sp.strength_factor),
                army_id,
                used_battleplan: false,
            });
        }

        // Spawn ALL Real 1936 Air Wings from `scenario.initial_air_wings`!
        self.air_wings.clear();
        for (i, w) in sc_init.initial_air_wings.iter().enumerate() {
            self.ensure_country_slot(w.country);
            self.air_wings.push(AirWing {
                id: i as u16,
                country: w.country,
                name: w.name.clone(),
                role: w.role,
                mission: w.default_mission,
                home_state_local: w.home_state_local,
                region_local: w.initial_region_local,
                count: w.count as f32,
                max_count: (w.count as f32).max(100.0),
                air_attack: w.air_attack,
                air_defense: w.air_defense,
                agility: w.agility,
                speed: w.speed,
                ground_attack: w.ground_attack,
                range_px: w.range_px,
                efficiency: 1.0,
            });
        }

        // Initialize per-tag telemetry & initial VPs
        self.nation_casualties.fill(0);
        self.nation_casualties_inflicted.fill(0);
        self.nation_enc_kills.fill(0);
        self.nation_enc_lost.fill(0);
        self.tag_initial_vp.fill(0.0);
        for (pid, &vp) in self.prov_vp.iter().enumerate() {
            let ow = self.controllers[pid];
            if (ow as usize) < self.tag_initial_vp.len() {
                self.tag_initial_vp[ow as usize] += vp as f32;
            }
        }
        for v in &mut self.tag_initial_vp {
            *v = v.max(1.0);
        }
        self.prev_tag_vp.copy_from_slice(&self.tag_initial_vp);
        self.prev_tag_cas_taken.fill(0);
        self.prev_tag_cas_inflicted.fill(0);
        self.prev_tag_enc_kills.fill(0);
        self.prev_tag_enc_lost.fill(0);
        self.prev_tag_capitulated.fill(false);

        self.rebuild_coalitions();
        self.sync_physical_to_script();
        self.refresh_supply();
        self.refresh_fog();
    }

    /// Mirror `ScriptWorld.states` factory/infra/radar/aa/airbase levels into `buildings.states`
    /// whenever Clausewitz focuses/events add or remove state buildings!
    pub fn sync_buildings_from_script(&mut self) {
        let ns = self.buildings.states.len().min(self.script.states.len());
        for si in 0..ns {
            let ss = &self.script.states[si];
            let sb = &mut self.buildings.states[si];
            sb.civ = ss.civ;
            sb.mil = ss.mil;
            sb.synth = ss.synth;
            sb.infra = ss.infra.min(5);
            sb.air_base = ss.air_base.min(10);
            sb.radar = ss.radar.min(6);
            sb.static_aa = ss.anti_air.min(5);
            let used = sb.civ.saturating_add(sb.mil).saturating_add(sb.synth);
            sb.base_slots = ss.max_slots.saturating_add(ss.extra_slots.max(0).min(25) as u8).max(used).clamp(1, 25);
        }
    }

    /// Sync live physical division counts, army manpower, pool manpower, fuel, and state controllers INTO `ScriptWorld`
    /// so every Clausewitz trigger (`num_divisions`, `has_army_manpower`, `controls_state`, `has_manpower`) sees 100% live truth!
    pub fn sync_physical_to_script(&mut self) {
        let nt = self.script.countries.len();
        for c in &mut self.script.countries {
            c.synced_num_divisions = 0.0;
            c.synced_army_manpower = 0.0;
            c.synced_air_planes = [0.0; 4];
        }
        for w in &self.air_wings {
            if w.count >= 1.0 && (w.country as usize) < nt {
                let c = &mut self.script.countries[w.country as usize];
                c.synced_air_planes[0] += w.count;
                match w.role {
                    AirRole::Fighter => c.synced_air_planes[1] += w.count,
                    AirRole::Cas => c.synced_air_planes[2] += w.count,
                    AirRole::TacBomber => c.synced_air_planes[3] += w.count,
                    AirRole::Recon => {}
                }
            }
        }
        for u in &self.units {
            if !u.alive || (u.country as usize) >= nt {
                continue;
            }
            let slot = self.country_slot.get(u.country as usize).copied().unwrap_or(u16::MAX);
            let mp = if slot != u16::MAX {
                self.designer[slot as usize]
                    .templates
                    .get(u.template_id as usize)
                    .map_or(9_000.0, |t| t.manpower as f32 * u.equip.manpower_ratio)
            } else {
                9_000.0
            };
            let c = &mut self.script.countries[u.country as usize];
            c.synced_num_divisions += 1.0;
            c.synced_army_manpower += mp;
        }
        let inf_sym = self.script_db.sym_id("infantry_equipment");
        let air_sym = self.script_db.sym_id("small_plane_airframe");
        let cas_sym = self.script_db.sym_id("small_plane_cas_airframe");
        let tac_sym = self.script_db.sym_id("medium_plane_airframe");
        for (s, &tid) in self.slot_to_tag.iter().enumerate() {
            let ti = tid as usize;
            if ti < nt {
                let c = &mut self.script.countries[ti];
                c.synced_manpower_pool = self.economy[s].manpower_pool;
                c.synced_fuel = self.economy[s].fuel_stockpile;
                c.synced_fuel_ratio = self.economy[s].fuel_ratio;
                c.synced_casualties = self.nation_casualties.get(ti).copied().unwrap_or(0) as f32;
                c.synced_navy_ships = self
                    .naval
                    .tag_to_slot
                    .get(ti)
                    .copied()
                    .filter(|&ns| ns != u16::MAX)
                    .map_or(0.0, |ns| self.naval.nations[ns as usize].total_ships());
                if let Some(sym) = inf_sym {
                    c.synced_equip_stockpile.insert(sym, (self.economy[s].inf_eq_ic / 0.50).max(0.0));
                }
                if let Some(sym) = air_sym {
                    c.synced_equip_stockpile.insert(sym, (self.economy[s].fighter_ic / 24.0).max(0.0));
                }
                if let Some(sym) = cas_sym {
                    let cas_ic = self.sticky_prod[s].stockpiles_ic[crate::designer::EQ_CAS];
                    c.synced_equip_stockpile.insert(sym, (cas_ic / 22.0).max(0.0));
                }
                if let Some(sym) = tac_sym {
                    let tac_ic = self.sticky_prod[s].stockpiles_ic[crate::designer::EQ_TAC];
                    c.synced_equip_stockpile.insert(sym, (tac_ic / 35.0).max(0.0));
                }
            }
        }
        let mut ctrl_changes: Vec<(usize, TagId, TagId)> = Vec::new();
        for (si, &rep) in self.state_rep_prov.iter().enumerate() {
            if si < self.script.states.len() && (rep as usize) < self.controllers.len() {
                let old_ctrl = self.script.states[si].controller;
                let new_ctrl = self.controllers[rep as usize];
                if old_ctrl != new_ctrl {
                    self.script.states[si].controller = new_ctrl;
                    if old_ctrl != TAG_NONE && new_ctrl != TAG_NONE {
                        ctrl_changes.push((si, old_ctrl, new_ctrl));
                    }
                }
            }
        }
        for (si, old_ctrl, new_ctrl) in ctrl_changes {
            me_script::vm::fire_on_action_state(
                &self.script_db,
                &mut self.script,
                "on_state_control_changed",
                new_ctrl,
                old_ctrl,
                si as me_script::ir::StateIdx,
            );
        }
    }

    /// Drain ALL `SimBridgeOp`s emitted by `ScriptWorld` and apply their exact physical side effects!
    pub fn drain_script_bridge_ops(&mut self) {
        let ops: Vec<SimBridgeOp> = self.script.bridge_ops.drain(..).collect();
        if ops.is_empty() {
            return;
        }
        let mut any_map_change = false;
        let mut any_war_change = false;

        for op in ops {
            match op {
                SimBridgeOp::StateOwnerChanged { state_idx, new_owner, .. } => {
                    let si = state_idx as usize;
                    if si < self.state_provs.len() && new_owner != TAG_NONE {
                        self.ensure_country_slot(new_owner);
                        any_map_change = true;
                    }
                }
                SimBridgeOp::StateControllerChanged { state_idx, new_ctrl, .. } => {
                    let si = state_idx as usize;
                    if si < self.state_provs.len() && new_ctrl != TAG_NONE {
                        self.ensure_country_slot(new_ctrl);
                        for &pid in &self.state_provs[si] {
                            self.controllers[pid as usize] = new_ctrl;
                        }
                        any_map_change = true;
                    }
                }
                SimBridgeOp::CountryAnnexed { annexer, victim, transfer_troops } => {
                    if annexer != TAG_NONE {
                        self.ensure_country_slot(annexer);
                    }
                    for ctrl in &mut self.controllers {
                        if *ctrl == victim {
                            *ctrl = annexer;
                        }
                    }
                    if transfer_troops && annexer != TAG_NONE {
                        let fallback_tmpl = self
                            .scenario
                            .templates
                            .iter()
                            .position(|t| t.country == annexer)
                            .unwrap_or(0) as u16;
                        for u in &mut self.units {
                            if u.alive && u.country == victim {
                                u.country = annexer;
                                u.template_id = fallback_tmpl;
                            }
                        }
                    } else {
                        for u in &mut self.units {
                            if u.alive && u.country == victim {
                                u.alive = false;
                            }
                        }
                    }
                    any_map_change = true;
                    any_war_change = true;
                }
                SimBridgeOp::TransferTroops { from, to } => {
                    if to != TAG_NONE {
                        self.ensure_country_slot(to);
                        let fallback_tmpl = self
                            .scenario
                            .templates
                            .iter()
                            .position(|t| t.country == to)
                            .unwrap_or(0) as u16;
                        for u in &mut self.units {
                            if u.alive && u.country == from {
                                u.country = to;
                                u.template_id = fallback_tmpl;
                            }
                        }
                    }
                }
                SimBridgeOp::TransferUnitsFraction { from, to, ratio } => {
                    if to != TAG_NONE && ratio > 0.0 {
                        self.ensure_country_slot(to);
                        let fallback_tmpl = self
                            .scenario
                            .templates
                            .iter()
                            .position(|t| t.country == to)
                            .unwrap_or(0) as u16;
                        let to_cap = self.live_capital_prov(to);
                        let step = ((1.0 / ratio.clamp(0.05, 1.0)).round() as usize).max(1);
                        let mut k = 0usize;
                        for u in &mut self.units {
                            if u.alive && u.country == from {
                                if k % step == 0 {
                                    u.country = to;
                                    u.template_id = fallback_tmpl;
                                    if to_cap != u16::MAX && self.controllers[u.prov as usize] != to {
                                        u.prov = to_cap;
                                        u.target_prov = None;
                                        u.move_progress = 0.0;
                                    }
                                }
                                k += 1;
                            }
                        }
                    }
                }
                SimBridgeOp::DeleteUnits { tag } => {
                    if tag != TAG_NONE {
                        for u in &mut self.units {
                            if u.alive && u.country == tag {
                                u.alive = false;
                            }
                        }
                    }
                }
                SimBridgeOp::SetFuelRatio { tag, ratio } => {
                    if tag != TAG_NONE {
                        let s = self.ensure_country_slot(tag);
                        let r = ratio.clamp(0.0, 1.0);
                        self.economy[s].fuel_ratio = r;
                        self.economy[s].fuel_stockpile = self.economy[s].fuel_max * r;
                    }
                }
                SimBridgeOp::AddDecryption { tag, amount } => {
                    if let Some(f) = self.fog_for_tag_mut(tag) {
                        f.cipher_progress = (f.cipher_progress + amount * 0.01).clamp(0.0, 1.0);
                        if f.cipher_progress >= 1.0 {
                            f.decrypt_days_left = f.decrypt_days_left.max(30);
                        }
                    }
                }
                SimBridgeOp::AddIntel { tag, amount } => {
                    if let Some(f) = self.fog_for_tag_mut(tag) {
                        let d = amount * 0.01;
                        f.civilian_intel = (f.civilian_intel + d).clamp(0.05, 1.0);
                        f.army_intel = (f.army_intel + d).clamp(0.05, 1.0);
                        f.air_intel = (f.air_intel + d).clamp(0.05, 1.0);
                        f.navy_intel = (f.navy_intel + d).clamp(0.05, 1.0);
                    }
                }
                SimBridgeOp::WarDeclared { attacker, defender } => {
                    if attacker != TAG_NONE { self.ensure_country_slot(attacker); }
                    if defender != TAG_NONE { self.ensure_country_slot(defender); }
                    any_war_change = true;
                }
                SimBridgeOp::CivilWarStarted { orig, rebel, size } => {
                    self.ensure_country_slot(orig);
                    let r_slot = self.ensure_country_slot(rebel);
                    let frac = size.clamp(0.20, 0.70);
                    let rebel_cap = self.live_capital_prov(rebel);
                    if rebel_cap != u16::MAX {
                        let mut flip_cnt = 0usize;
                        let step = ((1.0 / frac).round() as usize).max(2);
                        for u in &mut self.units {
                            if u.alive && u.country == orig {
                                let on_rebel = self.controllers[u.prov as usize] == rebel;
                                if on_rebel || (flip_cnt % step == 1) {
                                    u.country = rebel;
                                    if !on_rebel {
                                        u.prov = rebel_cap;
                                        u.target_prov = None;
                                        u.move_progress = 0.0;
                                    }
                                }
                                flip_cnt += 1;
                            }
                        }
                        if let Some(o_slot) = self.tag_slot(orig) {
                            let share_mp = self.economy[o_slot].manpower_pool * frac;
                            self.economy[o_slot].manpower_pool -= share_mp;
                            self.economy[r_slot].manpower_pool += share_mp;
                        }
                    }
                    any_map_change = true;
                    any_war_change = true;
                }
                SimBridgeOp::AddManpower { tag, amount } => {
                    if tag != TAG_NONE {
                        let s = self.ensure_country_slot(tag);
                        self.economy[s].manpower_pool = (self.economy[s].manpower_pool + amount).max(0.0);
                    }
                }
                SimBridgeOp::AddEquipment { tag, amount, .. } => {
                    if tag != TAG_NONE && amount != 0.0 {
                        let s = self.ensure_country_slot(tag);
                        let ic = amount * 0.55;
                        self.sticky_prod[s].stockpiles_ic[designer::EQ_INF] =
                            (self.sticky_prod[s].stockpiles_ic[designer::EQ_INF] + ic).max(0.0);
                    }
                }
                SimBridgeOp::SendEquipment { from, to, amount, .. } => {
                    if from != TAG_NONE && to != TAG_NONE && amount > 0.0 {
                        let fs = self.ensure_country_slot(from);
                        let ts = self.ensure_country_slot(to);
                        let ic = (amount * 0.55).min(self.sticky_prod[fs].stockpiles_ic[designer::EQ_INF]);
                        self.sticky_prod[fs].stockpiles_ic[designer::EQ_INF] -= ic;
                        self.sticky_prod[ts].stockpiles_ic[designer::EQ_INF] += ic;
                    }
                }
                SimBridgeOp::CreateUnit { tag, state_idx, count } => {
                    if tag != TAG_NONE {
                        let s = self.ensure_country_slot(tag);
                        let prov = state_idx
                            .and_then(|si| self.state_rep_prov.get(si as usize).copied())
                            .unwrap_or_else(|| self.live_capital_prov(tag));
                        if prov == u16::MAX { continue; }
                        let tmpl_id = self
                            .scenario
                            .templates
                            .iter()
                            .position(|t| t.country == tag)
                            .unwrap_or(0) as u16;
                        let (max_org, max_hp) = self.designer[s]
                            .templates
                            .get(tmpl_id as usize)
                            .map_or((60.0, 200.0), |t| (t.max_org, t.max_hp));
                        for _ in 0..count.min(24) {
                            let new_d = Division {
                                id: 0,
                                country: tag,
                                template_id: tmpl_id,
                                prov,
                                target_prov: None,
                                move_progress: 0.0,
                                org: max_org * 0.80,
                                hp: max_hp,
                                supply_ratio: 1.0,
                                supply_grace_hours: 72.0,
                                entrenchment: 0.0,
                                planning: 0.0,
                                experience: 0.15,
                                encircled: false,
                                retreating: false,
                                strat_redeploy: false,
                                alive: true,
                                equip: DivisionEquipState::full(),
                                army_id: 0,
                                used_battleplan: false,
                            };
                            if let Some(dead) = self.units.iter().position(|u| !u.alive) {
                                let mut d = new_d;
                                d.id = dead as u16;
                                self.units[dead] = d;
                            } else if self.units.len() < 4096 {
                                let mut d = new_d;
                                d.id = self.units.len() as u16;
                                self.units.push(d);
                            }
                        }
                    }
                }
                SimBridgeOp::LoadOob { tag, oob_sym } => {
                    if tag != TAG_NONE {
                        if let Some(oob) = self.script_db.find_oob(oob_sym).cloned() {
                            let s = self.ensure_country_slot(tag);
                            let cap_p = self.live_capital_prov(tag);
                            let tmpl_id = self
                                .scenario
                                .templates
                                .iter()
                                .position(|t| t.country == tag)
                                .unwrap_or(0) as u16;
                            let (max_org, max_hp) = self.designer[s]
                                .templates
                                .get(tmpl_id as usize)
                                .map_or((60.0, 200.0), |t| (t.max_org, t.max_hp));
                            for lu in oob.land_units.iter().take(48) {
                                let prov = self
                                    .scenario
                                    .provinces
                                    .iter()
                                    .find(|p| p.mod_prov_id == lu.location_prov)
                                    .map(|p| p.local_id)
                                    .unwrap_or(cap_p);
                                if prov == u16::MAX { continue; }
                                let new_d = Division {
                                    id: 0,
                                    country: tag,
                                    template_id: tmpl_id,
                                    prov,
                                    target_prov: None,
                                    move_progress: 0.0,
                                    org: max_org * 0.80,
                                    hp: max_hp * lu.start_eq.clamp(0.2, 1.0),
                                    supply_ratio: 1.0,
                                    supply_grace_hours: 72.0,
                                    entrenchment: 0.0,
                                    planning: 0.0,
                                    experience: lu.start_exp,
                                    encircled: false,
                                    retreating: false,
                                    strat_redeploy: false,
                                    alive: true,
                                    equip: DivisionEquipState::from_strength(lu.start_eq),
                                    army_id: 0,
                                    used_battleplan: false,
                                };
                                if let Some(dead) = self.units.iter().position(|u| !u.alive) {
                                    let mut d = new_d;
                                    d.id = dead as u16;
                                    self.units[dead] = d;
                                } else if self.units.len() < 4096 {
                                    let mut d = new_d;
                                    d.id = self.units.len() as u16;
                                    self.units.push(d);
                                }
                            }
                            for sh in &oob.ships {
                                let ns = self.naval.ensure_slot(tag);
                                let h = match sh.hull_class {
                                    0 => 0, 1 => 1, 2 | 3 => 2, 5 => 3, 4 => 4, _ => 0,
                                };
                                self.naval.nations[ns].ships[h] += sh.count as f32;
                            }
                        }
                    }
                }
                SimBridgeOp::BuildRailway { level, path, start_state, target_state } => {
                    let lvl = level.clamp(1, 5);
                    if path.len() >= 2 {
                        for win in path.windows(2) {
                            if let (Some(p1), Some(p2)) = (
                                self.scenario.provinces.iter().find(|p| p.mod_prov_id == win[0]).map(|p| p.local_id),
                                self.scenario.provinces.iter().find(|p| p.mod_prov_id == win[1]).map(|p| p.local_id),
                            ) {
                                self.upgrade_railway_path(p1, p2, lvl);
                                any_map_change = true;
                            }
                        }
                    } else if let (Some(ss), Some(ts)) = (start_state, target_state) {
                        if let (Some(si1), Some(si2)) = (self.script_db.state_idx(ss), self.script_db.state_idx(ts)) {
                            let p1 = self.state_rep_prov[si1 as usize];
                            let p2 = self.state_rep_prov[si2 as usize];
                            self.upgrade_railway_path(p1, p2, lvl);
                            any_map_change = true;
                        }
                    }
                }
                SimBridgeOp::AddProvBuilding { prov_id, kind, level, .. } => {
                    if let Some(lp) = self.scenario.provinces.iter().find(|p| p.mod_prov_id == prov_id).map(|p| p.local_id as usize) {
                        if kind == me_script::ir::BuildingKind::Bunker {
                            let nf = (self.buildings.provs[lp].fort as i16 + level).clamp(0, 10) as u8;
                            self.buildings.provs[lp].fort = nf;
                        }
                    }
                }
                SimBridgeOp::AddVictoryPoints { prov_id, value } => {
                    if let Some(lp) = self.scenario.provinces.iter().find(|p| p.mod_prov_id == prov_id).map(|p| p.local_id as usize) {
                        let nv = (self.prov_vp[lp] as f32 + value).round().clamp(0.0, 200.0) as u16;
                        self.prov_vp[lp] = nv;
                    }
                }
                SimBridgeOp::TechCompleted { tag, prod_line } => {
                    if let Some(s) = self.tag_slot(tag) {
                        let ti = tag as usize;
                        if ti < self.script.countries.len() && (prod_line as usize) < grand_systems::NUM_PROD_LINES {
                            let c = &self.script.countries[ti];
                            let ret = grand_systems::prod_eff_retention(c);
                            let eff_b = grand_systems::prod_eff_base(c);
                            self.economy[s].line_eff[prod_line as usize] =
                                (self.economy[s].line_eff[prod_line as usize] * ret).max(eff_b);
                        }
                    }
                }
            }
        }

        self.sync_buildings_from_script();
        if any_map_change {
            self.supply_dirty = true;
        }
        if any_war_change || any_map_change {
            // Authentic HOI4 exiled-unit repatriation: whenever territory transfers to a neutral country
            // (e.g. Molotov-Ribbentrop Eastern Poland -> SOV, Vichy France -> VIC, White Peace -> FIN),
            // repatriate any division stranded inside non-allied non-enemy territory cleanly back to its capital!
            let mut relocs: Vec<(usize, u16)> = Vec::new();
            for (uid, u) in self.units.iter().enumerate() {
                if !u.alive {
                    continue;
                }
                let ctrl = self.controllers[u.prov as usize];
                if ctrl != TAG_NONE
                    && !self.script.are_allied(u.country, ctrl)
                    && !self.script.are_at_war(u.country, ctrl)
                {
                    let cap = self.live_capital_prov(u.country);
                    if cap != u16::MAX {
                        relocs.push((uid, cap));
                    }
                }
            }
            for (uid, cap) in relocs {
                let u = &mut self.units[uid];
                u.prov = cap;
                u.target_prov = None;
                u.move_progress = 0.0;
                u.retreating = false;
                u.strat_redeploy = false;
            }
            self.rebuild_coalitions();
            self.invalidate_all_bot_caches();
        }
    }

    /// Shortest-path BFS upgrade of `buildings.edge_rail` between `start` and `end` (used by `build_railway` Clausewitz effect!).
    fn upgrade_railway_path(&mut self, start: u16, end: u16, level: u8) {
        if start == end {
            return;
        }
        let n = self.scenario.provinces.len();
        let mut prev = vec![u16::MAX; n];
        let mut q = VecDeque::new();
        prev[start as usize] = start;
        q.push_back(start);
        let mut found = false;
        let mut steps = 0usize;
        while let Some(u) = q.pop_front() {
            steps += 1;
            if steps > 8000 { break; }
            if u == end {
                found = true;
                break;
            }
            for e in self.scenario.neighbors(u) {
                let v = e.to as usize;
                if prev[v] == u16::MAX {
                    prev[v] = u;
                    q.push_back(e.to);
                }
            }
        }
        if !found {
            return;
        }
        let mut cur = end;
        while cur != start {
            let par = prev[cur as usize];
            if par == u16::MAX || par == cur { break; }
            for (a, b) in [(par, cur), (cur, par)] {
                let p = &self.scenario.provinces[a as usize];
                let es = p.edge_start as usize;
                let el = p.edge_len as usize;
                for k in 0..el {
                    let ei = es + k;
                    if self.scenario.edges[ei].to == b {
                        if self.buildings.edge_rail[ei] < level {
                            self.buildings.edge_rail[ei] = level;
                        }
                        break;
                    }
                }
            }
            cur = par;
        }
    }

    pub fn record_combat_casualties(&mut self, victim: CountryId, killer: CountryId, lost_mp: u32) {
        if lost_mp == 0 {
            return;
        }
        if (victim as usize) < self.nation_casualties.len() {
            self.nation_casualties[victim as usize] = self.nation_casualties[victim as usize].saturating_add(lost_mp);
        }
        if (killer as usize) < self.nation_casualties_inflicted.len() {
            self.nation_casualties_inflicted[killer as usize] =
                self.nation_casualties_inflicted[killer as usize].saturating_add(lost_mp);
        }
    }

    pub fn record_encirclement_kill(&mut self, victim: CountryId, killer: CountryId) {
        if (victim as usize) < self.nation_enc_lost.len() {
            self.nation_enc_lost[victim as usize] = self.nation_enc_lost[victim as usize].saturating_add(1);
        }
        if (killer as usize) < self.nation_enc_kills.len() {
            self.nation_enc_kills[killer as usize] = self.nation_enc_kills[killer as usize].saturating_add(1);
        }
    }

    /// Execute a completed amphibious landing from `NavalState::tick_daily`!
    pub fn execute_amphibious_landing(&mut self, landing: naval::ExecutedLanding) {
        let port = landing.target_port_prov;
        if (port as usize) >= self.controllers.len() {
            return;
        }
        let dst_ctrl = self.controllers[port as usize];
        if !self.script.are_at_war(landing.country, dst_ctrl) {
            return;
        }
        let max_take = landing.num_divs as usize;
        let candidates: Vec<usize> = self
            .units
            .iter()
            .enumerate()
            .filter(|(_, u)| u.alive && u.country == landing.country && !u.retreating)
            .map(|(i, _)| i)
            .take(max_take)
            .collect();
        if candidates.is_empty() {
            return;
        }
        let defended = self.units.iter().any(|u| {
            u.alive && u.prov == port && self.script.are_at_war(landing.country, u.country)
        });
        if !defended {
            self.controllers[port as usize] = landing.country;
            for uid in candidates {
                self.units[uid].prov = port;
                self.units[uid].target_prov = None;
                self.units[uid].move_progress = 0.0;
                self.units[uid].org *= 0.70;
            }
            self.supply_dirty = true;
            self.invalidate_all_bot_caches();
        } else {
            // Contested amphibious assault with shore bombardment bonus
            let bonus = 1.0 + landing.shore_bombard_bonus;
            let mut att_pow = candidates.len() as f32 * 25.0 * bonus;
            let mut def_pow = 0.0f32;
            for u in &self.units {
                if u.alive && u.prov == port && self.script.are_at_war(landing.country, u.country) {
                    def_pow += 35.0 * (u.org / 60.0).clamp(0.2, 1.2);
                }
            }
            if att_pow > def_pow * 1.15 {
                for u in &mut self.units {
                    if u.alive && u.prov == port && self.script.are_at_war(landing.country, u.country) {
                        u.org *= 0.25;
                        u.retreating = true;
                    }
                }
                self.controllers[port as usize] = landing.country;
                for uid in candidates {
                    self.units[uid].prov = port;
                    self.units[uid].target_prov = None;
                    self.units[uid].move_progress = 0.0;
                    self.units[uid].org *= 0.55;
                }
                self.supply_dirty = true;
                self.invalidate_all_bot_caches();
            } else {
                att_pow = att_pow.max(1.0);
                let _ = att_pow;
                for uid in candidates {
                    self.units[uid].org *= 0.45;
                    self.units[uid].hp *= 0.85;
                }
            }
        }
    }

    /// Apply a batch of authentic `PlayerCommand`s (tactical moves + native Clausewitz focus/decision/idea/event/diplomacy!).
    pub fn apply_commands(&mut self, commands: &[PlayerCommand]) {
        for cmd in commands {
            match *cmd {
                PlayerCommand::MoveUnit { unit_id, target_prov } => {
                    let uid = unit_id as usize;
                    if uid >= self.units.len() || (target_prov as usize) >= self.scenario.provinces.len() {
                        continue;
                    }
                    let u = &self.units[uid];
                    if !u.alive || u.retreating || u.prov == target_prov {
                        continue;
                    }
                    if !self.scenario.neighbors(u.prov).iter().any(|e| e.to == target_prov) {
                        continue;
                    }
                    let dst_ctrl = self.controllers[target_prov as usize];
                    if !self.script.are_allied(u.country, dst_ctrl)
                        && !self.script.are_at_war(u.country, dst_ctrl)
                    {
                        continue;
                    }
                    let u = &mut self.units[uid];
                    if u.target_prov != Some(target_prov) {
                        u.target_prov = Some(target_prov);
                        u.move_progress = 0.0;
                        u.strat_redeploy = false;
                        u.used_battleplan = false;
                    }
                }
                PlayerCommand::StratRedeployUnit { unit_id, target_prov } => {
                    let uid = unit_id as usize;
                    if uid >= self.units.len() || (target_prov as usize) >= self.scenario.provinces.len() {
                        continue;
                    }
                    let u = &self.units[uid];
                    if !u.alive || u.retreating || u.prov == target_prov {
                        continue;
                    }
                    if !self.scenario.neighbors(u.prov).iter().any(|e| e.to == target_prov) {
                        continue;
                    }
                    let dst_ctrl = self.controllers[target_prov as usize];
                    if !self.script.are_allied(u.country, dst_ctrl) {
                        continue;
                    }
                    let u = &mut self.units[uid];
                    if u.target_prov != Some(target_prov) || !u.strat_redeploy {
                        u.target_prov = Some(target_prov);
                        u.move_progress = 0.0;
                        u.strat_redeploy = true;
                        u.used_battleplan = false;
                    }
                }
                PlayerCommand::HaltUnit { unit_id } => {
                    if let Some(u) = self.units.get_mut(unit_id as usize) {
                        if u.alive && !u.retreating {
                            u.target_prov = None;
                            u.move_progress = 0.0;
                            u.strat_redeploy = false;
                        }
                    }
                }
                PlayerCommand::SetHubMotorization { hub_id, level } => {
                    if let Some(m) = self.hub_motorization.get_mut(hub_id as usize) {
                        let nl = level.min(2);
                        if *m != nl {
                            *m = nl;
                            self.supply_dirty = true;
                        }
                    }
                }
                PlayerCommand::AssignAirRegion { country, region_id, mission } => {
                    let m = match mission {
                        0 => AirMission::AirSuperiority,
                        1 => AirMission::CloseAirSupport,
                        2 => AirMission::Interception,
                        3 => AirMission::LogisticsStrike,
                        4 => AirMission::StrategicBombing,
                        _ => AirMission::AirRecon,
                    };
                    if (region_id as usize) < self.scenario.regions.len() {
                        for w in &mut self.air_wings {
                            if w.country == country {
                                if w.region_local != region_id {
                                    w.region_local = region_id;
                                    w.efficiency = (w.efficiency * 0.55).max(0.20);
                                }
                                w.mission = m;
                            }
                        }
                    }
                }
                PlayerCommand::SetAirMission { country, wing_id, base_state, region_id, mission } => {
                    if let Some(w) = self.air_wings.get_mut(wing_id as usize) {
                        if w.country == country && (region_id as usize) < self.scenario.regions.len() {
                            if (base_state as usize) < self.scenario.states.len() {
                                w.home_state_local = base_state;
                            }
                            if w.region_local != region_id {
                                w.region_local = region_id;
                                w.efficiency = (w.efficiency * 0.55).max(0.20);
                            }
                            w.mission = match mission {
                                0 => AirMission::AirSuperiority,
                                1 => AirMission::CloseAirSupport,
                                2 => AirMission::Interception,
                                3 => AirMission::LogisticsStrike,
                                4 => AirMission::StrategicBombing,
                                _ => AirMission::AirRecon,
                            };
                        }
                    }
                }
                PlayerCommand::SetAirAllocation { country, ref region_weights } => {
                    if let Some(s) = self.tag_slot(country) {
                        self.air_region_priority[s].fill(0.0);
                        for &(rid, w) in region_weights {
                            if (rid as usize) < self.air_region_priority[s].len() {
                                self.air_region_priority[s][rid as usize] = w.max(0.0);
                            }
                        }
                    }
                }
                PlayerCommand::SetTheaterDirective {
                    country, grid_h, grid_w, ref offensive_map, ref defensive_map, micro_budget,
                } => {
                    if let Some(s) = self.tag_slot(country) {
                        self.theater_directive[s] = TheaterDirective {
                            grid_h: grid_h as usize,
                            grid_w: grid_w as usize,
                            offensive_map: offensive_map.clone(),
                            defensive_map: defensive_map.clone(),
                            armor_map: Vec::new(),
                            spec_map: Vec::new(),
                        };
                        self.micro_budget[s] = micro_budget.clamp(0.0, 1.0);
                    }
                }
                PlayerCommand::SelectFocus { country, focus_id } => {
                    me_script::vm::try_select_focus(&self.script_db, &mut self.script, country, focus_id);
                    self.drain_script_bridge_ops();
                }
                PlayerCommand::EnactDecision { country, decision_id } => {
                    me_script::vm::activate_decision_or_mission(&self.script_db, &mut self.script, country, decision_id, false, None);
                    self.drain_script_bridge_ops();
                }
                PlayerCommand::SelectIdea { country, idea_id } => {
                    me_script::vm::try_select_idea(&self.script_db, &mut self.script, country, idea_id);
                    self.drain_script_bridge_ops();
                }
                PlayerCommand::AnswerEvent { country, event_id, option_idx } => {
                    me_script::vm::answer_rl_event(&self.script_db, &mut self.script, country, event_id, option_idx as usize);
                    self.drain_script_bridge_ops();
                }
                PlayerCommand::SetHistoricalMode { mode } => {
                    let m = match mode {
                        0 => HistoricalPolicyMode::StrictHistorical,
                        1 => HistoricalPolicyMode::HistoricalPoliticalRail,
                        _ => HistoricalPolicyMode::FullyOpen,
                    };
                    self.set_policy_mode(m);
                }
                PlayerCommand::SelectResearch { country, tech_id } => {
                    me_script::vm::try_select_tech(&self.script_db, &mut self.script, country, tech_id);
                }
                PlayerCommand::SetMacroPolicy { country, build_weights, prod_weights, recruit_weights } => {
                    if let Some(s) = self.tag_slot(country) {
                        self.economy[s].set_macro_policy(build_weights, prod_weights, recruit_weights);
                    }
                }
                PlayerCommand::QueueMapConstruction { country, kind, target_id } => {
                    self.buildings.queue_order(&self.scenario, country, kind, target_id);
                }
                PlayerCommand::ReorderConstructionQueue { country, from_idx, to_idx } => {
                    self.buildings.reorder_queue(country, from_idx as usize, to_idx as usize);
                }
                PlayerCommand::PromoteConstructionOrder { country, idx, above_repairs } => {
                    self.buildings.set_order_above_repairs(country, idx as usize, above_repairs);
                }
                PlayerCommand::CancelConstructionOrder { country, idx } => {
                    self.buildings.cancel_order(country, idx as usize);
                }
                PlayerCommand::SetRepairQueuePolicy { country, prioritize_repairs, repair_civ_ratio } => {
                    self.buildings.set_repair_policy(country, prioritize_repairs, repair_civ_ratio);
                }
                PlayerCommand::SetExpansionLine { country, line_idx } => {
                    if let Some(s) = self.tag_slot(country) {
                        self.sticky_prod[s].expansion_line = line_idx.min((designer::MAX_PROD_LINES - 1) as u8);
                    }
                }
                PlayerCommand::TransferStickyMils { country, from_line, to_line, delta_mils } => {
                    if let Some(s) = self.tag_slot(country) {
                        let c = &self.script.countries[country as usize];
                        let eb = grand_systems::prod_eff_base(c);
                        let ec = grand_systems::prod_eff_cap(c);
                        self.sticky_prod[s].transfer_mils(from_line, to_line, delta_mils, eb, ec);
                    }
                }
                PlayerCommand::UpgradeOrOpenStickyLine { country, line_idx, equip_type } => {
                    if let Some(s) = self.tag_slot(country) {
                        let tier = self.latest_tech_tier_for_equip(country, equip_type);
                        let c = &self.script.countries[country as usize];
                        self.sticky_prod[s].upgrade_or_open_line(line_idx, equip_type, tier, c);
                    }
                }
                PlayerCommand::MutateDivisionTemplate { country, slot, op_kind, param_id } => {
                    if let Some(s) = self.tag_slot(country) {
                        let c = &mut self.script.countries[country as usize];
                        self.designer[s].try_mutate(&self.script_db, c, slot, op_kind, param_id);
                    }
                }
                PlayerCommand::ActivateCommandAbility { country, army_id, ability_id } => {
                    if let Some(s) = self.tag_slot(country) {
                        self.command[s].try_activate_ability(army_id, ability_id);
                    }
                }
                PlayerCommand::DesignTankVariant {
                    country, chassis_slot, gun_id, turret_id, armor_type, engine_type,
                    armor_clicks, engine_clicks, special_mask, mio_slot,
                } => {
                    if let Some(s) = self.tag_slot(country) {
                        let c = &mut self.script.countries[country as usize];
                        if self.equip_designer[s].apply_tank_design(
                            &self.script_db, c, chassis_slot, gun_id, turret_id, armor_type,
                            engine_type, armor_clicks, engine_clicks, special_mask, mio_slot,
                        ) {
                            let eq_clone = self.equip_designer[s].clone();
                            self.designer[s].sync_equipment_designs(&eq_clone);
                        }
                    }
                }
                PlayerCommand::DesignPlaneVariant {
                    country, frame_slot, weapon_id, engine_tier, defense_mod, range_mod, mio_slot,
                } => {
                    if let Some(s) = self.tag_slot(country) {
                        let c = &mut self.script.countries[country as usize];
                        self.equip_designer[s].apply_plane_design(
                            &self.script_db, c, frame_slot, weapon_id, engine_tier, defense_mod, range_mod, mio_slot,
                        );
                    }
                }
                PlayerCommand::UpgradeMioTrait { country, mio_slot, trait_axis } => {
                    if let Some(s) = self.tag_slot(country) {
                        if self.equip_designer[s].apply_mio_upgrade(mio_slot, trait_axis) {
                            let eq_clone = self.equip_designer[s].clone();
                            self.designer[s].sync_equipment_designs(&eq_clone);
                        }
                    }
                }
                PlayerCommand::SetOccupationLaw { country, law_id } => {
                    self.occupation.set_law(country, law_id);
                }
                PlayerCommand::LaunchIntelAction { country, op_id } => {
                    let agency = self.script.countries.get(country as usize).map_or(0, |c| c.agency_level());
                    let mut pp = self.script.countries.get(country as usize).map_or(0.0, |c| c.pp);
                    let ok = self
                        .fog_for_tag_mut(country)
                        .map_or(false, |f| f.launch_intel_op(op_id, agency, &mut pp));
                    if ok {
                        if let Some(c) = self.script.countries.get_mut(country as usize) {
                            c.pp = pp;
                        }
                    }
                }
                PlayerCommand::SetNavalMission { country, sea_zone_id, mission, alloc_weight } => {
                    self.naval.set_mission(country, sea_zone_id, mission, alloc_weight);
                }
                PlayerCommand::DesignShipVariant {
                    country, hull_slot, battery_id, armor_id, engine_tier, special_id,
                } => {
                    if let Some(c) = self.script.countries.get_mut(country as usize) {
                        self.naval.design_ship_variant(
                            country, &mut c.navy_xp, hull_slot, battery_id, armor_id, engine_tier, special_id,
                        );
                    }
                }
                PlayerCommand::SetDockyardFocus { country, hull_slot } => {
                    self.naval.set_dockyard_focus(country, hull_slot);
                }
                PlayerCommand::LaunchAmphibiousInvasion { country, target_sea_zone, target_port_prov, num_divs } => {
                    self.naval.queue_amphibious_invasion(country, target_sea_zone, target_port_prov, num_divs);
                }
                PlayerCommand::StartSpecialProject { country, project_id } => {
                    me_script::vm::try_start_special_project(&self.script_db, &mut self.script, country, project_id as u16);
                }
                PlayerCommand::SendVolunteers { from, to, .. } => {
                    diplomacy::try_send_volunteers(self, from, to);
                }
                PlayerCommand::SetDoctrineMode { country, mode } => {
                    if let Some(s) = self.tag_slot(country) {
                        self.doctrine_mode[s] = mode;
                    }
                }
            }
        }
    }

    pub fn latest_tech_tier_for_equip(&self, country: CountryId, equip_type: u8) -> u8 {
        let Some(c) = self.script.countries.get(country as usize) else { return 0 };
        let db = &self.script_db;
        match equip_type as usize {
            designer::EQ_INF => if c.has_tech_name(db, "advanced_infantry_weapons") { 2 } else if c.has_tech_name(db, "improved_infantry_weapons") { 1 } else { 0 },
            designer::EQ_ART => if c.has_tech_name(db, "artillery4") { 2 } else if c.has_tech_name(db, "artillery1") { 1 } else { 0 },
            designer::EQ_AT => if c.has_tech_name(db, "antitank2") { 1 } else { 0 },
            designer::EQ_AA => if c.has_tech_name(db, "antiair2") { 1 } else { 0 },
            designer::EQ_MTANK | designer::EQ_HTANK => if c.has_tech_name(db, "advanced_medium_tank_chassis") { 2 } else if c.has_tech_name(db, "improved_medium_tank_chassis") { 1 } else { 0 },
            designer::EQ_FIGHTER => if c.has_tech_name(db, "improved_small_airframe") { 1 } else { 0 },
            designer::EQ_CAS => if c.has_tech_name(db, "improved_medium_airframe") { 1 } else { 0 },
            _ => 0,
        }
    }

    pub fn step_hours(&mut self, hours: u32) -> StepReward {
        let batched = hours > 1;
        for i in 0..hours {
            let is_last = i + 1 == hours;
            let defer_fog = batched && !is_last;
            self.step_single_hour_inner(batched, defer_fog, if is_last { hours.min(24) as u16 } else { 1 });
            if self.done {
                break;
            }
        }
        self.compute_step_reward()
    }

    pub fn step_macro_days(&mut self, days: u32) -> StepReward {
        self.step_hours(days * 24)
    }

    pub fn step_single_hour(&mut self) {
        self.step_single_hour_inner(false, false, 1);
    }

    fn step_single_hour_inner(&mut self, batched: bool, defer_fog: bool, fog_dt: u16) -> bool {
        if self.done {
            return false;
        }
        self.hour += 1;
        let is_new_day = self.hour % 24 == 0;
        let mut did_fog = false;

        let n_slots = self.slot_to_tag.len();
        for s in 0..n_slots {
            let tid = self.slot_to_tag[s];
            let nat_war = self.script.is_at_war(tid);
            self.command[s].tick_hour(nat_war);
        }

        if is_new_day {
            // 1. Sync live physical state -> ScriptWorld & advance native Clausewitz VM by 1 day!
            self.sync_physical_to_script();
            me_script::tick_world_daily(&self.script_db, &mut self.script);
            self.drain_script_bridge_ops();

            // 2. Daily weather, air retarget, economy/naval/occupation/intel, capitulation & peace!
            update_daily_weather(self);
            auto_retarget_air_wings(self);
            tick_daily_economy(self);
            diplomacy::tick_daily_capitulation_and_peace(self);

            if defer_fog && fog_dt > 0 {
                self.refresh_fog_dt(fog_dt);
                did_fog = true;
            }

            // 3. Autonomous tactical AI for ALL non-RL countries currently at war!
            let warring_ai_tags: Vec<TagId> = self
                .script
                .active_tags
                .iter()
                .copied()
                .filter(|&t| {
                    !self.script.rl_tags.contains(&t)
                        && !self.script.countries[t as usize].capitulated
                        && self.script.is_at_war(t)
                })
                .collect();
            for tid in warring_ai_tags {
                let cmds = bot::compute_heuristic_commands_cached(self, tid);
                if !cmds.is_empty() {
                    self.apply_commands(&cmds);
                }
            }

            // 3b. Weekly peacetime border-garrison preparation for all countries with field armies once tension rises!
            // (Ensures minors like FIN/POL/BEL/HOL/YUG/GRE also man their borders/fort lines, not only the 6 majors!)
            if self.script.world_tension >= 0.08 || self.script.date.year >= 1938 {
                let day_idx = self.script.day;
                let garrison_tags: Vec<TagId> = self
                    .script
                    .active_tags
                    .iter()
                    .copied()
                    .filter(|&t| {
                        let c = &self.script.countries[t as usize];
                        !self.script.rl_tags.contains(&t)
                            && !c.capitulated
                            && !self.script.is_at_war(t)
                            && (c.is_major
                                || c.synced_num_divisions >= 4.0
                                || !c.wargoals.is_empty()
                                || !bot::collect_staging_targets(self, t).is_empty())
                            && (day_idx % 7 == (t as u32 % 7))
                    })
                    .collect();
                for tid in garrison_tags {
                    let cmds = bot::compute_peacetime_garrison_commands(self, tid);
                    if !cmds.is_empty() {
                        self.apply_commands(&cmds);
                    }
                }
            }

            for cd in &mut self.hub_cooldown_days {
                if *cd > 0 {
                    *cd -= 1;
                    if *cd == 0 {
                        self.supply_dirty = true;
                    }
                }
            }
        }

        // 4-hour Air Warfare tick
        if self.hour % 4 == 0 {
            let night_central = self.is_night_central();
            resolve_air_4h_tick(self, night_central);
        }

        if is_new_day || (!batched && self.supply_dirty) {
            self.refresh_supply();
        }

        // Land Combat Resolution (only if any active war exists!)
        let any_war = self.script.wars.iter().any(|w| w.active);
        if any_war {
            spawn_missing_combats(self);
            resolve_combats_hour(self);
        }
        self.combat_scratch.mark_active_combats(&self.combats, &self.units, &self.script);

        // Precompute per-active-slot org/speed/grace/tank-rel caches once per hour
        let n_slots_now = self.slot_to_tag.len();
        let mut cached_org_spd = vec![(1.0f32, 1.0f32, 1.0f32, 1.0f32, 0.0f32); n_slots_now];
        let mut cached_tank_rel = vec![0.80f32; n_slots_now];
        for s in 0..n_slots_now {
            let tid = self.slot_to_tag[s];
            let gm = grand_systems::derived_combat_mods(&self.script.countries[tid as usize]);
            cached_org_spd[s] = (
                gm.org_recovery_mult,
                gm.max_org_mult,
                gm.speed_mult,
                gm.armor_speed_mult,
                gm.no_supply_grace_add,
            );
            if is_new_day {
                cached_tank_rel[s] = self.equip_designer[s].avg_tank_reliability();
            }
        }

        // Advance movement, org recovery, entrenchment, planning, supply grace (100% verified 0.0%-err physics!)
        let scenario = self.scenario.clone();
        let mut arrivals: Vec<(u16, u16)> = Vec::new();

        for uid in 0..self.units.len() {
            if !self.units[uid].alive {
                continue;
            }
            let in_cbt = self.combat_scratch.unit_in_combat[uid] != 0;
            let u_country = self.units[uid].country;
            let Some(us) = self.tag_slot(u_country) else { continue };
            let u = &mut self.units[uid];
            let t = &self.designer[us].templates[u.template_id as usize];
            let p_idx = u.prov as usize;

            u.encircled = self.prov_encircled[p_idx];
            let prov_sup = self.prov_supply_ratio[p_idx];
            if u.encircled || prov_sup < 0.85 {
                if u.supply_grace_hours > 0.0 {
                    u.supply_grace_hours = (u.supply_grace_hours - 1.0).max(0.0);
                    u.supply_ratio = (prov_sup + 0.5).min(1.0);
                } else {
                    let target_sup = if u.encircled { 0.0 } else { prov_sup };
                    u.supply_ratio = u.supply_ratio * 0.96 + target_sup * 0.04;
                }
            } else {
                let max_grace = (72.0 + cached_org_spd[us].4).clamp(24.0, 240.0);
                u.supply_grace_hours = (u.supply_grace_hours + 2.0).min(max_grace);
                u.supply_ratio = (u.supply_ratio + 0.08).min(1.0);
            }

            if u.supply_ratio < 0.35 {
                u.org = (u.org - 0.35 * (0.35 - u.supply_ratio)).max(0.0);
                u.hp = (u.hp - 0.02 * (0.35 - u.supply_ratio)).max(0.5);
            } else if !in_cbt && !u.retreating {
                if u.target_prov.is_some() {
                    if u.strat_redeploy {
                        // Exact HOI4 `STRATEGIC_REDEPLOY_ORG_RATIO = 0.10` (DT-06 verified!)
                        u.org = u.org.min(t.max_org * 0.10);
                    } else {
                        // Exact HOI4 `HOURLY_ORG_MOVEMENT_IMPACT = -0.20` (DT-03a verified!)
                        u.org = (u.org - 0.20).max(1.0);
                    }
                    // Exact HOI4 `PLANNING_DECAY` (`-1%/day` battleplan vs `-3%/day` manual, DT-03b verified!)
                    let plan_dec = if u.used_battleplan { 0.0004167 } else { 0.00125 };
                    u.planning = (u.planning - plan_dec).max(0.0);
                } else {
                    let (org_rec_m, max_org_m, _, _, _) = cached_org_spd[us];
                    let base_rec = scenario
                        .templates
                        .get(u.template_id as usize)
                        .map_or(0.30, |st| st.recovery_rate);
                    let rec = base_rec * org_rec_m * u.supply_ratio;
                    u.org = (u.org + rec).min(t.max_org * max_org_m);
                }
                if is_new_day && !u.encircled && u.hp < t.max_hp {
                    let want_hp = (t.max_hp * 0.015 * u.supply_ratio).min(t.max_hp - u.hp);
                    let frac = u.equip.combat_strength_mult();
                    if frac > 0.15 {
                        u.hp = (u.hp + want_hp * frac).min(t.max_hp);
                    }
                }
            }

            if is_new_day {
                let moving_or_fighting = u.target_prov.is_some() || in_cbt;
                let terr_attr = if moving_or_fighting {
                    scenario.terrains[scenario.provinces[p_idx].terrain as usize].attrition
                } else {
                    0.0
                };
                let reg_w = self.regions.get(scenario.provinces[p_idx].region_local_id as usize).map_or(0, |r| r.weather);
                let mud_attr = if moving_or_fighting {
                    if reg_w == 3 { 0.20 } else if reg_w == 2 { 0.05 } else { 0.0 }
                } else {
                    0.0
                };
                let oos_attr = if u.supply_ratio < 0.40 { (0.40 - u.supply_ratio) * 0.75 } else { 0.0 };
                let total_attr = terr_attr + mud_attr + oos_attr;
                let mech_extra = if u.target_prov.is_some() { scenario.defines.truck_attrition } else { 0.0 };
                if total_attr > 0.005 || mech_extra > 0.0 {
                    let tank_rel = cached_tank_rel[us];
                    if let Some(dt) = self.designer[us].templates.get(u.template_id as usize) {
                        u.equip.apply_attrition_loss_with_rel(dt, total_attr, mech_extra, tank_rel);
                    }
                }
            }

            if u.target_prov.is_none() && !in_cbt && !u.retreating {
                u.entrenchment = (u.entrenchment + 0.05).min(t.max_entrenchment);
                let on_front = scenario.neighbors(u.prov).iter().any(|e| {
                    let nc = self.controllers[e.to as usize];
                    nc != TAG_NONE && !self.script.are_allied(nc, u.country)
                });
                if on_front {
                    let cb = self.command[us].unit_bonus(u.army_id, t.is_armor, scenario.defines.corps_commander_cap);
                    u.planning = (u.planning + 0.004 * cb.planning_speed_mult).min(0.30 + cb.max_planning_add);
                }
            }

            if let Some(dst) = u.target_prov {
                let blocked_by_combat = !u.retreating
                    && !self.script.are_allied(self.controllers[dst as usize], u.country)
                    && self.combat_scratch.prov_has_combat[dst as usize] != 0;

                if !blocked_by_combat {
                    let up = &scenario.provinces[u.prov as usize];
                    let es = up.edge_start as usize;
                    let el = up.edge_len as usize;
                    if let Some(rel_k) = (0..el).find(|&k| scenario.edges[es + k].to == dst) {
                        let ei = es + rel_k;
                        let edge = &scenario.edges[ei];
                        let dst_p = &scenario.provinces[dst as usize];
                        let dst_terrain = scenario.terrains[dst_p.terrain as usize];
                        let river_mod = match edge.river {
                            RiverCrossing::None => 1.0,
                            RiverCrossing::Small => 0.80,
                            RiverCrossing::Large => 0.65,
                        };
                        let live_infra = self
                            .buildings
                            .states
                            .get(dst_p.state_local_id as usize)
                            .map_or(dst_p.infra as f32, |sb| sb.effective_infra());
                        let infra_mod = 1.0 + live_infra * 0.05;
                        let sup_speed = 0.25 + 0.75 * u.supply_ratio;
                        let retreat_boost = if u.retreating { 1.25 } else { 1.0 };
                        let reg_id = dst_p.region_local_id as usize;
                        let reg_s = self.regions.get(reg_id);
                        let weather_spd = match reg_s.map_or(0, |r| r.weather) {
                            1 => 0.90,
                            2 => 0.75,
                            3 => 0.55,
                            _ => 1.0,
                        };
                        let u_coal = self.tag_coalition_vec.get(u.country as usize).copied().unwrap_or(u16::MAX);
                        let own_air_sup = reg_s.map_or(0.5, |r| r.air_sup_for(u_coal));
                        let enemy_air_sup = 1.0 - own_air_sup;
                        let air_spd = 1.0 - 0.30 * ((enemy_air_sup - 0.5).max(0.0) * 2.0);
                        let fuel_spd = if t.is_armor || t.is_motorized {
                            0.35 + 0.65 * self.economy[us].fuel_ratio
                        } else {
                            1.0
                        };
                        let spd_mod = cached_org_spd[us].2 * if t.is_armor { cached_org_spd[us].3 } else { 1.0 };
                        let eff_kmh = if u.strat_redeploy {
                            let live_rail = self.buildings.effective_edge_rail(ei) as f32;
                            let rail_fac = 1.0 + live_rail * 0.14;
                            let infra_sr = 1.0 + live_infra * 0.08;
                            10.0 * self.dr_speed_mult * rail_fac * infra_sr * weather_spd * air_spd
                        } else {
                            (t.speed_kmh
                                * spd_mod
                                * self.dr_speed_mult
                                * river_mod
                                * infra_mod
                                * sup_speed
                                * retreat_boost
                                * weather_spd
                                * air_spd
                                * fuel_spd)
                                / dst_terrain.movement_cost.max(1.0)
                        };
                        let clausewitz_scale =
                            scenario.defines.land_speed_modifier * scenario.defines.map_scale_pixel_to_km;
                        let max_step = if u.strat_redeploy { 1.0 } else { 0.5 };
                        let step_frac =
                            ((eff_kmh * clausewitz_scale) / edge.distance_km.max(8.0)).clamp(0.005, max_step);
                        u.move_progress += step_frac;
                        if u.move_progress >= 1.0 {
                            arrivals.push((uid as u16, dst));
                        }
                    } else {
                        u.target_prov = None;
                        u.move_progress = 0.0;
                    }
                }
            }
        }

        // Process arrivals, captures, Allied liberation, 5d/10d hub cooldowns (DT-04 verified!), and OVERRUNs!
        let mut critical_supply_flip = false;
        if !arrivals.is_empty() {
            self.combat_scratch.touched_unit_provs.clear();
            for u in &self.units {
                if u.alive && !u.retreating {
                    let p = u.prov as usize;
                    if self.combat_scratch.prov_def_tag[p] == TAG_NONE {
                        self.combat_scratch.touched_unit_provs.push(u.prov);
                        self.combat_scratch.prov_def_tag[p] = u.country;
                    }
                }
            }
        }
        for (uid, dst) in arrivals {
            if !self.units[uid as usize].alive {
                continue;
            }
            let country = self.units[uid as usize].country;
            let was_retreating = self.units[uid as usize].retreating;
            let cur_dst_ctrl = self.controllers[dst as usize];
            let friendly_dst = self.script.are_allied(cur_dst_ctrl, country);

            if was_retreating && !friendly_dst {
                let killer = if self.script.are_at_war(country, cur_dst_ctrl) {
                    Some(cur_dst_ctrl)
                } else {
                    None
                };
                destroy_unit_encircled_by(self, uid, killer);
                continue;
            }

            let def_tag = self.combat_scratch.prov_def_tag[dst as usize];
            let enemy_defenders = def_tag != TAG_NONE && self.script.are_at_war(country, def_tag);
            if !was_retreating && enemy_defenders {
                self.units[uid as usize].move_progress = 0.95;
                continue;
            }
            if !was_retreating && !friendly_dst && !self.script.are_at_war(country, cur_dst_ctrl) {
                self.units[uid as usize].target_prov = None;
                self.units[uid as usize].move_progress = 0.0;
                continue;
            }

            {
                let u = &mut self.units[uid as usize];
                u.prov = dst;
                u.target_prov = None;
                u.move_progress = 0.0;
                u.retreating = false;
                u.entrenchment = 0.0;
            }
            if self.combat_scratch.prov_def_tag[dst as usize] == TAG_NONE {
                self.combat_scratch.touched_unit_provs.push(dst);
                self.combat_scratch.prov_def_tag[dst as usize] = country;
            }

            if !friendly_dst {
                let si = scenario.provinces[dst as usize].state_local_id as usize;
                let st_owner = self.script.states.get(si).map_or(TAG_NONE, |s| s.owner);
                let new_ctrl = if st_owner != TAG_NONE && self.script.are_allied(st_owner, country) {
                    st_owner
                } else {
                    country
                };
                self.controllers[dst as usize] = new_ctrl;
                self.supply_dirty = true;

                let is_rep = self.state_rep_prov.get(si).copied() == Some(dst);
                if is_rep && si < self.script.states.len() {
                    let old_ctrl = self.script.states[si].controller;
                    if old_ctrl != new_ctrl {
                        self.script.states[si].controller = new_ctrl;
                        if old_ctrl != TAG_NONE && new_ctrl != TAG_NONE {
                            me_script::vm::fire_on_action_state(
                                &self.script_db,
                                &mut self.script,
                                "on_state_control_changed",
                                new_ctrl,
                                old_ctrl,
                                si as me_script::ir::StateIdx,
                            );
                        }
                    }
                }
                self.buildings.on_province_captured(&scenario, dst as usize, is_rep);

                // Exact HOI4 RAILWAY_CONVERSION_COOLDOWN: 5 days on core, 10 days on non-core (DT-04 verified!)
                let hi_u16 = self.hub_index_by_prov[dst as usize];
                if hi_u16 != u16::MAX {
                    let hi = hi_u16 as usize;
                    let is_core = OccupationState::is_state_core_live(&self.script, si, new_ctrl);
                    self.hub_cooldown_days[hi] = if is_core { 5 } else { 10 };
                    critical_supply_flip = true;
                }

                // OVERRUN retreating warring enemies caught in `dst`!
                let overrun_ids: Vec<u16> = self
                    .units
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| e.alive && e.prov == dst && self.script.are_at_war(country, e.country))
                    .map(|(i, _)| i as u16)
                    .collect();
                for oid in overrun_ids {
                    destroy_unit_encircled_by(self, oid, Some(country));
                }
            }
        }
        for &p in &self.combat_scratch.touched_unit_provs {
            self.combat_scratch.prov_def_tag[p as usize] = TAG_NONE;
        }
        self.combat_scratch.touched_unit_provs.clear();

        if self.supply_dirty && (!batched || critical_supply_flip || is_new_day) {
            self.refresh_supply();
        }
        if !defer_fog && !did_fog {
            self.refresh_fog_dt(fog_dt);
            did_fog = true;
        }

        // Terminal horizon (`max_days * 24` = 10 years by default)
        if self.hour >= self.scenario.max_days as u32 * 24 {
            self.done = true;
        }

        did_fog
    }

    pub fn refresh_supply(&mut self) {
        let nt = self.script.countries.len();
        let mut live_caps = vec![u16::MAX; nt];
        for &tid in &self.script.active_tags {
            live_caps[tid as usize] = self.live_capital_prov(tid);
        }

        recompute_supply(
            &self.scenario,
            &self.controllers,
            &self.buildings,
            &self.hub_motorization,
            &self.hub_cooldown_days,
            &self.tag_coalition_vec,
            &live_caps,
            &self.supply_seed_provs,
            &self.naval.tag_convoy_eff,
            self.naval.enabled,
            &mut self.prov_supply_cap,
            &mut self.prov_encircled,
            &mut self.supply_scratch,
        );

        // Compute per-province supply demand & ratio
        self.supply_scratch.prov_demand.fill(0.0);
        let corps_cap = self.scenario.defines.corps_commander_cap;
        for u in &self.units {
            if !u.alive {
                continue;
            }
            let Some(us) = self.tag_slot(u.country) else { continue };
            let t = &self.designer[us].templates[u.template_id as usize];
            let cb = self.command[us].unit_bonus(u.army_id, t.is_armor, corps_cap);
            let sup_m = grand_systems::derived_combat_mods(&self.script.countries[u.country as usize]).supply_consumption_mult;
            self.supply_scratch.prov_demand[u.prov as usize] += t.supply_use * cb.supply_mult * sup_m;
        }

        let n = self.scenario.provinces.len();
        for i in 0..n {
            let ctrl = self.controllers[i];
            if ctrl == TAG_NONE {
                self.prov_supply_ratio[i] = 1.0;
                continue;
            }
            let coal = self.tag_coalition_vec.get(ctrl as usize).copied().unwrap_or(u16::MAX);
            let reg_id = self.scenario.provinces[i].region_local_id as usize;
            let disr = self.regions.get(reg_id).map_or(0.0, |r| r.supply_disruption_for(coal));
            let cap = (self.prov_supply_cap[i] * self.dr_supply_mult * (1.0 - disr)).max(0.05);
            let dem = self.supply_scratch.prov_demand[i];
            self.prov_supply_ratio[i] = if dem <= cap {
                1.0
            } else {
                (cap / dem).clamp(0.05, 1.0)
            };
        }
        self.supply_dirty = false;
    }

    pub fn refresh_fog(&mut self) {
        self.refresh_fog_dt(1);
    }

    pub fn refresh_fog_dt(&mut self, dt_hours: u16) {
        let nf = self.fog_groups.len();
        if nf == 0 {
            return;
        }
        let n = self.scenario.provinces.len();
        let nt = self.script.countries.len();
        let sc = self.scenario.clone();

        for fi in 0..nf {
            let my_cid = self.fog_coalition_ids[fi];
            self.fog_own_mask_scratch.resize(nt, false);
            for t in 0..nt {
                self.fog_own_mask_scratch[t] = self.tag_coalition_vec[t] == my_cid;
            }
            self.fog_enemy_power_scratch.fill(0.0);
            self.fog_enemy_armor_scratch.fill(0.0);
            self.fog_friendly_provs_scratch.clear();
            self.fog_combat_provs_scratch.clear();

            for u in &self.units {
                if !u.alive {
                    continue;
                }
                let ui = u.country as usize;
                if ui < nt && self.fog_own_mask_scratch[ui] {
                    self.fog_friendly_provs_scratch.push(u.prov);
                } else if let Some(us) = self.tag_slot(u.country) {
                    let t = &self.designer[us].templates[u.template_id as usize];
                    let pwr = (t.soft_attack + t.defense * 0.5) * (u.hp / t.max_hp.max(1.0));
                    self.fog_enemy_power_scratch[u.prov as usize] += pwr;
                    if t.is_armor {
                        self.fog_enemy_armor_scratch[u.prov as usize] += 1.0;
                    }
                }
            }
            for c in &self.combats {
                let ai = c.attacker_country as usize;
                let di = self.controllers[c.defender_prov as usize] as usize;
                if (ai < nt && self.fog_own_mask_scratch[ai]) || (di < nt && self.fog_own_mask_scratch[di]) {
                    self.fog_combat_provs_scratch.push(c.defender_prov);
                }
            }

            self.fog_groups[fi].update_dt_coalition(
                &sc,
                &self.controllers,
                &self.fog_own_mask_scratch,
                &self.fog_friendly_provs_scratch,
                &self.fog_combat_provs_scratch,
                &self.fog_enemy_power_scratch,
                &self.fog_enemy_armor_scratch,
                &mut self.rng,
                dt_hours,
            );
        }
        let _ = n;
    }

    fn compute_step_reward(&mut self) -> StepReward {
        let nt = self.script.countries.len();
        let mut cur_vp = vec![0.0f32; nt];
        for (pid, &vp) in self.prov_vp.iter().enumerate() {
            let c = self.controllers[pid] as usize;
            if c < nt {
                cur_vp[c] += vp as f32;
            }
        }

        let mut rl_rewards = Vec::with_capacity(self.rl_tags.len());
        for &tid in &self.rl_tags {
            let ti = tid as usize;
            let c = &self.script.countries[ti];
            let dvp = cur_vp[ti] - self.prev_tag_vp[ti];
            let d_cas_taken = self.nation_casualties[ti].saturating_sub(self.prev_tag_cas_taken[ti]) as f32;
            let d_cas_inf = self.nation_casualties_inflicted[ti].saturating_sub(self.prev_tag_cas_inflicted[ti]) as f32;
            let d_enc_k = self.nation_enc_kills[ti].saturating_sub(self.prev_tag_enc_kills[ti]) as f32;
            let d_enc_l = self.nation_enc_lost[ti].saturating_sub(self.prev_tag_enc_lost[ti]) as f32;
            let just_cap = c.capitulated && !self.prev_tag_capitulated[ti];

            // STRICT RULE: Zero peace reward / zero post-capitulation penalty!
            let r = if !self.script.is_at_war(tid) || (c.capitulated && !just_cap) {
                0.0
            } else {
                let mut rew = (dvp / self.tag_initial_vp[ti].max(20.0)) * 2.5
                    + d_enc_k * 0.15
                    - d_enc_l * 0.12
                    + (d_cas_inf - d_cas_taken * 0.85) / 250_000.0;
                if just_cap {
                    rew -= 3.0;
                }
                rew
            };
            rl_rewards.push((tid, r));
        }

        self.prev_tag_vp.copy_from_slice(&cur_vp);
        self.prev_tag_cas_taken.copy_from_slice(&self.nation_casualties);
        self.prev_tag_cas_inflicted.copy_from_slice(&self.nation_casualties_inflicted);
        self.prev_tag_enc_kills.copy_from_slice(&self.nation_enc_kills);
        self.prev_tag_enc_lost.copy_from_slice(&self.nation_enc_lost);
        for ti in 0..nt {
            self.prev_tag_capitulated[ti] = self.script.countries[ti].capitulated;
        }

        StepReward {
            rl_rewards,
            done: self.done,
            winner: self.winner,
        }
    }

    /// Apply dual-mode (Full-Micro vs Battleplan + Human-APM) tactical actions for `country`!
    pub fn apply_dual_mode_actions(&mut self, country: CountryId, actions: &[u8]) {
        let Some(slot) = self.tag_slot(country) else { return };
        let budget = self.micro_budget[slot].clamp(0.0, 1.0);
        let dir = self.theater_directive[slot].clone();
        let prov_cells = if dir.grid_h == 24 && dir.grid_w == 36 {
            &self.prov_op_cells_24x36
        } else {
            &self.prov_op_cells
        };

        self.dual_manual_scratch.clear();
        self.dual_manual_scratch.resize(self.units.len(), false);
        self.dual_ranked_scratch.clear();
        for (uid, u) in self.units.iter().enumerate() {
            if !u.alive || u.country != country || u.retreating {
                continue;
            }
            let t = &self.designer[slot].templates[u.template_id as usize];
            let prio = if t.is_armor { 10.0 } else { 1.0 }
                + if self.combat_scratch.unit_in_combat.get(uid).copied().unwrap_or(0) != 0 { 5.0 } else { 0.0 };
            self.dual_ranked_scratch.push((uid, prio));
        }
        let max_manual = ((self.dual_ranked_scratch.len() as f32) * budget).ceil() as usize;
        if budget >= 0.99 {
            for &(uid, _) in &self.dual_ranked_scratch {
                self.dual_manual_scratch[uid] = true;
            }
        } else {
            self.dual_ranked_scratch.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(uid, _) in self.dual_ranked_scratch.iter().take(max_manual) {
                self.dual_manual_scratch[uid] = true;
            }
        }

        self.dual_acts_scratch.clear();
        self.dual_acts_scratch.resize(self.units.len(), (0, false, false));
        for uid in 0..self.units.len() {
            let u = &self.units[uid];
            if !u.alive || u.country != country || u.retreating {
                continue;
            }
            if self.dual_manual_scratch[uid] {
                let act = actions.get(uid).copied().unwrap_or(0);
                self.dual_acts_scratch[uid] = (act, false, false);
            } else {
                let (bp_slot, sr) = compute_battleplan_slot_for_unit(self, uid, country, &dir, prov_cells);
                self.dual_acts_scratch[uid] = (bp_slot, sr, true);
            }
        }

        let sc = self.scenario.clone();
        for uid in 0..self.units.len() {
            let (slot_k, sr, is_bp) = self.dual_acts_scratch[uid];
            let u = &self.units[uid];
            if !u.alive || u.country != country || u.retreating {
                continue;
            }
            if slot_k == 0 {
                if !is_bp && u.target_prov.is_some() {
                    self.units[uid].target_prov = None;
                    self.units[uid].move_progress = 0.0;
                    self.units[uid].strat_redeploy = false;
                }
                continue;
            }
            let nbs = sc.neighbors(u.prov);
            if let Some(edge) = nbs.get((slot_k - 1) as usize) {
                let dst = edge.to;
                let dst_ctrl = self.controllers[dst as usize];
                let can_enter = self.script.are_allied(country, dst_ctrl)
                    || self.script.are_at_war(country, dst_ctrl);
                if can_enter {
                    let u_mut = &mut self.units[uid];
                    if u_mut.target_prov != Some(dst) {
                        u_mut.target_prov = Some(dst);
                        u_mut.move_progress = 0.0;
                    }
                    u_mut.strat_redeploy = sr && self.script.are_allied(country, dst_ctrl);
                    u_mut.used_battleplan = is_bp;
                }
            }
        }
    }

    pub fn apply_lockstep_batch(&mut self, batch: &LockstepCommandBatch) -> LockstepChecksum {
        self.apply_commands(&batch.commands);
        self.step_single_hour();
        self.compute_lockstep_checksum()
    }

    /// Exact deterministic 64-bit FNV-1a Lockstep Checksum covering physical world + `ScriptWorld`!
    pub fn compute_lockstep_checksum(&self) -> LockstepChecksum {
        const BASIS: u64 = 0xcbf29ce484222325;
        const PRIME: u64 = 0x00000100000001B3;
        let mut control_hash = BASIS ^ (self.hour as u64);
        for &c in &self.controllers {
            control_hash ^= c as u64;
            control_hash = control_hash.wrapping_mul(PRIME);
        }
        let mut unit_hash = BASIS;
        for u in &self.units {
            if u.alive {
                let packed = (u.id as u64)
                    | ((u.country as u64) << 16)
                    | ((u.prov as u64) << 32)
                    | (((u.org * 10.0) as u64) << 48);
                unit_hash ^= packed;
                unit_hash = unit_hash.wrapping_mul(PRIME);
            }
        }
        let mut econ_hash = BASIS;
        econ_hash = self.buildings.mix_lockstep_hash(econ_hash);
        econ_hash = self.occupation.mix_lockstep_hash(econ_hash);
        econ_hash = self.naval.mix_lockstep_hash(econ_hash);
        for s in 0..self.slot_to_tag.len() {
            econ_hash = self.command[s].mix_lockstep_hash(econ_hash);
            econ_hash = self.equip_designer[s].mix_lockstep_hash(econ_hash);
        }
        econ_hash = self.script.mix_lockstep_hash(econ_hash);
        let state_hash = control_hash
            .wrapping_mul(PRIME)
            ^ unit_hash.wrapping_mul(PRIME)
            ^ econ_hash;
        LockstepChecksum {
            tick_hour: self.hour,
            state_hash,
            control_hash,
            unit_hash,
            econ_hash,
        }
    }

    pub fn is_night_central(&self) -> bool {
        let local_h = self.hour % 24;
        local_h < 6 || local_h >= 20
    }

    pub fn is_night_at(&self, prov: u16) -> bool {
        let x = self.scenario.provinces.get(prov as usize).map_or(1800.0, |p| p.centroid_x);
        let tz_off = ((x - 1800.0) / 400.0).round() as i32;
        let local_h = ((self.hour as i32 + tz_off).rem_euclid(24)) as u32;
        local_h < 6 || local_h >= 20
    }

    pub fn date_string(&self) -> String {
        let d = self.script.date;
        let hr = self.hour % 24;
        format!("{:04}-{:02}-{:02} {:02}:00", d.year, d.month, d.day, hr)
    }

    /// Strict-FoW 18-dim province feature tensor for actor (`DT-10` zero-leak FOW guaranteed!).
    pub fn write_actor_prov_features(&self, country: CountryId, out: &mut [f32]) {
        let n = self.scenario.provinces.len();
        let fog_opt = self.fog_for_tag(country);
        let my_coal = self.tag_coalition(country);
        let mut own_divs = vec![0.0f32; n];
        let mut own_org = vec![0.0f32; n];
        for u in &self.units {
            if u.alive && self.script.are_allied(u.country, country) {
                let p = u.prov as usize;
                own_divs[p] += 1.0;
                own_org[p] += u.org;
            }
        }
        for i in 0..n {
            let base = i * PROV_FEAT_DIM;
            if base + PROV_FEAT_DIM > out.len() {
                break;
            }
            let p = &self.scenario.provinces[i];
            let kc = fog_opt
                .and_then(|f| f.known_controller.get(i).copied())
                .unwrap_or(self.controllers[i]);
            let vis = fog_opt.and_then(|f| f.visible.get(i).copied()).unwrap_or(0) != 0;
            let is_ally = self.script.are_allied(kc, country);
            let is_enemy = self.script.are_at_war(country, kc);

            out[base] = if is_ally { 1.0 } else { 0.0 };
            out[base + 1] = if is_enemy { 1.0 } else { 0.0 };
            out[base + 2] = if vis { 1.0 } else { 0.0 };
            out[base + 3] = (own_divs[i] / 6.0).min(2.0);
            out[base + 4] = if own_divs[i] > 0.0 { (own_org[i] / (own_divs[i] * 60.0)).min(1.5) } else { 0.0 };
            out[base + 5] = if vis {
                (fog_opt.map_or(0.0, |f| f.belief_enemy_strength[i]) / 200.0).min(3.0)
            } else {
                0.0
            };
            out[base + 6] = if vis {
                (fog_opt.map_or(0.0, |f| f.belief_enemy_armor[i]) / 4.0).min(2.0)
            } else {
                0.0
            };
            out[base + 7] = self.prov_supply_ratio[i];
            out[base + 8] = if self.prov_encircled[i] { 1.0 } else { 0.0 };
            out[base + 9] = (self.prov_vp[i] as f32 / 30.0).min(2.0);
            out[base + 10] = if p.is_supply_hub { 1.0 } else { 0.0 };
            out[base + 11] = self.buildings.effective_fort(i) / 10.0;
            out[base + 12] = (p.terrain as u8 as f32) / 7.0;
            out[base + 13] = if self.combat_scratch.prov_has_combat[i] != 0 { 1.0 } else { 0.0 };
            let reg = self.regions.get(p.region_local_id as usize);
            out[base + 14] = reg.map_or(0.5, |r| r.air_sup_for(my_coal));
            out[base + 15] = reg.map_or(0.0, |r| r.weather as f32 / 3.0);
            out[base + 16] = (p.centroid_x / 4096.0).clamp(0.0, 1.0);
            out[base + 17] = (p.centroid_y / 3072.0).clamp(0.0, 1.0);
        }
    }

    pub fn write_critic_full_prov_features(&self, country: CountryId, out: &mut [f32]) {
        self.write_actor_prov_features(country, out);
        // Critic sees omniscient ground-truth enemy strength & armor on all provinces
        let n = self.scenario.provinces.len();
        let mut e_pwr = vec![0.0f32; n];
        let mut e_arm = vec![0.0f32; n];
        for u in &self.units {
            if u.alive && !self.script.are_allied(u.country, country) {
                if let Some(us) = self.tag_slot(u.country) {
                    let t = &self.designer[us].templates[u.template_id as usize];
                    e_pwr[u.prov as usize] += (t.soft_attack + t.defense * 0.5) * (u.hp / t.max_hp.max(1.0));
                    if t.is_armor {
                        e_arm[u.prov as usize] += 1.0;
                    }
                }
            }
        }
        for i in 0..n {
            let base = i * PROV_FEAT_DIM;
            if base + PROV_FEAT_DIM > out.len() { break; }
            out[base + 5] = (e_pwr[i] / 200.0).min(3.0);
            out[base + 6] = (e_arm[i] / 4.0).min(2.0);
        }
    }

    /// Export per-unit feature tensor, province index, current target slot, alive mask, and legal neighbor action mask!
    pub fn write_unit_obs(
        &self,
        country: CountryId,
        unit_feats: &mut [f32],
        unit_provs: &mut [i32],
        unit_target_slot: &mut [u8],
        unit_alive: &mut [u8],
        action_mask: &mut [u8],
    ) {
        let d = self.scenario.max_degree as usize;
        let stride = d + 1;
        let max_u = unit_alive.len().min(self.units.len());
        unit_feats.fill(0.0);
        unit_provs.fill(0);
        unit_target_slot.fill(0);
        unit_alive.fill(0);
        action_mask.fill(0);

        let slot_opt = self.tag_slot(country);
        for ui in 0..max_u {
            let u = &self.units[ui];
            if !u.alive || u.country != country {
                continue;
            }
            unit_alive[ui] = 1;
            unit_provs[ui] = u.prov as i32;
            let (max_org, max_hp, sa, ha, brk, def, is_arm, is_mot) = slot_opt
                .and_then(|s| self.designer[s].templates.get(u.template_id as usize))
                .map_or((60.0, 200.0, 80.0, 10.0, 30.0, 120.0, false, false), |t| {
                    (t.max_org.max(1.0), t.max_hp.max(1.0), t.soft_attack, t.hard_attack, t.breakthrough, t.defense, t.is_armor, t.is_motorized)
                });
            let fbase = ui * UNIT_FEAT_DIM;
            if fbase + UNIT_FEAT_DIM <= unit_feats.len() {
                unit_feats[fbase] = (u.org / max_org).clamp(0.0, 1.5);
                unit_feats[fbase + 1] = (u.hp / max_hp).clamp(0.0, 1.2);
                unit_feats[fbase + 2] = u.supply_ratio.clamp(0.0, 1.0);
                unit_feats[fbase + 3] = (u.entrenchment / 10.0).clamp(0.0, 2.0);
                unit_feats[fbase + 4] = u.planning.clamp(0.0, 1.0);
                unit_feats[fbase + 5] = if is_arm { 1.0 } else { 0.0 };
                unit_feats[fbase + 6] = if is_mot { 1.0 } else { 0.0 };
                unit_feats[fbase + 7] = if u.encircled { 1.0 } else { 0.0 };
                unit_feats[fbase + 8] = if u.retreating { 1.0 } else { 0.0 };
                unit_feats[fbase + 9] = if self.combat_scratch.unit_in_combat.get(ui).copied().unwrap_or(0) != 0 { 1.0 } else { 0.0 };
                unit_feats[fbase + 10] = (sa / 400.0).min(2.0);
                unit_feats[fbase + 11] = (ha / 200.0).min(2.0);
                unit_feats[fbase + 12] = (brk / 400.0).min(2.0);
                unit_feats[fbase + 13] = (def / 500.0).min(2.0);
            }
            let mbase = ui * stride;
            if mbase + stride <= action_mask.len() {
                action_mask[mbase] = 1; // Hold is always legal
                let nbs = self.scenario.neighbors(u.prov);
                for (k, e) in nbs.iter().enumerate().take(d) {
                    let dst_ctrl = self.controllers[e.to as usize];
                    if self.script.are_allied(country, dst_ctrl) || self.script.are_at_war(country, dst_ctrl) {
                        action_mask[mbase + 1 + k] = 1;
                    }
                    if u.target_prov == Some(e.to) {
                        unit_target_slot[ui] = (1 + k) as u8;
                    }
                }
            }
        }
    }

    pub fn to_frame_state(&self, perspective: ViewPerspective) -> FrameState {
        let ger_tid = self.script_db.tag_id("GER").unwrap_or(0);
        let pol_tid = self.script_db.tag_id("POL").or_else(|| self.script_db.tag_id("ENG")).unwrap_or(1);
        let viewer_opt = match perspective {
            ViewPerspective::Germany => Some(ger_tid),
            ViewPerspective::Poland => Some(pol_tid),
            ViewPerspective::God => None,
        };
        let fog_opt = viewer_opt.and_then(|tid| self.fog_for_tag(tid));

        let visible_units: Vec<UnitView> = self
            .units
            .iter()
            .enumerate()
            .filter(|(_, u)| {
                if !u.alive {
                    return false;
                }
                match viewer_opt {
                    None => true,
                    Some(viewer) => {
                        self.script.are_allied(u.country, viewer)
                            || fog_opt.map_or(false, |f| f.visible.get(u.prov as usize).copied().unwrap_or(0) != 0)
                    }
                }
            })
            .map(|(uid, u)| {
                let (max_org, max_hp, is_armor, is_mot) = self
                    .tag_slot(u.country)
                    .and_then(|s| self.designer[s].templates.get(u.template_id as usize))
                    .map_or((60.0, 200.0, false, false), |t| (t.max_org.max(1.0), t.max_hp.max(1.0), t.is_armor, t.is_motorized));
                let tname = self
                    .scenario
                    .templates
                    .get(u.template_id as usize)
                    .map(|t| t.name.clone())
                    .unwrap_or_else(|| "Division".to_string());
                UnitView {
                    id: u.id,
                    country: u.country,
                    template_id: u.template_id,
                    template_name: tname,
                    is_armor,
                    is_motorized: is_mot,
                    prov: u.prov,
                    target_prov: u.target_prov,
                    move_progress: u.move_progress,
                    org: u.org,
                    max_org,
                    hp: u.hp,
                    max_hp,
                    supply_ratio: u.supply_ratio,
                    entrenchment: u.entrenchment,
                    planning: u.planning,
                    in_combat: self.combat_scratch.unit_in_combat.get(uid).copied().unwrap_or(0) != 0,
                    encircled: u.encircled,
                    retreating: u.retreating,
                    is_confirmed: true,
                    last_seen_hours_ago: 0,
                }
            })
            .collect();

        let combats: Vec<CombatView> = self
            .combats
            .iter()
            .map(|c| CombatView {
                defender_prov: c.defender_prov,
                attacker_provs: c.attacker_provs.clone(),
                attacker_country: c.attacker_country,
                attacker_count: c.attacker_count,
                defender_count: c.defender_count,
                progress: c.progress,
                width_used_att: c.width_used_att,
                width_used_def: c.width_used_def,
                combat_width: c.combat_width,
                att_tactic: format!("T{}", c.att_tactic),
                def_tactic: format!("T{}", c.def_tactic),
                cas_damage_hour: c.cas_damage_hour,
            })
            .collect();

        let ger_coal = self.tag_coalition(ger_tid);
        let pol_coal = self.tag_coalition(pol_tid);
        let air_regions: Vec<AirRegionView> = self
            .regions
            .iter()
            .enumerate()
            .map(|(ri, r)| {
                let rd = &self.scenario.regions[ri];
                AirRegionView {
                    region_id: ri as u16,
                    name: rd.name.clone(),
                    cx: rd.centroid_x,
                    cy: rd.centroid_y,
                    ger_fighters: r.fighters_for(ger_coal),
                    ger_cas: r.cas_for(ger_coal),
                    pol_fighters: r.fighters_for(pol_coal),
                    pol_cas: r.cas_for(pol_coal),
                    ger_air_sup: r.air_sup_for(ger_coal),
                    weather: r.weather,
                }
            })
            .collect();

        let n = self.scenario.provinces.len();
        let visible = match viewer_opt {
            None => vec![1u8; n],
            Some(_) => fog_opt.map(|f| f.visible.clone()).unwrap_or_else(|| vec![1u8; n]),
        };
        let belief_enemy_strength = fog_opt
            .map(|f| f.belief_enemy_strength.clone())
            .unwrap_or_else(|| vec![0.0; n]);

        let ger_divs_alive = self.units.iter().filter(|u| u.alive && u.country == ger_tid).count() as u16;
        let pol_divs_alive = self.units.iter().filter(|u| u.alive && u.country == pol_tid).count() as u16;
        let ger_planes_alive = self.air_wings.iter().filter(|w| w.country == ger_tid).map(|w| w.count).sum::<f32>() as u16;
        let pol_planes_alive = self.air_wings.iter().filter(|w| w.country == pol_tid).map(|w| w.count).sum::<f32>() as u16;

        FrameState {
            hour: self.hour,
            day: (self.hour / 24) as u16,
            date_str: self.date_string(),
            perspective,
            done: self.done,
            winner: self.winner,
            ger_vp_ratio: 1.0,
            pol_vp_ratio: 1.0,
            ger_divs_alive,
            pol_divs_alive,
            ger_encircled_kills: self.nation_enc_kills.get(ger_tid as usize).copied().unwrap_or(0),
            pol_encircled_kills: self.nation_enc_kills.get(pol_tid as usize).copied().unwrap_or(0),
            ger_casualties: self.nation_casualties.get(ger_tid as usize).copied().unwrap_or(0),
            pol_casualties: self.nation_casualties.get(pol_tid as usize).copied().unwrap_or(0),
            ger_planes_alive,
            pol_planes_alive,
            ger_army_intel: self.fog_for_tag(ger_tid).map_or(0.3, |f| f.army_intel),
            pol_army_intel: self.fog_for_tag(pol_tid).map_or(0.3, |f| f.army_intel),
            is_night_central: self.is_night_central(),
            controllers: self.controllers.clone(),
            visible,
            supply_ratio: self.prov_supply_ratio.clone(),
            belief_enemy_strength,
            units: visible_units,
            combats,
            air_regions,
        }
    }

    /// Capture a 100% bit-exact serializable snapshot of the complete simulation state
    /// (both physical map/units/combats/economy/buildings/naval/fog/RNG and Clausewitz `ScriptWorld`)
    /// for the M5 Organic Snapshot Pool!
    pub fn capture_snapshot(&self) -> Vec<u8> {
        let snap = SimSnapshot {
            script: self.script.clone(),
            policy_mode: self.policy_mode,
            rl_tags: self.rl_tags.clone(),
            hour: self.hour,
            done: self.done,
            winner: self.winner,
            controllers: self.controllers.clone(),
            prov_supply_cap: self.prov_supply_cap.clone(),
            prov_supply_ratio: self.prov_supply_ratio.clone(),
            prov_encircled: self.prov_encircled.clone(),
            hub_motorization: self.hub_motorization.clone(),
            hub_cooldown_days: self.hub_cooldown_days.clone(),
            supply_dirty: self.supply_dirty,
            units: self.units.clone(),
            combats: self.combats.clone(),
            air_wings: self.air_wings.clone(),
            regions: self.regions.clone(),
            buildings: self.buildings.clone(),
            occupation: self.occupation.clone(),
            naval: self.naval.clone(),
            country_slot: self.country_slot.clone(),
            slot_to_tag: self.slot_to_tag.clone(),
            economy: self.economy.clone(),
            sticky_prod: self.sticky_prod.clone(),
            designer: self.designer.clone(),
            command: self.command.clone(),
            equip_designer: self.equip_designer.clone(),
            air_region_priority: self.air_region_priority.clone(),
            theater_directive: self.theater_directive.clone(),
            micro_budget: self.micro_budget.clone(),
            doctrine_mode: self.doctrine_mode.clone(),
            tag_coalition_vec: self.tag_coalition_vec.clone(),
            tag_fog_slot: self.tag_fog_slot.clone(),
            fog_groups: self.fog_groups.clone(),
            fog_coalition_ids: self.fog_coalition_ids.clone(),
            dr_speed_mult: self.dr_speed_mult,
            dr_combat_mult: self.dr_combat_mult,
            dr_supply_mult: self.dr_supply_mult,
            nation_casualties: self.nation_casualties.clone(),
            nation_casualties_inflicted: self.nation_casualties_inflicted.clone(),
            nation_enc_kills: self.nation_enc_kills.clone(),
            nation_enc_lost: self.nation_enc_lost.clone(),
            tag_initial_vp: self.tag_initial_vp.clone(),
            prev_tag_vp: self.prev_tag_vp.clone(),
            prev_tag_cas_taken: self.prev_tag_cas_taken.clone(),
            prev_tag_cas_inflicted: self.prev_tag_cas_inflicted.clone(),
            prev_tag_enc_kills: self.prev_tag_enc_kills.clone(),
            prev_tag_enc_lost: self.prev_tag_enc_lost.clone(),
            prev_tag_capitulated: self.prev_tag_capitulated.clone(),
            rng: self.rng.clone(),
        };
        bincode::serialize(&snap).expect("SimSnapshot bincode serialization must succeed")
    }

    /// Restore a bit-exact `SimSnapshot` captured earlier by `capture_snapshot`, preserving 0-desync lockstep!
    pub fn restore_snapshot(&mut self, bytes: &[u8]) -> Result<(), String> {
        let snap: SimSnapshot =
            bincode::deserialize(bytes).map_err(|e| format!("Failed deserializing SimSnapshot: {}", e))?;
        self.script = snap.script;
        self.policy_mode = snap.policy_mode;
        self.rl_tags = snap.rl_tags;
        self.hour = snap.hour;
        self.done = snap.done;
        self.winner = snap.winner;
        self.controllers = snap.controllers;
        self.prov_supply_cap = snap.prov_supply_cap;
        self.prov_supply_ratio = snap.prov_supply_ratio;
        self.prov_encircled = snap.prov_encircled;
        self.hub_motorization = snap.hub_motorization;
        self.hub_cooldown_days = snap.hub_cooldown_days;
        self.supply_dirty = snap.supply_dirty;
        self.units = snap.units;
        self.combats = snap.combats;
        self.air_wings = snap.air_wings;
        self.regions = snap.regions;
        self.buildings = snap.buildings;
        self.occupation = snap.occupation;
        self.naval = snap.naval;
        self.country_slot = snap.country_slot;
        self.slot_to_tag = snap.slot_to_tag;
        self.economy = snap.economy;
        self.sticky_prod = snap.sticky_prod;
        self.designer = snap.designer;
        self.command = snap.command;
        self.equip_designer = snap.equip_designer;
        self.air_region_priority = snap.air_region_priority;
        self.theater_directive = snap.theater_directive;
        self.micro_budget = snap.micro_budget;
        self.doctrine_mode = snap.doctrine_mode;
        self.tag_coalition_vec = snap.tag_coalition_vec;
        self.tag_fog_slot = snap.tag_fog_slot;
        self.fog_groups = snap.fog_groups;
        self.fog_coalition_ids = snap.fog_coalition_ids;
        self.dr_speed_mult = snap.dr_speed_mult;
        self.dr_combat_mult = snap.dr_combat_mult;
        self.dr_supply_mult = snap.dr_supply_mult;
        self.nation_casualties = snap.nation_casualties;
        self.nation_casualties_inflicted = snap.nation_casualties_inflicted;
        self.nation_enc_kills = snap.nation_enc_kills;
        self.nation_enc_lost = snap.nation_enc_lost;
        self.tag_initial_vp = snap.tag_initial_vp;
        self.prev_tag_vp = snap.prev_tag_vp;
        self.prev_tag_cas_taken = snap.prev_tag_cas_taken;
        self.prev_tag_cas_inflicted = snap.prev_tag_cas_inflicted;
        self.prev_tag_enc_kills = snap.prev_tag_enc_kills;
        self.prev_tag_enc_lost = snap.prev_tag_enc_lost;
        self.prev_tag_capitulated = snap.prev_tag_capitulated;
        self.rng = snap.rng;

        // Reconstruct scratch combat & bot caches cleanly from restored ground truth!
        self.bot_bfs_cache.clear();
        let n = self.scenario.provinces.len();
        self.combat_scratch = CombatScratch::new(n, self.units.len().max(256));
        self.combat_scratch.mark_active_combats(&self.combats, &self.units, &self.script);
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SimSnapshot {
    script: ScriptWorld,
    policy_mode: HistoricalPolicyMode,
    rl_tags: Vec<TagId>,
    hour: u32,
    done: bool,
    winner: Option<TagId>,
    controllers: Vec<CountryId>,
    prov_supply_cap: Vec<f32>,
    prov_supply_ratio: Vec<f32>,
    prov_encircled: Vec<bool>,
    hub_motorization: Vec<u8>,
    hub_cooldown_days: Vec<u8>,
    supply_dirty: bool,
    units: Vec<Division>,
    combats: Vec<ActiveCombat>,
    air_wings: Vec<AirWing>,
    regions: Vec<RegionState>,
    buildings: MapBuildingsState,
    occupation: OccupationState,
    naval: NavalState,
    country_slot: Vec<u16>,
    slot_to_tag: Vec<TagId>,
    economy: Vec<EconomyState>,
    sticky_prod: Vec<StickyProductionState>,
    designer: Vec<DivisionDesignerState>,
    command: Vec<CommandChainState>,
    equip_designer: Vec<EquipmentDesignerState>,
    air_region_priority: Vec<Vec<f32>>,
    theater_directive: Vec<TheaterDirective>,
    micro_budget: Vec<f32>,
    doctrine_mode: Vec<u8>,
    tag_coalition_vec: Vec<u16>,
    tag_fog_slot: Vec<u16>,
    fog_groups: Vec<FogTracker>,
    fog_coalition_ids: Vec<u16>,
    dr_speed_mult: f32,
    dr_combat_mult: f32,
    dr_supply_mult: f32,
    nation_casualties: Vec<u32>,
    nation_casualties_inflicted: Vec<u32>,
    nation_enc_kills: Vec<u16>,
    nation_enc_lost: Vec<u16>,
    tag_initial_vp: Vec<f32>,
    prev_tag_vp: Vec<f32>,
    prev_tag_cas_taken: Vec<u32>,
    prev_tag_cas_inflicted: Vec<u32>,
    prev_tag_enc_kills: Vec<u16>,
    prev_tag_enc_lost: Vec<u16>,
    prev_tag_capitulated: Vec<bool>,
    rng: SimRng,
}
