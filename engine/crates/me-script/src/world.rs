//! True Per-Tag World State Machine (`ScriptWorld`) — ZERO `NATION_ALM`/`NATION_AXM` bundling!
//!
//! Tracks all 553+ tags (64 on-map 1936 active tags + releasable `VIC`/`SLO`/`CRO` + dynamic `D01..D16` civil-war tags),
//! dynamic `Factions`, concurrent `WarState`s, subjects/autonomy, guarantees, NAPs, military access,
//! wargoals, volunteers, BoP, spy agency & collaboration, timed missions, event queues, flags, variables,
//! arrays, and live `ModifierSet`s!

use crate::ir::*;
use crate::modifiers::ModifierSet;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HistoricalPolicyMode {
    /// Mode 0: Strict `ai_national_focuses` schedule + deterministic `ai_chance` argmax (1:1 save-diff verification!).
    StrictHistorical = 0,
    /// Mode 1: Prunes `focus_factors = 0` & non-historical political roots + DAG descendants; RL diplomatic fork events locked to historical argmax; economic/military focuses & domestic decisions open!
    HistoricalPoliticalRail = 1,
    /// Mode 2: Zero masking — all ahistorical focus branches, event options, civil wars, factions, & wargoals open!
    FullyOpen = 2,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlagEntry {
    pub value: f32,
    pub set_day: u32,
    pub expires_day: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveIdea {
    pub idea_id: IdeaId,
    pub sym: SymId,
    pub slot: IdeaSlot,
    pub days_left: Option<u16>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveDynMod {
    pub mod_id: DynModId,
    pub sym: SymId,
    pub scope_tag: Option<TagId>,
    pub days_left: Option<u16>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveDecision {
    pub dec_id: DecisionId,
    pub sym: SymId,
    pub is_mission: bool,
    pub days_left: u16,
    pub target_tag: Option<TagId>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingEvent {
    pub event_id: EventId,
    pub target_tag: TagId,
    pub from_tag: TagId,
    pub root_tag: TagId,
    pub fire_day: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Wargoal {
    pub target: TagId,
    pub wargoal_sym: SymId,
    pub created_day: u32,
    pub expires_day: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamicFaction {
    pub id: u16,
    pub name_sym: SymId,
    pub leader: TagId,
    pub members: Vec<TagId>,
    pub active: bool,
    pub template_goals: Vec<SymId>,
    pub completed_goals: HashSet<SymId>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamicWar {
    pub id: u16,
    pub attackers: Vec<TagId>,
    pub defenders: Vec<TagId>,
    pub is_civil_war: bool,
    pub start_day: u32,
    pub active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateRuntime {
    pub mod_state_id: u32,
    pub owner: TagId,
    pub controller: TagId,
    pub cores: Vec<TagId>,
    pub claims: Vec<TagId>,
    pub manpower: u32,
    pub max_slots: u8,
    pub extra_slots: i16,
    pub continent: u8,
    pub region_id: u16,
    pub state_cat_sym: SymId,
    pub demilitarized: bool,
    pub impassable: bool,
    pub infra: u8,
    pub civ: u8,
    pub mil: u8,
    pub dockyard: u8,
    pub synth: u8,
    pub fuel_silo: u8,
    pub air_base: u8,
    pub radar: u8,
    pub anti_air: u8,
    pub resources: [f32; 7],
    pub compliance: f32,
    pub resistance: f32,
    pub flags: HashMap<SymId, FlagEntry>,
    pub vars: HashMap<SymId, f32>,
    pub dyn_mods: Vec<ActiveDynMod>,
}

/// Side-effect commands emitted by `ScriptWorld` for the physical `me-sim` engine to execute
/// (OOB spawning, unit transfers, civil war splits, railways, stockpile/manpower/XP deltas!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SimBridgeOp {
    LoadOob { tag: TagId, oob_sym: SymId },
    AddEquipment { tag: TagId, eq_sym: SymId, amount: f32 },
    SendEquipment { from: TagId, to: TagId, eq_sym: SymId, amount: f32 },
    AddManpower { tag: TagId, amount: f32 },
    TransferTroops { from: TagId, to: TagId },
    BuildRailway { level: u8, path: Vec<u32>, start_state: Option<u32>, target_state: Option<u32> },
    StateControllerChanged { state_idx: StateIdx, old_ctrl: TagId, new_ctrl: TagId },
    StateOwnerChanged { state_idx: StateIdx, old_owner: TagId, new_owner: TagId },
    AddProvBuilding { state_idx: StateIdx, prov_id: u32, kind: BuildingKind, level: i16 },
    AddVictoryPoints { prov_id: u32, value: f32 },
    WarDeclared { attacker: TagId, defender: TagId },
    CivilWarStarted { orig: TagId, rebel: TagId, size: f32 },
    CountryAnnexed { annexer: TagId, victim: TagId, transfer_troops: bool },
    CreateUnit { tag: TagId, state_idx: Option<StateIdx>, count: u8 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CountryRuntime {
    pub tag: TagId,
    pub original_tag: TagId,
    pub exists: bool,
    pub reserved: bool,
    pub has_pride_of_the_fleet: bool,
    pub is_major: bool,
    pub capitulated: bool,
    pub surrender_progress: f32,
    pub legitimacy: f32,
    pub capital_state: Option<StateIdx>,
    pub ruling_party: u8,
    pub elections_allowed: bool,
    pub last_election: Option<GameDate>,
    pub election_frequency: u16,
    pub party_popularity: [f32; 4],
    pub pp: f32,
    pub cp: f32,
    pub base_stability: f32,
    pub base_war_support: f32,
    pub army_xp: f32,
    pub navy_xp: f32,
    pub air_xp: f32,
    pub research_slots: u8,
    pub convoys: u32,
    pub manpower_bonus: f32,
    pub offsite_civ: i16,
    pub offsite_mil: i16,
    pub offsite_dock: i16,
    // Diplomacy
    pub faction_id: Option<u16>,
    pub overlord: Option<TagId>,
    pub autonomy_id: Option<AutonomyId>,
    pub autonomy_score: f32,
    pub guarantees: Vec<TagId>,
    pub non_aggression_pacts: Vec<TagId>,
    pub military_access: Vec<TagId>,
    pub opinions: HashMap<TagId, i16>,
    pub opinion_mods: HashSet<(TagId, SymId)>,
    pub wargoals: Vec<Wargoal>,
    pub volunteers_sent: HashMap<TagId, u16>,
    pub added_tension: f32,
    pub country_leader: Option<SymId>,
    pub bop_mods: HashSet<SymId>,
    // Focuses, Ideas, Dynamic Modifiers, Decisions, Characters, Techs, BoP, Intel
    pub focus_tree_id: FocusTreeId,
    pub active_focus: Option<FocusId>,
    pub focus_progress_days: f32,
    pub completed_focuses: HashSet<SymId>,
    /// Active parallel/Inner-Circle shining focuses (`activate_shine_on_focus` / `has_shine_effect_on_focus`).
    pub shining_focuses: HashSet<SymId>,
    pub ideas: Vec<ActiveIdea>,
    pub dyn_mods: Vec<ActiveDynMod>,
    pub active_decisions: Vec<ActiveDecision>,
    pub decision_cooldowns: HashMap<DecisionId, u16>,
    pub fired_once_decisions: HashSet<DecisionId>,
    pub activated_targeted_decisions: Vec<(DecisionId, TagId)>,
    pub fired_targeted_decisions: HashSet<(DecisionId, TagId)>,
    pub characters: HashSet<SymId>,
    pub techs: HashSet<SymId>,
    pub doctrines: HashSet<SymId>,
    pub special_projects: HashSet<SymId>,
    pub tech_bonuses: Vec<(SymId, f32, u8)>,
    pub doctrine_reductions: Vec<(SymId, f32, u8)>,
    pub has_intel_agency: bool,
    pub agency_upgrades: HashSet<SymId>,
    pub collaborations: HashMap<TagId, f32>,
    pub bop: Option<(BopId, f32)>,
    pub cosmetic_tag: Option<SymId>,
    pub ai_plan_id: Option<AiPlanId>,
    /// Precomputed DAG-descendant blocked focuses for `HistoricalPoliticalRail` (Mode 1)!
    pub mode1_blocked_focuses: HashSet<SymId>,
    pub ai_strategy_overrides: HashMap<(SymId, TagId), i16>,
    // Flags, Variables, Arrays
    pub flags: HashMap<SymId, FlagEntry>,
    pub vars: HashMap<SymId, f32>,
    pub arrays: HashMap<SymId, Vec<f32>>,
    // Cached live physical & modifier aggregates
    pub modifiers: ModifierSet,
    pub modifiers_dirty: bool,
    /// Synced from `me-sim` physical world for accurate Clausewitz triggers (`num_divisions`, `has_army_manpower`, `has_manpower`)!
    pub synced_num_divisions: f32,
    pub synced_army_manpower: f32,
    pub synced_manpower_pool: f32,
    pub synced_fuel: f32,
    pub synced_fuel_ratio: f32,
    pub synced_air_planes: [f32; 4], // [all, fighter, cas, bomber]
    pub synced_equip_stockpile: HashMap<SymId, f32>,
}

impl CountryRuntime {
    pub fn new(tag: TagId) -> Self {
        Self {
            tag,
            original_tag: tag,
            exists: false,
            reserved: false,
            has_pride_of_the_fleet: false,
            is_major: false,
            capitulated: false,
            surrender_progress: 0.0,
            legitimacy: 50.0,
            capital_state: None,
            ruling_party: IDEO_NEUTRALITY,
            elections_allowed: false,
            last_election: None,
            election_frequency: 48,
            party_popularity: [25.0, 25.0, 25.0, 25.0],
            pp: 0.0,
            cp: 0.0,
            base_stability: 0.50,
            base_war_support: 0.50,
            army_xp: 0.0,
            navy_xp: 0.0,
            air_xp: 0.0,
            research_slots: 2,
            convoys: 0,
            manpower_bonus: 0.0,
            offsite_civ: 0,
            offsite_mil: 0,
            offsite_dock: 0,
            faction_id: None,
            overlord: None,
            autonomy_id: None,
            autonomy_score: 0.0,
            guarantees: Vec::new(),
            non_aggression_pacts: Vec::new(),
            military_access: Vec::new(),
            opinions: HashMap::new(),
            opinion_mods: HashSet::new(),
            wargoals: Vec::new(),
            volunteers_sent: HashMap::new(),
            added_tension: 0.0,
            country_leader: None,
            bop_mods: HashSet::new(),
            focus_tree_id: 0,
            active_focus: None,
            focus_progress_days: 0.0,
            completed_focuses: HashSet::new(),
            shining_focuses: HashSet::new(),
            ideas: Vec::new(),
            dyn_mods: Vec::new(),
            active_decisions: Vec::new(),
            decision_cooldowns: HashMap::new(),
            fired_once_decisions: HashSet::new(),
            activated_targeted_decisions: Vec::new(),
            fired_targeted_decisions: HashSet::new(),
            characters: HashSet::new(),
            techs: HashSet::new(),
            doctrines: HashSet::new(),
            special_projects: HashSet::new(),
            tech_bonuses: Vec::new(),
            doctrine_reductions: Vec::new(),
            has_intel_agency: false,
            agency_upgrades: HashSet::new(),
            collaborations: HashMap::new(),
            bop: None,
            cosmetic_tag: None,
            ai_plan_id: None,
            mode1_blocked_focuses: HashSet::new(),
            ai_strategy_overrides: HashMap::new(),
            flags: HashMap::new(),
            vars: HashMap::new(),
            arrays: HashMap::new(),
            modifiers: ModifierSet::default(),
            modifiers_dirty: true,
            synced_num_divisions: 0.0,
            synced_army_manpower: 0.0,
            synced_manpower_pool: 0.0,
            synced_fuel: 0.0,
            synced_fuel_ratio: 1.0,
            synced_air_planes: [0.0; 4],
            synced_equip_stockpile: HashMap::new(),
        }
    }

    #[inline]
    pub fn effective_stability(&self) -> f32 {
        // Exact HOI4 `00_defines.lua`: BASE_STABILITY_PARTY_POPULARITY_FACTOR = 0.15
        let pop_bonus = (self.party_popularity[self.ruling_party.min(3) as usize] / 100.0) * 0.15;
        (self.base_stability + pop_bonus + self.modifiers.stability_factor).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn effective_war_support(&self) -> f32 {
        (self.base_war_support + self.modifiers.war_support_factor).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn effective_cg_ratio(&self) -> f32 {
        self.modifiers.effective_consumer_goods_ratio(self.effective_stability())
    }

    #[inline]
    pub fn effective_surrender_limit(&self, collab_pct: f32) -> f32 {
        self.modifiers.effective_surrender_limit(collab_pct)
    }

    #[inline]
    pub fn effective_recruitable_pop(&self) -> f32 {
        self.modifiers.effective_recruitable_pop()
    }

    #[inline]
    pub fn agency_level(&self) -> u8 {
        if !self.has_intel_agency {
            0
        } else {
            (1 + self.agency_upgrades.len() / 3).min(3) as u8
        }
    }
}

/// Interactive event awaiting RL decision (used in Mode 2 `FullyOpen` for RL-controlled tags).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingRlEvent {
    pub event_id: EventId,
    pub target_tag: TagId,
    pub from_tag: TagId,
    pub legal_options: Vec<u8>,
}

/// Full Clausewitz Strategic World Runtime (`ScriptWorld`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptWorld {
    pub mode: HistoricalPolicyMode,
    pub day: u32,
    pub date: GameDate,
    pub world_tension: f32,
    /// Exact HOI4 per-source threat ledger (`EDO_defines.lua`: `TENSION_DECAY_DAILY = 0.01` -> `0.0001/day` per source!).
    pub threat_sources: Vec<f32>,
    pub countries: Vec<CountryRuntime>,
    pub active_tags: Vec<TagId>,
    pub rl_tags: HashSet<TagId>,
    pub states: Vec<StateRuntime>,
    pub factions: Vec<DynamicFaction>,
    pub wars: Vec<DynamicWar>,
    pub global_flags: HashMap<SymId, FlagEntry>,
    pub global_vars: HashMap<SymId, f32>,
    pub global_event_targets: HashMap<SymId, TagId>,
    pub global_state_targets: HashMap<SymId, StateIdx>,
    pub fired_once_events: HashSet<EventId>,
    pub pending_events: Vec<PendingEvent>,
    pub pending_rl_events: Vec<PendingRlEvent>,
    /// Precomputed state-to-neighbor-state adjacency (optional, populated from map graph!)
    pub state_neighbors: Vec<Vec<StateIdx>>,
    pub bridge_ops: Vec<SimBridgeOp>,
    /// Deterministic splitmix64 PRNG state (0-desync lockstep!).
    pub rng_state: u64,
    /// Mandatory runtime audit ledger: `(unimplemented_sym, caller_context) -> execution_count`!
    pub runtime_unimplemented_hits: HashMap<(SymId, String), u64>,
    /// Event trace log for verification & forensic reporting: `(day, date_packed, tag, event_name)`.
    pub event_log: Vec<(u32, TagId, String)>,
    pub focus_log: Vec<(u32, TagId, String)>,
    pub war_log: Vec<(u32, TagId, TagId)>,
    /// Precomputed indices of non-triggered MTTH events for fast daily checks.
    pub mtth_event_ids: Vec<EventId>,
    /// Precomputed indices of auto-activating mission decisions.
    pub auto_mission_ids: Vec<DecisionId>,
    /// Cached state counts/factory totals per tag (refreshed lazily/daily for O(1) triggers!).
    pub cached_tag_civ: Vec<i32>,
    pub cached_tag_mil: Vec<i32>,
    pub cached_tag_dock: Vec<i32>,
    pub cached_tag_owned: Vec<u16>,
    pub cached_tag_ctrl: Vec<u16>,
    pub cached_tag_occ: Vec<u16>,
    #[serde(skip)]
    pub exec_depth: u16,
}

impl ScriptWorld {
    #[inline]
    pub fn next_rand_u64(&mut self) -> u64 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_rand_f32(&mut self) -> f32 {
        ((self.next_rand_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    pub fn is_historical(&self) -> bool {
        matches!(
            self.mode,
            HistoricalPolicyMode::StrictHistorical | HistoricalPolicyMode::HistoricalPoliticalRail
        )
    }

    /// Add a positive or negative World Tension delta using authentic HOI4 per-source threat decay!
    pub fn add_threat(&mut self, delta: f32) {
        if delta > 0.0 {
            self.threat_sources.push(delta);
        } else if delta < 0.0 {
            let mut rem = -delta;
            for s in self.threat_sources.iter_mut().rev() {
                if rem <= 0.0 {
                    break;
                }
                let take = (*s).min(rem);
                *s -= take;
                rem -= take;
            }
            self.threat_sources.retain(|&x| x > 1e-5);
        }
        self.world_tension = self.threat_sources.iter().copied().sum::<f32>().clamp(0.0, 1.0);
    }

    /// Daily World Tension decay matching `EDO_defines.lua` (`TENSION_DECAY_DAILY = 0.01` on 0..100 scale = `0.0001/day`).
    pub fn tick_daily_threat_decay(&mut self) {
        if self.threat_sources.is_empty() {
            self.world_tension = 0.0;
            return;
        }
        for s in &mut self.threat_sources {
            *s = (*s - 0.0001).max(0.0);
        }
        self.threat_sources.retain(|&x| x > 1e-5);
        self.world_tension = self.threat_sources.iter().copied().sum::<f32>().clamp(0.0, 1.0);
    }

    pub fn recompute_state_caches(&mut self) {
        let nt = self.countries.len();
        self.cached_tag_civ.resize(nt, 0);
        self.cached_tag_mil.resize(nt, 0);
        self.cached_tag_dock.resize(nt, 0);
        self.cached_tag_owned.resize(nt, 0);
        self.cached_tag_ctrl.resize(nt, 0);
        self.cached_tag_occ.resize(nt, 0);
        self.cached_tag_civ.fill(0);
        self.cached_tag_mil.fill(0);
        self.cached_tag_dock.fill(0);
        self.cached_tag_owned.fill(0);
        self.cached_tag_ctrl.fill(0);
        self.cached_tag_occ.fill(0);

        for st in &self.states {
            let own = st.owner as usize;
            let ctl = st.controller as usize;
            if own < nt {
                self.cached_tag_owned[own] = self.cached_tag_owned[own].saturating_add(1);
            }
            if ctl < nt {
                self.cached_tag_ctrl[ctl] = self.cached_tag_ctrl[ctl].saturating_add(1);
                self.cached_tag_civ[ctl] += st.civ as i32;
                self.cached_tag_mil[ctl] += st.mil as i32;
                self.cached_tag_dock[ctl] += st.dockyard as i32;
                if own != ctl {
                    self.cached_tag_occ[ctl] = self.cached_tag_occ[ctl].saturating_add(1);
                }
            }
        }
        // Include real `add_offsite_building` (e.g., USA 300 CIV + 10 MIL, CAN 12 CIV + 4 MIL!)
        for (i, c) in self.countries.iter().enumerate() {
            if c.exists {
                self.cached_tag_civ[i] = (self.cached_tag_civ[i] + c.offsite_civ as i32).max(0);
                self.cached_tag_mil[i] = (self.cached_tag_mil[i] + c.offsite_mil as i32).max(0);
                self.cached_tag_dock[i] = (self.cached_tag_dock[i] + c.offsite_dock as i32).max(0);
            }
        }
    }

    pub fn refresh_active_tags(&mut self) {
        self.active_tags.clear();
        for c in &self.countries {
            if c.exists {
                self.active_tags.push(c.tag);
            }
        }
    }

    pub fn are_at_war(&self, a: TagId, b: TagId) -> bool {
        if a == b || a == TAG_NONE || b == TAG_NONE {
            return false;
        }
        for w in &self.wars {
            if !w.active {
                continue;
            }
            if (w.attackers.contains(&a) && w.defenders.contains(&b))
                || (w.attackers.contains(&b) && w.defenders.contains(&a))
            {
                return true;
            }
        }
        false
    }

    pub fn has_any_war(&self, a: TagId) -> bool {
        self.wars
            .iter()
            .any(|w| w.active && (w.attackers.contains(&a) || w.defenders.contains(&a)))
    }

    #[inline]
    pub fn is_at_war(&self, a: TagId) -> bool {
        self.has_any_war(a)
    }

    /// Exact HOI4 effective stability including war penalty (`BASE_STABILITY_WAR_FACTOR = -0.20`).
    #[inline]
    pub fn effective_stability_of(&self, tid: TagId) -> f32 {
        let Some(c) = self.countries.get(tid as usize) else { return 0.5 };
        let war_pen = if self.has_any_war(tid) { -0.20 } else { 0.0 };
        let pop_bonus = (c.party_popularity[c.ruling_party.min(3) as usize] / 100.0) * 0.15;
        (c.base_stability + pop_bonus + war_pen + c.modifiers.stability_factor).clamp(0.0, 1.0)
    }

    /// Exact HOI4 effective war support including World Tension (`WAR_SUPPORT_TENSION_IMPACT = 0.40`),
    /// defensive war (`+0.20`), and offensive war (`-0.20`).
    #[inline]
    pub fn effective_war_support_of(&self, tid: TagId) -> f32 {
        let Some(c) = self.countries.get(tid as usize) else { return 0.5 };
        let wt_bonus = self.world_tension.clamp(0.0, 1.0) * 0.40;
        let def_bonus = if self.has_defensive_war(tid, None) { 0.20 } else { 0.0 };
        let off_pen = if self.has_offensive_war(tid, None) && def_bonus == 0.0 { -0.20 } else { 0.0 };
        (c.base_war_support + wt_bonus + def_bonus + off_pen + c.modifiers.war_support_factor).clamp(0.0, 1.0)
    }

    pub fn has_offensive_war(&self, a: TagId, target: Option<TagId>) -> bool {
        self.wars.iter().any(|w| {
            w.active
                && w.attackers.contains(&a)
                && target.map_or(true, |t| w.defenders.contains(&t))
        })
    }

    pub fn has_defensive_war(&self, a: TagId, target: Option<TagId>) -> bool {
        self.wars.iter().any(|w| {
            w.active
                && w.defenders.contains(&a)
                && target.map_or(true, |t| w.attackers.contains(&t))
        })
    }

    pub fn has_war_together(&self, a: TagId, b: TagId) -> bool {
        if a == b {
            return false;
        }
        self.wars.iter().any(|w| {
            w.active
                && ((w.attackers.contains(&a) && w.attackers.contains(&b))
                    || (w.defenders.contains(&a) && w.defenders.contains(&b)))
        })
    }

    pub fn in_same_faction(&self, a: TagId, b: TagId) -> bool {
        if a == b || a == TAG_NONE || b == TAG_NONE {
            return false;
        }
        let fa = self.countries.get(a as usize).and_then(|c| c.faction_id);
        let fb = self.countries.get(b as usize).and_then(|c| c.faction_id);
        fa.is_some() && fa == fb
    }

    pub fn faction_leader_of(&self, a: TagId) -> Option<TagId> {
        let fid = self.countries.get(a as usize)?.faction_id?;
        self.factions.get(fid as usize).filter(|f| f.active).map(|f| f.leader)
    }

    pub fn are_allied(&self, a: TagId, b: TagId) -> bool {
        if a == b {
            return true;
        }
        self.in_same_faction(a, b)
            || self.has_war_together(a, b)
            || self.countries.get(a as usize).and_then(|c| c.overlord) == Some(b)
            || self.countries.get(b as usize).and_then(|c| c.overlord) == Some(a)
    }

    /// Exact HOI4 `any_home_area_neighbor_country`: countries bordering the contiguous land component
    /// of controlled states connected to `tag`'s capital state (excludes overseas colonies across seas!).
    pub fn home_area_neighbors(&self, tag: TagId) -> Vec<TagId> {
        let mut out = Vec::new();
        if tag == TAG_NONE || (tag as usize) >= self.countries.len() || self.state_neighbors.len() != self.states.len() {
            return out;
        }
        let Some(cap) = self.countries[tag as usize].capital_state else {
            return out;
        };
        if (cap as usize) >= self.states.len() {
            return out;
        }
        let mut visited = vec![false; self.states.len()];
        let mut queue = std::collections::VecDeque::new();
        // Seed BFS from capital state (or any state owned+controlled by `tag` on the capital's continent if capital was lost)
        if self.states[cap as usize].controller == tag {
            visited[cap as usize] = true;
            queue.push_back(cap as usize);
        } else {
            let cap_cont = self.states[cap as usize].continent;
            for (si, st) in self.states.iter().enumerate() {
                if st.controller == tag && st.continent == cap_cont {
                    visited[si] = true;
                    queue.push_back(si);
                    break;
                }
            }
        }
        let mut seen_tags = HashSet::new();
        while let Some(si) = queue.pop_front() {
            for &nb in &self.state_neighbors[si] {
                let nbi = nb as usize;
                let nc = self.states[nbi].controller;
                if nc == tag {
                    if !visited[nbi] {
                        visited[nbi] = true;
                        queue.push_back(nbi);
                    }
                } else if nc != TAG_NONE && seen_tags.insert(nc) {
                    out.push(nc);
                }
            }
        }
        out
    }

    pub fn are_neighbors(&self, a: TagId, b: TagId) -> bool {
        if a == b || a == TAG_NONE || b == TAG_NONE {
            return false;
        }
        if self.state_neighbors.len() == self.states.len() {
            // Exact HOI4 engine rule: country border adjacency uses state `controller` (NOT `owner`!),
            // so capitulated countries controlling 0 states never block Barbarossa (`GER_war_with_the_ussr`),
            // and GER controlling Western Poland IS recognized as neighboring SOV in Eastern Poland!
            for (si, st) in self.states.iter().enumerate() {
                if st.controller == a {
                    for &nb in &self.state_neighbors[si] {
                        let nst = &self.states[nb as usize];
                        if nst.controller == b {
                            return true;
                        }
                    }
                }
            }
            false
        } else {
            // Fallback when state adjacency wasn't provided yet (standalone unit tests)
            true
        }
    }

    /// Recompute `ModifierSet` for `tag` from 100% real active ideas, dynamic modifiers (reading live vars!),
    /// active timed decisions, BoP range modifiers, and autonomy state modifiers!
    pub fn recompute_modifiers(&mut self, db: &CompiledScriptDb, tag: TagId) {
        let ti = tag as usize;
        if ti >= self.countries.len() {
            return;
        }
        let mut ms = ModifierSet::default();
        let vars = self.countries[ti].vars.clone();

        // 1. Active Ideas (national spirits, laws, advisors, high command, chiefs)
        for ai in &self.countries[ti].ideas {
            if let Some(idef) = db.ideas.get(ai.idea_id as usize) {
                ms.apply_entries(db, &idef.modifier, &vars);
                for tm in &idef.targeted_modifiers {
                    if let TagRef::Fixed(ttag) = tm.target {
                        for m in &tm.mods {
                            let val = match m.val {
                                ModVal::Const(x) => x,
                                ModVal::Var(sym) => vars.get(&sym).copied().unwrap_or(0.0),
                            };
                            match db.sym_name(m.key) {
                                "attack_bonus_against" => *ms.targeted_attack.entry(ttag).or_default() += val,
                                "defense_bonus_against" => *ms.targeted_defense.entry(ttag).or_default() += val,
                                _ => {}
                            }
                        }
                    }
                }
            }
        }

        // 2. Active Variable-Driven Dynamic Modifiers (`GER_mefo_bills_modifier`, `SOV_red_army_dynamic_modifier`, ...)
        for adm in &self.countries[ti].dyn_mods {
            if let Some(ddef) = db.dyn_mods.get(adm.mod_id as usize) {
                ms.apply_entries(db, &ddef.modifier, &vars);
            }
        }

        // 3. Active Timed Decisions (`days_remove` modifiers like `improved_worker_conditions` & `war_bonds`!)
        for ad in &self.countries[ti].active_decisions {
            if let Some(ddef) = db.decisions.get(ad.dec_id as usize) {
                ms.apply_entries(db, &ddef.modifier, &vars);
            }
        }

        // 4. Active Power Balance (`common/bop/`) range modifiers!
        if let Some((bop_id, val)) = self.countries[ti].bop {
            if let Some(bdef) = db.bops.get(bop_id as usize) {
                for rng in &bdef.ranges {
                    if val >= rng.min && val <= rng.max {
                        ms.apply_entries(db, &rng.modifier, &vars);
                    }
                }
            }
        }

        // 5. Autonomy State modifiers (if subject!)
        if let Some(aid) = self.countries[ti].autonomy_id {
            if let Some(adef) = db.autonomy_states.get(aid as usize) {
                ms.apply_entries(db, &adef.modifier, &vars);
            }
        }

        // 6. Active Country Leader trait modifiers (`GER_der_fuhrer`, `dictator`, `il_duce`, etc.!)
        if let Some(lch) = self.countries[ti].country_leader {
            let rp = self.countries[ti].ruling_party;
            if let Some(roles) = db.char_leaders.get(&lch) {
                if let Some(role) = roles.iter().find(|r| r.ideo == rp).or_else(|| roles.first()) {
                    ms.apply_entries(db, &role.modifier, &vars);
                }
            }
        }

        // 7. Controlled Gotterdammerung Landmark Buildings (`01_landmark_buildings.txt`: Eiffel Tower, Colosseum, Reichstag, Big Ben, Statue of Liberty, Kremlin, ...)
        let orig = self.countries[ti].original_tag;
        for lm in &db.landmarks {
            if let Some(st) = self.states.get(lm.state_idx as usize) {
                if st.controller == tag
                    && (lm.enable_for_controllers.is_empty()
                        || lm.enable_for_controllers.contains(&tag)
                        || lm.enable_for_controllers.contains(&orig))
                {
                    ms.apply_entries(db, &lm.modifier, &vars);
                }
            }
        }

        // 8. Man the Guns Pride of the Fleet static modifier (`00_static_modifiers.txt`: `pride_of_the_fleet_country = { war_support_factor = 0.05 }`)
        if self.countries[ti].has_pride_of_the_fleet {
            ms.war_support_factor += 0.05;
        }

        self.countries[ti].modifiers = ms;
        self.countries[ti].modifiers_dirty = false;
    }

    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x0000_0100_0000_01B3;
        h ^= (self.day as u64) | (((self.world_tension * 1000.0) as u64) << 32);
        h = h.wrapping_mul(PRIME);
        h ^= self.rng_state;
        h = h.wrapping_mul(PRIME);
        for &tid in &self.active_tags {
            let c = &self.countries[tid as usize];
            let v = (tid as u64)
                | ((c.ruling_party as u64) << 16)
                | ((c.completed_focuses.len() as u64) << 20)
                | ((c.ideas.len() as u64) << 32)
                | (((c.pp * 10.0) as i64 as u64 & 0xFFFF) << 44);
            h ^= v;
            h = h.wrapping_mul(PRIME);
        }
        for w in &self.wars {
            if w.active {
                h ^= (w.id as u64) | ((w.attackers.len() as u64) << 16) | ((w.defenders.len() as u64) << 32);
                h = h.wrapping_mul(PRIME);
            }
        }
        h
    }
}
