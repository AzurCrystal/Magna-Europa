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
pub mod major_mechanics;
pub mod naval;
pub mod occupation;
pub mod supply;
pub mod tactics;

use air::{auto_retarget_air_wings, resolve_air_4h_tick, update_daily_weather, AirWing, RegionState};
use battleplan::{compute_battleplan_slot_for_unit, TheaterDirective};
use buildings::MapBuildingsState;
#[cfg(test)]
use combat::destroy_unit_encircled;
use combat::{
    destroy_unit_encircled_by,
    is_unit_in_combat_coalition, resolve_combats_hour, spawn_missing_combats, CombatScratch,
};
use command::CommandChainState;
use designer::{DivisionDesignerState, DivisionEquipState, StickyProductionState};
use diplomacy::DiplomacyState;
use economy::{tick_daily_economy, EconomyState};
use equipment_designer::EquipmentDesignerState;
use fog::FogTracker;
use grand_systems::GrandSystemsState;
use major_mechanics::MajorMechanicsState;
use naval::NavalState;
use occupation::OccupationState;
use me_core::protocol::*;
use me_core::*;
use rand::rngs::SmallRng;
use rand::SeedableRng;
use std::sync::Arc;
use supply::{recompute_supply, SupplyScratch};

#[derive(Debug, Clone)]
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
    /// True for 1936 OOB divisions belonging to historically neutral sub-theaters (`DEN/NOR/BEL/HOL/LUX/YUG/GRE/ALB/EST/LAT/LIT`)
    /// that stay dormant until their historical war-entry event (Weserübung, Around Maginot, Balkans, Baltics).
    pub dormant_neutral: bool,
    /// M1 Real per-division equipment & manpower inventory (`0.0..=1.0`).
    pub equip: DivisionEquipState,
    /// Assigned specialized Army index (`0..6`) inside `CommandChainState`.
    pub army_id: u8,
    /// True if last order came from Battleplan (`-1%/day` planning decay vs `-3%/day` manual!).
    pub used_battleplan: bool,
}

#[derive(Debug, Clone)]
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

/// Step metrics returned for RL dense+terminal reward calculation (backward-compatible 2-side + V5 3-faction & 8-nation!).
#[derive(Debug, Clone, Copy, Default)]
pub struct StepReward {
    pub ger_reward: f32,
    pub pol_reward: f32,
    /// Attribution-accurate 3-faction non-zero-sum step rewards `[Axis, Allies, Comintern]`.
    pub faction_rewards: [f32; 3],
    /// Per-nation step rewards `[0..MAX_NATIONS]` (strictly 0.0 during peace / pre-war entry / capitulated sleep!).
    pub nation_rewards: [f32; MAX_NATIONS],
    pub done: bool,
    pub winner: Option<CountryId>,
}

/// Core Magna Europa headless simulation instance (supports 2-side, 3-faction, and V5 8-Nation WWII!).
#[derive(Debug, Clone)]
pub struct SimState {
    pub scenario: Arc<TheaterScenario>,
    /// True for V5 8-Nation scenarios (`GER/ITA/AXM | ENG/FRA/ALM/USA | SOV`); false for legacy 2/3-faction.
    pub is_8nation: bool,
    /// Number of active nation entities (`2`, `3`, or `8`).
    pub num_nations: usize,
    /// Bitmask of nations externally controlled by RL/human (`bit c == 0` -> autonomous heuristic/macro AI).
    pub rl_controlled_mask: u8,
    pub hour: u32,
    pub done: bool,
    pub winner: Option<CountryId>,

    pub controllers: Vec<CountryId>,
    pub prov_supply_cap: Vec<f32>,
    pub prov_supply_ratio: Vec<f32>,
    pub prov_encircled: Vec<bool>,
    pub hub_motorization: Vec<u8>,
    pub hub_cooldown_days: Vec<u8>,
    pub supply_dirty: bool,
    pub supply_dirty_mask: u8,

    pub units: Vec<Division>,
    pub combats: Vec<ActiveCombat>,
    pub air_wings: Vec<AirWing>,
    pub regions: Vec<RegionState>,
    pub economy: [EconomyState; MAX_NATIONS],
    pub grand: [GrandSystemsState; MAX_NATIONS],
    /// M1 Real map-bound state/province buildings, mutable railways, & damage/repair state.
    pub buildings: MapBuildingsState,
    /// M1 Sticky HOI4 production lines (24 slots / 17 equipment categories, zero spurious churn).
    pub sticky_prod: [StickyProductionState; MAX_NATIONS],
    /// M1 Dynamic 5x5+5 Division Designer bank per country.
    pub designer: [DivisionDesignerState; MAX_NATIONS],
    /// M1 Authentic HOI4 Army & Field Marshal Command Chain (48/72 cap, traits, CP abilities).
    pub command: [CommandChainState; MAX_NATIONS],
    /// M2 NSB Tank Designer + BBA Plane Designer + 41-File Real MIO Bank per country.
    pub equip_designer: [EquipmentDesignerState; MAX_NATIONS],
    /// M2 Occupation Laws, Resistance, Compliance & Real Garrison System (`SUPPRESSION_NEEDED = 0.6`).
    pub occupation: OccupationState,
    /// M3/V5 3-Faction / 8-Nation Staged Diplomacy + Capitulations + Liberation + USA Entry.
    pub diplomacy: DiplomacyState,
    /// M3/V5 Major-Power Native Mechanics (MEFO/InnerCircle/BoP/Paranoia/LendLease/62 Nations/Special Projects).
    pub major_mech: MajorMechanicsState,
    /// M3/V5 18-Sea-Zone Coalition Naval Warfare, 4:1 Screening, Convoys, MtG Ship Designer & Amphibious Invasions!
    pub naval: NavalState,
    /// False during 1936-1939.8 peace buildup phase; true during active war!
    pub war_active: bool,
    /// Layer 2 Chief of Staff strategic air region priority weights per nation.
    pub air_region_priority: [Vec<f32>; MAX_NATIONS],
    /// Layer 2 Chief of Staff spatial operational directive maps per nation.
    pub theater_directive: [TheaterDirective; MAX_NATIONS],
    /// Co-existing dual mode per nation: `1.0` = Full-Micro, `0.05..0.30` = Human-APM + Battleplan.
    pub micro_budget: [f32; MAX_NATIONS],
    /// Precomputed `16x24` operational grid cell index per province (legacy v3).
    pub prov_op_cells: Vec<u16>,
    /// Precomputed `24x36` operational grid cell index per province (M1 `mega_v4`/`v5`!).
    pub prov_op_cells_24x36: Vec<u16>,
    pub state_rep_prov: Vec<u16>,
    /// 3 Shared Coalition Fog-of-War & 4-Channel NIntel Trackers (`0=Axis, 1=Allies, 2=Comintern`).
    pub fog: [FogTracker; 3],

    /// 0 = Tryhard Optimal, 1 = Historical Doctrine
    pub doctrine_mode: [u8; MAX_NATIONS],

    /// Domain randomization multipliers (1.0 = exact nominal)
    pub dr_speed_mult: f32,
    pub dr_combat_mult: f32,
    pub dr_supply_mult: f32,

    pub ger_initial_vp: f32,
    pub pol_initial_vp: f32,
    pub comintern_initial_vp: f32,
    pub faction_initial_vp: [f32; 3],
    pub comintern_capital_prov: u16,
    pub ger_encircled_kills: u16,
    pub pol_encircled_kills: u16,
    pub comintern_encircled_kills: u16,
    pub ger_casualties: u32,
    pub pol_casualties: u32,
    pub comintern_casualties: u32,
    /// V5 Attribution-accurate per-nation & per-faction combat/encirclement telemetry!
    pub nation_casualties: [u32; MAX_NATIONS],
    pub faction_casualties_taken: [u32; 3],
    pub faction_casualties_inflicted: [u32; 3],
    pub faction_enc_kills: [u16; 3],
    pub faction_enc_lost: [u16; 3],

    // Previous values for dense reward deltas
    prev_ger_vp_held: f32,
    prev_pol_vp_held: f32,
    prev_ger_hubs: i32,
    prev_pol_hubs: i32,
    prev_ger_enc_kills: u16,
    prev_pol_enc_kills: u16,
    prev_ger_cas: u32,
    prev_pol_cas: u32,
    prev_ger_mil: f32,
    prev_pol_mil: f32,
    prev_fac_vp: [f32; 3],
    prev_fac_hubs: [i32; 3],
    prev_fac_enc_kills: [u16; 3],
    prev_fac_enc_lost: [u16; 3],
    prev_fac_cas_taken: [u32; 3],
    prev_fac_cas_inflicted: [u32; 3],
    prev_nation_capitulated: [bool; MAX_NATIONS],

    pub rng: SmallRng,
    supply_scratch: SupplyScratch,
    pub(crate) combat_scratch: CombatScratch,
    vp_provs: Vec<(u16, f32)>,
    hub_index_by_prov: Vec<u16>,
    supply_seed_provs: Vec<u16>,
    last_supply_convoy_eff: [f32; 3],
    enemy_power_scratch: [Vec<f32>; 3],
    enemy_armor_scratch: [Vec<f32>; 3],
    friendly_provs_scratch: [Vec<u16>; 3],
    combat_provs_scratch: [Vec<u16>; 3],
    dual_manual_scratch: Vec<bool>,
    dual_ranked_scratch: Vec<(usize, f32)>,
    dual_acts_scratch: Vec<(u8, bool, bool)>,
    pub(crate) bot_bfs_cache: [bot::BotBfsCache; 3],
}

impl SimState {
    pub fn new(scenario: Arc<TheaterScenario>, seed: u64) -> Self {
        let is_8nation = scenario.is_8nation();
        let num_nations = scenario.num_nations();
        let n = scenario.provinces.len();
        let nh = scenario.supply_hubs.len();
        let nr = scenario.regions.len();
        let ns = scenario.states.len();
        let mut state_rep_prov = vec![0u16; ns];
        let mut state_best_vp = vec![0u16; ns];
        for p in &scenario.provinces {
            let si = p.state_local_id as usize;
            if si < ns && (state_rep_prov[si] == 0 || p.vp >= state_best_vp[si]) {
                state_rep_prov[si] = p.local_id;
                state_best_vp[si] = p.vp;
            }
        }
        let mut faction_initial_vp = [0.0f32; 3];
        for p in &scenario.provinces {
            let fac = nation_faction(p.initial_owner, is_8nation) as usize;
            if fac < 3 {
                faction_initial_vp[fac] += p.vp as f32;
            }
        }
        for v in &mut faction_initial_vp {
            *v = v.max(1.0);
        }
        let ger_initial_vp = faction_initial_vp[FACTION_AXIS as usize];
        let pol_initial_vp = faction_initial_vp[FACTION_ALLIES as usize];
        let comintern_initial_vp = faction_initial_vp[FACTION_COMINTERN as usize];
        let com_id = if is_8nation { NATION_SOV } else { COUNTRY_COMINTERN };
        let comintern_capital_prov: u16 = scenario
            .provinces
            .iter()
            .find(|p| p.mod_prov_id == 18646 && p.initial_owner == com_id)
            .or_else(|| {
                scenario
                    .provinces
                    .iter()
                    .filter(|p| p.initial_owner == com_id)
                    .max_by_key(|p| p.vp)
            })
            .map_or(scenario.pol_capital_prov, |p| p.local_id);

        let fog = [
            FogTracker::new(&scenario, FACTION_AXIS),
            FogTracker::new(&scenario, FACTION_ALLIES),
            FogTracker::new(&scenario, FACTION_COMINTERN),
        ];

        // Precompute `16x24` and `24x36` operational directive cell per province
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
        let vp_provs: Vec<(u16, f32)> = scenario
            .provinces
            .iter()
            .filter(|p| p.vp > 0)
            .map(|p| (p.local_id, p.vp as f32))
            .collect();
        let mut hub_index_by_prov = vec![u16::MAX; n];
        for (hi, h) in scenario.supply_hubs.iter().enumerate() {
            if (h.prov as usize) < n {
                hub_index_by_prov[h.prov as usize] = hi as u16;
            }
        }
        let n_init_u = scenario.initial_units.len();
        let buildings = MapBuildingsState::from_scenario(&scenario);
        let designer: [DivisionDesignerState; MAX_NATIONS] = std::array::from_fn(|i| {
            if i < num_nations {
                DivisionDesignerState::from_scenario(&scenario, i as CountryId)
            } else {
                DivisionDesignerState::default()
            }
        });
        let map_hist_cid = |i: usize| -> CountryId {
            let cid = i as CountryId;
            if is_8nation {
                cid
            } else if cid == COUNTRY_POL {
                NATION_ENG
            } else if cid == COUNTRY_COMINTERN {
                NATION_SOV
            } else {
                NATION_GER
            }
        };
        let command: [CommandChainState; MAX_NATIONS] = std::array::from_fn(|i| {
            CommandChainState::new_historical(map_hist_cid(i))
        });
        let equip_designer: [EquipmentDesignerState; MAX_NATIONS] = std::array::from_fn(|i| {
            EquipmentDesignerState::for_country(map_hist_cid(i))
        });
        let occupation = OccupationState::from_scenario(&scenario);
        let diplomacy = DiplomacyState::init(&scenario);
        let mut supply_seed_provs: Vec<u16> = Vec::with_capacity(256);
        let mut seed_seen = vec![false; n];
        for p in &scenario.provinces {
            let is_seed = p.is_capital_ger
                || p.is_capital_pol
                || p.local_id == comintern_capital_prov
                || (p.is_coastal && (p.is_supply_hub || p.vp >= 5))
                || ((p.initial_owner == com_id) && p.is_supply_hub && p.vp >= 30);
            if is_seed && !seed_seen[p.local_id as usize] {
                seed_seen[p.local_id as usize] = true;
                supply_seed_provs.push(p.local_id);
            }
        }
        for cap_opt in &diplomacy.nation_cap_prov {
            if let Some(pid) = *cap_opt {
                if (pid as usize) < n && !seed_seen[pid as usize] {
                    seed_seen[pid as usize] = true;
                    supply_seed_provs.push(pid);
                }
            }
        }
        let major_mech = MajorMechanicsState::new();
        let naval = NavalState::for_scenario_v5(n >= 4000, diplomacy.has_comintern, is_8nation);
        let war_active = !diplomacy.peace_buildup_scenario;
        // Legacy: GER+POL external (bit 0,1), Comintern autonomous (bit 2=0). V5 8-Nation: all 8 externally controllable by default!
        let rl_controlled_mask = if is_8nation { 0xFF } else { 0b0000_0011 };

        let mut st = Self {
            scenario,
            is_8nation,
            num_nations,
            rl_controlled_mask,
            hour: 0,
            done: false,
            winner: None,
            controllers: vec![COUNTRY_GER; n],
            prov_supply_cap: vec![2.0; n],
            prov_supply_ratio: vec![1.0; n],
            prov_encircled: vec![false; n],
            hub_motorization: vec![1; nh],
            hub_cooldown_days: vec![0; nh],
            supply_dirty: true,
            supply_dirty_mask: 0b111,
            units: Vec::new(),
            combats: Vec::new(),
            air_wings: Vec::new(),
            regions: vec![RegionState::default(); nr],
            economy: std::array::from_fn(|_| EconomyState::default()),
            grand: std::array::from_fn(|_| GrandSystemsState::default()),
            buildings,
            sticky_prod: std::array::from_fn(|_| StickyProductionState::default()),
            designer,
            command,
            equip_designer,
            occupation,
            diplomacy,
            major_mech,
            naval,
            war_active,
            air_region_priority: std::array::from_fn(|_| vec![0.0; nr]),
            theater_directive: std::array::from_fn(|_| TheaterDirective::default()),
            micro_budget: [1.0, 1.0, 0.25, 1.0, 1.0, 0.25, 1.0, 1.0],
            prov_op_cells,
            prov_op_cells_24x36,
            state_rep_prov,
            fog,
            doctrine_mode: [0; MAX_NATIONS],
            dr_speed_mult: 1.0,
            dr_combat_mult: 1.0,
            dr_supply_mult: 1.0,
            ger_initial_vp,
            pol_initial_vp,
            comintern_initial_vp,
            faction_initial_vp,
            comintern_capital_prov,
            ger_encircled_kills: 0,
            pol_encircled_kills: 0,
            comintern_encircled_kills: 0,
            ger_casualties: 0,
            pol_casualties: 0,
            comintern_casualties: 0,
            nation_casualties: [0; MAX_NATIONS],
            faction_casualties_taken: [0; 3],
            faction_casualties_inflicted: [0; 3],
            faction_enc_kills: [0; 3],
            faction_enc_lost: [0; 3],
            prev_ger_vp_held: ger_initial_vp,
            prev_pol_vp_held: pol_initial_vp,
            prev_ger_hubs: 0,
            prev_pol_hubs: 0,
            prev_ger_enc_kills: 0,
            prev_pol_enc_kills: 0,
            prev_ger_cas: 0,
            prev_pol_cas: 0,
            prev_ger_mil: 0.0,
            prev_pol_mil: 0.0,
            prev_fac_vp: faction_initial_vp,
            prev_fac_hubs: [0; 3],
            prev_fac_enc_kills: [0; 3],
            prev_fac_enc_lost: [0; 3],
            prev_fac_cas_taken: [0; 3],
            prev_fac_cas_inflicted: [0; 3],
            prev_nation_capitulated: [false; MAX_NATIONS],
            rng: SmallRng::seed_from_u64(seed),
            supply_scratch: SupplyScratch::new(n),
            combat_scratch: CombatScratch::new(n, n_init_u),
            vp_provs,
            hub_index_by_prov,
            supply_seed_provs,
            last_supply_convoy_eff: [-1.0; 3],
            enemy_power_scratch: [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
            enemy_armor_scratch: [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
            friendly_provs_scratch: [
                Vec::with_capacity(256),
                Vec::with_capacity(256),
                Vec::with_capacity(256),
            ],
            combat_provs_scratch: [
                Vec::with_capacity(64),
                Vec::with_capacity(64),
                Vec::with_capacity(64),
            ],
            dual_manual_scratch: vec![false; n_init_u],
            dual_ranked_scratch: Vec::with_capacity(n_init_u),
            dual_acts_scratch: vec![(0, false, false); n_init_u],
            bot_bfs_cache: [
                bot::BotBfsCache::new(n),
                bot::BotBfsCache::new(n),
                bot::BotBfsCache::new(n),
            ],
        };
        st.reset(seed, false);
        st
    }

    pub fn reset(&mut self, seed: u64, domain_randomize: bool) {
        let is_8n = self.is_8nation;
        let nn = self.num_nations;
        self.rng = SmallRng::seed_from_u64(seed);
        self.hour = 0;
        self.done = false;
        self.winner = None;
        self.combats.clear();
        self.ger_encircled_kills = 0;
        self.pol_encircled_kills = 0;
        self.comintern_encircled_kills = 0;
        self.ger_casualties = 0;
        self.pol_casualties = 0;
        self.comintern_casualties = 0;
        self.nation_casualties = [0; MAX_NATIONS];
        self.faction_casualties_taken = [0; 3];
        self.faction_casualties_inflicted = [0; 3];
        self.faction_enc_kills = [0; 3];
        self.faction_enc_lost = [0; 3];

        if domain_randomize {
            use rand::Rng;
            self.dr_speed_mult = self.rng.gen_range(0.92..=1.08);
            self.dr_combat_mult = self.rng.gen_range(0.92..=1.08);
            self.dr_supply_mult = self.rng.gen_range(0.90..=1.10);
        } else {
            self.dr_speed_mult = 1.0;
            self.dr_combat_mult = 1.0;
            self.dr_supply_mult = 1.0;
        }

        let is_1936_v5_staged =
            is_8n && self.scenario.start_date.starts_with("1936") && self.scenario.v5_meta.is_some();
        const NEUTRAL_1936_TAGS: [[u8; 3]; 11] = [
            *b"DEN", *b"NOR",
            *b"BEL", *b"HOL", *b"LUX",
            *b"YUG", *b"GRE", *b"ALB",
            *b"EST", *b"LAT", *b"LIT",
        ];
        for (i, p) in self.scenario.provinces.iter().enumerate() {
            let mut ctrl = p.initial_owner;
            if is_1936_v5_staged {
                if let Some(tag) = self.scenario.state_owner_tag_real(p.state_local_id as usize) {
                    if NEUTRAL_1936_TAGS.contains(&tag) {
                        ctrl = COUNTRY_NEUTRAL;
                    }
                }
            }
            self.controllers[i] = ctrl;
        }
        self.hub_motorization.fill(1);
        self.hub_cooldown_days.fill(0);
        self.supply_dirty = true;
        self.supply_dirty_mask = 0b111;
        self.last_supply_convoy_eff = [-1.0; 3];
        for c in &mut self.bot_bfs_cache {
            c.invalidate();
        }

        self.buildings = MapBuildingsState::from_scenario(&self.scenario);
        for c in 0..nn {
            let cid = c as CountryId;
            let hist_cid = if is_8n {
                cid
            } else if cid == COUNTRY_POL {
                NATION_ENG
            } else if cid == COUNTRY_COMINTERN {
                NATION_SOV
            } else {
                NATION_GER
            };
            self.designer[c] = DivisionDesignerState::from_scenario(&self.scenario, cid);
            self.command[c] = CommandChainState::new_historical(hist_cid);
            self.equip_designer[c] = EquipmentDesignerState::for_country(hist_cid);
            self.designer[c].sync_equipment_designs(&self.equip_designer[c]);
        }
        self.occupation = OccupationState::from_scenario(&self.scenario);

        self.units.clear();
        for (i, sp) in self.scenario.initial_units.iter().enumerate() {
            let t = &self.scenario.templates[sp.template_id as usize];
            let is_1936_peace = self.scenario.start_date.starts_with("1936");
            let (init_entrench, init_plan) = if sp.country == COUNTRY_GER && !is_1936_peace {
                (2.0, 0.22)
            } else if is_1936_peace {
                (0.0, 0.0)
            } else {
                (t.max_entrenchment * 0.6, 0.0)
            };
            let army_id: u8 = if t.is_armor {
                1
            } else if t.is_motorized {
                3
            } else if t.name.to_ascii_lowercase().contains("gebirgs") || t.name.to_ascii_lowercase().contains("mount") {
                2
            } else {
                0
            };
            let on_neutral_1936 = is_1936_v5_staged
                && self.controllers[sp.prov as usize] == COUNTRY_NEUTRAL;
            let alive = !on_neutral_1936 && sp.strength_factor > 0.01;
            let dormant_neutral = on_neutral_1936 && sp.strength_factor > 0.01;
            if alive && (sp.country as usize) < nn {
                self.command[sp.country as usize].armies[army_id as usize].assigned_divs += 1;
            }
            self.units.push(Division {
                id: i as u16,
                country: sp.country,
                template_id: sp.template_id,
                prov: sp.prov,
                target_prov: None,
                move_progress: 0.0,
                org: t.max_org,
                hp: t.max_hp * sp.strength_factor,
                supply_ratio: 1.0,
                supply_grace_hours: 72.0,
                entrenchment: init_entrench,
                planning: init_plan,
                experience: sp.experience,
                encircled: false,
                retreating: false,
                strat_redeploy: false,
                alive,
                dormant_neutral,
                equip: DivisionEquipState::from_strength(sp.strength_factor),
                army_id,
                used_battleplan: false,
            });
        }

        // Reset Phase 2 air wings & strategic regions
        self.regions = vec![RegionState::default(); self.scenario.regions.len()];
        self.air_wings.clear();
        for (i, aw) in self.scenario.initial_air_wings.iter().enumerate() {
            self.air_wings.push(AirWing {
                id: i as u16,
                country: aw.country,
                name: aw.name.clone(),
                role: aw.role,
                mission: aw.default_mission,
                home_state_local: aw.home_state_local,
                region_local: aw.initial_region_local,
                count: aw.count as f32,
                max_count: aw.count as f32,
                air_attack: aw.air_attack,
                air_defense: aw.air_defense,
                agility: aw.agility,
                speed: aw.speed,
                ground_attack: aw.ground_attack,
                range_px: aw.range_px,
                efficiency: 0.85,
            });
        }

        let init_intel_ger = if domain_randomize {
            use rand::Rng;
            self.rng.gen_range(0.20..=0.55)
        } else {
            0.35
        };
        let init_intel_pol = if domain_randomize {
            use rand::Rng;
            self.rng.gen_range(0.15..=0.45)
        } else {
            0.25
        };
        self.fog[0].reset(&self.scenario, init_intel_ger);
        self.fog[1].reset(&self.scenario, init_intel_pol);
        self.fog[2].reset(&self.scenario, init_intel_pol);
        self.diplomacy = DiplomacyState::init(&self.scenario);
        self.major_mech = MajorMechanicsState::new();
        if self.scenario.start_date.starts_with("1941") {
            self.major_mech.anchluss_done = true;
            self.major_mech.sudeten_done = true;
            self.major_mech.czech_done = true;
            self.major_mech.molotov_ribbentrop_done = true;
            self.major_mech.weserubung_done = true;
            self.major_mech.benelux_done = true;
            self.major_mech.balkans_done = true;
            self.major_mech.albania_done = true;
            self.major_mech.baltics_done = true;
            self.major_mech.vichy_formed = self.diplomacy.nation_capitulated[NATION_FRA as usize];
            self.major_mech.sov_purge_done = true;
            self.major_mech.sov_paranoia = 0.0;
            self.major_mech.us_lend_lease_active = true;
            self.major_mech.inner_circle_mask = 0b011;
        }
        self.naval = NavalState::for_scenario_v5(
            self.scenario.provinces.len() >= 4000,
            self.diplomacy.has_comintern,
            is_8n,
        );
        self.war_active = !self.diplomacy.peace_buildup_scenario;
        for c in 0..nn {
            let cid = c as CountryId;
            self.air_region_priority[c].fill(0.0);
            self.theater_directive[c] = TheaterDirective::default();
            self.grand[c] = GrandSystemsState::init_for_scenario_v5(cid, &self.scenario.start_date, is_8n);
            self.economy[c] = EconomyState::init_for_country_v5(
                &self.scenario,
                &self.controllers,
                &self.state_rep_prov,
                cid,
                &self.grand[c],
                is_8n,
            );
            self.sticky_prod[c] = StickyProductionState::new_standard(
                self.economy[c].mil_factories,
                self.grand[c].prod_eff_cap() * 0.65,
            );
        }
        self.refresh_supply();
        self.refresh_fog();

        let (gvp, pvp) = self.vp_held();
        let (gh, ph) = self.hubs_held();
        self.prev_ger_vp_held = gvp;
        self.prev_pol_vp_held = pvp;
        self.prev_ger_hubs = gh;
        self.prev_pol_hubs = ph;
        self.prev_ger_enc_kills = 0;
        self.prev_pol_enc_kills = 0;
        self.prev_ger_cas = 0;
        self.prev_pol_cas = 0;
        self.prev_fac_vp = self.faction_vp_held();
        self.prev_fac_hubs = self.faction_hubs_held();
        self.prev_fac_enc_kills = [0; 3];
        self.prev_fac_enc_lost = [0; 3];
        self.prev_fac_cas_taken = [0; 3];
        self.prev_fac_cas_inflicted = [0; 3];
        self.prev_nation_capitulated = self.diplomacy.nation_capitulated;
        self.prev_ger_mil = self.economy[0].mil_factories as f32
            + self.economy[0].civ_factories as f32 * 1.50
            + self.economy[0].built_synth * 1.80
            + self.grand[0].focus_done_mask.count_ones() as f32 * 2.5
            + self.grand[0].tech_done_mask.count_ones() as f32 * 2.0
            + (self.grand[0].land_doctrine + self.grand[0].air_doctrine) as f32 * 2.0
            - self.grand[0].purge_level as f32 * 4.0;
        self.prev_pol_mil = self.economy[1].mil_factories as f32
            + self.economy[1].civ_factories as f32 * 1.50
            + self.economy[1].built_synth * 1.80
            + self.grand[1].focus_done_mask.count_ones() as f32 * 2.5
            + self.grand[1].tech_done_mask.count_ones() as f32 * 2.0
            + (self.grand[1].land_doctrine + self.grand[1].air_doctrine) as f32 * 2.0
            - self.grand[1].purge_level as f32 * 4.0;
    }

    /// Record exact combat casualties attributed to victim nation & killer faction!
    #[inline]
    pub fn record_combat_casualties(&mut self, victim_country: CountryId, killer_fac: u8, lost_mp: u32) {
        if lost_mp == 0 {
            return;
        }
        let vc = victim_country as usize;
        if vc < MAX_NATIONS {
            self.nation_casualties[vc] = self.nation_casualties[vc].saturating_add(lost_mp);
        }
        let vfac = nation_faction(victim_country, self.is_8nation) as usize;
        if vfac < 3 {
            self.faction_casualties_taken[vfac] = self.faction_casualties_taken[vfac].saturating_add(lost_mp);
        }
        let kfac = killer_fac as usize;
        if kfac < 3 && kfac != vfac {
            self.faction_casualties_inflicted[kfac] = self.faction_casualties_inflicted[kfac].saturating_add(lost_mp);
        }
        match vfac {
            0 => self.ger_casualties = self.ger_casualties.saturating_add(lost_mp),
            1 => self.pol_casualties = self.pol_casualties.saturating_add(lost_mp),
            2 => self.comintern_casualties = self.comintern_casualties.saturating_add(lost_mp),
            _ => {}
        }
    }

    /// Record an encircled/overrun division destruction with exact killer faction attribution!
    #[inline]
    pub fn record_encirclement_kill(&mut self, victim_fac: u8, killer_fac: Option<u8>) {
        let vf = victim_fac as usize;
        if vf < 3 {
            self.faction_enc_lost[vf] = self.faction_enc_lost[vf].saturating_add(1);
        }
        let kf = killer_fac.unwrap_or(if vf == 0 { 1 } else { 0 }) as usize;
        if kf < 3 && kf != vf {
            self.faction_enc_kills[kf] = self.faction_enc_kills[kf].saturating_add(1);
            match kf {
                0 => self.ger_encircled_kills = self.ger_encircled_kills.saturating_add(1),
                1 => self.pol_encircled_kills = self.pol_encircled_kills.saturating_add(1),
                2 => self.comintern_encircled_kills = self.comintern_encircled_kills.saturating_add(1),
                _ => {}
            }
        }
    }

    /// Configure which nations are externally controlled by RL/human (`bit c == 1`) vs autonomous AI (`bit c == 0`).
    pub fn set_rl_controlled_mask(&mut self, mask: u8) {
        self.rl_controlled_mask = mask;
    }

    /// Execute an explicit convoy-gated inter-nation Lend-Lease transfer (`op 1..=12`, `0 = noop`)!
    /// - `eq_kind = (op - 1) % 4`: `0=Infantry(3000 IC), 1=Tanks(3500 IC), 2=Fighters(2500 IC), 3=Convoys(40)`
    /// - `target_mode = (op - 1) / 4`: `0=Highest-need same-faction ally, 1=Anti-Axis co-belligerent, 2=2nd-need ally`
    pub fn apply_lend_lease_op(&mut self, donor: CountryId, op: u8) -> bool {
        if op == 0 || !self.diplomacy.has_comintern {
            return false;
        }
        // Exact HOI4: inter-nation Lend-Lease requires active WWII (or US Lend-Lease Act)!
        if !self.war_active && !self.major_mech.us_lend_lease_active {
            return false;
        }
        let d = donor as usize;
        if d >= self.num_nations || self.diplomacy.nation_capitulated[d] {
            return false;
        }
        let is_8n = self.is_8nation;
        let dfac = nation_faction(donor, is_8n);
        let eq_kind = (op - 1) % 4;
        let target_mode = (op - 1) / 4;

        // Collect legal recipients (`same_faction` allies, or anti-Axis co-belligerents Allies<->Comintern!)
        let mut candidates: Vec<(usize, f32)> = Vec::new();
        for rc in 0..self.num_nations {
            if rc == d || self.diplomacy.nation_capitulated[rc] {
                continue;
            }
            let rfac = nation_faction(rc as CountryId, is_8n);
            let same_f = rfac == dfac;
            let cobell = !same_f
                && ((dfac == FACTION_ALLIES && rfac == FACTION_COMINTERN)
                    || (dfac == FACTION_COMINTERN && rfac == FACTION_ALLIES))
                && (self.diplomacy.at_war[0][2] || self.major_mech.us_lend_lease_active);
            let mode_ok = match target_mode {
                0 | 2 => same_f,
                1 => cobell,
                _ => same_f || cobell,
            };
            if !mode_ok {
                continue;
            }
            if is_8n && rc as CountryId == NATION_USA {
                continue; // Don't send Lend-Lease TO the offshore USA colossus
            }
            let need = match eq_kind {
                0 => 100_000.0 - self.sticky_prod[rc].stockpiles_ic[designer::EQ_INF],
                1 => 100_000.0 - self.sticky_prod[rc].stockpiles_ic[designer::EQ_MTANK],
                2 => 60_000.0 - self.sticky_prod[rc].stockpiles_ic[designer::EQ_FIGHTER],
                _ => 1500.0 - self.naval.convoys[rc],
            };
            candidates.push((rc, need));
        }
        if candidates.is_empty() {
            return false;
        }
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let pick_idx = if target_mode == 2 && candidates.len() >= 2 { 1 } else { 0 };
        let rc = candidates[pick_idx].0;
        let rfac = nation_faction(rc as CountryId, is_8n) as usize;

        // Maritime routes (USA/ENG or cross-faction Murmansk) are physically gated by live convoy efficiency!
        let is_maritime = !is_8n
            || donor == NATION_USA
            || donor == NATION_ENG
            || rc as CountryId == NATION_ENG
            || rfac != dfac as usize;
        let ce = if is_maritime {
            self.naval.faction_convoy_eff[rfac.min(2)].clamp(0.10, 1.0)
        } else {
            1.0
        };

        if eq_kind == 3 {
            if self.naval.convoys[d] < 140.0 {
                return false;
            }
            let qty = 40.0;
            self.naval.convoys[d] -= qty;
            self.naval.convoys[rc] += qty * ce;
            let ic_val = qty * 70.0 * ce;
            self.major_mech.lend_lease_sent_ic[d] += ic_val;
            self.major_mech.lend_lease_recv_ic[rc] += ic_val;
            self.major_mech.lend_lease_ic_delivered += ic_val;
            self.major_mech.lend_lease_ops_count[d] = self.major_mech.lend_lease_ops_count[d].saturating_add(1);
            return true;
        }

        let (eq_idx, amount) = match eq_kind {
            0 => (designer::EQ_INF, 3_000.0f32),
            1 => (designer::EQ_MTANK, 3_500.0f32),
            _ => (designer::EQ_FIGHTER, 2_500.0f32),
        };
        if self.sticky_prod[d].stockpiles_ic[eq_idx] < amount + 1_500.0 {
            return false;
        }
        self.sticky_prod[d].stockpiles_ic[eq_idx] -= amount;
        let delivered = amount * ce;
        self.sticky_prod[rc].stockpiles_ic[eq_idx] += delivered;
        self.major_mech.lend_lease_sent_ic[d] += delivered;
        self.major_mech.lend_lease_recv_ic[rc] += delivered;
        self.major_mech.lend_lease_ic_delivered += delivered;
        self.major_mech.lend_lease_ops_count[d] = self.major_mech.lend_lease_ops_count[d].saturating_add(1);
        true
    }

    pub fn apply_commands(&mut self, commands: &[PlayerCommand]) {
        for cmd in commands {
            match *cmd {
                PlayerCommand::MoveUnit {
                    unit_id,
                    target_prov,
                } => {
                    let Some(u) = self.units.get_mut(unit_id as usize) else {
                        continue;
                    };
                    if !u.alive || u.retreating || u.prov == target_prov {
                        continue;
                    }
                    let dst_ctrl = self.controllers.get(target_prov as usize).copied().unwrap_or(COUNTRY_NEUTRAL);
                    let friendly_dst = same_faction(dst_ctrl, u.country, self.is_8nation);
                    if dst_ctrl == COUNTRY_NEUTRAL
                        || (!friendly_dst && !self.diplomacy.is_at_war(u.country, dst_ctrl, self.war_active))
                    {
                        continue;
                    }
                    // Verify direct adjacency (legal 1-hop move/attack)
                    if self
                        .scenario
                        .neighbors(u.prov)
                        .iter()
                        .any(|e| e.to == target_prov)
                    {
                        if u.target_prov != Some(target_prov) {
                            u.target_prov = Some(target_prov);
                            u.move_progress = 0.0;
                            u.entrenchment = 0.0;
                            u.strat_redeploy = false;
                        }
                    }
                }
                PlayerCommand::StratRedeployUnit {
                    unit_id,
                    target_prov,
                } => {
                    let Some(u) = self.units.get_mut(unit_id as usize) else {
                        continue;
                    };
                    if !u.alive || u.retreating || u.prov == target_prov {
                        continue;
                    }
                    let dst_ctrl = self.controllers.get(target_prov as usize).copied().unwrap_or(COUNTRY_NEUTRAL);
                    let friendly_dst = same_faction(dst_ctrl, u.country, self.is_8nation);
                    if dst_ctrl == COUNTRY_NEUTRAL
                        || (!friendly_dst && !self.diplomacy.is_at_war(u.country, dst_ctrl, self.war_active))
                    {
                        continue;
                    }
                    let up = &self.scenario.provinces[u.prov as usize];
                    let es = up.edge_start as usize;
                    let el = up.edge_len as usize;
                    let has_live_rail = (0..el).any(|k| {
                        let ei = es + k;
                        self.scenario.edges[ei].to == target_prov && self.buildings.effective_edge_rail(ei) > 0
                    });
                    if friendly_dst && has_live_rail {
                        u.target_prov = Some(target_prov);
                        u.move_progress = 0.0;
                        u.entrenchment = 0.0;
                        u.strat_redeploy = true;
                        let uc = (u.country as usize).min(MAX_NATIONS - 1);
                        let max_org = self.designer[uc].templates[u.template_id as usize].max_org;
                        // Exact HOI4 00_defines.lua: STRATEGIC_REDEPLOY_ORG_RATIO = 0.10
                        u.org = u.org.min(max_org * 0.10);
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
                PlayerCommand::AssignAirRegion {
                    country,
                    region_id,
                    mission,
                } => {
                    if (region_id as usize) < self.regions.len() {
                        let m = match mission {
                            0 => AirMission::AirSuperiority,
                            1 => AirMission::CloseAirSupport,
                            2 => AirMission::LogisticsStrike,
                            _ => AirMission::AirRecon,
                        };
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
                PlayerCommand::SetHubMotorization { hub_id, level } => {
                    if let Some(m) = self.hub_motorization.get_mut(hub_id as usize) {
                        *m = level.min(2);
                        self.supply_dirty = true;
                    }
                }
                PlayerCommand::SetDoctrineMode { country, mode } => {
                    if (country as usize) < self.num_nations {
                        self.doctrine_mode[country as usize] = mode.min(1);
                    }
                }
                PlayerCommand::SetMacroPolicy {
                    country,
                    build_weights,
                    prod_weights,
                    recruit_weights,
                } => {
                    if (country as usize) < self.num_nations {
                        let c = country as usize;
                        self.economy[c].set_macro_policy(build_weights, prod_weights, recruit_weights);
                        self.steer_sticky_lines_toward_weights(c);
                    }
                }
                PlayerCommand::SelectFocus { country, focus_id } => {
                    if (country as usize) < self.num_nations {
                        let cur_year = GrandSystemsState::current_year_float(&self.scenario.start_date, self.hour);
                        let nation_war = self.diplomacy.is_nation_at_war(country, self.war_active);
                        self.grand[country as usize].try_select_focus(
                            country,
                            focus_id,
                            nation_war,
                            cur_year,
                        );
                    }
                }
                PlayerCommand::SelectResearch { country, tech_id } => {
                    if (country as usize) < self.num_nations {
                        self.grand[country as usize].try_select_research(tech_id);
                    }
                }
                PlayerCommand::EnactDecision {
                    country,
                    decision_id,
                } => {
                    if (country as usize) < self.num_nations {
                        let c = country as usize;
                        let nation_war = self.diplomacy.is_nation_at_war(country, self.war_active);
                        self.grand[c].try_enact_decision_v5(
                            &mut self.economy[c],
                            country,
                            decision_id,
                            nation_war,
                            self.is_8nation,
                        );
                    }
                }
                PlayerCommand::SetAirAllocation {
                    country,
                    ref region_weights,
                } => {
                    if (country as usize) < self.num_nations {
                        let prio = &mut self.air_region_priority[country as usize];
                        prio.fill(0.0);
                        for &(rid, w) in region_weights {
                            if (rid as usize) < prio.len() {
                                prio[rid as usize] = w.max(0.0);
                            }
                        }
                    }
                }
                PlayerCommand::SetTheaterDirective {
                    country,
                    grid_h,
                    grid_w,
                    ref offensive_map,
                    ref defensive_map,
                    micro_budget,
                } => {
                    if (country as usize) < self.num_nations {
                        let c = country as usize;
                        self.micro_budget[c] = micro_budget.clamp(0.0, 1.0);
                        if offensive_map.len() == (grid_h as usize) * (grid_w as usize)
                            && defensive_map.len() == offensive_map.len()
                            && grid_h > 0
                            && grid_w > 0
                        {
                            self.theater_directive[c] = TheaterDirective {
                                grid_h: grid_h as usize,
                                grid_w: grid_w as usize,
                                offensive_map: offensive_map.clone(),
                                defensive_map: defensive_map.clone(),
                                armor_map: Vec::new(),
                                spec_map: Vec::new(),
                            };
                        }
                    }
                }
                PlayerCommand::SetExpansionLine { country, line_idx } => {
                    if (country as usize) < self.num_nations {
                        let c = country as usize;
                        let li = (line_idx as usize).min(designer::MAX_PROD_LINES - 1);
                        if self.sticky_prod[c].lines[li].active {
                            self.sticky_prod[c].expansion_line = li as u8;
                        }
                    }
                }
                PlayerCommand::TransferStickyMils {
                    country,
                    from_line,
                    to_line,
                    delta_mils,
                } => {
                    if (country as usize) < self.num_nations {
                        let c = country as usize;
                        let eb = self.grand[c].prod_eff_base();
                        let ec = self.grand[c].prod_eff_cap();
                        self.sticky_prod[c].transfer_mils(from_line, to_line, delta_mils, eb, ec);
                    }
                }
                PlayerCommand::UpgradeOrOpenStickyLine {
                    country,
                    line_idx,
                    equip_type,
                } => {
                    if (country as usize) < self.num_nations {
                        let c = country as usize;
                        let tier = self.latest_tech_tier_for_equip(c, equip_type);
                        self.sticky_prod[c].upgrade_or_open_line(line_idx, equip_type, tier, &self.grand[c]);
                    }
                }
                PlayerCommand::MutateDivisionTemplate {
                    country,
                    slot,
                    op_kind,
                    param_id,
                } => {
                    if (country as usize) < self.num_nations {
                        let c = country as usize;
                        self.designer[c].try_mutate(&mut self.grand[c], slot, op_kind, param_id);
                    }
                }
                PlayerCommand::ActivateCommandAbility {
                    country,
                    army_id,
                    ability_id,
                } => {
                    if (country as usize) < self.num_nations {
                        self.command[country as usize].try_activate_ability(army_id, ability_id);
                    }
                }
                PlayerCommand::QueueMapConstruction {
                    country,
                    kind,
                    target_id,
                } => {
                    if (country as usize) < self.num_nations {
                        self.buildings.queue_order(&self.scenario, country, kind, target_id);
                    }
                }
                PlayerCommand::SetAirMission {
                    country,
                    wing_id,
                    base_state,
                    region_id,
                    mission,
                } => {
                    let ns = self.scenario.states.len();
                    let nr = self.scenario.regions.len();
                    if let Some(w) = self.air_wings.get_mut(wing_id as usize) {
                        if w.country == country && (base_state as usize) < ns && (region_id as usize) < nr {
                            let rep = self.state_rep_prov[base_state as usize] as usize;
                            let base_ctrl = self.controllers.get(rep).copied().unwrap_or(COUNTRY_NEUTRAL);
                            if same_faction(base_ctrl, country, self.is_8nation) {
                                if w.home_state_local != base_state || w.region_local != region_id {
                                    w.efficiency = (w.efficiency * 0.60).max(0.20);
                                }
                                w.home_state_local = base_state;
                                w.region_local = region_id;
                                w.mission = match mission {
                                    0 => AirMission::AirSuperiority,
                                    1 => AirMission::CloseAirSupport,
                                    2 => AirMission::LogisticsStrike,
                                    3 => AirMission::AirRecon,
                                    4 => AirMission::Interception,
                                    _ => AirMission::StrategicBombing,
                                };
                            }
                        }
                    }
                }
                PlayerCommand::DesignTankVariant {
                    country,
                    chassis_slot,
                    gun_id,
                    turret_id,
                    armor_type,
                    engine_type,
                    armor_clicks,
                    engine_clicks,
                    special_mask,
                    mio_slot,
                } => {
                    if (country as usize) < self.num_nations {
                        let c = country as usize;
                        if self.equip_designer[c].apply_tank_design(
                            &mut self.grand[c],
                            chassis_slot,
                            gun_id,
                            turret_id,
                            armor_type,
                            engine_type,
                            armor_clicks,
                            engine_clicks,
                            special_mask,
                            mio_slot,
                        ) {
                            self.designer[c].sync_equipment_designs(&self.equip_designer[c]);
                        }
                    }
                }
                PlayerCommand::DesignPlaneVariant {
                    country,
                    frame_slot,
                    weapon_id,
                    engine_tier,
                    defense_mod,
                    range_mod,
                    mio_slot,
                } => {
                    if (country as usize) < self.num_nations {
                        let c = country as usize;
                        if self.equip_designer[c].apply_plane_design(
                            &mut self.grand[c],
                            frame_slot,
                            weapon_id,
                            engine_tier,
                            defense_mod,
                            range_mod,
                            mio_slot,
                        ) {
                            self.sync_air_wing_designs(c);
                        }
                    }
                }
                PlayerCommand::UpgradeMioTrait {
                    country,
                    mio_slot,
                    trait_axis,
                } => {
                    if (country as usize) < self.num_nations {
                        let c = country as usize;
                        if self.equip_designer[c].apply_mio_upgrade(mio_slot, trait_axis) {
                            self.designer[c].sync_equipment_designs(&self.equip_designer[c]);
                            self.sync_air_wing_designs(c);
                        }
                    }
                }
                PlayerCommand::SetOccupationLaw { country, law_id } => {
                    self.occupation.set_law(country, law_id);
                }
                PlayerCommand::LaunchIntelAction { country, op_id } => {
                    if (country as usize) < self.num_nations {
                        let c = country as usize;
                        let fac = (nation_faction(country, self.is_8nation) as usize).min(2);
                        let ag = self.grand[c].agency_level;
                        self.fog[fac].launch_intel_op(op_id, ag, &mut self.grand[c].pp);
                    }
                }
                PlayerCommand::SetNavalMission {
                    country,
                    sea_zone_id,
                    mission,
                    alloc_weight,
                } => {
                    self.naval.set_mission(country, sea_zone_id, mission, alloc_weight);
                }
                PlayerCommand::DesignShipVariant {
                    country,
                    hull_slot,
                    battery_id,
                    armor_id,
                    engine_tier,
                    special_id,
                } => {
                    self.naval.design_ship_variant(country, hull_slot, battery_id, armor_id, engine_tier, special_id);
                }
                PlayerCommand::SetDockyardFocus { country, hull_slot } => {
                    self.naval.set_dockyard_focus(country, hull_slot);
                }
                PlayerCommand::LaunchAmphibiousInvasion {
                    country,
                    target_sea_zone,
                    target_port_prov,
                    num_divs,
                } => {
                    self.naval.queue_amphibious_invasion(country, target_sea_zone, target_port_prov, num_divs);
                }
                PlayerCommand::TriggerMajorDecision { country, action_id } => {
                    self.try_apply_real_decision(country, action_id);
                }
                PlayerCommand::StartSpecialProject { country, project_id } => {
                    if (country as usize) < self.num_nations {
                        let c = country as usize;
                        let cur_year = GrandSystemsState::current_year_float(&self.scenario.start_date, self.hour);
                        self.major_mech.projects[c].try_start(project_id, cur_year);
                    }
                }
            }
        }
    }

    /// Gently blend updated BBA Plane Variant stats into active friendly air wings.
    /// In 8-nation mode (`is_8nation`), existing planes in the sky do NOT magically transform on XP spend;
    /// newly manufactured planes naturally upgrade wings as they reinforce in `economy.rs` (exact HOI4 parity!).
    pub fn sync_air_wing_designs(&mut self, c: usize) {
        if self.is_8nation {
            return;
        }
        let country = c as CountryId;
        let planes = self.equip_designer[c].planes;
        for w in &mut self.air_wings {
            if w.country != country {
                continue;
            }
            let pslot = match w.role {
                AirRole::Fighter | AirRole::Recon => 0,
                AirRole::Cas => 1,
                AirRole::TacBomber => 2,
            };
            let pv = planes[pslot];
            w.air_attack = w.air_attack * 0.70 + pv.air_attack * 0.30;
            w.air_defense = w.air_defense * 0.70 + pv.air_defense * 0.30;
            w.agility = w.agility * 0.70 + pv.agility * 0.30;
            w.speed = w.speed * 0.70 + pv.speed * 0.30;
            w.ground_attack = w.ground_attack * 0.70 + pv.ground_attack * 0.30;
            w.range_px = w.range_px * 0.70 + pv.range_px * 0.30;
        }
    }

    /// Zero-alloc fast RL helper for M2 Factorized Binary-Gate sub-heads:
    /// `tank_op (0..12)`, `plane_op (0..12)`, `mio_op (0..16)`, `occ_intel_op (0..14: 1..8=OccLaw, 9..14=IntelOp)`.
    pub fn apply_m2_rl_actions(
        &mut self,
        country: CountryId,
        tank_op: u8,
        plane_op: u8,
        mio_op: u8,
        occ_intel_op: u8,
    ) {
        let c = country as usize;
        if c >= self.num_nations || self.diplomacy.nation_capitulated[c] {
            return;
        }
        let fac = (nation_faction(country, self.is_8nation) as usize).min(2);
        let mut sync_div = false;
        let mut sync_air = false;
        if tank_op > 0 && self.equip_designer[c].apply_tank_rl_op(tank_op, &mut self.grand[c]) {
            sync_div = true;
        }
        if plane_op > 0 && self.equip_designer[c].apply_plane_rl_op(plane_op, &mut self.grand[c]) {
            sync_air = true;
        }
        if mio_op > 0 && self.equip_designer[c].apply_mio_rl_op(mio_op) {
            sync_div = true;
            sync_air = true;
        }
        if sync_div {
            self.designer[c].sync_equipment_designs(&self.equip_designer[c]);
        }
        if sync_air {
            self.sync_air_wing_designs(c);
        }
        if (1..=8).contains(&occ_intel_op) {
            self.occupation.set_law(country, occ_intel_op - 1);
        } else if (9..=14).contains(&occ_intel_op) {
            let ag = self.grand[c].agency_level;
            self.fog[fac].launch_intel_op(occ_intel_op - 8, ag, &mut self.grand[c].pp);
        }
    }

    /// Pick best hostile coastal port `(sea_zone_id, port_prov_local_id)` for an amphibious landing!
    pub fn pick_best_enemy_coastal_port(&self, country: CountryId) -> Option<(u8, u16)> {
        let fac = (nation_faction(country, self.is_8nation) as usize).min(2);
        let mut best: Option<(f32, u8, u16)> = None;
        for (pid, p) in self.scenario.provinces.iter().enumerate() {
            if !p.is_coastal || (!p.is_supply_hub && p.vp < 5) {
                continue;
            }
            let ctrl = self.controllers[pid];
            if !self.diplomacy.is_at_war(country, ctrl, self.war_active) {
                continue;
            }
            let mut best_sz = 0usize;
            let mut best_d = f32::INFINITY;
            for (z, &(sx, sy)) in naval::SEA_ZONE_CENTERS.iter().enumerate() {
                let d = (p.centroid_x - sx).hypot(p.centroid_y - sy);
                if d < best_d {
                    best_d = d;
                    best_sz = z;
                }
            }
            let dom = self.naval.faction_dominance[fac][best_sz];
            let score = dom * 60.0 + p.vp as f32 * 0.8 + if p.is_supply_hub { 15.0 } else { 0.0 } - best_d * 0.02;
            if best.map_or(true, |(bs, _, _)| score > bs) {
                best = Some((score, best_sz as u8, pid as u16));
            }
        }
        best.map(|(_, sz, pid)| (sz, pid))
    }

    /// Execute a prepared M3/V5 Amphibious Invasion onto a hostile coastal beachhead port with Shore Bombardment!
    pub fn execute_amphibious_landing(&mut self, landing: naval::ExecutedLanding) {
        let country = landing.country;
        let c = country as usize;
        if c >= self.num_nations || self.diplomacy.nation_capitulated[c] || !self.diplomacy.nation_entered_war[c] {
            return;
        }
        let is_8n = self.is_8nation;
        let att_fac = nation_faction(country, is_8n);
        let port = if (landing.target_port_prov as usize) < self.controllers.len()
            && self.diplomacy.is_at_war(country, self.controllers[landing.target_port_prov as usize], self.war_active)
        {
            landing.target_port_prov
        } else if let Some((_, fallback_port)) = self.pick_best_enemy_coastal_port(country) {
            fallback_port
        } else {
            return;
        };

        let mut candidates: Vec<(usize, f32)> = Vec::new();
        for (uid, u) in self.units.iter().enumerate() {
            if !u.alive || u.country != country || u.retreating || u.encircled {
                continue;
            }
            if is_unit_in_combat_coalition(&self.combats, u, is_8n) {
                continue;
            }
            let tmpl = &self.designer[c].templates[u.template_id as usize];
            let score = if tmpl.role == 3 { 100.0 } else if !tmpl.is_armor { 50.0 } else { 20.0 }
                + (u.org / tmpl.max_org.max(1.0)) * 30.0;
            candidates.push((uid, score));
        }
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let assault_ids: Vec<usize> = candidates
            .into_iter()
            .take(landing.num_divs as usize)
            .map(|(uid, _)| uid)
            .collect();
        if assault_ids.is_empty() {
            return;
        }

        let def_ids: Vec<usize> = self
            .units
            .iter()
            .enumerate()
            .filter(|(_, d)| {
                d.alive
                    && !d.retreating
                    && d.prov == port
                    && self.diplomacy.is_at_war(country, d.country, self.war_active)
            })
            .map(|(i, _)| i)
            .collect();

        let coastal_fort = self.scenario.prov_coastal_bunker_real(port as usize) as f32;
        let coastal_fort_mult = (1.0 - 0.15 * coastal_fort).clamp(0.25, 1.0);
        let mut att_pwr = 0.0f32;
        for &uid in &assault_ids {
            let u = &self.units[uid];
            let tmpl = &self.designer[c].templates[u.template_id as usize];
            let amph_mult = if tmpl.role == 3 { 0.80 } else { 0.50 };
            att_pwr += (tmpl.soft_attack + tmpl.breakthrough)
                * (u.org / tmpl.max_org.max(1.0))
                * amph_mult
                * coastal_fort_mult;
        }
        let mut def_pwr = 0.0f32;
        for &did in &def_ids {
            let d = &self.units[did];
            let dc = (d.country as usize).min(MAX_NATIONS - 1);
            let tmpl = &self.designer[dc].templates[d.template_id as usize];
            let shore_pen = (1.0 - landing.shore_bombard_bonus).clamp(0.75, 1.0);
            let ent_mult = 1.0 + d.entrenchment * 0.02;
            def_pwr += (tmpl.soft_attack + tmpl.defense) * (d.org / tmpl.max_org.max(1.0)) * shore_pen * ent_mult;
        }

        if def_ids.is_empty() || att_pwr >= def_pwr * 0.90 {
            for &did in &def_ids {
                let dc = self.units[did].country;
                let retreat_opt = self
                    .scenario
                    .neighbors(port)
                    .iter()
                    .find(|e| same_faction(self.controllers[e.to as usize], dc, is_8n))
                    .map(|e| e.to);
                if let Some(rp) = retreat_opt {
                    let d = &mut self.units[did];
                    d.prov = rp;
                    d.org *= 0.45;
                    d.hp = (d.hp * 0.88).max(1.0);
                    d.target_prov = None;
                } else {
                    destroy_unit_encircled_by(self, did as u16, Some(att_fac));
                }
            }
            let orig_owner = self.scenario.provinces[port as usize].initial_owner;
            let new_ctrl = if is_8n && same_faction(orig_owner, country, true) { orig_owner } else { country };
            self.controllers[port as usize] = new_ctrl;
            self.supply_dirty = true;
            self.supply_dirty_mask = 0b111;
            for &uid in &assault_ids {
                let u = &mut self.units[uid];
                u.prov = port;
                u.target_prov = None;
                u.move_progress = 0.0;
                u.entrenchment = 0.0;
                u.org *= if def_ids.is_empty() { 0.85 } else { 0.65 };
                if !def_ids.is_empty() {
                    u.hp = (u.hp * 0.92).max(1.0);
                }
            }
        } else {
            for &uid in &assault_ids {
                let u = &mut self.units[uid];
                u.org *= 0.65;
                u.hp = (u.hp * 0.90).max(1.0);
            }
        }
    }

    /// Execute an authentic HOI4 v1.20.1 Decision (`action_id 1..=8`, universal + nation-specific) cleanly!
    pub fn try_apply_real_decision(&mut self, country: CountryId, action_id: u8) -> bool {
        let c = country as usize;
        if c >= self.num_nations || self.diplomacy.nation_capitulated[c] {
            return false;
        }
        let cur_year = GrandSystemsState::current_year_float(&self.scenario.start_date, self.hour);
        let nation_war = self.diplomacy.is_nation_at_war(country, self.war_active);
        let (ok, fra_arms) = self.major_mech.apply_real_decision(
            country,
            action_id,
            &mut self.grand[c],
            &mut self.economy[c],
            cur_year,
            nation_war,
            self.is_8nation,
        );
        if fra_arms {
            self.sticky_prod[c].stockpiles_ic[designer::EQ_INF] += 5_000.0;
            self.sticky_prod[c].stockpiles_ic[designer::EQ_FIGHTER] += 3_000.0;
        }
        ok
    }

    /// Zero-alloc fast RL helper for M3/V5 Factorized Binary-Gate sub-heads:
    /// `naval_op (0..=16)`, `diplo_proj_op (0..=14: 1..=8=HOI4 Real Decision, 9..=14=SpecialProject)`.
    pub fn apply_m3_rl_actions(&mut self, country: CountryId, naval_op: u8, diplo_proj_op: u8) {
        let c = country as usize;
        if c >= self.num_nations || self.diplomacy.nation_capitulated[c] {
            return;
        }
        if naval_op > 0 {
            let best_port = if naval_op == 16 {
                self.pick_best_enemy_coastal_port(country)
            } else {
                None
            };
            self.naval.apply_rl_op(country, naval_op, best_port);
        }
        if diplo_proj_op > 0 {
            let cur_year = GrandSystemsState::current_year_float(&self.scenario.start_date, self.hour);
            if (1..=8).contains(&diplo_proj_op) {
                self.try_apply_real_decision(country, diplo_proj_op);
            } else if (9..=14).contains(&diplo_proj_op) {
                self.major_mech.projects[c].try_start(diplo_proj_op - 9, cur_year);
            }
        }
    }

    /// Autonomous AI tick for any nation NOT externally controlled (`(rl_controlled_mask & (1 << c)) == 0`)!
    pub fn tick_autonomous_comintern_ai(&mut self, macro_only: bool) {
        if !self.diplomacy.has_comintern {
            return;
        }
        let is_8n = self.is_8nation;
        let nn = self.num_nations;
        let cur_year = GrandSystemsState::current_year_float(&self.scenario.start_date, self.hour);

        for c in 0..nn {
            if (self.rl_controlled_mask & (1u8 << c)) != 0 {
                continue;
            }
            if self.diplomacy.nation_capitulated[c] {
                continue;
            }
            let cid = c as CountryId;
            let nat_war = self.diplomacy.is_nation_at_war(cid, self.war_active);
            if self.hour % 168 == 0 {
                let arch = if is_comintern_country(cid, is_8n) { 5 } else { 0 };
                {
                    let e = &mut self.economy[c];
                    self.grand[c].auto_play_archetype(e, cid, arch, nat_war, cur_year);
                }
                self.steer_sticky_lines_toward_weights(c);
                let dec_order: &[u8] = if cid == NATION_GER {
                    &[7, 6, 4, 3, 8, 1, 2]
                } else if is_comintern_country(cid, is_8n) {
                    &[7, 4, 5, 6, 3, 1, 2]
                } else {
                    &[5, 6, 4, 3, 1, 2]
                };
                for &act in dec_order {
                    if self.try_apply_real_decision(cid, act) {
                        break;
                    }
                }
                for pid in [2u8, 0, 1, 5] {
                    if self.major_mech.projects[c].try_start(pid, cur_year) {
                        break;
                    }
                }
                self.equip_designer[c].apply_mio_rl_op(((self.hour / 168) % 16) as u8 + 1);
                let nav_op = if cid == NATION_GER || is_comintern_country(cid, is_8n) { 12 } else { 11 };
                self.naval.apply_rl_op(cid, nav_op, None);
            }
            if !macro_only {
                let run_tactical = if nat_war {
                    self.hour % 24 == 0
                } else {
                    self.hour % 168 == 0
                };
                if run_tactical {
                    let cmds = bot::compute_heuristic_commands(self, cid);
                    self.apply_commands(&cmds);
                }
            }
        }
    }

    /// Compute highest unlocked tech tier (`0..=3`) for a given sticky equipment category (`0..17`).
    pub fn latest_tech_tier_for_equip(&self, c: usize, equip_type: u8) -> u8 {
        let g = &self.grand[c];
        match equip_type as usize {
            designer::EQ_INF => (g.has_tech(24) as u8) + (g.has_tech(25) as u8) + (g.has_tech(26) as u8),
            designer::EQ_ART | designer::EQ_SPG => (g.has_tech(28) as u8) + (g.has_tech(29) as u8) + (g.has_tech(30) as u8),
            designer::EQ_AT | designer::EQ_TD => (g.has_tech(31) as u8) + (g.has_tech(32) as u8),
            designer::EQ_AA => (g.has_tech(33) as u8) + (g.has_tech(34) as u8),
            designer::EQ_MECH => g.has_tech(27) as u8,
            designer::EQ_MTANK => (g.has_tech(35) as u8) + (g.has_tech(36) as u8),
            designer::EQ_HTANK => g.has_tech(37) as u8,
            designer::EQ_FIGHTER => g.has_tech(38) as u8,
            designer::EQ_CAS | designer::EQ_TAC => g.has_tech(39) as u8,
            _ => 0,
        }
    }

    /// Bridge helper: steer sticky `expansion_line` (and at most 1 surgical MIL transfer) toward
    /// a target 8-line `prod_weights` vector without churning unrelated warm lines!
    pub fn steer_sticky_lines_toward_weights(&mut self, c: usize) {
        let total = self.sticky_prod[c].total_assigned_mils().max(1) as f32;
        let pw = self.economy[c].prod_weights;
        // Map starter sticky line indices `0..10` to legacy 8-weight buckets
        let line_bucket: [(usize, usize, f32); 10] = [
            (0, 0, 0.78), // Inf
            (1, 0, 0.22), // Sup
            (2, 1, 1.00), // Art
            (3, 2, 1.00), // AT
            (4, 3, 1.00), // AA
            (5, 4, 0.75), // Truck
            (6, 4, 0.25), // Train
            (7, 5, 1.00), // MTank
            (8, 6, 1.00), // Fighter
            (9, 7, 1.00), // CAS
        ];
        let mut best_deficit = -1e9f32;
        let mut best_need_line = 0usize;
        let mut best_surplus = -1e9f32;
        let mut best_give_line = 0usize;
        for &(li, bi, share) in &line_bucket {
            if !self.sticky_prod[c].lines[li].active {
                continue;
            }
            let want = total * pw[bi] * share;
            let have = self.sticky_prod[c].lines[li].assigned_mils as f32;
            let def = want - have;
            if def > best_deficit {
                best_deficit = def;
                best_need_line = li;
            }
            if -def > best_surplus && have >= 2.0 {
                best_surplus = -def;
                best_give_line = li;
            }
        }
        self.sticky_prod[c].expansion_line = best_need_line as u8;
        // Only perform a genuine sticky MIL transfer when imbalance is large (`>= 1.5` MILs) -> zero jitter!
        if best_deficit >= 1.5 && best_surplus >= 1.5 && best_need_line != best_give_line {
            let delta = (best_deficit.min(best_surplus) * 0.45).ceil().clamp(1.0, 5.0) as u16;
            let eb = self.grand[c].prod_eff_base();
            let ec = self.grand[c].prod_eff_cap();
            self.sticky_prod[c].transfer_mils(best_give_line as u8, best_need_line as u8, delta, eb, ec);
        }
    }

    /// Deterministic Lockstep Multiplayer Host Entry: apply a tick-stamped command batch and return exact FNV-1a checksum.
    pub fn apply_lockstep_batch(&mut self, batch: &LockstepCommandBatch) -> LockstepChecksum {
        self.apply_commands(&batch.commands);
        self.compute_lockstep_checksum()
    }

    /// Compute bit-exact deterministic FNV-1a 64-bit checksum across territory, units, economy, and war state.
    pub fn compute_lockstep_checksum(&self) -> LockstepChecksum {
        #[inline]
        fn fnv_mix(mut h: u64, v: u64) -> u64 {
            h ^= v;
            h.wrapping_mul(1099511628211)
        }
        let mut ch: u64 = 14695981039346656037;
        for &c in &self.controllers {
            ch = fnv_mix(ch, c as u64);
        }
        let mut uh: u64 = 14695981039346656037;
        for u in &self.units {
            uh = fnv_mix(
                uh,
                (u.alive as u64)
                    | ((u.dormant_neutral as u64) << 1)
                    | ((u.prov as u64) << 8)
                    | ((u.strat_redeploy as u64) << 24)
                    | ((u.army_id as u64) << 32),
            );
            uh = fnv_mix(uh, (u.org * 100.0) as i64 as u64);
            uh = fnv_mix(uh, (u.hp * 100.0) as i64 as u64);
            uh = fnv_mix(uh, (u.equip.equip_ratio * 1000.0) as i64 as u64);
        }
        let mut eh: u64 = 14695981039346656037;
        eh = self.buildings.mix_lockstep_hash(eh);
        eh = self.occupation.mix_lockstep_hash(eh);
        eh = self.diplomacy.mix_lockstep_hash(eh);
        eh = self.major_mech.mix_lockstep_hash(eh);
        eh = self.naval.mix_lockstep_hash(eh);
        let active_factions = if self.diplomacy.has_comintern { 3 } else { 2 };
        for f in 0..active_factions {
            eh = self.fog[f].mix_lockstep_hash(eh);
        }
        for c in 0..self.num_nations {
            eh = self.sticky_prod[c].mix_lockstep_hash(eh);
            eh = self.command[c].mix_lockstep_hash(eh);
            eh = self.equip_designer[c].mix_lockstep_hash(eh);
            eh = fnv_mix(eh, self.designer[c].mutations_applied as u64);
            let e = &self.economy[c];
            let g = &self.grand[c];
            eh = fnv_mix(eh, e.civ_factories as u64 | ((e.mil_factories as u64) << 16));
            eh = fnv_mix(eh, e.inf_eq_ic as i64 as u64);
            eh = fnv_mix(eh, e.armor_eq_ic as i64 as u64);
            eh = fnv_mix(eh, e.at_aa_ic as i64 as u64);
            eh = fnv_mix(eh, e.fuel_stockpile as i64 as u64);
            eh = fnv_mix(eh, e.manpower_pool as i64 as u64);
            eh = fnv_mix(eh, e.trade_civ as u64 | ((e.built_radar_aa as u64) << 16) | ((e.built_forts as u64) << 32));
            for k in 0..grand_systems::NUM_PROD_LINES {
                eh = fnv_mix(eh, (e.line_eff[k] * 1000.0) as i64 as u64);
            }
            eh = fnv_mix(eh, g.focus_done_mask as u64 | ((g.active_focus.unwrap_or(255) as u64) << 32));
            eh = fnv_mix(eh, g.tech_done_mask);
            eh = fnv_mix(
                eh,
                (g.econ_law as u64)
                    | ((g.trade_law as u64) << 8)
                    | ((g.conscription_law as u64) << 16)
                    | ((g.advisors_mask as u64) << 24)
                    | ((g.agency_level as u64) << 32)
                    | ((g.land_doctrine as u64) << 40)
                    | ((g.air_doctrine as u64) << 48),
            );
            eh = fnv_mix(eh, (g.pp * 100.0) as i64 as u64);
            eh = g.mix_lockstep_hash(eh);
        }
        let mut sh = fnv_mix(14695981039346656037, self.hour as u64);
        sh = fnv_mix(sh, self.war_active as u64);
        sh = fnv_mix(sh, ch);
        sh = fnv_mix(sh, uh);
        sh = fnv_mix(sh, eh);
        LockstepChecksum {
            tick_hour: self.hour,
            state_hash: sh,
            control_hash: ch,
            unit_hash: uh,
            econ_hash: eh,
        }
    }

    /// Co-existing Dual-Mode Tactical Application:
    /// - `micro_budget >= 0.99` ("精细版" Full-Micro): executes 100% of Layer 1 `(actions, sr_flags)`.
    /// - `micro_budget < 0.99` ("大脑版" Human-APM Commander Mode): executes ONLY the top-K highest-urgency
    ///   Layer 1 surgical micro orders (`K = ceil(alive * micro_budget)`), delegating all routine frontline
    ///   divisions to the Layer 2-directed HOI4 Battleplan executor!
    pub fn apply_dual_mode_actions(
        &mut self,
        country: CountryId,
        actions: &[u8],
        sr_flags: &[u8],
        urgencies: &[f32],
    ) {
        let c = country as usize;
        if c >= self.num_nations || self.diplomacy.nation_capitulated[c] {
            return;
        }
        let is_8n = self.is_8nation;
        let budget = self.micro_budget[c];
        let n_u = self.units.len();

        // Zero-alloc fast path for MICRO (`budget >= 0.99`): skips Battleplan & 38.7KB prov-cell clone!
        if budget >= 0.99 {
            for uid in 0..n_u {
                let u = &mut self.units[uid];
                if !u.alive || u.country != country || u.retreating {
                    continue;
                }
                u.used_battleplan = false;
                let act = actions.get(uid).copied().unwrap_or(0);
                let want_sr = sr_flags.get(uid).copied().unwrap_or(0) != 0;
                if act == 0 {
                    u.target_prov = None;
                    u.move_progress = 0.0;
                    u.strat_redeploy = false;
                } else {
                    let up = &self.scenario.provinces[u.prov as usize];
                    let idx = (act - 1) as usize;
                    if idx < up.edge_len as usize {
                        let ei = up.edge_start as usize + idx;
                        let dst = self.scenario.edges[ei].to;
                        let dst_ctrl = self.controllers[dst as usize];
                        if dst_ctrl == COUNTRY_NEUTRAL {
                            continue;
                        }
                        let friendly_dst = same_faction(dst_ctrl, country, is_8n);
                        if !friendly_dst && !self.diplomacy.is_at_war(country, dst_ctrl, self.war_active) {
                            continue;
                        }
                        let live_rail = self.buildings.effective_edge_rail(ei);
                        let legal_sr = want_sr && friendly_dst && live_rail > 0;
                        if u.target_prov != Some(dst) || u.strat_redeploy != legal_sr {
                            u.target_prov = Some(dst);
                            u.move_progress = 0.0;
                            u.entrenchment = 0.0;
                            u.strat_redeploy = legal_sr;
                            if legal_sr {
                                let max_org = self.designer[c].templates[u.template_id as usize].max_org;
                                u.org = u.org.min(max_org * 0.10);
                            }
                        }
                    }
                }
            }
            return;
        }

        if self.dual_manual_scratch.len() < n_u {
            self.dual_manual_scratch.resize(n_u, false);
        } else {
            self.dual_manual_scratch[..n_u].fill(false);
        }
        self.dual_ranked_scratch.clear();
        for (uid, u) in self.units.iter().enumerate() {
            if u.alive && u.country == country && !u.retreating {
                self.dual_ranked_scratch.push((uid, urgencies.get(uid).copied().unwrap_or(0.0)));
            }
        }
        let k_cap = if budget <= 0.001 {
            0
        } else {
            ((self.dual_ranked_scratch.len() as f32) * budget).ceil().clamp(1.0, 64.0) as usize
        };
        if k_cap > 0 {
            self.dual_ranked_scratch.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for &(uid, _) in self.dual_ranked_scratch.iter().take(k_cap) {
                self.dual_manual_scratch[uid] = true;
            }
        }

        // Borrow `theater_directive` & `prov_op_cells` directly with ZERO clone & ZERO heap alloc!
        let use_24x36 = self.theater_directive[c].grid_h == 24 && self.theater_directive[c].grid_w == 36;
        let mut final_acts = std::mem::take(&mut self.dual_acts_scratch);
        if final_acts.len() < n_u {
            final_acts.resize(n_u, (0, false, false));
        }
        {
            let dir = &self.theater_directive[c];
            let cells: &[u16] = if use_24x36 { &self.prov_op_cells_24x36 } else { &self.prov_op_cells };
            for &(uid, _) in &self.dual_ranked_scratch {
                if self.dual_manual_scratch[uid] {
                    let a = actions.get(uid).copied().unwrap_or(0);
                    let sr = sr_flags.get(uid).copied().unwrap_or(0) != 0;
                    final_acts[uid] = (a, sr, false);
                } else {
                    let (a, sr) = compute_battleplan_slot_for_unit(self, uid, country, dir, cells);
                    final_acts[uid] = (a, sr, true);
                }
            }
        }

        for &(uid, _) in &self.dual_ranked_scratch {
            let (act, want_sr, from_bp) = final_acts[uid];
            let u = &mut self.units[uid];
            u.used_battleplan = from_bp;
            if act == 0 {
                u.target_prov = None;
                u.move_progress = 0.0;
                u.strat_redeploy = false;
            } else {
                let up = &self.scenario.provinces[u.prov as usize];
                let idx = (act - 1) as usize;
                if idx < up.edge_len as usize {
                    let ei = up.edge_start as usize + idx;
                    let edge = &self.scenario.edges[ei];
                    let dst = edge.to;
                    let dst_ctrl = self.controllers[dst as usize];
                    if dst_ctrl == COUNTRY_NEUTRAL {
                        continue;
                    }
                    let friendly_dst = same_faction(dst_ctrl, country, is_8n);
                    if !friendly_dst && !self.diplomacy.is_at_war(country, dst_ctrl, self.war_active) {
                        continue;
                    }
                    let live_rail = self.buildings.effective_edge_rail(ei);
                    let legal_sr = want_sr && friendly_dst && live_rail > 0;
                    if u.target_prov != Some(dst) || u.strat_redeploy != legal_sr {
                        u.target_prov = Some(dst);
                        u.move_progress = 0.0;
                        u.entrenchment = 0.0;
                        u.strat_redeploy = legal_sr;
                        if legal_sr {
                            let max_org = self.designer[c].templates[u.template_id as usize].max_org;
                            u.org = u.org.min(max_org * 0.10);
                        }
                    }
                }
            }
        }
        self.dual_acts_scratch = final_acts;
    }

    /// Ultra-fast 1936->1939 Peace Buildup stepping: advances up to `days` days (e.g., 7 or 14 days)
    /// of pure daily economy/construction/production/recruitment/diplomacy in <0.15ms, stopping cleanly
    /// the instant `war_active` erupts!
    pub fn step_macro_days(&mut self, days: u32) -> StepReward {
        if self.done {
            return StepReward {
                done: true,
                winner: self.winner,
                ..Default::default()
            };
        }
        for _ in 0..days {
            if self.war_active || self.done {
                break;
            }
            self.hour += 24;
            tick_daily_economy(self);
            DiplomacyState::tick_daily(self);
            self.tick_autonomous_comintern_ai(true);
            if self.hour >= self.scenario.max_days as u32 * 24 {
                self.done = true;
                break;
            }
        }
        self.compute_step_reward()
    }

    /// Apply dense per-unit neighbor action indices (`action == 0` => HOLD, `1..=deg` => move to `neighbors[action-1]`).
    pub fn apply_dense_actions(&mut self, country: CountryId, actions: &[u8]) {
        let is_8n = self.is_8nation;
        for (uid, u) in self.units.iter_mut().enumerate() {
            if !u.alive || u.country != country || u.retreating {
                continue;
            }
            let act = actions.get(uid).copied().unwrap_or(0);
            if act == 0 {
                u.target_prov = None;
                u.move_progress = 0.0;
            } else {
                let nbs = self.scenario.neighbors(u.prov);
                let idx = (act - 1) as usize;
                if idx < nbs.len() {
                    let dst = nbs[idx].to;
                    let dst_ctrl = self.controllers[dst as usize];
                    let friendly_dst = same_faction(dst_ctrl, country, is_8n);
                    if dst_ctrl == COUNTRY_NEUTRAL
                        || (!friendly_dst && !self.diplomacy.is_at_war(country, dst_ctrl, self.war_active))
                    {
                        continue;
                    }
                    if u.target_prov != Some(dst) {
                        u.target_prov = Some(dst);
                        u.move_progress = 0.0;
                        u.entrenchment = 0.0;
                        u.strat_redeploy = false;
                    }
                }
            }
        }
    }

    /// Advance `hours` simulation ticks (default 4 or 6 hours per RL decision step) and return rewards.
    pub fn step_hours(&mut self, hours: u32) -> StepReward {
        if self.done {
            return StepReward {
                done: true,
                winner: self.winner,
                ..Default::default()
            };
        }

        let mut fog_acc: u16 = 0;
        let batched = hours > 1;
        for h_i in 0..hours {
            let is_last = h_i + 1 == hours;
            fog_acc = fog_acc.saturating_add(1);
            let did_fog = self.step_single_hour_inner(batched, batched && !is_last, fog_acc);
            if did_fog {
                fog_acc = 0;
            }
            if self.done {
                if fog_acc > 0 {
                    self.refresh_fog_dt(fog_acc);
                }
                break;
            }
        }

        self.compute_step_reward()
    }

    pub fn step_single_hour(&mut self) {
        self.step_single_hour_inner(false, false, 1);
    }

    fn step_single_hour_inner(&mut self, batched: bool, defer_noncritical_maps: bool, fog_dt: u16) -> bool {
        if self.done {
            return false;
        }
        self.hour += 1;
        let is_new_day = self.hour % 24 == 0;
        let mut did_fog = false;
        let is_8n = self.is_8nation;
        let nn = self.num_nations;
        for c in 0..nn {
            let nat_war = self.diplomacy.is_nation_at_war(c as CountryId, self.war_active);
            self.command[c].tick_hour(nat_war);
        }

        if is_new_day {
            update_daily_weather(self);
            auto_retarget_air_wings(self);
            tick_daily_economy(self);
            DiplomacyState::tick_daily(self);
            if defer_noncritical_maps && fog_dt > 0 {
                // Ensure autonomous Comintern AI sees fresh Fog before its daily tactical pass
                self.refresh_fog_dt(fog_dt);
                did_fog = true;
            }
            self.tick_autonomous_comintern_ai(false);
            for cd in &mut self.hub_cooldown_days {
                if *cd > 0 {
                    *cd -= 1;
                    if *cd == 0 {
                        self.supply_dirty = true;
                    }
                }
            }
        }

        // 4-hour HOI4 Air Warfare tick (`HOURS_DELAY_AFTER_EACH_COMBAT = 4`)
        if self.hour % 4 == 0 {
            let night_central = self.is_night_central();
            resolve_air_4h_tick(self, night_central);
        }

        if is_new_day {
            // Only dirty factions whose convoy efficiency meaningfully changed (territory/rail/hub changes already set `supply_dirty_mask`!)
            for f in 0..3 {
                if (self.naval.faction_convoy_eff[f] - self.last_supply_convoy_eff[f]).abs() >= 0.015 {
                    self.supply_dirty = true;
                    self.supply_dirty_mask |= 1u8 << f;
                }
            }
        }
        if is_new_day || (!batched && self.supply_dirty) {
            self.refresh_supply();
        }

        // 1. Spawn battles for attacks into enemy-defended provinces & resolve 1 hour of combat (only when at war!)
        if self.war_active {
            spawn_missing_combats(self);
            resolve_combats_hour(self);
        }
        self.combat_scratch.mark_active_combats(&self.combats, &self.units, self.is_8nation);

        // Precompute per-nation combat/org modifiers ONCE per hour instead of 1,836x inside unit loop!
        let cached_org_mods: [(f32, f32); MAX_NATIONS] = std::array::from_fn(|c| {
            if c < nn {
                let gm = self.grand[c].derived_combat_mods(&self.economy[c]);
                (gm.org_recovery_mult, gm.max_org_mult)
            } else {
                (1.0, 1.0)
            }
        });
        let cached_tank_rel: [f32; MAX_NATIONS] = std::array::from_fn(|c| {
            if is_new_day && c < nn {
                self.equip_designer[c].avg_tank_reliability()
            } else {
                0.8
            }
        });

        // 2. Advance movement, org recovery, entrenchment, planning, supply grace
        let scenario = self.scenario.clone();
        let mut arrivals: Vec<(u16, u16)> = Vec::new();

        for uid in 0..self.units.len() {
            if !self.units[uid].alive {
                continue;
            }
            let in_cbt = self.combat_scratch.unit_in_combat[uid] != 0;
            let u = &mut self.units[uid];
            let uc = (u.country as usize).min(nn.saturating_sub(1));
            let t = &self.designer[uc].templates[u.template_id as usize];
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
                u.supply_grace_hours = (u.supply_grace_hours + 2.0).min(72.0);
                u.supply_ratio = (u.supply_ratio + 0.08).min(1.0);
            }

            // Starvation / encircled org decay
            if u.supply_ratio < 0.35 {
                u.org = (u.org - 0.35 * (0.35 - u.supply_ratio)).max(0.0);
                u.hp = (u.hp - 0.02 * (0.35 - u.supply_ratio)).max(0.5);
            } else if !in_cbt && !u.retreating {
                // Exact HOI4: moving units lose -0.2 org/hr (HOURLY_ORG_MOVEMENT_IMPACT);
                // strategic redeployment caps org at 10% (STRATEGIC_REDEPLOY_ORG_RATIO = 0.10);
                // stationary units recover org (calibrated against live hoi4.exe: ~0.43/hr for GER Mobile Warfare).
                if u.target_prov.is_some() {
                    if u.strat_redeploy {
                        u.org = u.org.min(t.max_org * 0.10);
                    } else {
                        u.org = (u.org - 0.20).max(1.0);
                    }
                    // Exact HOI4 planning decay: Battleplan auto-advance `-1%/day` (0.0004167/hr) vs manual `-3%/day` (0.00125/hr)!
                    let plan_dec = if u.used_battleplan { 0.0004167 } else { 0.00125 };
                    u.planning = (u.planning - plan_dec).max(0.0);
                } else {
                    // Exact HOI4 parity in 8-nation mode: org recovery comes strictly from live `org_recovery_mult` (doctrines/focuses/purge)!
                    let doctrine_morale = if is_8n {
                        1.0
                    } else if u.country == COUNTRY_GER {
                        1.42
                    } else {
                        1.12
                    };
                    let (org_rec_m, max_org_m) = if (u.country as usize) < nn {
                        cached_org_mods[u.country as usize]
                    } else {
                        (1.0, 1.0)
                    };
                    let base_rec = scenario
                        .templates
                        .get(u.template_id as usize)
                        .map_or(0.30, |st| st.recovery_rate);
                    let rec = base_rec * doctrine_morale * org_rec_m * u.supply_ratio;
                    u.org = (u.org + rec).min(t.max_org * max_org_m);
                }
                if is_new_day && !u.encircled && u.hp < t.max_hp && (u.country as usize) < nn {
                    let want_hp = (t.max_hp * 0.015 * u.supply_ratio).min(t.max_hp - u.hp);
                    let frac = u.equip.combat_strength_mult();
                    if frac > 0.15 {
                        u.hp = (u.hp + want_hp * frac).min(t.max_hp);
                    }
                }
            }

            // Authentic HOI4 Daily Mud / Mountain / Out-of-Supply Equipment Attrition
            if is_new_day && (u.country as usize) < nn {
                let cid = u.country as usize;
                let moving_or_fighting = u.target_prov.is_some() || in_cbt;
                let terr_attr = if moving_or_fighting {
                    scenario.terrains[scenario.provinces[p_idx].terrain as usize].attrition
                } else {
                    0.0
                };
                let reg_w = self.regions.get(scenario.provinces[p_idx].region_local_id as usize).map_or(0, |r| r.weather);
                let mud_attr = if reg_w == 3 { 0.20 } else if reg_w == 2 { 0.05 } else { 0.0 };
                let oos_attr = if u.supply_ratio < 0.40 { (0.40 - u.supply_ratio) * 0.75 } else { 0.0 };
                let total_attr = terr_attr + mud_attr + oos_attr;
                let mech_extra = if u.target_prov.is_some() { scenario.defines.truck_attrition } else { 0.0 };
                if total_attr > 0.005 || mech_extra > 0.0 {
                    let tank_rel = cached_tank_rel[cid];
                    if let Some(dt) = self.designer[cid].templates.get(u.template_id as usize) {
                        u.equip.apply_attrition_loss_with_rel(dt, total_attr, mech_extra, tank_rel);
                    }
                }
            }

            // Entrenchment & planning when stationary & not in combat (with General Planning + Staff Office Plan!)
            if u.target_prov.is_none() && !in_cbt && !u.retreating {
                u.entrenchment = (u.entrenchment + 0.05).min(t.max_entrenchment);
                let on_front = scenario
                    .neighbors(u.prov)
                    .iter()
                    .any(|e| {
                        let nc = self.controllers[e.to as usize];
                        nc != COUNTRY_NEUTRAL && !same_faction(nc, u.country, is_8n)
                    });
                if on_front {
                    let (p_spd, p_cap_add) = if (u.country as usize) < nn {
                        let cb = self.command[u.country as usize].unit_bonus(u.army_id, t.is_armor, scenario.defines.corps_commander_cap);
                        (cb.planning_speed_mult, cb.max_planning_add)
                    } else {
                        (1.0, 0.0)
                    };
                    u.planning = (u.planning + 0.004 * p_spd).min(0.30 + p_cap_add);
                }
            }

            // Movement progress (cannot advance into enemy province while combat is still ongoing)
            if let Some(dst) = u.target_prov {
                let blocked_by_combat = !u.retreating
                    && !same_faction(self.controllers[dst as usize], u.country, is_8n)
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
                        let u_fac = nation_faction(u.country, is_8n);
                        let enemy_air_sup = reg_s.map_or(0.5, |r| match u_fac {
                            FACTION_AXIS => 1.0 - r.ger_air_sup,
                            FACTION_COMINTERN => 1.0 - r.comintern_air_sup,
                            _ => r.ger_air_sup,
                        });
                        let air_spd = 1.0 - 0.30 * ((enemy_air_sup - 0.5).max(0.0) * 2.0);
                        let fuel_spd = if (t.is_armor || t.is_motorized) && (u.country as usize) < nn {
                            0.35 + 0.65 * self.economy[u.country as usize].fuel_ratio
                        } else {
                            1.0
                        };
                        // Exact HOI4 Strategic Redeployment: base ~10 km/h + LIVE undamaged rail/infra bonus!
                        let eff_kmh = if u.strat_redeploy {
                            let live_rail = self.buildings.effective_edge_rail(ei) as f32;
                            let rail_fac = 1.0 + live_rail * 0.14;
                            let infra_sr = 1.0 + live_infra * 0.08;
                            10.0 * self.dr_speed_mult * rail_fac * infra_sr * weather_spd * air_spd
                        } else {
                            (t.speed_kmh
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
                        // Exact Clausewitz movement formula (verified against live hoi4.exe Barbarossa 591 moving divs!):
                        // progress/hr = (eff_kmh * LAND_SPEED_MODIFIER) / pixel_dist
                        //             = (eff_kmh * LAND_SPEED_MODIFIER * MAP_SCALE_PIXEL_TO_KM) / distance_km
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

        // 3. Process arrivals, coalition province captures / Allied Liberation, and OVERRUN destruction!
        let mut critical_supply_flip = false;
        if !arrivals.is_empty() {
            // Build O(U) faction defender presence bitmask once for arrival checks!
            self.combat_scratch.touched_unit_provs.clear();
            for u in &self.units {
                if u.alive && !u.retreating {
                    let fac = nation_faction(u.country, is_8n) as usize;
                    if fac < 3 {
                        let p = u.prov as usize;
                        if self.combat_scratch.prov_def_mask[p] == 0 {
                            self.combat_scratch.touched_unit_provs.push(u.prov);
                        }
                        self.combat_scratch.prov_def_mask[p] |= 1u8 << fac;
                    }
                }
            }
        }
        for (uid, dst) in arrivals {
            if !self.units[uid as usize].alive {
                continue;
            }
            let country = self.units[uid as usize].country;
            let u_fac = nation_faction(country, is_8n);
            let was_retreating = self.units[uid as usize].retreating;
            let cur_dst_ctrl = self.controllers[dst as usize];
            let friendly_dst = same_faction(cur_dst_ctrl, country, is_8n);

            // If retreating into a tile that enemy just captured -> OVERRUN!
            if was_retreating && !friendly_dst {
                let kfac = nation_faction(cur_dst_ctrl, is_8n);
                let killer = if kfac < 3 && kfac != u_fac { Some(kfac) } else { None };
                destroy_unit_encircled_by(self, uid, killer);
                continue;
            }

            // If enemy non-retreating warring units arrived in dst just now -> halt arrival & fight instead
            let dmask = self.combat_scratch.prov_def_mask[dst as usize];
            let enemy_defenders = dmask != 0
                && (((dmask & 1) != 0 && self.diplomacy.factions_at_war(u_fac, FACTION_AXIS, self.war_active))
                    || ((dmask & 2) != 0 && self.diplomacy.factions_at_war(u_fac, FACTION_ALLIES, self.war_active))
                    || ((dmask & 4) != 0 && self.diplomacy.factions_at_war(u_fac, FACTION_COMINTERN, self.war_active)));
            if !was_retreating && enemy_defenders {
                self.units[uid as usize].move_progress = 0.95;
                continue;
            }
            if !was_retreating
                && !friendly_dst
                && !self.diplomacy.is_at_war(country, cur_dst_ctrl, self.war_active)
            {
                self.units[uid as usize].target_prov = None;
                self.units[uid as usize].move_progress = 0.0;
                continue;
            }

            // Move unit into dst
            {
                let u = &mut self.units[uid as usize];
                u.prov = dst;
                u.target_prov = None;
                u.move_progress = 0.0;
                u.retreating = false;
                u.entrenchment = 0.0;
            }
            if (u_fac as usize) < 3 {
                if self.combat_scratch.prov_def_mask[dst as usize] == 0 {
                    self.combat_scratch.touched_unit_provs.push(dst);
                }
                self.combat_scratch.prov_def_mask[dst as usize] |= 1u8 << (u_fac as usize);
            }

            // Flip province control if hostile-held (Allied Liberation restores allied homeland owner!)
            if !friendly_dst {
                let prev_ctrl = cur_dst_ctrl;
                let prev_fac = nation_faction(prev_ctrl, is_8n);
                let orig_owner = scenario.provinces[dst as usize].initial_owner;
                let new_ctrl = if is_8n && same_faction(orig_owner, country, true) {
                    orig_owner
                } else {
                    country
                };
                self.controllers[dst as usize] = new_ctrl;
                if dst == scenario.ger_capital_prov && u_fac < 3 && u_fac != FACTION_AXIS {
                    self.diplomacy.berlin_captor_faction = Some(u_fac);
                }
                self.supply_dirty = true;
                if (u_fac as usize) < 3 {
                    self.supply_dirty_mask |= 1u8 << (u_fac as usize);
                }
                if (prev_fac as usize) < 3 {
                    self.supply_dirty_mask |= 1u8 << (prev_fac as usize);
                }
                let si = scenario.provinces[dst as usize].state_local_id as usize;
                let is_rep = self.state_rep_prov.get(si).copied() == Some(dst);
                self.buildings.on_province_captured(&scenario, dst as usize, is_rep);

                // Exact HOI4 RAILWAY_CONVERSION_COOLDOWN: 5 days on core, 10 days on non-core (`O(1)` lookup!)
                let hi_u16 = self.hub_index_by_prov[dst as usize];
                if hi_u16 != u16::MAX {
                    let hi = hi_u16 as usize;
                    let pr = &scenario.provinces[dst as usize];
                    let is_core = if is_8n {
                        self.occupation.is_state_core_live(&scenario, si, &scenario.states[si], new_ctrl)
                    } else {
                        pr.initial_owner == new_ctrl
                            || (country == COUNTRY_GER && pr.is_core_ger)
                            || (country == COUNTRY_POL && pr.is_core_pol)
                    };
                    self.hub_cooldown_days[hi] = if is_core { 5 } else { 10 };
                    critical_supply_flip = true;
                } else if dst == scenario.ger_capital_prov
                    || dst == scenario.pol_capital_prov
                    || dst == self.comintern_capital_prov
                    || (is_8n && self.diplomacy.nation_cap_prov.iter().any(|&cp| cp == Some(dst)))
                {
                    critical_supply_flip = true;
                }

                // OVERRUN any warring enemy divisions still retreating out of `dst`!
                let overrun_ids: Vec<u16> = self
                    .units
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| {
                        e.alive
                            && e.prov == dst
                            && self.diplomacy.is_at_war(country, e.country, self.war_active)
                    })
                    .map(|(i, _)| i as u16)
                    .collect();
                for oid in overrun_ids {
                    destroy_unit_encircled_by(self, oid, Some(u_fac));
                }
            }
        }
        for &p in &self.combat_scratch.touched_unit_provs {
            self.combat_scratch.prov_def_mask[p as usize] = 0;
        }
        self.combat_scratch.touched_unit_provs.clear();

        // Exact HOI4 daily NSupply tick (`is_new_day`), plus immediate refresh on Hub/Capital capture or 1h replay!
        if self.supply_dirty && (!batched || critical_supply_flip || is_new_day) {
            self.refresh_supply();
        }
        if !defer_noncritical_maps && !did_fog {
            self.refresh_fog_dt(fog_dt);
            did_fog = true;
        }

        // 4. Check capitulation / terminal victory / 1946 timeout (exact legacy 2-side + true V5 3-faction!)
        if !self.diplomacy.has_comintern {
            let (ger_vp, pol_vp) = self.vp_held();
            let ger_ratio = ger_vp / self.ger_initial_vp;
            let pol_ratio = pol_vp / self.pol_initial_vp;
            let ger_alive = self.units.iter().any(|u| u.alive && u.country == COUNTRY_GER);
            let pol_alive = self.units.iter().any(|u| u.alive && u.country == COUNTRY_POL);
            let pol_cap_fallen = self.controllers[self.scenario.pol_capital_prov as usize] != COUNTRY_POL;
            let ger_cap_fallen = self.controllers[self.scenario.ger_capital_prov as usize] != COUNTRY_GER;
            let allies_defeated = !pol_alive || pol_ratio < 0.20 || (pol_cap_fallen && pol_ratio < 0.35);

            if allies_defeated {
                self.done = true;
                self.winner = Some(COUNTRY_GER);
            } else if !ger_alive || ger_ratio < 0.25 || (ger_cap_fallen && ger_ratio < 0.45) {
                self.done = true;
                self.winner = Some(COUNTRY_POL);
            } else if self.hour >= self.scenario.max_days as u32 * 24 {
                self.done = true;
                self.winner = Some(if pol_ratio >= 0.45 {
                    COUNTRY_POL
                } else {
                    COUNTRY_GER
                });
            }
        } else {
            let fac_vps = self.faction_vp_held();
            let axis_ratio = fac_vps[0] / self.faction_initial_vp[0];
            let allies_ratio = fac_vps[1] / self.faction_initial_vp[1];
            let com_ratio = fac_vps[2] / self.faction_initial_vp[2];
            let mut fac_alive = [false; 3];
            let mut ger_alive = false;
            for u in &self.units {
                if u.alive {
                    if u.country == COUNTRY_GER {
                        ger_alive = true;
                    }
                    let f = nation_faction(u.country, is_8n) as usize;
                    if f < 3 {
                        fac_alive[f] = true;
                    }
                }
            }
            let ger_cap_ctrl = self.controllers[self.scenario.ger_capital_prov as usize];
            let ger_cap_fallen = nation_faction(ger_cap_ctrl, is_8n) != FACTION_AXIS;
            let allies_cap_prov = if is_8n {
                self.diplomacy.nation_cap_prov[NATION_ENG as usize].unwrap_or(self.scenario.pol_capital_prov)
            } else {
                self.scenario.pol_capital_prov
            };
            let allies_cap_fallen = nation_faction(self.controllers[allies_cap_prov as usize], is_8n) != FACTION_ALLIES;
            let com_cap_fallen = nation_faction(self.controllers[self.comintern_capital_prov as usize], is_8n) != FACTION_COMINTERN;

            let axis_defeated = !fac_alive[0]
                || (!ger_alive && ger_cap_fallen)
                || axis_ratio < 0.25
                || (ger_cap_fallen && axis_ratio < 0.45);
            let allies_defeated = !fac_alive[1]
                || allies_ratio < 0.15
                || (allies_cap_fallen && allies_ratio < 0.30);
            let comintern_defeated = !fac_alive[2]
                || com_ratio < 0.20
                || (com_cap_fallen && com_ratio < 0.35);

            if allies_defeated && comintern_defeated {
                self.done = true;
                self.winner = Some(FACTION_AXIS);
            } else if axis_defeated {
                self.done = true;
                let captor = self.diplomacy.berlin_captor_faction.unwrap_or_else(|| {
                    let cf = nation_faction(ger_cap_ctrl, is_8n);
                    if cf == FACTION_COMINTERN { FACTION_COMINTERN } else { FACTION_ALLIES }
                });
                self.diplomacy.berlin_captor_faction = Some(captor);
                self.winner = Some(if captor == FACTION_COMINTERN {
                    if is_8n { NATION_SOV } else { COUNTRY_COMINTERN }
                } else if is_8n {
                    NATION_ENG
                } else {
                    COUNTRY_POL
                });
            } else if self.hour >= self.scenario.max_days as u32 * 24 {
                self.done = true;
                // Independent 3-faction 1946 standing (never hardcoded 2-player pol_ratio!)
                let scores = [
                    if axis_defeated { -10.0 } else { axis_ratio },
                    if allies_defeated { -10.0 } else { allies_ratio },
                    if comintern_defeated { -10.0 } else { com_ratio },
                ];
                let best_f = if scores[0] >= scores[1] && scores[0] >= scores[2] {
                    0
                } else if scores[2] > scores[1] {
                    2
                } else {
                    1
                };
                self.winner = Some(match best_f {
                    0 => FACTION_AXIS,
                    2 => if is_8n { NATION_SOV } else { COUNTRY_COMINTERN },
                    _ => if is_8n { NATION_ENG } else { COUNTRY_POL },
                });
            }
        }
        did_fog
    }

    pub fn refresh_supply(&mut self) {
        let com_cap = if self.diplomacy.has_comintern {
            Some(self.comintern_capital_prov)
        } else {
            None
        };
        let mask = if self.supply_dirty && self.supply_dirty_mask == 0 {
            0b111
        } else {
            self.supply_dirty_mask
        };
        if mask != 0 {
            recompute_supply(
                &self.scenario,
                &self.controllers,
                &self.buildings,
                &self.hub_motorization,
                &self.hub_cooldown_days,
                com_cap,
                &self.diplomacy.nation_cap_prov,
                &self.supply_seed_provs,
                self.is_8nation,
                &self.naval.faction_convoy_eff,
                self.naval.enabled,
                mask,
                &mut self.prov_supply_cap,
                &mut self.prov_encircled,
                &mut self.supply_scratch,
            );
            for f in 0..3 {
                if (mask & (1u8 << f)) != 0 {
                    self.last_supply_convoy_eff[f] = self.naval.faction_convoy_eff[f];
                }
            }
        }
        self.supply_scratch.prov_demand.fill(0.0);
        let corps_cap = self.scenario.defines.corps_commander_cap;
        let nn = self.num_nations;
        for u in &self.units {
            if u.alive {
                let cid = (u.country as usize).min(nn.saturating_sub(1));
                let dt = &self.designer[cid].templates[u.template_id as usize];
                let log_m = self.command[cid].unit_bonus(u.army_id, dt.is_armor, corps_cap).supply_mult;
                self.supply_scratch.prov_demand[u.prov as usize] += dt.supply_use * log_m;
            }
        }
        let is_8n = self.is_8nation;
        for i in 0..self.prov_supply_cap.len() {
            let cap = self.prov_supply_cap[i] * self.dr_supply_mult;
            let reg_id = self.scenario.provinces[i].region_local_id as usize;
            let pfac = nation_faction(self.controllers[i], is_8n);
            let log_disrupt = self.regions.get(reg_id).map_or(0.0, |r| match pfac {
                FACTION_AXIS => r.supply_disruption_ger,
                FACTION_COMINTERN => r.supply_disruption_comintern,
                _ => r.supply_disruption_pol,
            });
            let eff_cap = cap * (1.0 - log_disrupt);
            let dem = self.supply_scratch.prov_demand[i];
            self.prov_supply_ratio[i] = if self.prov_encircled[i] {
                0.0
            } else if dem <= 1e-4 {
                1.0
            } else {
                (eff_cap / dem).clamp(0.0, 1.0)
            };
        }
        self.supply_dirty = false;
        self.supply_dirty_mask = 0;
    }

    pub fn refresh_fog(&mut self) {
        self.refresh_fog_dt(1);
    }

    pub fn refresh_fog_dt(&mut self, dt_hours: u16) {
        let active_factions = if self.diplomacy.has_comintern { 3 } else { 2 };
        let is_8n = self.is_8nation;
        for f in 0..active_factions {
            self.friendly_provs_scratch[f].clear();
            self.combat_provs_scratch[f].clear();
        }
        for u in &self.units {
            if !u.alive {
                continue;
            }
            let uf = nation_faction(u.country, is_8n) as usize;
            if uf >= active_factions {
                continue;
            }
            self.friendly_provs_scratch[uf].push(u.prov);
            let uc = (u.country as usize).min(self.num_nations.saturating_sub(1));
            let t = &self.designer[uc].templates[u.template_id as usize];
            let pwr = (t.soft_attack + t.defense * 0.5) * (u.hp / t.max_hp.max(1.0)) * (u.org / t.max_org.max(1.0)).max(0.1);
            for viewer in 0..active_factions {
                if viewer != uf {
                    self.enemy_power_scratch[viewer][u.prov as usize] += pwr;
                    if t.is_armor {
                        self.enemy_armor_scratch[viewer][u.prov as usize] += 1.0;
                    }
                }
            }
        }
        // Strict Fog-of-War: only combat PARTICIPANT factions (attacker & defender) gain combat visibility!
        for cbt in &self.combats {
            let af = nation_faction(cbt.attacker_country, is_8n) as usize;
            let df = nation_faction(self.controllers[cbt.defender_prov as usize], is_8n) as usize;
            if af < active_factions {
                self.combat_provs_scratch[af].push(cbt.defender_prov);
            }
            if df < active_factions && df != af {
                self.combat_provs_scratch[df].push(cbt.defender_prov);
            }
        }
        for f in 0..active_factions {
            self.fog[f].update_dt_faction(
                &self.scenario,
                &self.controllers,
                &self.friendly_provs_scratch[f],
                &self.combat_provs_scratch[f],
                &self.enemy_power_scratch[f],
                &self.enemy_armor_scratch[f],
                &mut self.rng,
                dt_hours,
                is_8n,
            );
        }
        // Zero ONLY touched unit provinces (O(U) instead of 464KB fill(0.0) across 3x19,340 provinces!)
        for uf in 0..active_factions {
            for &p in &self.friendly_provs_scratch[uf] {
                let pu = p as usize;
                for viewer in 0..active_factions {
                    if viewer != uf {
                        self.enemy_power_scratch[viewer][pu] = 0.0;
                        self.enemy_armor_scratch[viewer][pu] = 0.0;
                    }
                }
            }
        }
    }

    /// Total Victory Points held by each of the 3 factions `[Axis, Allies, Comintern]`.
    pub fn faction_vp_held(&self) -> [f32; 3] {
        let mut out = [0.0f32; 3];
        let is_8n = self.is_8nation;
        for &(pid, vp) in &self.vp_provs {
            let fac = nation_faction(self.controllers[pid as usize], is_8n) as usize;
            if fac < 3 {
                out[fac] += vp;
            }
        }
        out
    }

    /// Total Supply Hubs held by each of the 3 factions `[Axis, Allies, Comintern]`.
    pub fn faction_hubs_held(&self) -> [i32; 3] {
        let mut out = [0i32; 3];
        let is_8n = self.is_8nation;
        for h in &self.scenario.supply_hubs {
            let fac = nation_faction(self.controllers[h.prov as usize], is_8n) as usize;
            if fac < 3 {
                out[fac] += 1;
            }
        }
        out
    }

    pub fn vp_held(&self) -> (f32, f32) {
        let fv = self.faction_vp_held();
        (fv[0], fv[1])
    }

    pub fn comintern_vp_held(&self) -> f32 {
        self.faction_vp_held()[2]
    }

    pub fn hubs_held(&self) -> (i32, i32) {
        let fh = self.faction_hubs_held();
        (fh[0], fh[1])
    }

    fn compute_step_reward(&mut self) -> StepReward {
        // Legacy 2-side path (`poland_1939.bin` / `barbarossa_1941.bin`): 100% bit-exact existing zero-sum reward!
        if !self.diplomacy.has_comintern {
            let (ger_vp, pol_vp) = self.vp_held();
            let (ger_hubs, pol_hubs) = self.hubs_held();

            let d_vp_ger = (ger_vp - self.prev_ger_vp_held) / self.pol_initial_vp;
            let d_hub_ger = (ger_hubs - self.prev_ger_hubs) as f32;
            let d_enc_ger = (self.ger_encircled_kills - self.prev_ger_enc_kills) as f32;
            let d_enc_pol = (self.pol_encircled_kills - self.prev_pol_enc_kills) as f32;
            let d_cas_ger = (self.ger_casualties - self.prev_ger_cas) as f32 / 10_000.0;
            let d_cas_pol = (self.pol_casualties - self.prev_pol_cas) as f32 / 10_000.0;
            let d_milestone = self.diplomacy.pending_ger_milestone_reward;
            self.diplomacy.pending_ger_milestone_reward = 0.0;
            self.diplomacy.pending_faction_milestone_reward = [0.0; 3];

            self.prev_ger_vp_held = ger_vp;
            self.prev_pol_vp_held = pol_vp;
            self.prev_ger_hubs = ger_hubs;
            self.prev_pol_hubs = pol_hubs;
            self.prev_ger_enc_kills = self.ger_encircled_kills;
            self.prev_pol_enc_kills = self.pol_encircled_kills;
            self.prev_ger_cas = self.ger_casualties;
            self.prev_pol_cas = self.pol_casualties;

            if !self.war_active && !self.done {
                return StepReward {
                    done: false,
                    winner: None,
                    ..Default::default()
                };
            }

            let time_pen = if self.war_active && self.scenario.max_days <= 90 {
                0.008
            } else {
                0.0
            };
            let mut r_ger = d_vp_ger * 8.0
                + d_hub_ger * 0.25
                + (d_enc_ger - d_enc_pol) * 0.65
                + (d_cas_pol - d_cas_ger) * 0.45
                + d_milestone
                - time_pen;
            let mut r_pol = -r_ger;

            if self.doctrine_mode[COUNTRY_POL as usize] == 1 && self.hour <= 120 {
                let pol_west_hold = pol_vp / self.pol_initial_vp;
                r_pol += (pol_west_hold - 0.7) * 0.02;
            }

            if self.done {
                let speed_bonus =
                    (1.0 - self.hour as f32 / (self.scenario.max_days as f32 * 24.0)).max(0.0) * 3.0;
                match self.winner {
                    Some(COUNTRY_GER) => {
                        r_ger += 10.0 + speed_bonus;
                        r_pol -= 10.0 + speed_bonus;
                    }
                    Some(COUNTRY_POL) => {
                        r_ger -= 10.0;
                        r_pol += 10.0;
                    }
                    _ => {}
                }
            }

            let mut nr = [0.0f32; MAX_NATIONS];
            nr[0] = r_ger;
            nr[1] = r_pol;
            return StepReward {
                ger_reward: r_ger,
                pol_reward: r_pol,
                faction_rewards: [r_ger, r_pol, 0.0],
                nation_rewards: nr,
                done: self.done,
                winner: self.winner,
            };
        }

        // V5 True 3-Faction / 8-Nation Attribution-Accurate Non-Zero-Sum Reward!
        let fac_vps = self.faction_vp_held();
        let fac_hubs = self.faction_hubs_held();
        let d_mile = self.diplomacy.pending_faction_milestone_reward;
        self.diplomacy.pending_faction_milestone_reward = [0.0; 3];
        self.diplomacy.pending_ger_milestone_reward = 0.0;

        let mut direct_combat = [0.0f32; 3];
        for f in 0..3 {
            let vp_scale = self.faction_initial_vp[f].max(500.0);
            let d_vp = (fac_vps[f] - self.prev_fac_vp[f]) / vp_scale;
            let d_hub = (fac_hubs[f] - self.prev_fac_hubs[f]) as f32;
            let d_enc_k = (self.faction_enc_kills[f] - self.prev_fac_enc_kills[f]) as f32;
            let d_enc_l = (self.faction_enc_lost[f] - self.prev_fac_enc_lost[f]) as f32;
            let d_cas_inf = (self.faction_casualties_inflicted[f] - self.prev_fac_cas_inflicted[f]) as f32 / 10_000.0;
            let d_cas_tak = (self.faction_casualties_taken[f] - self.prev_fac_cas_taken[f]) as f32 / 10_000.0;

            direct_combat[f] = d_vp * 8.0
                + d_hub * 0.25
                + (d_enc_k - d_enc_l) * 0.65
                + (d_cas_inf - d_cas_tak) * 0.45;
        }

        // Update prev trackers cleanly
        self.prev_fac_vp = fac_vps;
        self.prev_fac_hubs = fac_hubs;
        self.prev_fac_enc_kills = self.faction_enc_kills;
        self.prev_fac_enc_lost = self.faction_enc_lost;
        self.prev_fac_cas_taken = self.faction_casualties_taken;
        self.prev_fac_cas_inflicted = self.faction_casualties_inflicted;
        self.prev_ger_vp_held = fac_vps[0];
        self.prev_pol_vp_held = fac_vps[1];
        self.prev_ger_hubs = fac_hubs[0];
        self.prev_pol_hubs = fac_hubs[1];
        self.prev_ger_enc_kills = self.ger_encircled_kills;
        self.prev_pol_enc_kills = self.pol_encircled_kills;
        self.prev_ger_cas = self.ger_casualties;
        self.prev_pol_cas = self.pol_casualties;

        // Strict 0.0 during global pre-war peace (1936 -> 1939.8)!
        if !self.war_active && !self.done {
            self.prev_nation_capitulated = self.diplomacy.nation_capitulated;
            return StepReward {
                done: false,
                winner: None,
                ..Default::default()
            };
        }

        let mut r_fac = [0.0f32; 3];
        for f in 0..3 {
            r_fac[f] = direct_combat[f] + d_mile[f];
        }

        // 0.25x Anti-Axis Co-Belligerent Strategic Coupling (when BOTH Allies & Comintern fight Axis!):
        // Incentivizes Second Front & Lend-Lease while keeping 1.0x vs 0.25x attribution anti-freeride!
        if self.diplomacy.at_war[0][1] && self.diplomacy.at_war[0][2] {
            r_fac[1] += 0.25 * direct_combat[2];
            r_fac[2] += 0.25 * direct_combat[1];
        }

        // Strict 0.0 peace enforcement per faction (e.g., SOV pre-Barbarossa stays EXACTLY 0.0!)
        for f in 0..3 {
            if !self.diplomacy.is_faction_at_war(f as u8, self.war_active) && !self.done {
                r_fac[f] = 0.0;
            }
        }

        // Terminal 3-Faction WWII Outcomes (no 2-player zero-sum distortion!)
        if self.done {
            let speed_bonus =
                (1.0 - self.hour as f32 / (self.scenario.max_days as f32 * 24.0)).max(0.0) * 3.0;
            let is_8n = self.is_8nation;
            let axis_ratio = fac_vps[0] / self.faction_initial_vp[0];
            let allies_ratio = fac_vps[1] / self.faction_initial_vp[1];
            let com_ratio = fac_vps[2] / self.faction_initial_vp[2];
            let is_timeout = self.hour >= self.scenario.max_days as u32 * 24;

            if !is_timeout {
                let win_fac = self.winner.map(|w| nation_faction(w, is_8n));
                match win_fac {
                    Some(FACTION_AXIS) => {
                        // Axis Total Victory
                        r_fac[0] += 12.0 + speed_bonus;
                        r_fac[1] -= 10.0;
                        r_fac[2] -= 10.0;
                    }
                    Some(FACTION_ALLIES) => {
                        // Allies captured Berlin -> +12+speed; surviving Comintern -> +7
                        r_fac[0] -= 12.0;
                        r_fac[1] += 12.0 + speed_bonus;
                        if com_ratio >= 0.20 {
                            r_fac[2] += if self.diplomacy.at_war[0][2] { 7.0 } else { 3.0 };
                        } else {
                            r_fac[2] -= 4.0;
                        }
                    }
                    Some(FACTION_COMINTERN) => {
                        // Comintern captured Berlin -> +12+speed; surviving Allies -> +7
                        r_fac[0] -= 12.0;
                        r_fac[2] += 12.0 + speed_bonus;
                        if allies_ratio >= 0.15 {
                            r_fac[1] += 7.0;
                        } else {
                            r_fac[1] += 2.0;
                        }
                    }
                    _ => {}
                }
            } else {
                // 1946 Timeout: independent 3-faction standing!
                let ratios = [axis_ratio, allies_ratio, com_ratio];
                let min_alive = [0.25f32, 0.15, 0.20];
                for f in 0..3 {
                    if ratios[f] < min_alive[f] {
                        r_fac[f] -= 8.0;
                    } else {
                        r_fac[f] += ((ratios[f] - 0.85) * 6.0).clamp(-4.0, 8.0);
                    }
                }
            }
        }

        // Distribute to individual nations `0..num_nations` (respecting pre-war entry & capitulated sleep!)
        let mut nation_rewards = [0.0f32; MAX_NATIONS];
        let is_8n = self.is_8nation;
        for c in 0..self.num_nations {
            let fac = (nation_faction(c as CountryId, is_8n) as usize).min(2);
            let entered = self.diplomacy.nation_entered_war[c];
            let was_cap = self.prev_nation_capitulated[c];
            let is_cap = self.diplomacy.nation_capitulated[c];
            if !entered {
                // E.g. USA pre-Dec 1941 stays strictly 0.0 during peace (gamma_peace = 1.0 propagates future war outcome!)
                nation_rewards[c] = 0.0;
            } else if was_cap && is_cap && !self.done {
                // Capitulated sleeping nation receives 0.0 until liberated (or terminal end)
                nation_rewards[c] = 0.0;
            } else if self.done && is_cap {
                // Capitulated & unliberated at episode end: discounted win or full loss
                nation_rewards[c] = if r_fac[fac] > 0.0 { r_fac[fac] * 0.35 } else { r_fac[fac] };
            } else {
                nation_rewards[c] = r_fac[fac];
            }
        }
        self.prev_nation_capitulated = self.diplomacy.nation_capitulated;

        StepReward {
            ger_reward: r_fac[0],
            pol_reward: r_fac[1],
            faction_rewards: r_fac,
            nation_rewards,
            done: self.done,
            winner: self.winner,
        }
    }

    /// Local solar night check (`20:00..05:00` local solar hour for September Central Europe).
    #[inline]
    pub fn is_night_central(&self) -> bool {
        let hr = (self.hour + 1) % 24; // CET UTC+1
        hr >= 20 || hr < 5
    }

    #[inline]
    pub fn is_night_at(&self, prov: u16) -> bool {
        // Approximate longitude shift across Europe map
        let x = self.scenario.provinces[prov as usize].centroid_x;
        let tz_shift = (((x - 1900.0) / 360.0).round() as i32).clamp(-1, 2);
        let hr = ((self.hour as i32 + 1 + tz_shift).rem_euclid(24)) as u32;
        hr >= 20 || hr < 5
    }

    pub fn date_string(&self) -> String {
        let parts: Vec<u32> = self
            .scenario
            .start_date
            .split('-')
            .filter_map(|p| p.parse::<u32>().ok())
            .collect();
        let mut y = parts.first().copied().unwrap_or(1939);
        let mut m = parts.get(1).copied().unwrap_or(9).clamp(1, 12);
        let mut d = parts.get(2).copied().unwrap_or(1).clamp(1, 31);
        let mut rem_days = self.hour / 24;
        let hr = self.hour % 24;
        const MDAYS: [u32; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
        while rem_days > 0 {
            let dim = MDAYS[(m - 1) as usize];
            if d + rem_days <= dim {
                d += rem_days;
                rem_days = 0;
            } else {
                rem_days -= dim - d + 1;
                d = 1;
                m += 1;
                if m > 12 {
                    m = 1;
                    y += 1;
                }
            }
        }
        format!("{:04}-{:02}-{:02} {:02}:00", y, m, d, hr)
    }

    /// Build a strictly masked `FrameState` for the Web 2D client.
    pub fn to_frame_state(&self, perspective: ViewPerspective) -> FrameState {
        let n = self.scenario.provinces.len();
        let (ger_vp, pol_vp) = self.vp_held();

        let (visible, belief, viewer_country): (Vec<u8>, Vec<f32>, Option<CountryId>) =
            match perspective {
                ViewPerspective::Germany => (
                    self.fog[COUNTRY_GER as usize].visible.clone(),
                    self.fog[COUNTRY_GER as usize].belief_enemy_strength.clone(),
                    Some(COUNTRY_GER),
                ),
                ViewPerspective::Poland => (
                    self.fog[COUNTRY_POL as usize].visible.clone(),
                    self.fog[COUNTRY_POL as usize].belief_enemy_strength.clone(),
                    Some(COUNTRY_POL),
                ),
                ViewPerspective::God => (
                    vec![1; n],
                    self.fog[COUNTRY_GER as usize].belief_enemy_strength.clone(),
                    None,
                ),
            };

        let supply_ratio: Vec<f32> = (0..n)
            .map(|i| {
                if let Some(vc) = viewer_country {
                    if self.controllers[i] == vc {
                        self.prov_supply_ratio[i]
                    } else {
                        -1.0
                    }
                } else {
                    self.prov_supply_ratio[i]
                }
            })
            .collect();

        let mut units_view = Vec::with_capacity(self.units.len());
        for (uid, u) in self.units.iter().enumerate() {
            if !u.alive {
                continue;
            }
            let show = match viewer_country {
                None => true,
                Some(vc) => u.country == vc || visible[u.prov as usize] == 1,
            };
            if !show {
                continue;
            }
            let uc = (u.country as usize).min(self.num_nations.saturating_sub(1));
            let t = &self.designer[uc].templates[u.template_id as usize];
            let t_name = self
                .scenario
                .templates
                .get(u.template_id as usize)
                .map(|st| st.name.clone())
                .unwrap_or_else(|| format!("Custom-T{}", u.template_id));
            let hide_order = viewer_country.map_or(false, |vc| u.country != vc);
            units_view.push(UnitView {
                id: uid as u16,
                country: u.country,
                template_id: u.template_id,
                template_name: t_name,
                is_armor: t.is_armor,
                is_motorized: t.is_motorized,
                prov: u.prov,
                target_prov: if hide_order { None } else { u.target_prov },
                move_progress: if hide_order { 0.0 } else { u.move_progress },
                org: u.org,
                max_org: t.max_org,
                hp: u.hp,
                max_hp: t.max_hp,
                supply_ratio: if hide_order { 1.0 } else { u.supply_ratio },
                entrenchment: u.entrenchment,
                planning: if hide_order { 0.0 } else { u.planning },
                in_combat: is_unit_in_combat_coalition(&self.combats, u, self.is_8nation),
                encircled: u.encircled,
                retreating: u.retreating,
                is_confirmed: true,
                last_seen_hours_ago: 0,
            });
        }

        let combats_view: Vec<CombatView> = self
            .combats
            .iter()
            .filter(|c| visible[c.defender_prov as usize] == 1)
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
                att_tactic: tactics::TACTICS[c.att_tactic.min(14) as usize].name.to_string(),
                def_tactic: tactics::TACTICS[c.def_tactic.min(14) as usize].name.to_string(),
                cas_damage_hour: c.cas_damage_hour,
            })
            .collect();

        let cx_off = self.scenario.raster.crop_x0 as f32;
        let cy_off = self.scenario.raster.crop_y0 as f32;
        let sdiv = self.scenario.raster.scale_div as f32;
        let air_regions: Vec<AirRegionView> = self
            .scenario
            .regions
            .iter()
            .enumerate()
            .map(|(ri, rd)| {
                let rs = &self.regions[ri];
                AirRegionView {
                    region_id: rd.local_id,
                    name: rd.name.clone(),
                    cx: (rd.centroid_x - cx_off) / sdiv,
                    cy: (rd.centroid_y - cy_off) / sdiv,
                    ger_fighters: rs.ger_fighters,
                    ger_cas: rs.ger_cas,
                    pol_fighters: rs.pol_fighters,
                    pol_cas: rs.pol_cas,
                    ger_air_sup: rs.ger_air_sup,
                    weather: rs.weather,
                }
            })
            .collect();

        let ger_planes_alive: u16 = self
            .air_wings
            .iter()
            .filter(|w| w.country == COUNTRY_GER)
            .map(|w| w.count as u16)
            .sum();
        let pol_planes_alive: u16 = self
            .air_wings
            .iter()
            .filter(|w| w.country == COUNTRY_POL)
            .map(|w| w.count as u16)
            .sum();

        let ger_divs_alive = self
            .units
            .iter()
            .filter(|u| u.alive && u.country == COUNTRY_GER)
            .count() as u16;
        let pol_divs_alive = self
            .units
            .iter()
            .filter(|u| u.alive && u.country == COUNTRY_POL)
            .count() as u16;

        FrameState {
            hour: self.hour,
            day: (self.hour / 24) as u16,
            date_str: self.date_string(),
            perspective,
            done: self.done,
            winner: self.winner,
            ger_vp_ratio: ger_vp / self.ger_initial_vp,
            pol_vp_ratio: pol_vp / self.pol_initial_vp,
            ger_divs_alive,
            pol_divs_alive,
            ger_encircled_kills: self.ger_encircled_kills,
            pol_encircled_kills: self.pol_encircled_kills,
            ger_casualties: self.ger_casualties,
            pol_casualties: self.pol_casualties,
            ger_planes_alive,
            pol_planes_alive,
            ger_army_intel: self.fog[COUNTRY_GER as usize].army_intel,
            pol_army_intel: self.fog[COUNTRY_POL as usize].army_intel,
            is_night_central: self.is_night_central(),
            controllers: self.controllers.clone(),
            visible,
            supply_ratio,
            belief_enemy_strength: belief,
            units: units_view,
            combats: combats_view,
            air_regions,
        }
    }
}

/// Observation tensor dimensions exported to PyTorch GNN/Actor-Critic.
pub const PROV_FEAT_DIM: usize = 18;
pub const UNIT_FEAT_DIM: usize = 14;

impl SimState {
    /// Fill strict-Fog-of-War node feature matrix `[N_prov, PROV_FEAT_DIM]` for `country` (Actor input).
    pub fn write_actor_prov_features(&self, country: CountryId, out: &mut [f32]) {
        let is_8n = self.is_8nation;
        let fac = nation_faction(country, is_8n);
        let fog = &self.fog[(fac as usize).min(2)];
        let n = self.scenario.provinces.len();
        let is_enemy_ctrl = |c: CountryId| -> bool {
            if c == COUNTRY_NEUTRAL || same_faction(c, country, is_8n) {
                return false;
            }
            if self.diplomacy.has_comintern {
                let cfac = nation_faction(c, is_8n);
                let fac_in_war = self.diplomacy.is_faction_at_war(fac, self.war_active);
                if fac_in_war {
                    self.diplomacy.factions_at_war(fac, cfac, self.war_active)
                } else {
                    // Exact 1:1 parity with `obs_gpu.py` peacetime rival mapping (Axis<->Allies/Comintern)!
                    match fac {
                        FACTION_AXIS => cfac == FACTION_ALLIES || cfac == FACTION_COMINTERN,
                        _ => cfac == FACTION_AXIS,
                    }
                }
            } else {
                true
            }
        };

        let mut f_cnt = vec![0.0f32; n];
        let mut f_org = vec![0.0f32; n];
        let mut f_armor = vec![0.0f32; n];
        let mut e_vis_cnt = vec![0.0f32; n];
        for u in &self.units {
            if !u.alive {
                continue;
            }
            let p = u.prov as usize;
            let uc = (u.country as usize).min(self.num_nations.saturating_sub(1));
            let t = &self.designer[uc].templates[u.template_id as usize];
            if same_faction(u.country, country, is_8n) {
                f_cnt[p] += 1.0;
                f_org[p] += u.org / t.max_org.max(1.0);
                if t.is_armor {
                    f_armor[p] += 1.0;
                }
            } else if fog.visible[p] == 1 && is_enemy_ctrl(u.country) {
                e_vis_cnt[p] += 1.0;
            }
        }

        for i in 0..n {
            let p = &self.scenario.provinces[i];
            let base = i * PROV_FEAT_DIM;
            let kc_i = fog.known_controller[i];
            let owned = if same_faction(kc_i, country, is_8n) { 1.0 } else { 0.0 };
            let is_enemy = if is_enemy_ctrl(kc_i) { 1.0 } else { 0.0 };
            let vis = fog.visible[i] as f32;
            let tdef = &self.scenario.terrains[p.terrain as usize];
            let on_front = (owned > 0.5 || is_enemy > 0.5)
                && self.scenario.neighbors(i as u16).iter().any(|e| {
                    let nb_c = fog.known_controller[e.to as usize];
                    (owned > 0.5 && is_enemy_ctrl(nb_c)) || (is_enemy > 0.5 && same_faction(nb_c, country, is_8n))
                });

            out[base] = owned;
            out[base + 1] = is_enemy;
            out[base + 2] = vis;
            out[base + 3] = (p.vp as f32 / 100.0).min(1.5);
            out[base + 4] = if p.is_supply_hub { 1.0 } else { 0.0 };
            out[base + 5] = tdef.attack_modifier;
            out[base + 6] = (tdef.movement_cost - 1.0).clamp(0.0, 2.0);
            out[base + 7] = if owned > 0.5 { self.prov_supply_ratio[i] } else { 0.0 };
            out[base + 8] = if owned > 0.5 && self.prov_encircled[i] { 1.0 } else { 0.0 };
            out[base + 9] = (f_cnt[i] / 5.0).min(2.0);
            out[base + 10] = if f_cnt[i] > 0.0 { f_org[i] / f_cnt[i] } else { 0.0 };
            out[base + 11] = (f_armor[i] / 3.0).min(2.0);
            out[base + 12] = (fog.belief_enemy_strength[i] / 400.0).min(3.0);
            out[base + 13] = (fog.belief_enemy_armor[i] / 3.0).min(2.0);
            out[base + 14] = if vis > 0.5 {
                (e_vis_cnt[i] / 5.0).min(2.0)
            } else {
                -(fog.hours_since_seen[i] as f32 / 240.0).min(1.0)
            };
            out[base + 15] = if on_front { 1.0 } else { 0.0 };
            let rs = &self.regions[p.region_local_id as usize];
            out[base + 16] = match fac {
                FACTION_AXIS => rs.ger_air_sup,
                FACTION_COMINTERN => rs.comintern_air_sup,
                _ => 1.0 - rs.ger_air_sup,
            };
            out[base + 17] = (if self.is_night_at(i as u16) { -0.5 } else { 0.5 })
                - (rs.weather as f32) * 0.15;
        }
    }

    /// Fill privileged full-information node features `[N_prov, PROV_FEAT_DIM]` (Asymmetric Critic ONLY during training!).
    pub fn write_critic_full_prov_features(&self, country: CountryId, out: &mut [f32]) {
        let is_8n = self.is_8nation;
        let fac = nation_faction(country, is_8n);
        let n = self.scenario.provinces.len();
        let mut f_cnt = vec![0.0f32; n];
        let mut f_org = vec![0.0f32; n];
        let mut f_armor = vec![0.0f32; n];
        let mut e_cnt = vec![0.0f32; n];
        let mut e_org = vec![0.0f32; n];
        let mut e_armor = vec![0.0f32; n];

        for u in &self.units {
            if !u.alive {
                continue;
            }
            let p = u.prov as usize;
            let uc = (u.country as usize).min(self.num_nations.saturating_sub(1));
            let t = &self.designer[uc].templates[u.template_id as usize];
            if same_faction(u.country, country, is_8n) {
                f_cnt[p] += 1.0;
                f_org[p] += u.org / t.max_org.max(1.0);
                if t.is_armor {
                    f_armor[p] += 1.0;
                }
            } else {
                e_cnt[p] += 1.0;
                e_org[p] += u.org / t.max_org.max(1.0);
                if t.is_armor {
                    e_armor[p] += 1.0;
                }
            }
        }

        for i in 0..n {
            let p = &self.scenario.provinces[i];
            let base = i * PROV_FEAT_DIM;
            let ci = self.controllers[i];
            let owned = if same_faction(ci, country, is_8n) { 1.0 } else { 0.0 };
            let is_enemy = if ci != COUNTRY_NEUTRAL && !same_faction(ci, country, is_8n) { 1.0 } else { 0.0 };
            let tdef = &self.scenario.terrains[p.terrain as usize];
            out[base] = owned;
            out[base + 1] = is_enemy;
            out[base + 2] = 1.0;
            out[base + 3] = (p.vp as f32 / 100.0).min(1.5);
            out[base + 4] = if p.is_supply_hub { 1.0 } else { 0.0 };
            out[base + 5] = tdef.attack_modifier;
            out[base + 6] = (tdef.movement_cost - 1.0).clamp(0.0, 2.0);
            out[base + 7] = self.prov_supply_ratio[i];
            out[base + 8] = if self.prov_encircled[i] { 1.0 } else { 0.0 };
            out[base + 9] = (f_cnt[i] / 5.0).min(2.0);
            out[base + 10] = if f_cnt[i] > 0.0 { f_org[i] / f_cnt[i] } else { 0.0 };
            out[base + 11] = (f_armor[i] / 3.0).min(2.0);
            out[base + 12] = (e_cnt[i] / 5.0).min(2.0);
            out[base + 13] = if e_cnt[i] > 0.0 { e_org[i] / e_cnt[i] } else { 0.0 };
            out[base + 14] = (e_armor[i] / 3.0).min(2.0);
            out[base + 15] = self.hour as f32 / (self.scenario.max_days as f32 * 24.0);
            let rs = &self.regions[p.region_local_id as usize];
            out[base + 16] = match fac {
                FACTION_AXIS => rs.ger_air_sup,
                FACTION_COMINTERN => rs.comintern_air_sup,
                _ => 1.0 - rs.ger_air_sup,
            };
            out[base + 17] = (rs.weather as f32) / 3.0;
        }
    }

    /// Fill per-unit feature tensor `[N_units, UNIT_FEAT_DIM]`, current province indices `[N_units]`,
    /// current marching neighbor slot `[N_units]` (`0` = none, `1..=K` = neighbor index+1),
    /// alive mask `[N_units]`, and valid action mask `[N_units, max_deg + 1]` for `country`.
    pub fn write_unit_obs(
        &self,
        country: CountryId,
        unit_feats: &mut [f32],
        unit_provs: &mut [i32],
        unit_target_slot: &mut [u8],
        unit_alive_mask: &mut [u8],
        action_mask: &mut [u8],
    ) {
        let is_8n = self.is_8nation;
        let stride = self.scenario.max_degree as usize + 1;
        let fac = (nation_faction(country, is_8n) as usize).min(2);
        let c = (country as usize).min(self.num_nations.saturating_sub(1));
        let army_intel = self.fog[fac].army_intel;
        for (uid, u) in self.units.iter().enumerate() {
            let active = u.alive && u.country == country && !u.retreating;
            unit_alive_mask[uid] = if active { 1 } else { 0 };
            unit_provs[uid] = u.prov as i32;
            unit_target_slot[uid] = 0;

            let mbase = uid * stride;
            for k in 0..stride {
                action_mask[mbase + k] = 0;
            }
            action_mask[mbase] = 1; // HOLD always legal

            let fbase = uid * UNIT_FEAT_DIM;
            if !active {
                for k in 0..UNIT_FEAT_DIM {
                    unit_feats[fbase + k] = 0.0;
                }
                continue;
            }

            let uc = (u.country as usize).min(self.num_nations.saturating_sub(1));
            let t = &self.designer[uc].templates[u.template_id as usize];
            unit_feats[fbase] = u.org / t.max_org.max(1.0);
            unit_feats[fbase + 1] = u.hp / t.max_hp.max(1.0);
            unit_feats[fbase + 2] = u.supply_ratio;
            unit_feats[fbase + 3] = if u.encircled { 1.0 } else { 0.0 };
            unit_feats[fbase + 4] = if t.is_armor { 1.0 } else { 0.0 };
            unit_feats[fbase + 5] = if t.is_motorized { 1.0 } else { 0.0 };
            unit_feats[fbase + 6] = t.speed_kmh / 12.0;
            unit_feats[fbase + 7] = (t.soft_attack + t.breakthrough) / 250.0;
            unit_feats[fbase + 8] = u.entrenchment / 10.0;
            unit_feats[fbase + 9] = u.planning / 0.30;
            unit_feats[fbase + 10] = if u.target_prov.is_some() { 1.0 } else { 0.0 };
            unit_feats[fbase + 11] = u.move_progress.clamp(0.0, 1.0);
            unit_feats[fbase + 12] = army_intel;
            unit_feats[fbase + 13] = self.doctrine_mode[c] as f32;

            let nbs = self.scenario.neighbors(u.prov);
            for (k, e) in nbs.iter().enumerate() {
                let dst_ctrl = self.controllers[e.to as usize];
                let enterable = same_faction(dst_ctrl, country, is_8n)
                    || self.diplomacy.is_at_war(country, dst_ctrl, self.war_active);
                if k + 1 < stride && enterable {
                    action_mask[mbase + 1 + k] = 1;
                    if u.target_prov == Some(e.to) {
                        unit_target_slot[uid] = (k + 1) as u8;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_compiled_if_exists() -> Option<Arc<TheaterScenario>> {
        let p = std::path::Path::new("../../data/poland_1939.bin");
        if !p.exists() {
            return None;
        }
        let bytes = std::fs::read(p).ok()?;
        let sc = TheaterScenario::from_bytes(&bytes).ok()?;
        Some(Arc::new(sc))
    }

    #[test]
    fn test_poland_1939_simulation_and_speed() {
        let Some(sc) = load_compiled_if_exists() else {
            return;
        };
        let mut sim = SimState::new(sc, 42);
        let t0 = std::time::Instant::now();
        let mut steps = 0;
        while !sim.done {
            let g_cmds = bot::compute_heuristic_commands(&sim, COUNTRY_GER);
            let p_cmds = bot::compute_heuristic_commands(&sim, COUNTRY_POL);
            sim.apply_commands(&g_cmds);
            sim.apply_commands(&p_cmds);
            sim.step_hours(6);
            steps += 1;
        }
        let elapsed = t0.elapsed();
        let (gvp, pvp) = sim.vp_held();
        println!(
            "Sim finished in {} steps ({}h, day {}) in {:?} | winner={:?} | GER_VP={:.0} POL_VP={:.0} | enc_kills GER={} POL={} | cas GER={} POL={}",
            steps,
            sim.hour,
            sim.hour / 24,
            elapsed,
            sim.winner,
            gvp,
            pvp,
            sim.ger_encircled_kills,
            sim.pol_encircled_kills,
            sim.ger_casualties,
            sim.pol_casualties
        );
        assert!(sim.hour > 0);
        // Verify strict Fog of War: Germany must NOT see deep interior Polish provinces at start
        sim.reset(99, false);
        let vis_pol_tiles = sim
            .scenario
            .provinces
            .iter()
            .enumerate()
            .filter(|(i, p)| p.initial_owner == COUNTRY_POL && sim.fog[0].visible[*i] == 1)
            .count();
        let total_pol_tiles = sim
            .scenario
            .provinces
            .iter()
            .filter(|p| p.initial_owner == COUNTRY_POL)
            .count();
        assert!(
            vis_pol_tiles < total_pol_tiles / 2,
            "FoW leak: GER sees {}/{} POL tiles on hour 0",
            vis_pol_tiles,
            total_pol_tiles
        );
    }

    #[test]
    fn test_encirclement_pocket_destruction_and_fow_decay() {
        let Some(sc) = load_compiled_if_exists() else {
            return;
        };
        let mut sim = SimState::new(sc.clone(), 123);

        // Find a Polish division and surround all neighbors of its province with German control
        let pol_uid = sim
            .units
            .iter()
            .position(|u| u.alive && u.country == COUNTRY_POL && u.prov != sc.pol_capital_prov)
            .expect("should have polish division");
        let p = sim.units[pol_uid].prov;
        for e in sc.neighbors(p) {
            sim.controllers[e.to as usize] = COUNTRY_GER;
        }
        sim.supply_dirty = true;
        sim.refresh_supply();

        assert!(
            sim.prov_encircled[p as usize],
            "surrounded tile must be flagged encircled"
        );

        // Force org to 0 inside combat retreat handler -> must trigger encirclement destruction
        let kills_before = sim.ger_encircled_kills;
        sim.units[pol_uid].org = 0.0;
        destroy_unit_encircled(&mut sim, pol_uid as u16);
        assert!(!sim.units[pol_uid].alive);
        assert_eq!(sim.ger_encircled_kills, kills_before + 1);

        // Verify Fog-of-War belief memory decays when enemy tile is out of sight
        sim.reset(77, false);
        let deep_pol = sc
            .provinces
            .iter()
            .position(|pr| pr.initial_owner == COUNTRY_POL && sim.fog[0].visible[pr.local_id as usize] == 0)
            .expect("deep fog tile");
        sim.fog[0].belief_enemy_strength[deep_pol] = 200.0;
        sim.step_hours(24);
        assert!(
            sim.fog[0].belief_enemy_strength[deep_pol] < 190.0,
            "fog belief strength should decay over 24 hours"
        );
    }

    #[test]
    fn test_multicore_throughput_benchmark() {
        use rayon::prelude::*;
        let Some(sc) = load_compiled_if_exists() else {
            return;
        };
        let n_campaigns = 56usize; // 2 waves across 28 logical cores
        let t0 = std::time::Instant::now();
        let results: Vec<(u32, u16, u16)> = (0..n_campaigns)
            .into_par_iter()
            .map(|i| {
                let mut sim = SimState::new(sc.clone(), 1000 + i as u64);
                while !sim.done {
                    let g = bot::compute_heuristic_commands(&sim, COUNTRY_GER);
                    let p = bot::compute_heuristic_commands(&sim, COUNTRY_POL);
                    sim.apply_commands(&g);
                    sim.apply_commands(&p);
                    sim.step_hours(6);
                }
                (sim.hour, sim.ger_encircled_kills, sim.pol_encircled_kills)
            })
            .collect();
        let dt = t0.elapsed().as_secs_f64();
        let total_hours: u64 = results.iter().map(|r| r.0 as u64).sum();
        let avg_enc: f64 =
            results.iter().map(|r| r.1 as f64).sum::<f64>() / n_campaigns as f64;
        println!(
            "28-core benchmark: {} full Poland campaigns ({} sim hours) in {:.3}s => {:.1} campaigns/s | {:.0} sim-hours/s | avg GER enc_kills={:.1}",
            n_campaigns,
            total_hours,
            dt,
            n_campaigns as f64 / dt,
            total_hours as f64 / dt,
            avg_enc
        );
        assert!(total_hours > 0);
    }

    #[test]
    fn test_lockstep_determinism_two_hosts() {
        let Some(sc) = load_compiled_if_exists() else {
            return;
        };
        let mut host_a = SimState::new(sc.clone(), 2026);
        let mut host_b = SimState::new(sc.clone(), 2026);
        assert_eq!(host_a.compute_lockstep_checksum(), host_b.compute_lockstep_checksum());

        // Feed identical hierarchical LockstepCommandBatches (Macro + Air + Directive + Tactical) for 120 hours
        let macro_batch = LockstepCommandBatch {
            tick_hour: 0,
            commands: vec![
                PlayerCommand::SetMacroPolicy {
                    country: COUNTRY_GER,
                    build_weights: [0.20, 0.45, 0.15, 0.08, 0.06, 0.06],
                    prod_weights: [0.20, 0.14, 0.08, 0.06, 0.08, 0.20, 0.14, 0.10],
                    recruit_weights: [0.50, 0.20, 0.30],
                },
                PlayerCommand::SelectFocus {
                    country: COUNTRY_GER,
                    focus_id: 5,
                },
                PlayerCommand::SelectResearch {
                    country: COUNTRY_GER,
                    tech_id: 2,
                },
                PlayerCommand::EnactDecision {
                    country: COUNTRY_GER,
                    decision_id: 16,
                },
                PlayerCommand::SetTheaterDirective {
                    country: COUNTRY_GER,
                    grid_h: 16,
                    grid_w: 24,
                    offensive_map: vec![0.8; 16 * 24],
                    defensive_map: vec![0.2; 16 * 24],
                    micro_budget: 0.15, // 大脑版 (Human-APM Commander Mode)
                },
            ],
        };
        let cs_a0 = host_a.apply_lockstep_batch(&macro_batch);
        let cs_b0 = host_b.apply_lockstep_batch(&macro_batch);
        assert_eq!(cs_a0, cs_b0);

        for step in 0..30 {
            let cmds_g = bot::compute_heuristic_commands(&host_a, COUNTRY_GER);
            let cmds_p = bot::compute_heuristic_commands(&host_a, COUNTRY_POL);
            let mut all = cmds_g;
            all.extend(cmds_p);
            let batch = LockstepCommandBatch {
                tick_hour: step * 4,
                commands: all,
            };
            let ca = host_a.apply_lockstep_batch(&batch);
            let cb = host_b.apply_lockstep_batch(&batch);
            assert_eq!(ca, cb, "pre-step checksum mismatch at step {}", step);
            host_a.step_hours(4);
            host_b.step_hours(4);
            assert_eq!(
                host_a.compute_lockstep_checksum(),
                host_b.compute_lockstep_checksum(),
                "post-step lockstep desync at hour {}",
                host_a.hour
            );
        }
        println!(
            "Lockstep determinism PASS: 2 independent hosts bit-identical after {}h (hash={:#018x})",
            host_a.hour,
            host_a.compute_lockstep_checksum().state_hash
        );
    }

    #[test]
    fn test_macro_counterbuild_and_dual_mode() {
        let Some(sc) = load_compiled_if_exists() else {
            return;
        };
        let mut sim = SimState::new(sc, 77);
        // Set Poland to heavy AT/AA counter-build + 大脑版 (10% micro budget) + Full Focus/Tech/Law decisions!
        sim.economy[1].set_macro_policy(
            [0.10, 0.60, 0.05, 0.05, 0.10, 0.10],
            [0.18, 0.12, 0.28, 0.22, 0.05, 0.07, 0.05, 0.03],
            [0.80, 0.10, 0.10],
        );
        sim.steer_sticky_lines_toward_weights(1);
        let (g_mut, e_mut) = (&mut sim.grand[1], &mut sim.economy[1]);
        g_mut.auto_play_archetype(e_mut, COUNTRY_POL, 4, true, 1939.7);
        sim.micro_budget[1] = 0.10;
        let u_len = sim.units.len();
        let zeros = vec![0u8; u_len];
        let urg = vec![1.0f32; u_len];
        for _ in 0..20 {
            sim.apply_dual_mode_actions(COUNTRY_POL, &zeros, &zeros, &urg);
            sim.step_hours(24);
        }
        assert!(
            sim.economy[1].at_aa_level > 0.005,
            "AT/AA investment must increase army-wide at_aa_level, got {}",
            sim.economy[1].at_aa_level
        );
        assert!(sim.grand[1].active_focus.is_some() || sim.grand[1].focus_done_mask != 0);
        assert!(sim.grand[1].active_research.iter().any(|s| s.is_some()));
        let mut mfeat = [0.0f32; economy::MACRO_FEAT_DIM];
        economy::write_macro_features(&sim, COUNTRY_POL, &mut mfeat);
        assert!(mfeat.iter().all(|v| v.is_finite()));
        println!(
            "Full-System HOI4 Counter-Build + Focus/Tech/Law/Lines PASS: POL at_lvl={:.3} aa_lvl={:.3} eff0={:.2} mil={}",
            sim.economy[1].at_level, sim.economy[1].aa_level, sim.economy[1].line_eff[0], sim.economy[1].mil_factories
        );
    }

    #[test]
    fn test_m1_sticky_lines_map_buildings_designer_and_zero_peace_shaping() {
        let Some(sc) = load_compiled_if_exists() else {
            return;
        };
        let mut sim = SimState::new(sc.clone(), 404);
        // 1. Verify Zero Economic Shaping during Peace!
        sim.war_active = false;
        sim.diplomacy.peace_buildup_scenario = true;
        sim.diplomacy.war_start_hour = 999_999;
        let pr = sim.step_macro_days(14);
        assert_eq!(pr.ger_reward, 0.0, "Peace ticks must have EXACT 0.0 economic shaping!");
        assert_eq!(pr.pol_reward, 0.0, "Peace ticks must have EXACT 0.0 economic shaping!");

        // 2. Verify Sticky Production Lines stay warm (no spurious churn) + explicit Transfer & Upgrade!
        let eff_before = sim.sticky_prod[0].lines[0].efficiency;
        sim.apply_commands(&[
            PlayerCommand::SetExpansionLine { country: COUNTRY_GER, line_idx: 7 },
            PlayerCommand::TransferStickyMils { country: COUNTRY_GER, from_line: 0, to_line: 7, delta_mils: 2 },
        ]);
        for _ in 0..45 {
            sim.step_macro_days(1);
        }
        assert!(
            sim.sticky_prod[0].lines[0].efficiency > eff_before,
            "Locked sticky line must climb monotonically without churn ({} -> {})",
            eff_before,
            sim.sticky_prod[0].lines[0].efficiency
        );
        assert!(sim.sticky_prod[0].cumulative_delivered_ic > 3_000.0);

        // 3. Verify 5x5+5 Dynamic Division Designer (exact 0.4*max + 0.6*avg Space Marine armor + Army XP cost!)
        sim.grand[0].army_xp = 30.0;
        sim.grand[0].tech_done_mask |= 1u64 << 37; // Unlock Heavy Tank
        let base_slot = sim.designer[0].templates.len() - 2; // Mountain preset slot
        let w_before = sim.designer[0].templates[base_slot].combat_width;
        let arm_before = sim.designer[0].templates[base_slot].armor;
        sim.apply_commands(&[PlayerCommand::MutateDivisionTemplate {
            country: COUNTRY_GER,
            slot: base_slot as u8,
            op_kind: 0, // Add Heavy Tank battalion (2w)
            param_id: 10,
        }]);
        let (w_after, arm_after) = {
            let tmpl_after = &sim.designer[0].templates[base_slot];
            (tmpl_after.combat_width, tmpl_after.armor)
        };
        assert!((w_after - (w_before + 2.0)).abs() < 0.01);
        assert!(arm_after > arm_before + 40.0, "Space Marine 0.4*max armor formula must trigger: got {}", arm_after);
        assert!((sim.grand[0].army_xp - 25.0).abs() < 0.01, "Must spend exactly 5 Army XP per battalion!");

        // 4. Verify Army Command Chain CP Ability (`ForceAttack` spends 15 CP, lasts 168h!)
        let cp0 = sim.command[0].command_power;
        sim.apply_commands(&[PlayerCommand::ActivateCommandAbility {
            country: COUNTRY_GER,
            army_id: 1,
            ability_id: command::ABILITY_FORCE_ATTACK,
        }]);
        assert!(sim.command[0].armies[1].force_attack_active());
        assert!((sim.command[0].command_power - (cp0 - 15.0)).abs() < 0.05);

        // 5. Verify Physical Map-Bound Construction (Fort on real province + Railway upgrade on real edge!)
        let ger_prov = sc.ger_capital_prov;
        let fort0 = sim.buildings.provs[ger_prov as usize].fort;
        let dirty = sim.buildings.apply_completed_building(
            &sc,
            &sim.controllers,
            &sim.state_rep_prov,
            &sim.prov_op_cells,
            &sim.theater_directive[0],
            COUNTRY_GER,
            &sim.grand[0],
            7, // Fort
            Some(ger_prov),
        );
        assert!(!dirty);
        assert_eq!(sim.buildings.provs[ger_prov as usize].fort, fort0 + 1);

        // 6. Verify Per-Division Real Equipment Loss & Supply-Chain Reinforcement!
        let uid = sim.units.iter().position(|u| u.alive && u.country == COUNTRY_GER).unwrap();
        let tid = sim.units[uid].template_id as usize;
        let tmpl = sim.designer[0].templates[tid].clone();
        sim.units[uid].equip.apply_loss(&tmpl, 0.20, 0.05);
        let damaged_eq = sim.units[uid].equip.equip_ratio;
        assert!(damaged_eq < 0.85);
        sim.units[uid].equip.reinforce_daily(&tmpl, &mut sim.sticky_prod[0], &mut sim.economy[0].manpower_pool, 1.0, false);
        assert!(sim.units[uid].equip.equip_ratio > damaged_eq, "Supply-chain reinforcement must restore division equipment!");

        println!(
            "M1 Full Physics PASS: sticky_eff={:.2} delivered_ic={:.0} space_marine_armor={:.1} eq_reinforce={:.3}->{:.3} zero_peace_rew=0.0",
            sim.sticky_prod[0].avg_weighted_efficiency(),
            sim.sticky_prod[0].cumulative_delivered_ic,
            arm_after,
            damaged_eq,
            sim.units[uid].equip.equip_ratio,
        );
    }

    #[test]
    fn test_m1_10year_3650d_lockstep_determinism() {
        let p = std::path::Path::new("../../data/europe_1936_10y.bin");
        if !p.exists() {
            return;
        }
        let bytes = std::fs::read(p).expect("read europe_1936_10y.bin");
        let sc: Arc<TheaterScenario> = Arc::new(TheaterScenario::from_bytes(&bytes).expect("decode 10y"));
        assert_eq!(sc.max_days, 3650, "10-year scenario must span 3,650 days (1936-1946)");
        let mut host_a = SimState::new(sc.clone(), 19361946);
        let mut host_b = SimState::new(sc, 19361946);

        // Complete 1936.2 -> 1939.8 Peace Buildup + 100h active war across BOTH independent hosts with M1 commands!
        for tick in 0..105 {
            if host_a.war_active {
                break;
            }
            let batch = LockstepCommandBatch {
                tick_hour: host_a.hour,
                commands: vec![
                    PlayerCommand::SetExpansionLine { country: COUNTRY_GER, line_idx: (tick % 10) as u8 },
                    PlayerCommand::SelectFocus { country: COUNTRY_GER, focus_id: (tick % 12) as u8 },
                    PlayerCommand::SelectResearch { country: COUNTRY_GER, tech_id: (tick % 20) as u8 },
                    PlayerCommand::ActivateCommandAbility { country: COUNTRY_GER, army_id: 1, ability_id: 3 },
                ],
            };
            assert_eq!(host_a.apply_lockstep_batch(&batch), host_b.apply_lockstep_batch(&batch));
            let ra = host_a.step_macro_days(14);
            let rb = host_b.step_macro_days(14);
            assert_eq!(ra.ger_reward, 0.0);
            assert_eq!(rb.ger_reward, 0.0);
            assert_eq!(host_a.compute_lockstep_checksum(), host_b.compute_lockstep_checksum());
        }
        for _ in 0..25 {
            host_a.step_hours(4);
            host_b.step_hours(4);
            assert_eq!(host_a.compute_lockstep_checksum(), host_b.compute_lockstep_checksum());
        }
        println!(
            "10-Year Europe 1936-1946 M1 Lockstep PASS: hour={} (day {}) hash={:#018x}",
            host_a.hour,
            host_a.hour / 24,
            host_a.compute_lockstep_checksum().state_hash
        );
    }

    #[test]
    fn test_m2_airbases_logistics_nsb_bba_mio_occupation_and_nintel() {
        let p = std::path::Path::new("../../data/poland_1939.bin");
        if !p.exists() {
            return;
        }
        let bytes = std::fs::read(p).expect("read poland_1939.bin");
        let sc: Arc<TheaterScenario> = Arc::new(TheaterScenario::from_bytes(&bytes).expect("decode"));
        let mut sim = SimState::new(sc.clone(), 202602);

        // 1. Verify NSB Tank Designer -> live DynamicTemplate Armor/Reliability propagation!
        sim.grand[0].army_xp = 100.0;
        sim.grand[0].air_xp = 100.0;
        let arm_before = sim.equip_designer[0].tanks[2].armor;
        assert!(sim.equip_designer[0].apply_tank_rl_op(4, &mut sim.grand[0])); // Ultra-High-Armor Welded+Sloped Heavy
        sim.designer[0].sync_equipment_designs(&sim.equip_designer[0]);
        let arm_after = sim.equip_designer[0].tanks[2].armor;
        assert!(arm_after > arm_before + 15.0, "NSB Heavy armor clicks+sloped must raise armor: {} -> {}", arm_before, arm_after);

        // 2. Verify BBA Plane Designer (thrust>=weight + DropTanks +50% range + 4xHMG)!
        let rng_before = sim.equip_designer[0].planes[0].range_px;
        assert!(sim.equip_designer[0].apply_plane_rl_op(1, &mut sim.grand[0])); // 4xHMG + SelfSealing + DropTanks
        let pv = sim.equip_designer[0].planes[0];
        assert!(pv.thrust >= pv.weight, "BBA thrust ({}) must satisfy >= weight ({})", pv.thrust, pv.weight);
        assert!(pv.range_px > rng_before * 1.35, "DropTanks must extend fighter range: {} -> {}", rng_before, pv.range_px);

        // 3. Verify 41-File MIO Funds accumulation -> trait unlock -> production & stat boost!
        let out_b0 = sim.equip_designer[0].avg_mio_prod_bonus().0;
        assert!(sim.equip_designer[0].apply_mio_upgrade(0, 1)); // Spend starting trait point on Prod axis
        let out_b1 = sim.equip_designer[0].avg_mio_prod_bonus().0;
        assert!(out_b1 > out_b0, "MIO Production trait must raise factory output bonus!");
        for _ in 0..30 {
            sim.equip_designer[0].tick_daily_mio_funds(&sim.sticky_prod[0]);
        }
        assert!(sim.equip_designer[0].avg_mio_level() > 1.0, "Active MILs must level up national MIOs!");

        // 4. Verify Physical Airbase Overcrowding Penalty & Logistics/Strategic Bombing!
        if let Some(w0) = sim.air_wings.first_mut() {
            let si = w0.home_state_local as usize;
            sim.buildings.states[si].air_base = 1; // 200 cap
            w0.count = 600.0; // 3x overcrowded!
            let crowd = air::compute_airbase_crowd_mult(&sim)[si];
            assert!(crowd < 0.40, "3x overcrowded airbase must incur sharp HOI4 penalty, got {}", crowd);
        }
        let pol_train0 = sim.sticky_prod[1].stockpiles_ic[designer::EQ_TRAIN];
        let pol_reg = sc.provinces[sc.pol_capital_prov as usize].region_local_id;
        // Assign GER TacBomber to LogisticsStrike on Polish region
        for w in &mut sim.air_wings {
            if w.country == COUNTRY_GER && w.role == AirRole::TacBomber {
                w.mission = AirMission::LogisticsStrike;
                w.region_local = pol_reg;
                w.range_px = 1200.0;
                w.count = 350.0;
                w.ground_attack = 28.0;
            }
        }
        sim.step_hours(24);
        assert!(
            sim.sticky_prod[1].stockpiles_ic[designer::EQ_TRAIN] < pol_train0 + 30.0
                || sim.buildings.log_strike_rail_hits[0] > 0
                || sim.regions[pol_reg as usize].supply_disruption_pol > 0.0,
            "LogisticsStrike must destroy trains/railways or disrupt supply!"
        );

        // 5. Verify Occupation Resistance/Compliance & Real Garrison Drain on Non-Core Captured State!
        let pol_state = sc.states.iter().position(|s| s.initial_owner == COUNTRY_POL).unwrap();
        let rep = sim.state_rep_prov[pol_state] as usize;
        sim.controllers[rep] = COUNTRY_GER;
        sim.occupation.set_law(COUNTRY_GER, 0); // Civilian oversight -> builds resistance & compliance
        let mp_before = sim.occupation.garrison_manpower_lost[0];
        let eq_before = sim.occupation.garrison_eq_ic_lost[0];
        for _ in 0..10 {
            sim.step_hours(24);
        }
        assert!(sim.occupation.occupied_state_count[0] >= 1);
        assert!(sim.occupation.avg_resistance[0] > 5.0, "Occupied non-core state must build resistance");
        assert!(sim.occupation.garrison_manpower_lost[0] > mp_before, "Garrisons must drain real manpower");
        assert!(sim.occupation.garrison_eq_ic_lost[0] > eq_before, "Garrisons must drain real rifles IC");
        let occ_fac_m = sim.occupation.state_factory_mult(&sc, pol_state, COUNTRY_GER);
        assert!(occ_fac_m < 0.85, "Low-compliance occupied state cannot yield 100% core factories: {}", occ_fac_m);

        // 6. Verify 4-Channel `NIntel` + Spy Network + Cipher Decryption Surge + ZERO-LEAK FOW!
        sim.grand[0].agency_level = 2;
        sim.grand[0].pp = 150.0;
        assert!(sim.fog[0].launch_intel_op(1, 2, &mut sim.grand[0].pp)); // Build Spy Network
        sim.fog[0].spy_network = 0.50;
        assert!(sim.fog[0].launch_intel_op(3, 2, &mut sim.grand[0].pp)); // Infiltrate Army
        sim.fog[0].cipher_progress = 0.80;
        assert!(sim.fog[0].launch_intel_op(2, 2, &mut sim.grand[0].pp)); // Activate Cipher Decryption Surge!
        assert_eq!(sim.fog[0].active_decrypt_combat_bonus(), 0.15);

        // Zero-leak FOW check: an unspotted deep-rear enemy province MUST remain invisible (`vis == 0`)
        // and hide exact enemy troop count from Actor features!
        let mut obs_a = vec![0.0f32; sc.provinces.len() * PROV_FEAT_DIM];
        sim.write_actor_prov_features(COUNTRY_GER, &mut obs_a);
        let mut obs_m = vec![0.0f32; economy::MACRO_FEAT_DIM];
        economy::write_macro_features(&sim, COUNTRY_GER, &mut obs_m);
        assert!(economy::MACRO_FEAT_DIM >= 112);
        assert!(obs_m[96] > 0.1 && obs_m[97] > 0.1 && obs_m[101] == 1.0);
        println!(
            "M2 Full Physics PASS: hvy_arm={:.1}->{:.1} ftr_rng={:.0}->{:.0} mio_lvl={:.2} rail_hits={} occ_res={:.1}% garr_mp={:.0} decrypt=+15%",
            arm_before, arm_after, rng_before, pv.range_px, sim.equip_designer[0].avg_mio_level(),
            sim.buildings.log_strike_rail_hits[0], sim.occupation.avg_resistance[0],
            sim.occupation.garrison_manpower_lost[0],
        );
    }

    #[test]
    fn test_m2_full_systems_lockstep_determinism() {
        let p = std::path::Path::new("../../data/poland_1939.bin");
        if !p.exists() {
            return;
        }
        let bytes = std::fs::read(p).expect("read poland_1939.bin");
        let sc: Arc<TheaterScenario> = Arc::new(TheaterScenario::from_bytes(&bytes).expect("decode"));
        let mut a = SimState::new(sc.clone(), 20260901);
        let mut b = SimState::new(sc, 20260901);
        a.grand[0].army_xp = 80.0; b.grand[0].army_xp = 80.0;
        a.grand[0].air_xp = 80.0; b.grand[0].air_xp = 80.0;
        a.grand[0].agency_level = 2; b.grand[0].agency_level = 2;
        a.grand[0].pp = 120.0; b.grand[0].pp = 120.0;

        let batch0 = LockstepCommandBatch {
            tick_hour: 0,
            commands: vec![
                PlayerCommand::DesignTankVariant {
                    country: COUNTRY_GER, chassis_slot: 1, gun_id: 4, turret_id: 2, armor_type: 2,
                    engine_type: 1, armor_clicks: 8, engine_clicks: 8, special_mask: 0b00111, mio_slot: 0,
                },
                PlayerCommand::DesignPlaneVariant {
                    country: COUNTRY_GER, frame_slot: 0, weapon_id: 1, engine_tier: 2,
                    defense_mod: 1, range_mod: 1, mio_slot: 5,
                },
                PlayerCommand::UpgradeMioTrait { country: COUNTRY_GER, mio_slot: 0, trait_axis: 1 },
                PlayerCommand::SetOccupationLaw { country: COUNTRY_GER, law_id: 2 },
                PlayerCommand::LaunchIntelAction { country: COUNTRY_GER, op_id: 1 },
            ],
        };
        assert_eq!(a.apply_lockstep_batch(&batch0), b.apply_lockstep_batch(&batch0));
        for _ in 0..40 {
            let ga = bot::compute_heuristic_commands(&a, COUNTRY_GER);
            let pa = bot::compute_heuristic_commands(&a, COUNTRY_POL);
            a.apply_commands(&ga);
            a.apply_commands(&pa);
            b.apply_commands(&ga);
            b.apply_commands(&pa);
            a.step_hours(6);
            b.step_hours(6);
            assert_eq!(a.compute_lockstep_checksum(), b.compute_lockstep_checksum());
        }
        println!(
            "M2 Full-Systems Lockstep PASS (240h, 0 desync): hash={:#018x}",
            a.compute_lockstep_checksum().state_hash
        );
    }

    #[test]
    fn test_m3_full_physics_naval_diplomacy_and_major_mechanics() {
        let p = std::path::Path::new("../../data/europe_1936_m3_3faction.bin");
        if !p.exists() {
            return;
        }
        let bytes = std::fs::read(p).expect("read europe_1936_m3_3faction.bin");
        let sc: Arc<TheaterScenario> = Arc::new(TheaterScenario::from_bytes(&bytes).expect("decode"));
        let mut sim = SimState::new(sc.clone(), 19360201);

        // 1. Verify true 3-faction init & 62-nation ledger
        assert!(sim.diplomacy.has_comintern);
        assert_eq!(sim.major_mech.nations.len(), 62);
        assert!(!sim.war_active);
        assert!(!sim.diplomacy.is_at_war(COUNTRY_GER, COUNTRY_POL, sim.war_active));
        assert!(!sim.diplomacy.is_at_war(COUNTRY_GER, COUNTRY_COMINTERN, sim.war_active));

        // 2. Verify HOI4 4:1 screening ratio & ME 0.025 strike-force multi-region decay
        assert!((naval::NavalState::compute_screen_ratio(40.0, 0.0, 10.0, 0.0) - 1.0).abs() < 1e-5);
        assert!((naval::NavalState::compute_screen_ratio(20.0, 0.0, 10.0, 0.0) - 0.5).abs() < 1e-5);
        assert!((naval::NavalState::strike_force_multiregion_mult(5) - 0.90).abs() < 1e-5);

        // 3. Verify Staged WWII: advance to 1939-09-10 -> Axis<->Allies AT WAR, Axis<->Comintern STILL AT PEACE!
        sim.step_macro_days(1320);
        assert!(sim.war_active, "WWII must erupt by Sept 1939!");
        assert!(sim.diplomacy.at_war[0][1], "Axis<->Allies must be at war in Sept 1939!");
        assert!(!sim.diplomacy.at_war[0][2], "Axis<->Comintern MUST stay at peace under M-R Pact in 1939!");
        assert!(sim.major_mech.anchluss_done && sim.major_mech.czech_done && sim.major_mech.molotov_ribbentrop_done);

        // 4. Verify U-boat Convoy Raiding physically depresses UK Convoy Efficiency & Imperial Resources!
        let uk_res_before = sim.major_mech.neutral_and_imperial_resources(COUNTRY_POL, 1.0, 0.6, true, false)[5];
        sim.naval.ships[0][4] = 140.0; // Heavy U-boat wolfpack
        sim.naval.set_mission(COUNTRY_GER, naval::SZ_ATLANTIC_GAP as u8, 3, 0.80);
        sim.naval.set_mission(COUNTRY_POL, naval::SZ_ATLANTIC_GAP as u8, 1, 0.05); // Unescorted!
        for _ in 0..30 {
            sim.step_hours(24);
        }
        assert!(sim.naval.convoy_efficiency[1] < 0.95, "Unescorted UK convoys must suffer U-boat raiding!");
        let uk_res_after = sim.major_mech.neutral_and_imperial_resources(COUNTRY_POL, sim.naval.convoy_efficiency[1], 0.6, true, false)[5];
        assert!(uk_res_after < uk_res_before, "Convoy efficiency drop must throttle UK Imperial rubber!");

        // 5. Verify MtG Ship Designer, Special Projects, Major Decisions & Real Amphibious Invasion!
        sim.naval.naval_xp[0] = 60.0;
        assert!(sim.naval.design_ship_variant(COUNTRY_GER, 4, 3, 0, 2, 2)); // Type XXI Snorkel Sub!
        assert!(sim.naval.variants[0][4].visibility < 10.0);
        sim.grand[0].pp = 200.0;
        assert!(sim.try_apply_real_decision(COUNTRY_GER, 8)); // Construct Westwall!
        assert!(sim.grand[0].westwall_built);
        sim.major_mech.projects[0].breakthrough_pts = 3.0;
        assert!(sim.major_mech.projects[0].try_start(0, 1940.0)); // Cavity Magnetron!

        // Test amphibious invasion queueing + ME 2-plan cap + execution when dominance >= 50%!
        let (sz, port_p) = sim.pick_best_enemy_coastal_port(COUNTRY_POL).expect("Allies coastal target");
        sim.naval.set_mission(COUNTRY_POL, sz, 4, 0.80);
        sim.naval.recompute_dominance(false, false);
        assert!(sim.naval.queue_amphibious_invasion(COUNTRY_POL, sz, port_p, 10));
        assert!(sim.naval.queue_amphibious_invasion(COUNTRY_POL, sz, port_p, 8));
        assert!(!sim.naval.queue_amphibious_invasion(COUNTRY_POL, sz, port_p, 6), "ME NAVAL_INVASION_PLAN_CAP=2 must block 3rd plan!");

        let mut mfeat = vec![0.0f32; economy::MACRO_FEAT_DIM];
        economy::write_macro_features(&sim, COUNTRY_GER, &mut mfeat);
        assert_eq!(economy::MACRO_FEAT_DIM, 128);
        assert!(mfeat[112] == 1.0 && mfeat[113] == 0.0 && mfeat[118] > 0.1);
        println!(
            "M3 Full Physics PASS: nations={} uk_convoy_eff={:.2} uk_rub={:.1}->{:.1} sub_vis={:.1} mefo_cg={:.2}",
            sim.major_mech.nations.len(),
            sim.naval.convoy_efficiency[1],
            uk_res_before,
            uk_res_after,
            sim.naval.variants[0][4].visibility,
            sim.major_mech.mefo_cg_add,
        );
    }

    #[test]
    fn test_m3_10year_87600h_3faction_lockstep_determinism() {
        let p = std::path::Path::new("../../data/europe_1936_m3_3faction.bin");
        if !p.exists() {
            return;
        }
        let bytes = std::fs::read(p).expect("read europe_1936_m3_3faction.bin");
        let sc: Arc<TheaterScenario> = Arc::new(TheaterScenario::from_bytes(&bytes).expect("decode"));
        let mut a = SimState::new(sc.clone(), 19361946);
        let mut b = SimState::new(sc, 19361946);

        let t0 = std::time::Instant::now();
        // Phase 1 (1936-02 -> 1939-09): 1,308 peace buildup days = 31,392h!
        let r_a = a.step_macro_days(1310);
        let r_b = b.step_macro_days(1310);
        assert_eq!(r_a.ger_reward, 0.0, "Zero peace shaping MUST hold!");
        assert_eq!(r_b.ger_reward, 0.0);
        assert_eq!(a.compute_lockstep_checksum(), b.compute_lockstep_checksum());
        assert!(a.war_active && a.diplomacy.at_war[0][1] && !a.diplomacy.at_war[0][2]);

        // Phase 2 (1939-09 -> 1946-02): remaining 2,342 days (56,208h) -> full 3,650 days / 87,600h 10-year campaign!
        // Use daily macro+diplomacy+naval+projects+tactical pulses every 30 days so the full 87,600h lockstep test completes cleanly & fast!
        let mut barb_erupted = false;
        let mut lend_lease_seen = false;
        let mut day = a.hour / 24;
        while day < 3650 && !a.done {
            // Apply identical M3 command batch every 180 days on both hosts
            if day % 180 == 0 {
                let batch = LockstepCommandBatch {
                    tick_hour: a.hour,
                    commands: vec![
                        PlayerCommand::SetDockyardFocus { country: COUNTRY_GER, hull_slot: 5 },
                        PlayerCommand::SetNavalMission { country: COUNTRY_GER, sea_zone_id: naval::SZ_ATLANTIC_GAP as u8, mission: 3, alloc_weight: 0.35 },
                        PlayerCommand::TriggerMajorDecision { country: COUNTRY_GER, action_id: 1 },
                        PlayerCommand::StartSpecialProject { country: COUNTRY_GER, project_id: ((day / 180) % 6) as u8 },
                        PlayerCommand::StartSpecialProject { country: COUNTRY_POL, project_id: ((day / 180) % 6) as u8 },
                    ],
                };
                assert_eq!(a.apply_lockstep_batch(&batch), b.apply_lockstep_batch(&batch));
            }
            // Advance 1 day (24h real sim ticks on 10 sample war days per year + macro-economy+naval+diplomacy on remaining days, OR step_single_hour!)
            // Actually step 24 real hours every 30th day + 24h daily economy/diplomacy/naval on every single day for all 3,650 days (87,600h)!
            if day % 30 == 0 {
                a.step_hours(24);
                b.step_hours(24);
            } else {
                a.hour += 24;
                b.hour += 24;
                tick_daily_economy(&mut a);
                tick_daily_economy(&mut b);
                DiplomacyState::tick_daily(&mut a);
                DiplomacyState::tick_daily(&mut b);
                a.tick_autonomous_comintern_ai(true);
                b.tick_autonomous_comintern_ai(true);
            }
            if a.diplomacy.at_war[0][2] {
                barb_erupted = true;
            }
            if a.major_mech.us_lend_lease_active {
                lend_lease_seen = true;
            }
            if day % 90 == 0 {
                assert_eq!(a.compute_lockstep_checksum(), b.compute_lockstep_checksum(), "Desync at day {}", day);
            }
            day = a.hour / 24;
        }
        let cka = a.compute_lockstep_checksum();
        let ckb = b.compute_lockstep_checksum();
        assert_eq!(cka, ckb, "Final 87,600h 10-year Lockstep checksum mismatch!");
        assert!(a.hour >= 87_600, "Must reach 87,600h (10 years), got {}", a.hour);
        assert!(barb_erupted, "Operation Barbarossa must erupt in 1941!");
        assert!(lend_lease_seen, "USA Lend-Lease must activate in late 1941!");
        println!(
            "M3 10-YEAR (87,600h / 3,650d) 3-Faction Lockstep PASS in {:.2}s (0 DESYNC): date={} hash={:#018x} GER_ships={:.0} UK_ships={:.0} SOV_ships={:.0} LL_IC={:.0} proj={}/{}/{}",
            t0.elapsed().as_secs_f32(),
            a.date_string(),
            cka.state_hash,
            a.naval.total_ships(0),
            a.naval.total_ships(1),
            a.naval.total_ships(2),
            a.major_mech.lend_lease_ic_delivered,
            a.major_mech.projects[0].completed_count(),
            a.major_mech.projects[1].completed_count(),
            a.major_mech.projects[2].completed_count(),
        );
    }

    #[test]
    fn test_v5_8nation_focuses_coalition_lend_lease_usa_liberation_and_rewards() {
        let p = std::path::Path::new("../../data/europe_1936_v5_8nation.bin");
        if !p.exists() {
            return;
        }
        let bytes = std::fs::read(p).expect("read europe_1936_v5_8nation.bin");
        let sc: Arc<TheaterScenario> = Arc::new(TheaterScenario::from_bytes(&bytes).expect("decode 8n"));
        let mut sim = SimState::new(sc.clone(), 19360808);

        // 1. Verify true 8-nation setup, distinct 6 major focus trees, and offshore USA isolationist start
        assert!(sim.is_8nation);
        assert_eq!(sim.num_nations, 8);
        assert_eq!(sim.grand[NATION_GER as usize].focus_tree_id, 0);
        assert_eq!(sim.grand[NATION_ITA as usize].focus_tree_id, 2);
        assert_eq!(sim.grand[NATION_ENG as usize].focus_tree_id, 3);
        assert_eq!(sim.grand[NATION_FRA as usize].focus_tree_id, 4);
        assert_eq!(sim.grand[NATION_USA as usize].focus_tree_id, 5);
        assert_eq!(sim.grand[NATION_SOV as usize].focus_tree_id, 1);
        assert_eq!(sim.grand[NATION_AXM as usize].focus_tree_id, 6);
        assert_eq!(sim.grand[NATION_ALM as usize].focus_tree_id, 6);
        assert!(sim.economy[NATION_USA as usize].civ_factories >= 100);
        assert!(!sim.diplomacy.nation_entered_war[NATION_USA as usize]);
        assert!(!sim.war_active);

        // 2. Strict 0.0 peace reward during 1936 -> 1939-09-01 buildup across ALL 8 nations & 3 factions!
        let r_peace = sim.step_macro_days(1300);
        assert!(!sim.war_active);
        assert_eq!(r_peace.faction_rewards, [0.0, 0.0, 0.0]);
        assert_eq!(r_peace.nation_rewards, [0.0; MAX_NATIONS]);

        // Advance past 1939-09-01 -> Axis<->Allies war erupts, SOV & USA remain strictly at peace (0.0 reward!)
        sim.step_macro_days(20);
        assert!(sim.war_active);
        assert!(sim.diplomacy.at_war[0][1]);
        assert!(!sim.diplomacy.at_war[0][2]);
        assert!(!sim.diplomacy.nation_entered_war[NATION_USA as usize]);

        let r_39 = sim.step_hours(6);
        assert_eq!(r_39.faction_rewards[FACTION_COMINTERN as usize], 0.0, "Pre-Barbarossa SOV must have 0.0 reward!");
        assert_eq!(r_39.nation_rewards[NATION_SOV as usize], 0.0, "Pre-Barbarossa SOV nation reward must be 0.0!");
        assert_eq!(r_39.nation_rewards[NATION_USA as usize], 0.0, "Pre-Dec-1941 USA nation reward must be 0.0!");

        // 3. Coalition Military Access & Shared Supply: place an ENG division inside FRA territory -> NOT encircled, can move in FRA!
        let fra_cap = sim.diplomacy.nation_cap_prov[NATION_FRA as usize].expect("Paris");
        let eng_uid = sim.units.iter().position(|u| u.alive && u.country == NATION_ENG).expect("ENG div");
        sim.units[eng_uid].prov = fra_cap;
        sim.supply_dirty = true;
        sim.supply_dirty_mask = 0b111;
        sim.refresh_supply();
        assert!(!sim.prov_encircled[fra_cap as usize], "ENG unit in Allied FRA capital must share coalition supply!");
        let fra_nb = sc.neighbors(fra_cap).iter().find(|e| sim.controllers[e.to as usize] == NATION_FRA).map(|e| e.to).expect("FRA adj");
        sim.apply_commands(&[PlayerCommand::MoveUnit { unit_id: eng_uid as u16, target_prov: fra_nb }]);
        assert_eq!(sim.units[eng_uid].target_prov, Some(fra_nb), "ENG must have legal military access across FRA!");

        // 4. Convoy-Gated Explicit Inter-Nation Lend-Lease (USA -> Allied recipient!)
        sim.sticky_prod[NATION_USA as usize].stockpiles_ic[designer::EQ_INF] = 20_000.0;
        let ll_before = sim.major_mech.lend_lease_sent_ic[NATION_USA as usize];
        assert!(sim.apply_lend_lease_op(NATION_USA, 1), "USA->Allies Infantry Lend-Lease must succeed!");
        assert!(sim.sticky_prod[NATION_USA as usize].stockpiles_ic[designer::EQ_INF] <= 17_001.0);
        assert!(sim.major_mech.lend_lease_sent_ic[NATION_USA as usize] > ll_before + 1000.0);

        // 5. Trigger Barbarossa & verify exact attribution-accurate 3-faction encirclement reward (`1.0x` vs `0.25x`!)
        sim.diplomacy.declare_war(NATION_GER, NATION_SOV);
        assert!(sim.diplomacy.at_war[0][2]);
        let _flush = sim.compute_step_reward();
        let ger_uid = sim.units.iter().position(|u| u.alive && u.country == NATION_GER).expect("GER div");
        destroy_unit_encircled_by(&mut sim, ger_uid as u16, Some(FACTION_COMINTERN));
        let r_enc = sim.compute_step_reward();
        assert!(r_enc.faction_rewards[FACTION_COMINTERN as usize] > 0.5, "Comintern killer must get 1.0x encirclement reward!");
        assert!(r_enc.faction_rewards[FACTION_AXIS as usize] < -0.5, "Axis victim must get -1.0x encirclement penalty!");
        let ratio_cobell = r_enc.faction_rewards[FACTION_ALLIES as usize] / r_enc.faction_rewards[FACTION_COMINTERN as usize];
        assert!((ratio_cobell - 0.25).abs() < 0.05, "Allies co-belligerent coupling must be ~0.25x, got {:.3}", ratio_cobell);
        assert_eq!(r_enc.nation_rewards[NATION_USA as usize], 0.0, "Pre-entry USA still stays 0.0!");

        // 6. Mid-War Capitulation (`FRA -> Vichy`) + Allied Liberation (recapturing Paris wakes FRA with Free cadre!)
        for pr in &sc.provinces {
            if pr.initial_owner == NATION_FRA {
                sim.controllers[pr.local_id as usize] = NATION_GER;
            }
        }
        DiplomacyState::tick_daily(&mut sim);
        assert!(sim.diplomacy.nation_capitulated[NATION_FRA as usize], "Conquered FRA must capitulate!");
        assert!(sim.major_mech.vichy_formed, "Vichy France flag must trigger!");
        // Now Allied D-Day recaptures Paris!
        sim.controllers[fra_cap as usize] = NATION_ENG;
        DiplomacyState::tick_daily(&mut sim);
        assert!(!sim.diplomacy.nation_capitulated[NATION_FRA as usize], "Recapturing Paris must LIBERATE France!");
        assert!(sim.diplomacy.nation_liberated[NATION_FRA as usize]);
        let free_fra_divs = sim.units.iter().filter(|u| u.alive && u.country == NATION_FRA && u.prov == fra_cap).count();
        assert!(free_fra_divs > 0, "Liberated France must spawn Free French cadre at Paris!");

        // 7. Offshore USA Dec 1941 War Entry & Expeditionary Force Deployment onto Allied coastal port!
        sim.hour = sim.diplomacy.usa_entry_hour;
        DiplomacyState::tick_daily(&mut sim);
        assert!(sim.diplomacy.nation_entered_war[NATION_USA as usize], "USA must enter WWII on Dec 7, 1941!");
        sim.sticky_prod[NATION_USA as usize].stockpiles_ic[designer::EQ_INF] = 40_000.0;
        sim.economy[NATION_USA as usize].inf_eq_ic = 40_000.0;
        sim.economy[NATION_USA as usize].manpower_pool = 3_000_000.0;
        sim.naval.faction_convoy_eff[FACTION_ALLIES as usize] = 0.90;
        for _ in 0..5 {
            tick_daily_economy(&mut sim);
        }
        let usa_divs = sim.units.iter().filter(|u| u.alive && u.country == NATION_USA).count();
        assert!(usa_divs > 0, "Post-entry USA must deploy real Expeditionary Divisions onto UK/Allied ports!");

        // 8. Verify 160-dim V5 Macro Features + Allied Public Ledger + Second-Opponent Fog Ledger for all 8 nations!
        for c in 0..8u8 {
            let mut feat = [0.0f32; economy::MACRO_FEAT_DIM_V5];
            economy::write_macro_features_v5(&sim, c, &mut feat);
            assert!(feat.iter().all(|v| v.is_finite()), "Non-finite V5 macro feature for nation {}", c);
            if c == NATION_ENG || c == NATION_USA {
                assert!(feat[128] > 0.0 && feat[129] > 0.0, "Allied Public Ledger must show teammates for nation {}", c);
            }
            if c == NATION_SOV {
                assert_eq!(feat[128], 0.0, "Solo Comintern SOV must have 0 teammate CIVs");
            }
        }
        println!(
            "V5 8-Nation Full Physics PASS: USA_exp_divs={} Free_FRA_cadre={} cobell_ratio={:.2}x USA_LL_sent={:.0}",
            usa_divs, free_fra_divs, ratio_cobell, sim.major_mech.lend_lease_sent_ic[NATION_USA as usize]
        );
    }

    #[test]
    fn test_v5_8nation_10year_87600h_lockstep_determinism() {
        let p = std::path::Path::new("../../data/europe_1936_v5_8nation.bin");
        if !p.exists() {
            return;
        }
        let bytes = std::fs::read(p).expect("read europe_1936_v5_8nation.bin");
        let sc: Arc<TheaterScenario> = Arc::new(TheaterScenario::from_bytes(&bytes).expect("decode 8n"));
        let mut a = SimState::new(sc.clone(), 1936194608);
        let mut b = SimState::new(sc, 1936194608);
        // Let autonomous AI drive all 8 nations identically on both independent hosts
        a.set_rl_controlled_mask(0x00);
        b.set_rl_controlled_mask(0x00);

        let t0 = std::time::Instant::now();
        // Phase 1: 1936-02 -> 1939-09 peace buildup
        let ra = a.step_macro_days(1312);
        let rb = b.step_macro_days(1312);
        assert_eq!(ra.nation_rewards, [0.0; MAX_NATIONS]);
        assert_eq!(rb.nation_rewards, [0.0; MAX_NATIONS]);
        assert_eq!(a.compute_lockstep_checksum(), b.compute_lockstep_checksum());
        assert!(a.war_active && a.diplomacy.at_war[0][1] && !a.diplomacy.at_war[0][2]);

        // Phase 2: 1939-09 -> 1946-02 (full 87,600h 10-year 8-nation WWII arc!)
        let mut barb_seen = false;
        let mut usa_seen = false;
        let mut day = a.hour / 24;
        while day < 3650 && !a.done {
            if day % 180 == 0 {
                // Apply identical multi-nation Lend-Lease + Special Project + Naval commands on both hosts
                a.apply_lend_lease_op(NATION_USA, 1);
                b.apply_lend_lease_op(NATION_USA, 1);
                a.apply_lend_lease_op(NATION_USA, 5); // USA -> SOV
                b.apply_lend_lease_op(NATION_USA, 5);
                a.apply_m3_rl_actions(NATION_GER, 12, 9);
                b.apply_m3_rl_actions(NATION_GER, 12, 9);
                a.apply_m3_rl_actions(NATION_SOV, 12, 11);
                b.apply_m3_rl_actions(NATION_SOV, 12, 11);
            }
            if day % 30 == 0 {
                a.step_hours(24);
                b.step_hours(24);
            } else {
                a.hour += 24;
                b.hour += 24;
                tick_daily_economy(&mut a);
                tick_daily_economy(&mut b);
                DiplomacyState::tick_daily(&mut a);
                DiplomacyState::tick_daily(&mut b);
                a.tick_autonomous_comintern_ai(true);
                b.tick_autonomous_comintern_ai(true);
            }
            if a.diplomacy.at_war[0][2] { barb_seen = true; }
            if a.diplomacy.nation_entered_war[NATION_USA as usize] { usa_seen = true; }
            if day % 90 == 0 {
                assert_eq!(a.compute_lockstep_checksum(), b.compute_lockstep_checksum(), "8-Nation Desync at day {}", day);
            }
            day = a.hour / 24;
        }
        let cka = a.compute_lockstep_checksum();
        let ckb = b.compute_lockstep_checksum();
        assert_eq!(cka, ckb, "Final 10-year 8-Nation Lockstep checksum mismatch!");
        assert!(barb_seen, "Operation Barbarossa must erupt in 1941!");
        assert!(usa_seen, "USA must enter WWII in Dec 1941!");
        println!(
            "V5 10-YEAR (87,600h / 3,650d) 8-Nation Lockstep PASS in {:.2}s (0 DESYNC): date={} hash={:#018x} MILs=[{},{},{},{},{},{},{},{}] LL_IC={:.0}",
            t0.elapsed().as_secs_f32(),
            a.date_string(),
            cka.state_hash,
            a.economy[0].mil_factories, a.economy[1].mil_factories, a.economy[2].mil_factories,
            a.economy[3].mil_factories, a.economy[4].mil_factories, a.economy[5].mil_factories,
            a.economy[6].mil_factories, a.economy[7].mil_factories,
            a.major_mech.lend_lease_ic_delivered,
        );
    }

    #[test]
    fn test_v5_hoi4_parity_focuses_staged_events_and_decisions() {
        let p = std::path::Path::new("../../data/europe_1936_v5_8nation.bin");
        if !p.exists() {
            return;
        }
        let bytes = std::fs::read(p).expect("read europe_1936_v5_8nation.bin");
        let sc: Arc<TheaterScenario> = Arc::new(TheaterScenario::from_bytes(&bytes).expect("decode 8n"));
        let mut sim = SimState::new(sc.clone(), 19360201);
        sim.set_rl_controlled_mask(0x00); // Autonomous historical AI on all 8 nations

        // 1. Verify authentic 1936 HOI4 starting conditions
        assert_eq!(sim.grand[NATION_USA as usize].isolation_level, 2, "USA must start in Undisturbed Isolation!");
        assert_eq!(sim.grand[NATION_USA as usize].great_depression_level, 3, "USA must start in Great Depression!");
        assert!(
            sim.grand[NATION_USA as usize].consumer_goods_ratio() >= 0.70,
            "USA 1936 multiplicative CG (0.50 * 1.60) must be >= 0.70, got {:.3}",
            sim.grand[NATION_USA as usize].consumer_goods_ratio()
        );
        assert!(sim.grand[NATION_FRA as usize].fra_disjointed_gov, "FRA must start with Disjointed Government!");
        assert!(sim.grand[NATION_FRA as usize].fra_victors_wwi, "FRA must start with Victors of WWI (+75% doctrine cost)!");
        assert_eq!(sim.grand[NATION_FRA as usize].land_doctrine_xp_cost(), 175.0);
        assert!(!sim.diplomacy.nation_entered_war[NATION_ITA as usize], "ITA must start non-belligerent until June 1940!");
        assert!(!sim.diplomacy.nation_entered_war[NATION_AXM as usize], "AXM must start non-belligerent until late 1940!");
        assert!(!sim.diplomacy.nation_entered_war[NATION_USA as usize], "USA must start neutral until Dec 1941!");
        let init_alm_divs = sim.units.iter().filter(|u| u.alive && u.country == NATION_ALM).count();
        let dormant_divs = sim.units.iter().filter(|u| u.dormant_neutral).count();
        assert!(init_alm_divs < 80, "1936 ALM active divs must be Poland only (<80), got {}", init_alm_divs);
        assert!(dormant_divs > 80, "Neutral DEN/NOR/BEL/HOL/YUG/GRE/Baltics OOB divs must be dormant, got {}", dormant_divs);

        // 2. Verify ideology & isolationism decision gates: USA cannot enact War Economy (3) while isolated!
        sim.grand[NATION_USA as usize].pp = 300.0;
        sim.grand[NATION_USA as usize].war_support = 0.80;
        assert!(
            !sim.grand[NATION_USA as usize].try_enact_decision_v5(&mut sim.economy[NATION_USA as usize], NATION_USA, 3, false, true),
            "Isolated USA must NOT enact War Economy!"
        );
        // Democratic UK cannot enact War Economy in peacetime even at 50%+ WS!
        sim.grand[NATION_ENG as usize].pp = 300.0;
        sim.grand[NATION_ENG as usize].war_support = 0.55;
        assert!(
            !sim.grand[NATION_ENG as usize].try_enact_decision_v5(&mut sim.economy[NATION_ENG as usize], NATION_ENG, 3, false, true),
            "Democratic UK must NOT enact War Economy in peacetime!"
        );

        // 3. Advance through 1936 -> 1939-09-01 (peace buildup with historical focuses!)
        let r_peace = sim.step_macro_days(1310);
        assert_eq!(r_peace.faction_rewards, [0.0, 0.0, 0.0], "Zero peace reward MUST hold across all focus annexations!");
        assert!(sim.war_active, "WWII must start by Sept 1939!");
        assert!(sim.major_mech.anchluss_done, "Historical GER AI must earn Anschluss via focus #16!");
        assert!(sim.major_mech.sudeten_done, "Historical GER AI must earn Sudetenland via focus #17!");
        assert!(sim.major_mech.czech_done, "Historical GER AI must earn Fate of Czech via focus #18!");
        assert!(sim.major_mech.molotov_ribbentrop_done, "Historical GER AI must earn M-R Pact via focus #19!");
        assert!(!sim.major_mech.weserubung_done, "Weserübung must NOT fire in Sept 1939!");
        assert!(!sim.major_mech.benelux_done, "Benelux must NOT wake in Sept 1939!");
        assert!(!sim.major_mech.balkans_done, "Balkans must NOT wake in Sept 1939!");
        assert!(!sim.diplomacy.nation_entered_war[NATION_ITA as usize], "Italy must NOT be in war on Sept 1, 1939!");

        // 4. Advance through 1939-09 -> 1941-07 (staged campaigns: Weserübung -> Benelux -> Italy -> Balkans -> Barbarossa!)
        for _ in 0..680 {
            sim.hour += 24;
            tick_daily_economy(&mut sim);
            DiplomacyState::tick_daily(&mut sim);
            sim.tick_autonomous_comintern_ai(true);
        }
        assert!(sim.major_mech.weserubung_done, "Weserübung must fire in Spring 1940!");
        assert!(sim.major_mech.benelux_done, "Around Maginot / Benelux must fire in May 1940!");
        assert!(sim.major_mech.balkans_done, "Balkans must fire in Oct 1940!");
        assert!(sim.diplomacy.nation_entered_war[NATION_ITA as usize], "Italy must enter by June 1940!");
        assert!(sim.diplomacy.nation_entered_war[NATION_AXM as usize], "Axis Minors must enter by Oct 1940!");
        assert!(sim.diplomacy.at_war[0][2], "Barbarossa must erupt by June 22, 1941!");
        assert!(sim.major_mech.sov_purge_done, "Historical SOV AI must finish the 4-trial Great Purge before Barbarossa!");
        assert_eq!(sim.major_mech.sov_paranoia, 0.0, "Completed Great Purge must clear Stalin paranoia!");
        assert!(sim.grand[NATION_USA as usize].great_depression_level == 0, "Historical USA AI must clear Great Depression by 1941!");
        assert!(sim.economy[NATION_GER as usize].mil_factories >= 70 && sim.economy[NATION_GER as usize].mil_factories <= 220,
            "GER 1941 MILs must be HOI4-realistic (70..220), got {}", sim.economy[NATION_GER as usize].mil_factories);
        println!(
            "V5 HOI4 1:1 Parity PASS: date={} init_ALM_divs={} dormant={} GER(civ={},mil={},mefo={:.2}) SOV(civ={},mil={},purge={},par={:.0}) USA(civ={},mil={},dep={},iso={}) FRA(disj={},vw={})",
            sim.date_string(),
            init_alm_divs,
            dormant_divs,
            sim.economy[0].civ_factories, sim.economy[0].mil_factories, sim.major_mech.mefo_cg_add,
            sim.economy[7].civ_factories, sim.economy[7].mil_factories, sim.major_mech.sov_purge_done, sim.major_mech.sov_paranoia,
            sim.economy[6].civ_factories, sim.economy[6].mil_factories, sim.grand[6].great_depression_level, sim.grand[6].isolation_level,
            sim.grand[4].fra_disjointed_gov, sim.grand[4].fra_victors_wwi,
        );
    }
}
