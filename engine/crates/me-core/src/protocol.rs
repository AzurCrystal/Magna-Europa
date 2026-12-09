use crate::TagId;
use serde::{Deserialize, Serialize};

/// Legal human-level & RL player commands on authentic per-Tag (`TagId(u16)`) Clausewitz world state.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum PlayerCommand {
    /// Order division `unit_id` to move/attack toward adjacent province `target_prov`.
    MoveUnit { unit_id: u16, target_prov: u16 },
    /// Order division `unit_id` to strategic-redeploy rapidly along friendly railways (drops org to 10%).
    StratRedeployUnit { unit_id: u16, target_prov: u16 },
    /// Order division `unit_id` to halt / hold current position & dig in.
    HaltUnit { unit_id: u16 },
    /// Reassign all friendly air wings of `role` to strategic region `region_id` on `mission`.
    AssignAirRegion { country: TagId, region_id: u16, mission: u8 },
    /// Toggle supply hub motorization level (0 = horse, 1 = truck, 2 = full truck).
    SetHubMotorization { hub_id: u16, level: u8 },
    /// Set AI/Doctrine constraint mode for a country (0 = Tryhard Optimal, 1 = Historical Doctrine).
    SetDoctrineMode { country: TagId, mode: u8 },
    /// Layer 3 Grand Strategy: set CIV construction mix, 8-line MIL production mix, and recruitment mix.
    SetMacroPolicy {
        country: TagId,
        build_weights: [f32; 6],
        prod_weights: [f32; 8],
        recruit_weights: [f32; 3],
    },
    /// Native Clausewitz Focus selection (`focus_id` = real `me_script::ir::FocusId` across all 6,319 focuses!).
    SelectFocus {
        country: TagId,
        focus_id: u16,
    },
    /// Native Research selection (`tech_id` = real tech ID!).
    SelectResearch {
        country: TagId,
        tech_id: u16,
    },
    /// Native Clausewitz Decision activation (`decision_id` = real `me_script::ir::DecisionId` across all 2,558 decisions!).
    EnactDecision {
        country: TagId,
        decision_id: u16,
    },
    /// Native Clausewitz Law / Advisor / Idea purchase (`idea_id` = real `me_script::ir::IdeaId` across all 8,286 ideas!).
    SelectIdea {
        country: TagId,
        idea_id: u16,
    },
    /// Mode 2 (`FullyOpen`) interactive event response (`event_id` = real `EventId`, `option_idx` = legal option index).
    AnswerEvent {
        country: TagId,
        event_id: u16,
        option_idx: u8,
    },
    /// Switch 3-Mode Historical Rule Mask (`0=StrictHistorical, 1=HistoricalPoliticalRail, 2=FullyOpen`).
    SetHistoricalMode {
        mode: u8,
    },
    /// Layer 2 Chief of Staff: set strategic air region priority scores `(region_id, weight)` for wing concentration.
    SetAirAllocation {
        country: TagId,
        region_weights: Vec<(u16, f32)>,
    },
    /// Layer 2 Chief of Staff: set operational spatial directive grid.
    SetTheaterDirective {
        country: TagId,
        grid_h: u8,
        grid_w: u8,
        offensive_map: Vec<f32>,
        defensive_map: Vec<f32>,
        micro_budget: f32,
    },
    /// Sticky Production controls.
    SetExpansionLine {
        country: TagId,
        line_idx: u8,
    },
    TransferStickyMils {
        country: TagId,
        from_line: u8,
        to_line: u8,
        delta_mils: u16,
    },
    UpgradeOrOpenStickyLine {
        country: TagId,
        line_idx: u8,
        equip_type: u8,
    },
    /// Dynamic 5x5+5 Division Designer mutation.
    MutateDivisionTemplate {
        country: TagId,
        slot: u8,
        op_kind: u8,
        param_id: u8,
    },
    /// Command Chain CP ability activation.
    ActivateCommandAbility {
        country: TagId,
        army_id: u8,
        ability_id: u8,
    },
    /// Map-Bound Construction queue (appends below auto-repairs, matching HOI4 default).
    QueueMapConstruction {
        country: TagId,
        kind: u8,
        target_id: u16,
    },
    /// Human-identical Construction UI: drag/reorder a queued building from `from_idx` to `to_idx`.
    ReorderConstructionQueue {
        country: TagId,
        from_idx: u16,
        to_idx: u16,
    },
    /// Human-identical Construction UI: manually promote a queued building ABOVE auto-repairs
    /// (`above_repairs = true`) or demote it back below auto-repairs (`above_repairs = false`).
    PromoteConstructionOrder {
        country: TagId,
        idx: u16,
        above_repairs: bool,
    },
    /// Human-identical Construction UI: cancel/remove a queued building at index `idx`.
    CancelConstructionOrder {
        country: TagId,
        idx: u16,
    },
    /// Human-identical Construction UI: control whether auto-repairs auto-schedule above normal
    /// construction orders (`prioritize_repairs`, vanilla default `true`) and the max fraction of
    /// free CIVs allowed for auto-repairs (`repair_civ_ratio`, vanilla default `1.0` = `INITIAL_ALLOWED_FACTORY_RATIO_FOR_REPAIRS`).
    SetRepairQueuePolicy {
        country: TagId,
        prioritize_repairs: bool,
        repair_civ_ratio: f32,
    },
    /// Physical Airbase rebasing & mission assignment.
    SetAirMission {
        country: TagId,
        wing_id: u16,
        base_state: u16,
        region_id: u16,
        mission: u8,
    },
    /// NSB Tank Designer.
    DesignTankVariant {
        country: TagId,
        chassis_slot: u8,
        gun_id: u8,
        turret_id: u8,
        armor_type: u8,
        engine_type: u8,
        armor_clicks: u8,
        engine_clicks: u8,
        special_mask: u8,
        mio_slot: u8,
    },
    /// BBA Plane Designer.
    DesignPlaneVariant {
        country: TagId,
        frame_slot: u8,
        weapon_id: u8,
        engine_tier: u8,
        defense_mod: u8,
        range_mod: u8,
        mio_slot: u8,
    },
    /// MIO trait upgrade.
    UpgradeMioTrait {
        country: TagId,
        mio_slot: u8,
        trait_axis: u8,
    },
    /// National occupation law.
    SetOccupationLaw {
        country: TagId,
        law_id: u8,
    },
    /// Spy agency / cryptology operation.
    LaunchIntelAction {
        country: TagId,
        op_id: u8,
    },
    /// Naval mission assignment on real compiled `map/strategicregions/` sea zone (`0..sea_zones.len()`).
    SetNavalMission {
        country: TagId,
        sea_zone_id: u16,
        mission: u8,
        alloc_weight: f32,
    },
    /// MtG Ship Designer.
    DesignShipVariant {
        country: TagId,
        hull_slot: u8,
        battery_id: u8,
        armor_id: u8,
        engine_tier: u8,
        special_id: u8,
    },
    /// Dockyard production focus.
    SetDockyardFocus {
        country: TagId,
        hull_slot: u8,
    },
    /// Amphibious invasion plan launch.
    LaunchAmphibiousInvasion {
        country: TagId,
        target_sea_zone: u16,
        target_port_prov: u16,
        num_divs: u8,
    },
    /// Send volunteers (e.g. Spanish Civil War 2x scale per `EDO_defines.lua`).
    SendVolunteers {
        from: TagId,
        to: TagId,
        num_divs: u8,
    },
    /// Special Project launch (natively bound in M4.5).
    StartSpecialProject {
        country: TagId,
        project_id: u16,
    },
}

/// Deterministic multiplayer lockstep command batch for a specific simulation hour.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LockstepCommandBatch {
    pub tick_hour: u32,
    pub commands: Vec<PlayerCommand>,
}

/// Deterministic FNV-1a 64-bit state checksum for HOI4-compatible lockstep multiplayer sync verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockstepChecksum {
    pub tick_hour: u32,
    pub state_hash: u64,
    pub control_hash: u64,
    pub unit_hash: u64,
    pub econ_hash: u64,
}

/// Snapshot of a single division visible to a viewer (respecting Fog of War).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnitView {
    pub id: u16,
    pub country: TagId,
    pub template_id: u16,
    pub template_name: String,
    pub is_armor: bool,
    pub is_motorized: bool,
    pub prov: u16,
    pub target_prov: Option<u16>,
    pub move_progress: f32,
    pub org: f32,
    pub max_org: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub supply_ratio: f32,
    pub entrenchment: f32,
    pub planning: f32,
    pub in_combat: bool,
    pub encircled: bool,
    pub retreating: bool,
    pub is_confirmed: bool,
    pub last_seen_hours_ago: u16,
}

/// Active land battle view (only visible to participants or God view).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CombatView {
    pub defender_prov: u16,
    pub attacker_provs: Vec<u16>,
    pub attacker_country: TagId,
    pub attacker_count: u8,
    pub defender_count: u8,
    pub progress: f32,
    pub width_used_att: f32,
    pub width_used_def: f32,
    pub combat_width: f32,
    pub att_tactic: String,
    pub def_tactic: String,
    pub cas_damage_hour: f32,
}

/// Air superiority & weather summary per strategic region for the Web 2D client.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirRegionView {
    pub region_id: u16,
    pub name: String,
    pub cx: f32,
    pub cy: f32,
    pub ger_fighters: u16,
    pub ger_cas: u16,
    pub pol_fighters: u16,
    pub pol_cas: u16,
    pub ger_air_sup: f32,
    pub weather: u8,
}

/// View mode for Web client & observation export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewPerspective {
    Germany,
    Poland,
    God,
}

/// Full frame state pushed to Web 2D client over WebSocket.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameState {
    pub hour: u32,
    pub day: u16,
    pub date_str: String,
    pub perspective: ViewPerspective,
    pub done: bool,
    pub winner: Option<TagId>,
    pub ger_vp_ratio: f32,
    pub pol_vp_ratio: f32,
    pub ger_divs_alive: u16,
    pub pol_divs_alive: u16,
    pub ger_encircled_kills: u16,
    pub pol_encircled_kills: u16,
    pub ger_casualties: u32,
    pub pol_casualties: u32,
    pub ger_planes_alive: u16,
    pub pol_planes_alive: u16,
    pub ger_army_intel: f32,
    pub pol_army_intel: f32,
    pub is_night_central: bool,
    /// Current controller per local province (`TagId`).
    pub controllers: Vec<u16>,
    /// Visible flag per local province under selected perspective (0 = fog, 1 = visible).
    pub visible: Vec<u8>,
    pub supply_ratio: Vec<f32>,
    pub belief_enemy_strength: Vec<f32>,
    pub units: Vec<UnitView>,
    pub combats: Vec<CombatView>,
    pub air_regions: Vec<AirRegionView>,
}
