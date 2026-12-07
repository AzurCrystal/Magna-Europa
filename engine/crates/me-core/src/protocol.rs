use crate::CountryId;
use serde::{Deserialize, Serialize};

/// Legal human-level player commands.
/// Designed so the exact same command protocol drives:
/// 1) RL policy inference, 2) Web 2D human client, 3) future live HOI4 client bridge.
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
    AssignAirRegion { country: CountryId, region_id: u16, mission: u8 },
    /// Toggle supply hub motorization level (0 = horse, 1 = truck, 2 = full truck).
    SetHubMotorization { hub_id: u16, level: u8 },
    /// Set AI/Doctrine constraint mode for a country (0 = Tryhard Optimal, 1 = Historical Doctrine).
    SetDoctrineMode { country: CountryId, mode: u8 },
    /// Layer 3 Grand Strategy: set CIV construction mix `[civ, mil, synth, infra, radar_aa, fort_hub]`,
    /// 8-line MIL production mix `[inf, art, at, aa, mot, armor, fighter, cas]`, and recruitment mix `[inf, mot, armor]`.
    SetMacroPolicy {
        country: CountryId,
        build_weights: [f32; 6],
        prod_weights: [f32; 8],
        recruit_weights: [f32; 3],
    },
    /// Layer 3 Grand Strategy: start a National Focus from the country's DAG focus tree (`0..32`).
    SelectFocus {
        country: CountryId,
        focus_id: u8,
    },
    /// Layer 3 Grand Strategy: assign an idle Research Slot to a legal Technology (`0..40`).
    SelectResearch {
        country: CountryId,
        tech_id: u8,
    },
    /// Layer 3 Grand Strategy: enact a PP Law / Cabinet Advisor / Intel Agency / Land or Air Doctrine (`0..19`).
    EnactDecision {
        country: CountryId,
        decision_id: u8,
    },
    /// Layer 2 Chief of Staff: set strategic air region priority scores `(region_id, weight)` for wing concentration.
    SetAirAllocation {
        country: CountryId,
        region_weights: Vec<(u16, f32)>,
    },
    /// Layer 2 Chief of Staff: set operational spatial directive grid (Schwerpunkt offensive/defensive maps + micro APM budget).
    SetTheaterDirective {
        country: CountryId,
        grid_h: u8,
        grid_w: u8,
        offensive_map: Vec<f32>,
        defensive_map: Vec<f32>,
        /// `1.0` = Full-Micro ("精细版"), `0.05..0.30` = Human-APM Commander ("大脑版" + Battleplan).
        micro_budget: f32,
    },
    /// M1 Sticky Production: route newly constructed/captured MILs to `line_idx` without disturbing warm lines.
    SetExpansionLine {
        country: CountryId,
        line_idx: u8,
    },
    /// M1 Sticky Production: explicitly transfer `delta_mils` factories from `from_line` to `to_line`
    /// (incurs real HOI4 base-efficiency dilution on added factories).
    TransferStickyMils {
        country: CountryId,
        from_line: u8,
        to_line: u8,
        delta_mils: u16,
    },
    /// M1 Sticky Production: upgrade `line_idx` to latest researched tech tier (eating real HOI4 retention penalty)
    /// or open a fresh line for `equip_type` when `line_idx == 255`.
    UpgradeOrOpenStickyLine {
        country: CountryId,
        line_idx: u8,
        equip_type: u8,
    },
    /// M1 Dynamic 5x5+5 Division Designer: mutate an active template slot by spending real Army XP.
    MutateDivisionTemplate {
        country: CountryId,
        slot: u8,
        /// `0 = AddBattalion`, `1 = RemoveBattalion`, `2 = ToggleSupport`, `3 = SetRole`.
        op_kind: u8,
        /// Battalion id (`0..14`), support id (`0..8`), or army role (`0..6`).
        param_id: u8,
    },
    /// M1 Command Chain: activate a Command Power ability on an Army (`0=ForceAttack, 1=LastStand, 2=MakeshiftBridges, 3=StaffOfficePlan`).
    ActivateCommandAbility {
        country: CountryId,
        army_id: u8,
        ability_id: u8,
    },
    /// M1 Map-Bound Construction: queue a physical building on a concrete `state_local_id` or `prov_local_id`.
    QueueMapConstruction {
        country: CountryId,
        /// `0=CIV, 1=MIL, 2=Synth, 3=Infra, 4=Radar, 5=StaticAA, 6=Airbase, 7=Fort(prov), 8=Railway(prov), 9=SupplyHub(prov)`.
        kind: u8,
        target_id: u16,
    },
    /// M2 Physical Airbases & Missions: rebase `wing_id` to friendly `base_state` and assign region & mission
    /// (`0=AirSup, 1=CAS, 2=LogisticsStrike, 3=AirRecon, 4=Interception, 5=StrategicBombing`).
    SetAirMission {
        country: CountryId,
        wing_id: u16,
        base_state: u16,
        region_id: u16,
        mission: u8,
    },
    /// M2 NSB Tank Designer: create/update a tank variant for `chassis_slot` (`0=Lt, 1=Med, 2=Hvy, 3=TD, 4=SPG`) spending real Army XP.
    DesignTankVariant {
        country: CountryId,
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
    /// M2 BBA Plane Designer: create/update an aircraft variant for `frame_slot` (`0=Fighter, 1=CAS, 2=TacBomber, 3=StratBomber`) spending real Air XP.
    DesignPlaneVariant {
        country: CountryId,
        frame_slot: u8,
        weapon_id: u8,
        engine_tier: u8,
        defense_mod: u8,
        range_mod: u8,
        mio_slot: u8,
    },
    /// M2 41-File MIO System: spend accumulated MIO Funds to unlock a trait along axis `0=Quality, 1=Production, 2=Reliability/Range`.
    UpgradeMioTrait {
        country: CountryId,
        mio_slot: u8,
        trait_axis: u8,
    },
    /// M2 Occupation & Garrisons: set national occupation law (`0..=7` matching Magna Europa `occupation_laws.txt`).
    SetOccupationLaw {
        country: CountryId,
        law_id: u8,
    },
    /// M2 Exact 4-Channel `NIntel` & Spy Agency: trigger espionage / cryptology op
    /// (`0=NoOp, 1=BuildSpyNetwork, 2=DecryptCipher, 3=InfiltrateArmy, 4=InfiltrateAir, 5=InfiltrateCiv, 6=CounterIntel`).
    LaunchIntelAction {
        country: CountryId,
        op_id: u8,
    },
    /// M3 Naval Warfare: assign naval mission (`0=Patrol, 1=StrikeForce, 2=ConvoyEscort, 3=ConvoyRaiding, 4=InvasionSupport`)
    /// & fleet weight on European sea zone `sea_zone_id (0..18)`.
    SetNavalMission {
        country: CountryId,
        sea_zone_id: u8,
        mission: u8,
        alloc_weight: f32,
    },
    /// M3 MtG Ship Designer: create/update ship hull variant (`0=DD, 1=CL, 2=BB, 3=CV, 4=SS`) spending Naval XP.
    DesignShipVariant {
        country: CountryId,
        hull_slot: u8,
        battery_id: u8,
        armor_id: u8,
        engine_tier: u8,
        special_id: u8,
    },
    /// M3 Sticky Naval Dockyard Queue: steer dockyard production focus (`0=Convoy, 1=DD, 2=CL, 3=BB, 4=CV, 5=SS`).
    SetDockyardFocus {
        country: CountryId,
        hull_slot: u8,
    },
    /// M3 Amphibious Invasion: prepare/launch naval invasion across `target_sea_zone` onto coastal port `target_port_prov`
    /// (requires `>=50%` Naval Dominance + Convoys + ME `10` divs/plan & `2` concurrent plan cap!).
    LaunchAmphibiousInvasion {
        country: CountryId,
        target_sea_zone: u8,
        target_port_prov: u16,
        num_divs: u8,
    },
    /// M3 Major-Power Native Mechanics & Staged Diplomacy (`0=NoOp, 1..=8`: GER MEFO/InnerCircle/Barbarossa,
    /// SOV Purge/MoveUrals/Order227, ENG ImperialConvoy/LendLease, ITA BoP, Neutral Trade).
    TriggerMajorDecision {
        country: CountryId,
        action_id: u8,
    },
    /// M3 10-Year Special Projects (`0=RadarMagnetron, 1=JetEngine, 2=FlameTank, 3=SnorkelSub, 4=V2Rocket, 5=AtomicProgram`).
    StartSpecialProject {
        country: CountryId,
        project_id: u8,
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
    pub country: CountryId,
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
    /// True if this is an exact friendly/spotted unit, false if decayed Fog-of-War memory ghost.
    pub is_confirmed: bool,
    pub last_seen_hours_ago: u16,
}

/// Active land battle view (only visible to participants or God view).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CombatView {
    pub defender_prov: u16,
    pub attacker_provs: Vec<u16>,
    pub attacker_country: CountryId,
    pub attacker_count: u8,
    pub defender_count: u8,
    pub progress: f32, // 0.0 (defender winning) .. 1.0 (attacker winning)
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
    pub ger_air_sup: f32, // 0.0 (POL green) .. 0.5 (contested) .. 1.0 (GER green)
    pub weather: u8,      // 0=Clear, 1=LightRain, 2=HeavyRain, 3=Mud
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
    pub winner: Option<CountryId>,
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
    /// Current controller per local province (`CountryId`).
    pub controllers: Vec<u8>,
    /// Visible flag per local province under selected perspective (0 = fog, 1 = visible).
    pub visible: Vec<u8>,
    /// Friendly supply level (0.0..=1.0) per province (0 in fog).
    pub supply_ratio: Vec<f32>,
    /// Decayed enemy belief strength per province (for AI Belief Heatmap visualization!).
    pub belief_enemy_strength: Vec<f32>,
    pub units: Vec<UnitView>,
    pub combats: Vec<CombatView>,
    pub air_regions: Vec<AirRegionView>,
}
