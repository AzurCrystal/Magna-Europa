//! Compiled Clausewitz v1.20.1 Typed Intermediate Representation (`CompiledScriptDb`).
//!
//! Zero string allocations or regexes in hot simulation loops:
//! every Tag, State, Focus, Decision, Idea, DynamicModifier, Event, Flag, Variable,
//! Character, Tech, and Equipment symbol is interned to a compact integer ID at compile time.

use crate::lexer::Op;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub type TagId = u16;
pub type StateIdx = u16;
pub type FocusId = u16;
pub type FocusTreeId = u16;
pub type DecisionId = u16;
pub type DecCatId = u16;
pub type IdeaId = u16;
pub type DynModId = u16;
pub type EventId = u16;
pub type SymId = u32;
pub type STrigId = u16;
pub type SEffId = u16;
pub type BopId = u16;
pub type AutonomyId = u16;
pub type AiPlanId = u16;
pub type TechId = u16;
pub type DoctrineId = u16;
pub type MioId = u16;
pub type SpId = u16;

pub const TAG_NONE: TagId = u16::MAX;
pub const SYM_NONE: SymId = u32::MAX;

pub const IDEO_DEMOCRATIC: u8 = 0;
pub const IDEO_FASCISM: u8 = 1;
pub const IDEO_COMMUNISM: u8 = 2;
pub const IDEO_NEUTRALITY: u8 = 3;

#[inline]
pub fn parse_ideology(s: &str) -> Option<u8> {
    match s.to_ascii_lowercase().as_str() {
        "democratic" => Some(IDEO_DEMOCRATIC),
        "fascism" => Some(IDEO_FASCISM),
        "communism" => Some(IDEO_COMMUNISM),
        "neutrality" => Some(IDEO_NEUTRALITY),
        _ => None,
    }
}

/// Compact YYYY.M.D date packed as `year * 10000 + month * 100 + day` for O(1) comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, Default)]
pub struct GameDate {
    pub year: u16,
    pub month: u8,
    pub day: u8,
}

impl GameDate {
    pub const START_1936: Self = Self {
        year: 1936,
        month: 1,
        day: 1,
    };

    pub fn parse(s: &str) -> Option<Self> {
        let mut it = s.trim().trim_matches('"').split('.');
        let year: u16 = it.next()?.parse().ok()?;
        let month: u8 = it.next().and_then(|x| x.parse().ok()).unwrap_or(1).clamp(1, 12);
        let day: u8 = it.next().and_then(|x| x.parse().ok()).unwrap_or(1).clamp(1, 31);
        Some(Self { year, month, day })
    }

    #[inline]
    pub fn packed(self) -> u32 {
        (self.year as u32) * 10_000 + (self.month as u32) * 100 + (self.day as u32)
    }

    /// Exact HOI4 calendar (NO leap years — HOI4 uses a fixed 365-day year!).
    pub fn from_days_since_1936(days: u32) -> Self {
        const MDAYS: [u32; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
        let year = 1936 + (days / 365) as u16;
        let mut rem = days % 365;
        let mut month = 1u8;
        for &md in &MDAYS {
            if rem < md {
                break;
            }
            rem -= md;
            month += 1;
        }
        Self {
            year,
            month,
            day: (rem + 1) as u8,
        }
    }

    pub fn days_since_1936(self) -> u32 {
        const MPREFIX: [u32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
        let y = self.year.saturating_sub(1936) as u32;
        let m = (self.month.saturating_sub(1) as usize).min(11);
        let d = self.day.saturating_sub(1) as u32;
        y * 365 + MPREFIX[m] + d
    }

    pub fn add_months(self, months: u16) -> Self {
        const MDAYS: [u8; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
        let total_m = (self.year as u32) * 12 + (self.month.saturating_sub(1) as u32) + (months as u32);
        let y = (total_m / 12) as u16;
        let m = ((total_m % 12) + 1) as u8;
        let d = self.day.min(MDAYS[(m - 1) as usize]).max(1);
        Self { year: y, month: m, day: d }
    }
}

/// Reference to a country tag or scope keyword inside IR instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TagRef {
    Fixed(TagId),
    Root,
    From(u8), // 1 = FROM, 2 = FROM.FROM, ...
    Prev(u8), // 1 = PREV, 2 = PREV.PREV, ...
    This,
    Overlord,
    FactionLeader,
    Owner,
    Controller,
    EventTarget(SymId),
    Var(SymId),
    /// Dynamic macro parameter `$PARAM$` resolved from current call frame!
    Param(SymId),
}

/// Reference to a state ID (fixed mod state ID or dynamic scope/var/param).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StateRef {
    FixedModId(u32),
    This,
    From(u8),
    Prev(u8),
    Capital,
    EventTarget(SymId),
    Var(SymId),
    Param(SymId),
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum NumExpr {
    Const(f32),
    Var(VarRef),
    Param(SymId),
    Random,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VarRef {
    pub scope: Option<TagRef>,
    pub name: SymId,
    pub is_global: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScopeSel {
    Tag(TagRef),
    State(StateRef),
    CapitalScope,
    Owner,
    Controller,
    Overlord,
    FactionLeader,
    Root,
    From(u8),
    Prev(u8),
    This,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantKind {
    AnyCountry,
    AllCountry,
    AnyOtherCountry,
    AllOtherCountry,
    AnyNeighborCountry,
    AnyHomeAreaNeighborCountry,
    AllNeighborCountry,
    AnyAlliedCountry,
    AllAlliedCountry,
    AnyEnemyCountry,
    AllEnemyCountry,
    AnySubjectCountry,
    AllSubjectCountry,
    AnyCountryWithOriginalTag(TagRef),
    AnyOtherCountryWithOriginalTag(TagRef),
    AnyOwnedState,
    AllOwnedState,
    AnyControlledState,
    AllControlledState,
    AnyCoreState,
    AllCoreState,
    AnyState,
    AllState,
    AnyNeighborState,
    AllNeighborState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EffIterKind {
    EveryCountry,
    RandomCountry,
    EveryOtherCountry,
    RandomOtherCountry,
    EveryNeighborCountry,
    RandomNeighborCountry,
    EveryAlliedCountry,
    EveryEnemyCountry,
    EverySubjectCountry,
    EveryFactionMember,
    EveryCountryWithOriginalTag(TagRef),
    EveryOwnedState,
    RandomOwnedState,
    RandomOwnedControlledState,
    EveryControlledState,
    RandomControlledState,
    EveryCoreState,
    RandomCoreState,
    EveryState,
    RandomState,
    EveryNeighborState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlagScope {
    Country,
    Global,
    State,
    Character,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FacKind {
    All,
    Military,
    Civilian,
    Naval,
    ControlledStates,
    OwnedStates,
    OccupiedStates,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BuildingKind {
    IndustrialComplex,
    ArmsFactory,
    Dockyard,
    Infrastructure,
    SyntheticRefinery,
    FuelSilo,
    AirBase,
    RadarStation,
    AntiAir,
    Bunker,
    CoastalBunker,
    NavalBase,
    SupplyNode,
    NuclearReactor,
    RocketSite,
    LandFacility,
    AirFacility,
    NavalFacility,
    NuclearFacility,
    Other(SymId),
}

impl BuildingKind {
    pub fn parse(s: &str, sym: SymId) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "industrial_complex" => Self::IndustrialComplex,
            "arms_factory" => Self::ArmsFactory,
            "dockyard" => Self::Dockyard,
            "infrastructure" => Self::Infrastructure,
            "synthetic_refinery" => Self::SyntheticRefinery,
            "fuel_silo" => Self::FuelSilo,
            "air_base" => Self::AirBase,
            "radar_station" => Self::RadarStation,
            "anti_air_building" => Self::AntiAir,
            "bunker" => Self::Bunker,
            "coastal_bunker" => Self::CoastalBunker,
            "naval_base" => Self::NavalBase,
            "supply_node" => Self::SupplyNode,
            "nuclear_reactor" => Self::NuclearReactor,
            "rocket_site" => Self::RocketSite,
            "land_facility" => Self::LandFacility,
            "air_facility" => Self::AirFacility,
            "naval_facility" => Self::NavalFacility,
            "nuclear_facility" => Self::NuclearFacility,
            _ => Self::Other(sym),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResourceKind {
    Oil = 0,
    Steel = 1,
    Aluminium = 2,
    Tungsten = 3,
    Chromium = 4,
    Rubber = 5,
    Coal = 6,
}

impl ResourceKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "oil" => Some(Self::Oil),
            "steel" => Some(Self::Steel),
            "aluminium" | "aluminum" => Some(Self::Aluminium),
            "tungsten" => Some(Self::Tungsten),
            "chromium" => Some(Self::Chromium),
            "rubber" => Some(Self::Rubber),
            "coal" => Some(Self::Coal),
            _ => None,
        }
    }
}

/// Typed Trigger IR instruction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TriggerNode {
    Always(bool),
    And(Vec<TriggerNode>),
    Or(Vec<TriggerNode>),
    Not(Vec<TriggerNode>),
    If {
        limit: Vec<TriggerNode>,
        then_body: Vec<TriggerNode>,
        else_ifs: Vec<(Vec<TriggerNode>, Vec<TriggerNode>)>,
        else_body: Vec<TriggerNode>,
    },
    CountTriggers { amount: u16, body: Vec<TriggerNode> },
    Scope(ScopeSel, Vec<TriggerNode>),
    Quantifier { kind: QuantKind, body: Vec<TriggerNode> },
    CallScripted { id: STrigId, params: Vec<(SymId, SymId)> },
    Tag(TagRef),
    OriginalTag(TagRef),
    Exists(bool),
    CountryExists(TagRef),
    IsMajor(bool),
    IsAi(bool),
    IsHistoricalFocusOn(bool),
    HasDlc(SymId),
    HasGameRule { rule: SymId, option: SymId },
    Date { op: Op, date: GameDate },
    Threat { op: Op, val: f32 },
    HasGovernment(u8),
    HasGovernmentSameAs(TagRef),
    HasFocusTree(SymId),
    HasAllowedIdeaWithTraits(SymId),
    NotAlreadyHiredExceptAs(SymId),
    PartyPopularity { ideo: u8, op: Op, val: f32 },
    HasStability(Op, f32),
    HasWarSupport(Op, f32),
    HasPp(Op, f32),
    HasCp(Op, f32),
    HasArmyXp(Op, f32),
    HasNavyXp(Op, f32),
    HasAirXp(Op, f32),
    HasCompletedFocus(SymId),
    FocusProgress { focus: SymId, op: Op, val: f32 },
    HasIdea(SymId),
    HasDynamicModifier(SymId),
    HasDecision(SymId),
    HasActiveMission(SymId),
    HasFlag { scope: FlagScope, flag: SymId, days_op: Option<(Op, i32)>, val_op: Option<(Op, f32)> },
    HasVariable(VarRef),
    CheckVariable { lhs: VarRef, op: Op, rhs: NumExpr },
    IsInArray { array: SymId, val: NumExpr },
    HasWar(bool),
    HasWarWith(TagRef),
    HasOffensiveWar(bool),
    HasOffensiveWarWith(TagRef),
    HasDefensiveWar(bool),
    HasDefensiveWarWith(TagRef),
    HasWarTogetherWith(TagRef),
    HasWarWithMajor(bool),
    HasCivilWar(bool),
    HasCapitulated(bool),
    SurrenderProgress(Op, f32),
    IsInFaction(bool),
    IsInFactionWith(TagRef),
    IsFactionLeader(bool),
    IsSubject(bool),
    IsSubjectOf(TagRef),
    HasAutonomyState(SymId),
    HasGuaranteed(TagRef),
    IsGuaranteedBy(TagRef),
    HasNapWith(TagRef),
    HasMilAccessTo(TagRef),
    HasWargoalAgainst(TagRef),
    HasOpinion { target: TagRef, op: Op, val: f32 },
    IsNeighborOf(TagRef),
    StateIs(StateRef),
    OwnsState(StateRef),
    ControlsState(StateRef),
    IsOwnedBy(TagRef),
    IsControlledBy(TagRef),
    IsOwnedAndControlledBy(TagRef),
    IsFullyControlledBy(TagRef),
    HasFullControlOfState(StateRef),
    IsCoreOf(TagRef),
    IsClaimedBy(TagRef),
    IsDemilitarizedZone(bool),
    IsCoastal(bool),
    IsCapital(bool),
    NumFactories { kind: FacKind, op: Op, val: f32 },
    NumDivisions(Op, f32),
    HasArmyManpower(Op, f32),
    HasManpower(Op, f32),
    HasTech(SymId),
    HasDoctrine(SymId),
    HasCharacter(SymId),
    HasTrait(SymId),
    HasCosmeticTag(SymId),
    HasIntelligenceAgency(bool),
    HasDoneAgencyUpgrade(SymId),
    HasCollaboration { target: TagRef, op: Op, val: f32 },
    HasPowerBalance(SymId),
    PowerBalanceValue { id: SymId, op: Op, val: f32 },
    IsPowerBalanceInRange { id: SymId, range: SymId },
    StrengthRatio { tag: TagRef, op: Op, val: NumExpr },
    IcRatio { tag: TagRef, op: Op, val: f32 },
    HasEquipment { eq: SymId, op: Op, val: NumExpr },
    FreeBuildingSlots { building: BuildingKind, op: Op, val: f32 },
    StateBuildingLevel { building: BuildingKind, op: Op, val: f32 },
    StateCompliance(Op, f32),
    StateResistance(Op, f32),
    StatePopulation(Op, f32),
    HasResources { res: ResourceKind, op: Op, val: f32, in_country: bool },
    AmountResearchSlots(Op, f32),
    HasIdeaWithTrait(SymId),
    HasCountryLeader { name: Option<SymId>, character: Option<SymId>, ruling_only: bool },
    HasOpinionModifier { target: TagRef, modifier: SymId },
    HasPowerBalanceModifier(SymId),
    IsOnContinent(u8),
    IsGovernmentInExile(bool),
    ManpowerPerMilitaryFactory(Op, f32),
    NavalStrengthComparison { other: TagRef, op: Op, val: f32 },
    RegionIs(u16),
    HasResistance(bool),
    IsInHomeArea(bool),
    IsJustifyingWargoalAgainst(TagRef),
    HasVolunteersAmountFrom { tag: TagRef, op: Op, val: f32 },
    HasElections(bool),
    EnemiesStrengthRatio(Op, f32),
    DivisionsInState { state: StateRef, op: Op, val: f32 },
    CanConstructBuilding(BuildingKind),
    HasAddedTensionAmount(Op, f32),
    HasStateCategory(SymId),
    ControlsProvince(u32),
    NumOfOperatives(Op, f32),
    HasEventTarget(SymId),
    NumSubjects(Op, f32),
    HasSubject(TagRef),
    IsPowerBalanceSideActive { id: SymId, side: SymId },
    IsIslandState(bool),
    HasShineEffectOnFocus(SymId),
    HasRelationModifier { target: TagRef, modifier: SymId },
    HasFuel(Op, f32),
    AmountTakenIdeas { slot: IdeaSlot, op: Op, val: f32 },
    HasCountryLeaderWithTrait(SymId),
    IsSpecialProjectCompleted(SymId),
    IsResearchingTechnology(SymId),
    StateImpassable(bool),
    PoliticalPowerDaily(Op, f32),
    FuelRatio(Op, f32),
    LongestWarLength(Op, f32),
    WarSupportPenalty { kind: u8, op: Op, val: f32 }, // 0=bombing, 1=convoys, 2=casualties
    HasCoreOccupationModifier { tag: TagRef, modifier: SymId },
    AnyProvinceBuildingLevel { building: BuildingKind, op: Op, val: f32 },
    ScopeArrayQuantifier { is_all: bool, array_scope: Option<TagRef>, array_sym: SymId, body: Vec<TriggerNode> },
    AnyWarScore(Op, f32),
    WarLengthWith { tag: TagRef, op: Op, months: f32 },
    CasualtiesInflictedBy { opponent: TagRef, op: Op, thousands: f32 },
    CanBeCountryLeader(SymId),
    HasLegitimacy(Op, f32),
    IsHostingExile(bool),
    OriginalResearchSlots(Op, f32),
    HasDeployedAirForceSize { role_filter: Option<u8>, op: Op, size: f32 }, // role_filter: None=all, Some(0)=fighter, Some(1)=cas, Some(2)=bomber
    TriggerTempVarOp { kind: VarOpKind, var: SymId, rhs: NumExpr },
    HasCompletedGoal(SymId),
    HasResourcesInCollection { resource: u8, op: Op, amount: f32 },
    GivesMilitaryAccessTo(TagRef),
    CanResearch(SymId),
    ConvoyThreat(Op, f32),
    EnergyRatio(Op, f32),
    EstimatedIntelMaxArmor(Op, f32),
    Casualties { op: Op, val: f32, is_k: bool },
    HasNavySize { op: Op, val: f32 },
    StockpileRatio { op: Op, val: f32 },
    CompareAutonomy { op: Op, val: f32, is_ratio: bool },
    IsEmbargoedBy(TagRef),
    IsEmbargoing(TagRef),
    HasRule(SymId),
    IsInTechSharingGroup(Option<SymId>),
    IsSpResearching(SymId),
    AgencyUpgradeNum(Op, f32),
    HasMio(SymId),
    HasMioSize { mio: SymId, op: Op, val: f32 },
    HasTechBonus(SymId),
    CoreResistance(Op, f32),
    OwnsAnyStateOf(Vec<StateRef>),
    HasCountryLeaderIdeology(u8),
    IsCharacter(SymId),
    IsCountryLeader(bool),
    HasBorderWar(bool),
    HasBorderWarWith(TagRef),
    DivisionsInBorderState { op: Op, val: f32 },
    DistanceTo { target: StateRef, op: Op, val: f32 },
    ValueArrayQuantifier {
        is_all: bool,
        array_scope: Option<TagRef>,
        array_sym: SymId,
        val_var: SymId,
        idx_var: SymId,
        body: Vec<TriggerNode>,
    },
    IsDynamicCountry(bool),
    CosmeticTrue,
    Unimplemented(SymId),
}

/// Typed Effect IR instruction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum EffectNode {
    If {
        limit: Vec<TriggerNode>,
        then_body: Vec<EffectNode>,
        else_ifs: Vec<(Vec<TriggerNode>, Vec<EffectNode>)>,
        else_body: Vec<EffectNode>,
    },
    Scope(ScopeSel, Vec<EffectNode>),
    Iterate {
        kind: EffIterKind,
        limit: Vec<TriggerNode>,
        body: Vec<EffectNode>,
        random_select: u16,
    },
    Random {
        chance: f32,
        body: Vec<EffectNode>,
    },
    RandomList {
        entries: Vec<(WeightIr, Vec<TriggerNode>, Vec<EffectNode>)>,
    },
    WhileLoop {
        limit: Vec<TriggerNode>,
        body: Vec<EffectNode>,
    },
    ForEachLoop {
        array: SymId,
        val_var: SymId,
        idx_var: SymId,
        body: Vec<EffectNode>,
    },
    ForEachScopeLoop {
        array: SymId,
        body: Vec<EffectNode>,
    },
    CallScripted {
        id: SEffId,
        params: Vec<(SymId, SymId)>,
    },
    SaveEventTarget { name: SymId, global: bool },
    // Territory & State
    TransferState(StateRef),
    TransferStateTo(TagRef),
    SetStateOwner(StateRef),
    SetStateController(StateRef),
    SetStateControllerTo(TagRef),
    AnnexCountry { target: TagRef, transfer_troops: bool },
    Release { target: TagRef, puppet: bool },
    AddCoreOf(TagRef),
    RemoveCoreOf(TagRef),
    AddStateCore(StateRef),
    RemoveStateCore(StateRef),
    AddClaimBy(TagRef),
    RemoveClaimBy(TagRef),
    AddStateClaim(StateRef),
    RemoveStateClaim(StateRef),
    SetDemilitarizedZone(bool),
    SetCapital(StateRef),
    AddVictoryPoints { province: u32, value: f32 },
    AddCompliance(f32),
    AddResistance(f32),
    SetCompliance(f32),
    SetResistance(f32),
    AddExtraBuildingSlots(i16),
    AddBuilding { kind: BuildingKind, level: i16, instant: bool, province: Option<u32> },
    SetBuildingLevel { kind: BuildingKind, level: u8 },
    RemoveBuilding { kind: BuildingKind, level: i16 },
    AddResource { res: ResourceKind, amount: f32, state: Option<StateRef> },
    BuildRailway { level: u8, path: Vec<u32>, start_state: Option<StateRef>, target_state: Option<StateRef> },
    AddOffsiteBuilding { kind: BuildingKind, level: i16 },
    // Diplomacy, Wars, Factions, Subjects, Civil Wars
    DeclareWarOn { target: TagRef, wargoal: SymId },
    CreateWargoal { target: TagRef, wargoal: SymId, expire_days: u16 },
    AddToWar { targeted_alliance: TagRef, enemy: TagRef },
    WhitePeace(TagRef),
    CreateFaction { name: SymId },
    AddToFaction(TagRef),
    RemoveFromFaction(TagRef),
    LeaveFaction,
    DismantleFaction,
    SetFactionLeader,
    GiveGuarantee(TagRef),
    DiplomaticRelation { country: TagRef, relation: SymId, active: bool },
    GiveMilitaryAccess(TagRef),
    AddOpinion { target: TagRef, modifier: SymId, value: i16 },
    AddThreat(f32),
    Puppet(TagRef),
    SetAutonomy { target: TagRef, autonomy_state: SymId, end_wars: bool },
    EndPuppet(TagRef),
    AddAutonomyScore(f32),
    StartCivilWar { ideology: u8, size: f32, states: Vec<u32> },
    SetMajor(bool),
    SendEquipment { target: TagRef, eq_type: SymId, amount: f32 },
    // Politics, Ideas, Dynamic Modifiers, Characters
    AddIdeas(Vec<SymId>),
    RemoveIdeas(Vec<SymId>),
    SwapIdeas { remove: SymId, add: SymId },
    AddTimedIdea { idea: SymId, days: u16 },
    ModifyTimedIdea { idea: SymId, days: i16 },
    AddDynamicModifier { modifier: SymId, scope: Option<TagRef>, days: Option<u16> },
    RemoveDynamicModifier { modifier: SymId, scope: Option<TagRef> },
    ActivateAdvisor(SymId),
    DeactivateAdvisor(SymId),
    RecruitCharacter(SymId),
    PromoteCharacter(SymId),
    RetireCharacter(SymId),
    SetPolitics {
        ruling_party: Option<u8>,
        elections_allowed: Option<bool>,
        last_election: Option<GameDate>,
        election_frequency: Option<u16>,
    },
    SetPopularities([f32; 4]),
    AddPopularity { ideo: u8, amount: f32 },
    AddPp(f32),
    AddStability(f32),
    SetStability(f32),
    AddWarSupport(f32),
    SetWarSupport(f32),
    SetResearchSlots(u8),
    SetConvoys(u32),
    AddCp(f32),
    AddArmyXp(f32),
    AddNavyXp(f32),
    AddAirXp(f32),
    AddManpower(f32),
    AddFuel(f32),
    AddEquipmentToStockpile { eq_type: SymId, amount: f32, producer: Option<TagRef> },
    // Focus, Decisions, Missions, Events, Flags, Variables, Arrays, BoP, Tech, OOB, Intel
    CompleteNationalFocus(SymId),
    UnlockNationalFocus(SymId),
    UncompleteNationalFocus(SymId),
    ActivateShineOnFocus(SymId),
    DeactivateShineOnFocus(SymId),
    LoadFocusTree { tree: SymId, keep_completed: bool },
    FireEvent { id: SymId, kind: u8, days: NumExpr, hours: u16, random_days: NumExpr },
    ActivateDecision(SymId),
    ActivateTargetedDecision { target: TagRef, decision: SymId },
    RemoveTargetedDecision { target: TagRef, decision: SymId },
    ActivateMission(SymId),
    RemoveDecision(SymId),
    RemoveMission(SymId),
    AddDaysMissionTimeout { mission: SymId, days: i16 },
    SetFlag { scope: FlagScope, flag: SymId, days: Option<u16>, value: Option<f32> },
    ClrFlag { scope: FlagScope, flag: SymId },
    ModifyFlag { scope: FlagScope, flag: SymId, value_add: f32 },
    VarOp { kind: VarOpKind, var: VarRef, rhs: NumExpr, clamp_min: Option<f32>, clamp_max: Option<f32> },
    ClearVar(VarRef),
    AddToArray { scope: Option<TagRef>, array: SymId, val: NumExpr },
    RemoveFromArray { scope: Option<TagRef>, array: SymId, val: NumExpr },
    ClearArray(SymId),
    SetPowerBalance { id: SymId, set_value: Option<f32> },
    AddPowerBalanceValue { id: SymId, value: f32 },
    RemovePowerBalance(SymId),
    AddResearchSlot(i8),
    AddTechBonus { category: SymId, bonus: f32, uses: u8 },
    SetTechnology(Vec<(SymId, u8)>),
    AddDoctrineCostReduction { category: SymId, reduction: f32, uses: u8 },
    AddBreakthroughProgress { spec: SymId, value: f32 },
    AddMioFunds { mio: SymId, amount: f32 },
    AddMioSize { mio: SymId, amount: i8 },
    LoadOob(SymId),
    CreateIntelligenceAgency,
    AddCollaboration { target: TagRef, value: f32 },
    AddAiStrategy { stype: SymId, id: TagRef, value: i16 },
    SetCosmeticTag(SymId),
    DropCosmeticTag,
    RetireCountryLeader,
    RemoveOpinionModifier { target: TagRef, modifier: SymId },
    AddPowerBalanceModifier { id: SymId, modifier: SymId },
    RemovePowerBalanceModifier { id: SymId, modifier: SymId },
    RecallVolunteersFrom(TagRef),
    ClampTempVar { var: SymId, min: Option<f32>, max: Option<f32> },
    RandomizeTempVar { var: SymId, min: f32, max: f32 },
    ClearEventTarget { name: SymId, global: bool },
    SetDoctrine(SymId),
    CreateCountryLeader(SymId),
    CreateUnit { state: Option<StateRef>, count: u8 },
    DamageBuilding { kind: BuildingKind, amount: f32 },
    CompleteSpecialProject(SymId),
    CreateDynamicCountry {
        original_tag: TagRef,
        copy_tag: Option<TagRef>,
        reserve: bool,
        body: Vec<EffectNode>,
    },
    AddCivilWarTarget(TagRef),
    InheritTechnology(TagRef),
    SetPoliticalParty { ideo: u8, popularity: f32 },
    SetTempVarRandom { var: SymId, min: NumExpr, max: NumExpr },
    AddLegitimacy(f32),
    AddResistanceTarget(f32),
    AddStateModifier(Vec<ModEntry>),
    SetStateCategory { cat_sym: SymId, max_slots: u8 },
    SetEmbargo { target: TagRef, active: bool },
    SetRule { rule: SymId, active: bool },
    AddToTechSharingGroup(SymId),
    UpgradeIntelAgency(SymId),
    AddDecryption { target: TagRef, amount: f32 },
    AddIntel { target: TagRef, amount: f32 },
    AddDaysRemove { dec: SymId, days: i16 },
    ForLoop { var: SymId, start: NumExpr, end: NumExpr, step: NumExpr, body: Vec<EffectNode> },
    HoldElection,
    SetFuelRatio(f32),
    TransferUnitsFraction { target: TagRef, ratio: f32 },
    DeleteUnits,
    AddNuclearBombs(i16),
    SetResourceRights { state: Option<StateRef>, receiver: Option<TagRef> },
    AddMioResearchBonus { mio: Option<SymId>, bonus: f32 },
    SetProvinceController(u32),
    ResizeArray { array: SymId, size: NumExpr, value: NumExpr },
    CosmeticNoOp,
    Unimplemented(SymId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VarOpKind {
    Set,
    Add,
    Sub,
    Mul,
    Div,
    Clamp,
    Round,
    SetTemp,
    AddTemp,
    SubTemp,
    MulTemp,
    DivTemp,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightModIr {
    pub factor: Option<f32>,
    pub add: Option<f32>,
    pub trigger: Vec<TriggerNode>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct WeightIr {
    pub base: f32,
    pub modifiers: Vec<WeightModIr>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum ModVal {
    Const(f32),
    Var(SymId),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModEntry {
    pub key: SymId,
    pub val: ModVal,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetedModEntry {
    pub target: TagRef,
    pub mods: Vec<ModEntry>,
}

// ---- Domain Definitions ----

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledFocus {
    pub id: FocusId,
    pub sym: SymId,
    pub name: String,
    pub tree_id: FocusTreeId,
    pub cost_days: u16, // HOI4 exact: cost * 7 days!
    pub available_if_capitulated: bool,
    pub x: i16,
    pub y: i16,
    /// Outer Vec = AND across prerequisite blocks; Inner Vec = OR within each prerequisite block!
    pub prereq_groups: Vec<Vec<SymId>>,
    pub mutually_exclusive: Vec<SymId>,
    pub allow_branch: Vec<TriggerNode>,
    pub available: Vec<TriggerNode>,
    pub bypass: Vec<TriggerNode>,
    pub cancel: Vec<TriggerNode>,
    pub select_effect: Vec<EffectNode>,
    pub completion_reward: Vec<EffectNode>,
    pub ai_will_do: WeightIr,
    /// HOI4 historical focus trigger (`historical_ai = { ... }`): checked in historical mode for `ai_national_focuses`!
    pub historical_ai: Vec<TriggerNode>,
    /// Compiler-synthesized dense IR semantic features `[32]` for M5 Pointer RL!
    pub ir_feat: [f32; 32],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledFocusTree {
    pub id: FocusTreeId,
    pub sym: SymId,
    pub name: String,
    pub is_default: bool,
    pub country_weight: WeightIr,
    pub focus_ids: Vec<FocusId>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledDecCat {
    pub id: DecCatId,
    pub sym: SymId,
    pub priority: i16,
    pub allowed: Vec<TriggerNode>,
    pub visible: Vec<TriggerNode>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledDecision {
    pub id: DecisionId,
    pub sym: SymId,
    pub name: String,
    pub cat_id: DecCatId,
    pub cost_pp: f32,
    pub cost_pp_var: Option<VarRef>,
    pub days_remove: u16,
    pub days_remove_var: Option<VarRef>,
    pub days_re_enable: u16,
    pub days_re_enable_var: Option<VarRef>,
    pub days_mission_timeout: u16,
    pub days_mission_timeout_var: Option<VarRef>,
    pub is_mission: bool,
    pub selectable_mission: bool,
    pub cancel_if_not_visible: bool,
    pub is_good: bool,
    pub fire_only_once: bool,
    pub is_targeted: bool,
    pub target_non_existing: bool,
    pub target_array: Option<(Option<TagRef>, SymId)>,
    pub targets: Vec<TagRef>,
    pub target_root_trigger: Vec<TriggerNode>,
    pub target_trigger: Vec<TriggerNode>,
    pub allowed: Vec<TriggerNode>,
    pub visible: Vec<TriggerNode>,
    pub available: Vec<TriggerNode>,
    pub activation: Vec<TriggerNode>,
    pub cancel_trigger: Vec<TriggerNode>,
    pub complete_effect: Vec<EffectNode>,
    pub remove_effect: Vec<EffectNode>,
    pub timeout_effect: Vec<EffectNode>,
    pub cancel_effect: Vec<EffectNode>,
    pub modifier: Vec<ModEntry>,
    pub ai_will_do: WeightIr,
    pub ir_feat: [f32; 32],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IdeaSlot {
    CountrySpirit,
    EconomyLaw,
    TradeLaw,
    ConscriptionLaw,
    PoliticalAdvisor,
    TankManufacturer,
    NavalManufacturer,
    AircraftManufacturer,
    MaterielManufacturer,
    IndustrialConcern,
    Theorist,
    ArmyChief,
    NavyChief,
    AirChief,
    HighCommand,
    Hidden,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledIdea {
    pub id: IdeaId,
    pub sym: SymId,
    pub name: String,
    pub slot: IdeaSlot,
    pub cost_pp: f32,
    pub removal_cost: f32,
    pub level: u8,
    pub is_default: bool,
    pub allowed: Vec<TriggerNode>,
    pub visible: Vec<TriggerNode>,
    pub available: Vec<TriggerNode>,
    pub cancel: Vec<TriggerNode>,
    pub modifier: Vec<ModEntry>,
    pub targeted_modifiers: Vec<TargetedModEntry>,
    pub on_add: Vec<EffectNode>,
    pub on_remove: Vec<EffectNode>,
    pub traits: Vec<SymId>,
    pub ai_will_do: WeightIr,
    pub ir_feat: [f32; 32],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledDynMod {
    pub id: DynModId,
    pub sym: SymId,
    pub name: String,
    pub enable: Vec<TriggerNode>,
    pub remove_trigger: Vec<TriggerNode>,
    pub modifier: Vec<ModEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledEventOption {
    pub name: String,
    pub trigger: Vec<TriggerNode>,
    pub ai_chance: WeightIr,
    pub effects: Vec<EffectNode>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledEvent {
    pub id: EventId,
    pub sym: SymId,
    pub name: String,
    pub kind: u8, // 0=country, 1=news, 2=state, 3=unit_leader
    pub is_triggered_only: bool,
    pub fire_only_once: bool,
    pub hidden: bool,
    pub trigger: Vec<TriggerNode>,
    pub mtth_days: f32,
    pub mtth_mods: Vec<WeightModIr>,
    pub immediate: Vec<EffectNode>,
    pub options: Vec<CompiledEventOption>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CompiledOnAction {
    pub effects: Vec<Vec<EffectNode>>,
    /// Separate `random_events = { ... }` groups per HOI4 semantics (each group filters by `ev.trigger` before rolling!).
    pub random_event_groups: Vec<Vec<(u32, SymId)>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledAiPlan {
    pub id: AiPlanId,
    pub name: String,
    pub is_historical: bool,
    pub allowed: Vec<TriggerNode>,
    pub enable: Vec<TriggerNode>,
    pub abort: Vec<TriggerNode>,
    pub ai_national_focuses: Vec<SymId>,
    pub focus_factors: Vec<(SymId, f32)>,
    pub ideas: Vec<(SymId, f32)>,
    pub research: Vec<(SymId, f32)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledAiStrategy {
    pub name: String,
    pub allowed: Vec<TriggerNode>,
    pub enable: Vec<TriggerNode>,
    pub abort: Vec<TriggerNode>,
    pub actions: Vec<(SymId, TagRef, i16)>, // (type, id_tag_or_sym, value)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledBopRange {
    pub sym: SymId,
    pub min: f32,
    pub max: f32,
    pub modifier: Vec<ModEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledBop {
    pub id: BopId,
    pub sym: SymId,
    pub initial_value: f32,
    pub ranges: Vec<CompiledBopRange>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledAutonomy {
    pub id: AutonomyId,
    pub sym: SymId,
    pub name: String,
    pub min_freedom_level: f32,
    pub cic_to_overlord: f32,
    pub mic_to_overlord: f32,
    pub manpower_to_overlord: f32,
    pub modifier: Vec<ModEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledStateInit {
    pub mod_state_id: u32,
    pub name: String,
    pub owner: TagId,
    pub cores: Vec<TagId>,
    pub claims: Vec<TagId>,
    pub manpower: u32,
    pub max_slots: u8,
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
    pub resources: [f32; 7], // oil, steel, al, tung, chr, rub, coal
    pub provinces: Vec<u32>,
    pub vps: Vec<(u32, u16)>,
    pub prov_bunkers: Vec<(u32, u8)>,
    pub prov_coastal_bunkers: Vec<(u32, u8)>,
    pub prov_naval_bases: Vec<(u32, u8)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledCountryHistory {
    pub tag: TagId,
    pub capital_state_id: u32,
    pub research_slots: u8,
    pub stability: f32,
    pub war_support: f32,
    pub convoys: u32,
    pub starting_train_buffer: f32,
    pub oob: Option<SymId>,
    pub air_oob: Option<SymId>,
    pub naval_oob: Option<SymId>,
    pub init_effects: Vec<EffectNode>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledOobUnit {
    pub name: String,
    pub template: String,
    pub location_prov: u32,
    pub start_exp: f32,
    pub start_eq: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledAirOobWing {
    pub state_id: u32,
    pub equip_type: String,
    pub amount: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledNavalOobShip {
    pub hull_class: u8, // 0=DD, 1=CL, 2=CA, 3=BB/BC, 4=SS, 5=CV
    pub count: u16,
    pub base_prov: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CompiledOob {
    pub name: String,
    pub land_units: Vec<CompiledOobUnit>,
    pub air_wings: Vec<CompiledAirOobWing>,
    pub ships: Vec<CompiledNavalOobShip>,
    pub has_pride_of_the_fleet: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledScriptedTrigger {
    pub id: STrigId,
    pub name: String,
    pub body: Vec<TriggerNode>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledScriptedEffect {
    pub id: SEffId,
    pub name: String,
    pub body: Vec<EffectNode>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledCharLeader {
    pub ideo: u8,
    pub traits: Vec<SymId>,
    pub modifier: Vec<ModEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledTagAlias {
    pub alias_tag: TagId,
    pub original_tag: Option<TagId>,
    pub var_ref: Option<VarRef>,
    pub flag_any: Vec<SymId>,
    pub cosmetic_tag: Option<SymId>,
    pub focus_tree_sym: Option<SymId>,
    pub ruling_party: Option<u8>,
    pub fallback: Option<TagId>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledLandmark {
    pub sym: SymId,
    pub state_idx: StateIdx,
    pub enable_for_controllers: Vec<TagId>,
    pub modifier: Vec<ModEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledFactionGoal {
    pub sym: SymId,
    pub name: String,
    pub visible: Vec<TriggerNode>,
    pub cancel: Vec<TriggerNode>,
    pub completed: Vec<TriggerNode>,
    pub complete_effect: Vec<EffectNode>,
}

/// Native compiled HOI4 v1.20.1 Technology (`common/technologies/*.txt`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledTech {
    pub id: TechId,
    pub sym: SymId,
    pub name: String,
    pub research_cost: f32,
    pub start_year: u16,
    pub researchable: bool,
    /// `0=industry, 1=electronics, 2=infantry/art/support, 3=armor, 4=air, 5=naval, 6=other`
    pub folder_kind: u8,
    /// Production line index `0..7` upgraded on completion (for retention drop), or `-1`.
    pub prod_line: i8,
    /// AND across outer groups, OR within each inner group (inverted from `path = { leads_to_tech }` + `dependencies`).
    pub prereq_groups: Vec<Vec<SymId>>,
    /// Symmetric `XOR = { ... }` exclusions (e.g. `concentrated_industry` <-> `dispersed_industry`).
    pub mutually_exclusive: Vec<SymId>,
    pub categories: Vec<SymId>,
    /// `0=land, 1=naval, 2=air, 3=nuclear` breakthrough specializations.
    pub specializations: Vec<u8>,
    pub allow: Vec<TriggerNode>,
    pub allow_branch: Vec<TriggerNode>,
    pub modifier: Vec<ModEntry>,
    /// Derived combat/air/intel bonuses from subunit blocks & unlocked equipment tiers:
    /// `[0]=soft, [1]=hard, [2]=def, [3]=bt, [4]=armor, [5]=pierce, [6]=fighter, [7]=cas, [8]=aa_mit, [9]=radar_intel`.
    pub combat_bonuses: [f32; 10],
    pub synth_oil_add: f32,
    pub synth_rubber_add: f32,
    pub on_research_complete: Vec<EffectNode>,
    pub ai_will_do: WeightIr,
    pub ir_feat: [f32; 32],
}

/// Native compiled HOI4 v1.20.1 Grand Doctrine or Subdoctrine (`common/doctrines/**/*.txt`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledDoctrine {
    pub id: DoctrineId,
    pub sym: SymId,
    pub name: String,
    pub is_grand: bool,
    /// `0=land, 1=air, 2=sea, 3=special_forces`
    pub folder: u8,
    pub track: SymId,
    pub xp_cost: f32,
    /// `0=army, 1=air, 2=navy`
    pub xp_type: u8,
    pub available: Vec<TriggerNode>,
    pub modifier: Vec<ModEntry>,
    pub combat_bonuses: [f32; 10],
    pub effect: Vec<EffectNode>,
    pub ai_will_do: WeightIr,
    pub ir_feat: [f32; 32],
}

/// Native compiled HOI4 v1.20.1 Military Industrial Organization (`common/military_industrial_organization/organizations/*.txt`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledMio {
    pub id: MioId,
    pub sym: SymId,
    pub name: String,
    /// `0=tank, 1=infantry/materiel, 2=air, 3=naval`
    pub equip_class: u8,
    pub allowed: Vec<TriggerNode>,
    pub visible: Vec<TriggerNode>,
    pub available: Vec<TriggerNode>,
    pub research_categories: Vec<SymId>,
    pub research_bonus: f32,
    pub prod_cap_per_size: f32,
    pub stat_bonus_per_size: f32,
    pub cost_bonus_per_size: f32,
}

/// Native compiled HOI4 v1.20.1 Special Project (`common/special_projects/projects/*.txt`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledSpecialProject {
    pub id: SpId,
    pub sym: SymId,
    pub name: String,
    /// `0=land, 1=naval, 2=air, 3=nuclear`
    pub spec: u8,
    pub breakthrough_cost: f32,
    pub prototype_days: f32,
    pub allowed: Vec<TriggerNode>,
    pub visible: Vec<TriggerNode>,
    pub available: Vec<TriggerNode>,
    pub ai_will_do: WeightIr,
    pub country_effects: Vec<EffectNode>,
    pub bonus_radar: f32,
    pub bonus_land: f32,
    pub bonus_air: f32,
    pub bonus_sub: f32,
}

/// Complete compiled database of ALL HOI4 v1.20.1 + `mods/Magna-Europa/` scripts!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledScriptDb {
    pub tags: Vec<String>,
    pub tag_to_id: HashMap<String, TagId>,
    pub tag_aliases: HashMap<TagId, CompiledTagAlias>,
    pub landmarks: Vec<CompiledLandmark>,
    pub symbols: Vec<String>,
    pub sym_to_id: HashMap<String, SymId>,
    pub states: Vec<CompiledStateInit>,
    pub mod_state_to_idx: HashMap<u32, StateIdx>,
    pub focus_trees: Vec<CompiledFocusTree>,
    pub focuses: Vec<CompiledFocus>,
    pub focus_sym_to_id: HashMap<SymId, FocusId>,
    pub decision_cats: Vec<CompiledDecCat>,
    pub decisions: Vec<CompiledDecision>,
    pub decision_sym_to_id: HashMap<SymId, DecisionId>,
    pub ideas: Vec<CompiledIdea>,
    pub idea_sym_to_id: HashMap<SymId, IdeaId>,
    pub dyn_mods: Vec<CompiledDynMod>,
    pub dyn_mod_sym_to_id: HashMap<SymId, DynModId>,
    pub events: Vec<CompiledEvent>,
    pub event_sym_to_id: HashMap<SymId, EventId>,
    pub on_actions: HashMap<String, CompiledOnAction>,
    pub scripted_triggers: Vec<CompiledScriptedTrigger>,
    pub scripted_effects: Vec<CompiledScriptedEffect>,
    pub ai_plans: Vec<CompiledAiPlan>,
    pub ai_strategies: Vec<CompiledAiStrategy>,
    pub bops: Vec<CompiledBop>,
    pub bop_sym_to_id: HashMap<SymId, BopId>,
    pub autonomy_states: Vec<CompiledAutonomy>,
    pub autonomy_sym_to_id: HashMap<SymId, AutonomyId>,
    pub country_histories: HashMap<TagId, CompiledCountryHistory>,
    pub oobs: HashMap<SymId, CompiledOob>,
    pub char_leaders: HashMap<SymId, Vec<CompiledCharLeader>>,
    pub prov_to_state: HashMap<u32, StateIdx>,
    pub enabled_dlcs: Vec<SymId>,
    pub faction_goals: Vec<CompiledFactionGoal>,
    pub faction_template_goals: HashMap<SymId, Vec<SymId>>,
    pub techs: Vec<CompiledTech>,
    pub tech_sym_to_id: HashMap<SymId, TechId>,
    pub doctrines: Vec<CompiledDoctrine>,
    pub doctrine_sym_to_id: HashMap<SymId, DoctrineId>,
    pub mios: Vec<CompiledMio>,
    pub mio_sym_to_id: HashMap<SymId, MioId>,
    pub special_projects: Vec<CompiledSpecialProject>,
    pub sp_sym_to_id: HashMap<SymId, SpId>,
}

impl CompiledScriptDb {
    #[inline]
    pub fn tag_id(&self, name: &str) -> Option<TagId> {
        self.tag_to_id.get(name).copied()
    }

    #[inline]
    pub fn tag_name(&self, id: TagId) -> &str {
        self.tags.get(id as usize).map(|s| s.as_str()).unwrap_or("???")
    }

    #[inline]
    pub fn sym_id(&self, name: &str) -> Option<SymId> {
        self.sym_to_id.get(name).copied()
    }

    #[inline]
    pub fn sym_name(&self, id: SymId) -> &str {
        self.symbols.get(id as usize).map(|s| s.as_str()).unwrap_or("")
    }

    #[inline]
    pub fn state_idx(&self, mod_state_id: u32) -> Option<StateIdx> {
        self.mod_state_to_idx.get(&mod_state_id).copied()
    }

    pub fn find_oob(&self, sym: SymId) -> Option<&CompiledOob> {
        if let Some(o) = self.oobs.get(&sym) {
            return Some(o);
        }
        let target = self.sym_name(sym);
        if target.is_empty() {
            return None;
        }
        self.oobs
            .values()
            .find(|o| o.name.eq_ignore_ascii_case(target))
    }
}
