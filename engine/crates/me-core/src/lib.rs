pub mod protocol;

use serde::{Deserialize, Serialize};

/// Country / faction index inside a compiled theater scenario.
/// In MVP v0.1 (1939 Poland): 0 = GER (+ SLO), 1 = POL (+ DNZ), 255 = Neutral/Out-of-theater.
pub type CountryId = u8;
pub const COUNTRY_GER: CountryId = 0;
pub const COUNTRY_POL: CountryId = 1;
pub const COUNTRY_COMINTERN: CountryId = 2;
pub const COUNTRY_NEUTRAL: CountryId = 255;

/// Land terrain categories parsed directly from `common/terrain/00_terrain.txt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TerrainType {
    Plains = 0,
    Forest = 1,
    Hills = 2,
    Mountain = 3,
    Urban = 4,
    Marsh = 5,
    Desert = 6,
    Jungle = 7,
    Water = 8,
    Unknown = 9,
}

impl TerrainType {
    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "plains" => Self::Plains,
            "forest" => Self::Forest,
            "hills" => Self::Hills,
            "mountain" => Self::Mountain,
            "urban" => Self::Urban,
            "marsh" => Self::Marsh,
            "desert" => Self::Desert,
            "jungle" => Self::Jungle,
            "ocean" | "lakes" | "water_fjords" | "water_shallow_sea" | "water_deep_ocean" => {
                Self::Water
            }
            _ => Self::Unknown,
        }
    }

    pub const NUM_LAND_TYPES: usize = 8;
}

/// Terrain parameters loaded from `common/terrain/00_terrain.txt`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TerrainParams {
    pub movement_cost: f32,
    pub combat_width: f32,
    pub combat_support_width: f32,
    pub attack_modifier: f32,
    pub attrition: f32,
    pub supply_flow_penalty: f32,
}

impl Default for TerrainParams {
    fn default() -> Self {
        Self {
            movement_cost: 1.0,
            combat_width: 70.0,
            combat_support_width: 35.0,
            attack_modifier: 0.0,
            attrition: 0.0,
            supply_flow_penalty: 0.0,
        }
    }
}

/// River crossing severity detected from `map/rivers.bmp` along province borders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum RiverCrossing {
    None = 0,
    Small = 1, // -30% attack, -20% movement
    Large = 2, // -60% attack, -35% movement
}

/// Mod balance defines parsed from `common/defines/EDO_defines.lua` (+ HOI4 vanilla base).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimDefines {
    pub map_scale_pixel_to_km: f32,
    pub land_speed_modifier: f32,
    pub min_supply_consumption: f32,
    pub capital_supply_base: f32,
    pub capital_initial_supply_flow: f32,
    pub capital_starting_penalty_per_prov: f32,
    pub capital_added_penalty_per_prov: f32,
    pub node_initial_supply_flow: f32,
    pub node_starting_penalty_per_prov: f32,
    pub node_added_penalty_per_prov: f32,
    pub infra_to_supply: f32,
    pub vp_to_supply_bonus: f32,
    pub naval_base_initial_supply_flow: f32,
    pub num_railways_train_factor: f32,
    pub truck_attrition: f32,
    pub corps_commander_cap: u16,
    pub field_marshal_cap: u16,
    pub radar_range_base: f32,
    pub radar_range_min: f32,
    pub radar_range_max: f32,
    pub air_region_superiority_pixel_scale: f32,
}

impl Default for SimDefines {
    fn default() -> Self {
        Self {
            map_scale_pixel_to_km: 1.74,
            land_speed_modifier: 0.18,
            min_supply_consumption: 0.025,
            capital_supply_base: 1.6,
            capital_initial_supply_flow: 3.0,
            capital_starting_penalty_per_prov: 0.3,
            capital_added_penalty_per_prov: 0.4,
            node_initial_supply_flow: 2.0,
            node_starting_penalty_per_prov: 0.3,
            node_added_penalty_per_prov: 0.4,
            infra_to_supply: 0.5,
            vp_to_supply_bonus: 0.02,
            naval_base_initial_supply_flow: 0.8,
            num_railways_train_factor: 0.03,
            truck_attrition: 0.01,
            corps_commander_cap: 48,
            field_marshal_cap: 72,
            radar_range_base: 100.0,
            radar_range_min: 100.0,
            radar_range_max: 1000.0,
            air_region_superiority_pixel_scale: 0.02,
        }
    }
}

/// Directed adjacency edge between two local province indices in a theater.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ProvinceEdge {
    pub to: u16,
    pub distance_km: f32,
    pub river: RiverCrossing,
    pub railway_level: u8, // 0 = no rail, 1..=5 = railway level
    pub is_strait: bool,
    pub border_pixels: u16,
}

/// Static province record inside a theater slice.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvinceData {
    pub local_id: u16,
    pub mod_prov_id: u32,
    pub state_id: u32,
    pub state_local_id: u16,
    pub region_local_id: u16,
    pub initial_owner: CountryId,
    pub is_core_ger: bool,
    pub is_core_pol: bool,
    pub terrain: TerrainType,
    pub vp: u16,
    pub infra: u8,
    pub fort_level: u8,
    pub is_supply_hub: bool,
    pub is_capital_ger: bool,
    pub is_capital_pol: bool,
    pub is_coastal: bool,
    pub centroid_x: f32,
    pub centroid_y: f32,
    pub pixel_count: u32,
    pub edge_start: u32,
    pub edge_len: u8,
}

/// Static state metadata (for hierarchical pooling & future macro/economy layers).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateData {
    pub local_id: u16,
    pub mod_state_id: u32,
    pub name: String,
    pub initial_owner: CountryId,
    pub manpower: u32,
    pub infra: u8,
    pub civ_factories: u8,
    pub mil_factories: u8,
    pub air_base_level: u8,
    pub radar_level: u8,
    pub anti_air_level: u8,
    pub total_vp: u16,
    pub centroid_x: f32,
    pub centroid_y: f32,
}

/// Strategic air/weather region compiled from `map/strategicregions/*.txt`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategicRegionData {
    pub local_id: u16,
    pub mod_region_id: u32,
    pub name: String,
    pub pixel_area: u32,
    pub centroid_x: f32,
    pub centroid_y: f32,
    pub rain_light_prob: f32,
    pub rain_heavy_prob: f32,
    pub mud_factor: f32,
}

/// Air wing mission & role types (HOI4 v1.20 BBA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum AirRole {
    Fighter = 0,
    Cas = 1,
    TacBomber = 2,
    Recon = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum AirMission {
    AirSuperiority = 0,
    CloseAirSupport = 1,
    LogisticsStrike = 2,
    AirRecon = 3,
    Interception = 4,
    StrategicBombing = 5,
}

/// Initial 1939 air wing compiled from `GER_1939_air_bba.txt` / `POL_1939_air_bba.txt`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirWingSpawn {
    pub country: CountryId,
    pub name: String,
    pub role: AirRole,
    pub default_mission: AirMission,
    pub home_state_local: u16,
    pub initial_region_local: u16,
    pub count: u16,
    pub air_attack: f32,
    pub air_defense: f32,
    pub agility: f32,
    pub speed: f32,
    pub ground_attack: f32,
    pub range_px: f32,
}

/// Static supply hub record inside a theater slice.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupplyHubData {
    pub hub_id: u16,
    pub prov: u16,
    pub is_capital: bool,
    pub initial_owner: CountryId,
}

/// Static railway chain (for visualization & railway-capacity BFS).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RailwayLink {
    pub a: u16,
    pub b: u16,
    pub level: u8,
}

/// Division template stats compiled from `common/units/` + 1939 OOBs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DivisionTemplate {
    pub id: u16,
    pub name: String,
    pub country: CountryId,
    pub is_armor: bool,
    pub is_motorized: bool,
    pub combat_width: f32,
    pub max_org: f32,
    pub max_hp: f32,
    pub recovery_rate: f32, // org/hour base recovery
    pub speed_kmh: f32,
    pub soft_attack: f32,
    pub hard_attack: f32,
    pub defense: f32,
    pub breakthrough: f32,
    pub hardness: f32, // 0.0..=1.0
    pub armor: f32,
    pub piercing: f32,
    pub supply_use: f32,
    pub max_entrenchment: f32,
    pub river_attack_bonus: f32, // e.g., engineers +0.25
    pub recon: f32,
    pub manpower: u32,
    pub ic_cost: f32,
}

/// Initial unit spawn compiled from 1939 OOB.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnitSpawn {
    pub name: String,
    pub country: CountryId,
    pub template_id: u16,
    pub prov: u16,
    pub experience: f32,
    pub strength_factor: f32,
}

/// Compact map raster crop for pixel-exact Web 2D client rendering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapRaster {
    pub width: u16,
    pub height: u16,
    pub crop_x0: u16,
    pub crop_y0: u16,
    pub scale_div: u8, // 1 = native 1:1 bmp pixels, 2 = 2x downsampled
    /// Local province index per pixel (`u16::MAX` = water/outside theater).
    pub prov_grid: Vec<u16>,
    /// Bitflags per pixel: bit0 = province border, bit1 = small river, bit2 = large river, bit3 = water.
    pub overlay_flags: Vec<u8>,
}

/// Complete compiled theater scenario (e.g. `poland_1939.bin`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TheaterScenario {
    pub name: String,
    pub start_date: String,
    pub max_days: u16,
    pub defines: SimDefines,
    pub terrains: Vec<TerrainParams>, // indexed by TerrainType as usize
    pub provinces: Vec<ProvinceData>,
    pub edges: Vec<ProvinceEdge>, // CSR adjacency list
    pub max_degree: u8,
    pub states: Vec<StateData>,
    pub regions: Vec<StrategicRegionData>,
    pub supply_hubs: Vec<SupplyHubData>,
    pub railways: Vec<RailwayLink>,
    pub templates: Vec<DivisionTemplate>,
    pub initial_units: Vec<UnitSpawn>,
    pub initial_air_wings: Vec<AirWingSpawn>,
    pub ger_capital_prov: u16,
    pub pol_capital_prov: u16,
    pub raster: MapRaster,
}

impl TheaterScenario {
    #[inline]
    pub fn neighbors(&self, prov: u16) -> &[ProvinceEdge] {
        let p = &self.provinces[prov as usize];
        let s = p.edge_start as usize;
        let e = s + p.edge_len as usize;
        &self.edges[s..e]
    }
}

/// Real MIO record compiled from Magna Europa `common/military_industrial_organization/organizations/*.txt`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MioCatalogEntry {
    pub id: String,
    pub source_file: String,
    pub owner_tag: String,
    pub include_archetype: String,
    pub trait_count: u16,
}

/// Real NSB tank equipment module compiled from `common/units/equipment/modules/00_tank_modules.txt`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TankModuleSpec {
    pub id: String,
    pub category: String,
    pub build_cost_ic: f32,
    pub soft_attack: f32,
    pub hard_attack: f32,
    pub ap_attack: f32,
    pub armor_value: f32,
    pub breakthrough: f32,
    pub defense: f32,
    pub maximum_speed: f32,
    pub reliability: f32,
    pub fuel_consumption: f32,
}

/// Real BBA aircraft module compiled from `common/units/equipment/modules/00_plane_modules.txt`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaneModuleSpec {
    pub id: String,
    pub category: String,
    pub build_cost_ic: f32,
    pub air_attack: f32,
    pub air_defense: f32,
    pub air_agility: f32,
    pub air_ground_attack: f32,
    pub air_bombing: f32,
    pub air_range: f32,
    pub thrust: f32,
    pub weight: f32,
    pub fuel_consumption: f32,
}

/// Real occupation law compiled from `common/occupation_laws/occupation_laws.txt`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OccupationLawSpec {
    pub id: String,
    pub resistance_target: f32,
    pub compliance_gain: f32,
    pub required_garrison_factor: f32,
    pub resistance_damage_to_garrison: f32,
    pub local_factories: f32,
    pub local_resources: f32,
}

/// Complete compiled M2 Magna Europa data catalog (`data/m2_catalog.bin`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct M2Catalog {
    pub mio_file_count: u16,
    pub mios: Vec<MioCatalogEntry>,
    pub tank_modules: Vec<TankModuleSpec>,
    pub plane_modules: Vec<PlaneModuleSpec>,
    pub occupation_laws: Vec<OccupationLawSpec>,
    pub suppression_per_resistance_point: f32,
}

/// Active 1936 country compiled from `history/states/*.txt` + `history/countries/*.txt`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CountryHistoryEntry {
    pub tag: String,
    pub faction: u8, // 0=Axis, 1=Allies, 2=Comintern, 255=Neutral
    pub states: u16,
    pub civ_factories: u16,
    pub mil_factories: u16,
    pub dockyards: u16,
    pub manpower: u64,
}

/// National Focus tree compiled from `common/national_focus/*.txt`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FocusTreeEntry {
    pub file_name: String,
    pub tree_id: String,
    pub focus_count: u16,
}

/// Sea strategic region compiled from `map/strategicregions/*.txt`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeaRegionEntry {
    pub mod_region_id: u32,
    pub name: String,
    pub naval_terrain: String,
    pub is_mediterranean: bool,
    pub prov_count: u16,
}

/// MtG Ship Module compiled from `common/units/equipment/modules/00_ship_modules.txt`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShipModuleSpec {
    pub id: String,
    pub category: String,
    pub build_cost_ic: f32,
    pub lg_attack: f32,
    pub hg_attack: f32,
    pub torpedo_attack: f32,
    pub sub_attack: f32,
    pub anti_air_attack: f32,
    pub armor_value: f32,
    pub max_strength: f32,
    pub naval_speed: f32,
    pub sub_detection: f32,
    pub surface_detection: f32,
    pub fuel_consumption: f32,
}

/// Complete compiled M3 World Catalog (`data/m3_world_catalog.bin`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct M3WorldCatalog {
    pub country_history_files: u16,
    pub active_countries: Vec<CountryHistoryEntry>,
    pub focus_trees: Vec<FocusTreeEntry>,
    pub sea_regions: Vec<SeaRegionEntry>,
    pub ship_modules: Vec<ShipModuleSpec>,
    pub med_sr_ids: Vec<u32>,
}
