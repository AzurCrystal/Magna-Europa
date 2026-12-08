pub mod protocol;

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Authentic HOI4 per-Tag country identifier (`0..tags.len()`, aligned 1-to-1 with `me_script::CompiledScriptDb::tags`).
/// ZERO artificial `NATION_ALM` / `NATION_AXM` bundling!
pub type TagId = u16;
pub type CountryId = TagId;
pub const TAG_NONE: TagId = u16::MAX;
pub const COUNTRY_NEUTRAL: CountryId = TAG_NONE;

/// Default RL-controlled major powers (runtime-configurable via `SimState::set_rl_tags`).
pub const DEFAULT_RL_TAGS: &[&str] = &["GER", "ITA", "ENG", "FRA", "USA", "SOV"];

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

/// Static province record inside a compiled theater scenario.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvinceData {
    pub local_id: u16,
    pub mod_prov_id: u32,
    pub state_id: u32,
    pub state_local_id: u16,
    pub region_local_id: u16,
    pub initial_owner: TagId,
    pub terrain: TerrainType,
    pub vp: u16,
    pub infra: u8,
    pub fort_level: u8,
    pub coastal_bunker: u8,
    pub naval_base: u8,
    pub is_supply_hub: bool,
    pub is_coastal: bool,
    pub adjacent_sea_zone: u16, // u16::MAX if inland
    pub centroid_x: f32,
    pub centroid_y: f32,
    pub pixel_count: u32,
    pub edge_start: u32,
    pub edge_len: u8,
}

/// Static state metadata compiled 100% natively from `history/states/*.txt`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateData {
    pub local_id: u16,
    pub mod_state_id: u32,
    pub name: String,
    pub initial_owner: TagId,
    pub manpower: u32,
    pub max_slots: u8,
    pub infra: u8,
    pub civ_factories: u8,
    pub mil_factories: u8,
    pub dockyards: u8,
    pub air_base_level: u8,
    pub radar_level: u8,
    pub anti_air_level: u8,
    pub resources: [f32; 7], // oil, steel, aluminium, tungsten, chromium, rubber, coal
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

/// Authentic naval sea strategic region compiled directly from `map/strategicregions/*.txt`
/// (replaces hardcoded 18 sea zones!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeaZoneData {
    pub id: u16,
    pub mod_region_id: u32,
    pub name: String,
    pub naval_terrain: String,
    pub is_mediterranean: bool,
    pub is_baltic: bool,
    pub is_black_sea: bool,
    pub is_atlantic: bool,
    pub centroid_x: f32,
    pub centroid_y: f32,
    pub coastal_ports: Vec<u16>, // local province IDs with naval bases on this sea zone
    pub neighbors: Vec<u16>,     // adjacent sea zone IDs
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

/// Initial 1936 air wing compiled directly from ALL 29 real `history/units/*_1936_air_bba.txt` OOBs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirWingSpawn {
    pub country: TagId,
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

/// Initial 1936 naval ship group compiled directly from ALL 19 real `history/units/*_1936_naval_mtg.txt` OOBs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NavalShipSpawn {
    pub country: TagId,
    /// `0=DD, 1=CL, 2=CA, 3=BB/BC, 4=SS, 5=CV`.
    pub hull_class: u8,
    pub count: u16,
    pub home_sea_zone: u16,
}

/// Static supply hub record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupplyHubData {
    pub hub_id: u16,
    pub prov: u16,
    pub is_capital: bool,
    pub initial_owner: TagId,
}

/// Static railway chain (for visualization & railway-capacity BFS).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RailwayLink {
    pub a: u16,
    pub b: u16,
    pub level: u8,
}

/// Division template stats compiled from `common/units/` + 1936 OOBs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DivisionTemplate {
    pub id: u16,
    pub name: String,
    pub country: TagId,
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
    pub river_attack_bonus: f32,
    pub recon: f32,
    pub manpower: u32,
    pub ic_cost: f32,
}

/// Initial land unit spawn compiled from ALL real `history/units/*_1936.txt` OOBs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnitSpawn {
    pub name: String,
    pub country: TagId,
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

/// Complete compiled single-track `TagId(u16)` Magna Europa scenario (`europe_1936_native.bin`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TheaterScenario {
    pub name: String,
    pub start_date: String,
    pub max_days: u16,
    pub defines: SimDefines,
    pub terrains: Vec<TerrainParams>, // indexed by TerrainType as usize
    /// Authoritative Country Tag table aligned 1-to-1 with `me_script::CompiledScriptDb::tags`.
    pub tags: Vec<String>,
    pub tag_to_id: HashMap<String, TagId>,
    /// Capital local province ID per country tag (`u16::MAX` if off-map / none).
    pub tag_capital_prov: Vec<u16>,
    pub provinces: Vec<ProvinceData>,
    pub edges: Vec<ProvinceEdge>, // CSR adjacency list
    pub max_degree: u8,
    pub states: Vec<StateData>,
    /// Real per-state core tags parsed directly from `history/states/*.txt`.
    pub state_cores: Vec<Vec<TagId>>,
    /// Real state-to-state land adjacency built directly from `provinces.bmp` + `adjacencies.csv`.
    pub state_neighbors: Vec<Vec<u16>>,
    pub regions: Vec<StrategicRegionData>,
    /// Real naval sea strategic regions compiled from `map/strategicregions/*.txt`.
    pub sea_zones: Vec<SeaZoneData>,
    pub supply_hubs: Vec<SupplyHubData>,
    pub railways: Vec<RailwayLink>,
    pub templates: Vec<DivisionTemplate>,
    pub initial_units: Vec<UnitSpawn>,
    pub initial_air_wings: Vec<AirWingSpawn>,
    pub initial_ships: Vec<NavalShipSpawn>,
    pub raster: MapRaster,
}

impl TheaterScenario {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, bincode::Error> {
        bincode::deserialize(bytes)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, bincode::Error> {
        bincode::serialize(self)
    }

    #[inline]
    pub fn tag_id(&self, tag: &str) -> TagId {
        self.tag_to_id.get(tag).copied().unwrap_or(TAG_NONE)
    }

    #[inline]
    pub fn tag_name(&self, id: TagId) -> &str {
        self.tags.get(id as usize).map(|s| s.as_str()).unwrap_or("???")
    }

    #[inline]
    pub fn num_tags(&self) -> usize {
        self.tags.len()
    }

    #[inline]
    pub fn capital_prov(&self, tag: TagId) -> Option<u16> {
        let p = self.tag_capital_prov.get(tag as usize).copied().unwrap_or(u16::MAX);
        if p == u16::MAX { None } else { Some(p) }
    }

    #[inline]
    pub fn is_state_core_for(&self, si: usize, tag: TagId) -> bool {
        self.state_cores
            .get(si)
            .map(|v| v.contains(&tag))
            .unwrap_or(false)
    }

    #[inline]
    pub fn state_resources_real(&self, si: usize) -> Option<[f32; 7]> {
        self.states.get(si).map(|s| s.resources)
    }

    #[inline]
    pub fn state_dockyards_real(&self, si: usize) -> u8 {
        self.states.get(si).map(|s| s.dockyards).unwrap_or(0)
    }

    #[inline]
    pub fn state_base_slots_real(&self, si: usize) -> Option<u8> {
        self.states.get(si).map(|s| s.max_slots)
    }

    #[inline]
    pub fn prov_naval_base_real(&self, pid: usize) -> u8 {
        self.provinces.get(pid).map(|p| p.naval_base).unwrap_or(0)
    }

    #[inline]
    pub fn prov_coastal_bunker_real(&self, pid: usize) -> u8 {
        self.provinces.get(pid).map(|p| p.coastal_bunker).unwrap_or(0)
    }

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

/// Active 1936 country summary entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CountryHistoryEntry {
    pub tag: String,
    pub faction: u8,
    pub states: u16,
    pub civ_factories: u16,
    pub mil_factories: u16,
    pub dockyards: u16,
    pub manpower: u64,
}

/// National Focus tree summary entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FocusTreeEntry {
    pub file_name: String,
    pub tree_id: String,
    pub focus_count: u16,
}

/// Sea strategic region summary entry.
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
