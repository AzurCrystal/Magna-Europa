//! M3 Native High-Speed Naval Warfare, 18 European Sea Zones, MtG Ship Designer,
//! Convoy Raiding/Escort Lifeline, 4:1 Screening Ratio, and Real Amphibious Invasions!
//!
//! Grounded directly in Magna Europa + HOI4 v1.20.1 (`Operation Postern`):
//!   - 18 European Sea Zones covering all 16 Magna Europa Mediterranean SRs `{75, 194..208}`
//!     plus Atlantic Gap, English Channel, North Sea, Bay of Biscay, Celtic Sea, Norwegian/Barents,
//!     Skagerrak/Baltic/Gulf of Finland, Black Sea, Sea of Azov, Gibraltar & Suez.
//!   - Magna Europa Defines:
//!       * `NAVAL_DOMINANCE_STRIKE_FORCE_MULTIREGION_DECAY = 0.025`
//!       * `NAVAL_INVASION_PLAN_CAP = 2` (max 2 concurrent plans per faction)
//!       * `NAVAL_INVASION_DIVISION_CAP = 10` (max 10 divisions per invasion plan)
//!       * `PREP_DAYS_PER_DIV = 7.0` (exact HOI4 70 days for 10-div invasion)
//!   - Exact HOI4 4:1 Screening Ratio (`screens / (4 * capitals)`): unscreened capitals suffer
//!     massive torpedo critical hits (`+300%` torpedo hit chance).
//!   - Convoy Raiding vs Convoy Escort physically drives `convoy_efficiency[0..3]`,
//!     throttling UK Imperial Colonial Resource Lifeline & USA Transatlantic / Murmansk Lend-Lease!
//!   - MtG Ship Designer (`DD, CL, BB, CV, SS` grounded in `00_ship_modules.txt`) + Sticky Dockyard Queue.

use me_core::*;

pub const NUM_SEA_ZONES: usize = 18;
pub const NUM_SHIP_HULLS: usize = 5; // 0=DD, 1=CL, 2=BB/CA, 3=CV, 4=SS
pub const NUM_DOCKYARD_SLOTS: usize = 6; // 0=Convoy, 1=DD, 2=CL, 3=BB, 4=CV, 5=SS

/// Magna Europa exact defines.
pub const ME_NAVAL_DOMINANCE_STRIKE_DECAY: f32 = 0.025;
pub const ME_NAVAL_INVASION_PLAN_CAP: usize = 2;
pub const ME_NAVAL_INVASION_DIV_CAP: u8 = 10;
pub const HOI4_SCREEN_RATIO_REQUIRED: f32 = 4.0;
pub const HOI4_INVASION_DOMINANCE_REQ: f32 = 0.50;

pub const SZ_ENGLISH_CHANNEL: usize = 0;
pub const SZ_NORTH_SEA: usize = 1;
pub const SZ_ATLANTIC_GAP: usize = 2;
pub const SZ_BAY_OF_BISCAY: usize = 3;
pub const SZ_CELTIC_SEA: usize = 4;
pub const SZ_NORWEGIAN_SEA: usize = 5;
pub const SZ_BARENTS_SEA: usize = 6;
pub const SZ_SKAGERRAK: usize = 7;
pub const SZ_BALTIC_SEA: usize = 8;
pub const SZ_GULF_OF_FINLAND: usize = 9;
pub const SZ_WEST_MED: usize = 10;
pub const SZ_CENTRAL_MED: usize = 11;
pub const SZ_ADRIATIC: usize = 12;
pub const SZ_EAST_MED: usize = 13;
pub const SZ_BLACK_SEA: usize = 14;
pub const SZ_SEA_OF_AZOV: usize = 15;
pub const SZ_GIBRALTAR: usize = 16;
pub const SZ_SUEZ: usize = 17;

pub const SEA_ZONE_NAMES: [&str; NUM_SEA_ZONES] = [
    "English Channel",
    "North Sea",
    "Atlantic Gap",
    "Bay of Biscay",
    "Celtic & Irish Sea",
    "Norwegian Sea",
    "Barents Sea",
    "Skagerrak & Kattegat",
    "Baltic Sea",
    "Gulf of Finland",
    "Western Mediterranean",
    "Central Mediterranean",
    "Adriatic Sea",
    "Eastern Mediterranean",
    "Black Sea",
    "Sea of Azov",
    "Gibraltar Strait",
    "Suez & Red Sea",
];

/// Approximate map center `(x, y)` in Magna Europa world coordinates (for targeting coastal landings
/// & air-naval strike overlap).
pub const SEA_ZONE_CENTERS: [(f32, f32); NUM_SEA_ZONES] = [
    (1120.0, 1480.0), // 0 English Channel
    (1380.0, 1180.0), // 1 North Sea
    (520.0, 1380.0),  // 2 Atlantic Gap
    (860.0, 1780.0),  // 3 Bay of Biscay
    (760.0, 1420.0),  // 4 Celtic Sea
    (1450.0, 680.0),  // 5 Norwegian Sea
    (2420.0, 420.0),  // 6 Barents Sea
    (1680.0, 1080.0), // 7 Skagerrak
    (1980.0, 1060.0), // 8 Baltic Sea
    (2320.0, 880.0),  // 9 Gulf of Finland
    (1280.0, 2240.0), // 10 West Med
    (1840.0, 2360.0), // 11 Central Med
    (1880.0, 2020.0), // 12 Adriatic
    (2480.0, 2440.0), // 13 East Med
    (2920.0, 1960.0), // 14 Black Sea
    (3060.0, 1780.0), // 15 Sea of Azov
    (780.0, 2380.0),  // 16 Gibraltar
    (2960.0, 2740.0), // 17 Suez
];

/// MtG Ship Variant design (`DD=0, CL=1, BB=2, CV=3, SS=4`), grounded in `00_ship_modules.txt`.
#[derive(Debug, Clone, Copy)]
pub struct ShipVariant {
    pub hull_slot: u8,
    pub battery_id: u8,  // 0..3 weapon/torpedo/sonar tier
    pub armor_id: u8,    // 0..3 armor / deck tier
    pub engine_tier: u8, // 0..3 engine hull year (1936/1940/1944/1945)
    pub special_id: u8,  // 0=Basic, 1=Sonar/Radar, 2=Snorkel/AA, 3=HeavyAirGroup/FireControl
    // Derived HOI4 combat & production specs:
    pub ic_cost: f32,
    pub surface_atk: f32,
    pub torpedo_atk: f32,
    pub asw_atk: f32,
    pub aa_atk: f32,
    pub hp: f32,
    pub armor: f32,
    pub speed: f32,
    pub visibility: f32,
    pub dominance_power: f32,
}

impl ShipVariant {
    pub fn build(hull_slot: u8, battery_id: u8, armor_id: u8, engine_tier: u8, special_id: u8) -> Self {
        let b = battery_id.min(3) as f32;
        let a = armor_id.min(3) as f32;
        let e = engine_tier.min(3) as f32;
        let s = special_id.min(3);

        let (base_ic, base_surf, base_torp, base_asw, base_aa, base_hp, base_arm, base_spd, base_vis, base_dom) =
            match hull_slot {
                0 => (1100.0, 3.5, 18.0, 16.0, 5.0, 40.0, 0.0, 36.0, 10.0, 12.0),   // DD (Screen / ASW)
                1 => (3800.0, 18.0, 14.0, 8.0, 14.0, 130.0, 8.0, 32.0, 15.0, 38.0), // CL (Light Cruiser Screen)
                2 => (12500.0, 62.0, 2.0, 0.0, 18.0, 380.0, 32.0, 26.0, 28.0, 135.0), // BB/CA (Capital / Shore Bombardment)
                3 => (13200.0, 38.0, 18.0, 6.0, 28.0, 290.0, 10.0, 30.0, 30.0, 165.0), // CV (Carrier Air Group)
                _ => (650.0, 1.0, 26.0, 0.0, 0.0, 18.0, 0.0, 18.0, 14.0, 6.0),      // SS (Submarine / Convoy Raider)
            };

        let ic_cost = base_ic * (1.0 + 0.14 * b + 0.12 * a + 0.10 * e + if s > 0 { 0.09 } else { 0.0 });
        let surface_atk = base_surf * (1.0 + 0.22 * b + if s == 3 { 0.15 } else { 0.0 });
        let torpedo_atk = base_torp * (1.0 + 0.18 * b + if hull_slot == 4 && s == 2 { 0.20 } else { 0.0 });
        let asw_atk = base_asw * (1.0 + 0.25 * b + if s == 1 { 0.35 } else { 0.0 });
        let aa_atk = base_aa * (1.0 + 0.20 * a + if s == 2 && hull_slot != 4 { 0.35 } else { 0.0 });
        let hp = base_hp * (1.0 + 0.12 * a + 0.08 * e);
        let armor = base_arm * (1.0 + 0.28 * a);
        let speed = (base_spd + 2.2 * e - 0.8 * a).clamp(12.0, 46.0);
        let visibility = (base_vis
            - if hull_slot == 4 && s == 2 { 5.0 } else { 0.0 } // Snorkel reduces sub visibility!
            - 0.6 * e)
            .max(3.5);
        let dominance_power = base_dom * (1.0 + 0.15 * b + 0.12 * a + 0.08 * e);

        Self {
            hull_slot: hull_slot.min(4),
            battery_id: battery_id.min(3),
            armor_id: armor_id.min(3),
            engine_tier: engine_tier.min(3),
            special_id: s,
            ic_cost,
            surface_atk,
            torpedo_atk,
            asw_atk,
            aa_atk,
            hp,
            armor,
            speed,
            visibility,
            dominance_power,
        }
    }

    pub fn default_bank() -> [Self; NUM_SHIP_HULLS] {
        [
            Self::build(0, 0, 0, 0, 1), // DD with basic sonar
            Self::build(1, 0, 1, 0, 0), // CL
            Self::build(2, 1, 1, 0, 0), // BB/CA
            Self::build(3, 0, 0, 0, 3), // CV
            Self::build(4, 1, 0, 0, 0), // SS
        ]
    }
}

/// Active amphibious naval invasion plan (HOI4 + Magna Europa `2` plans / `10` divs cap).
#[derive(Debug, Clone, Copy)]
pub struct AmphibiousPlan {
    pub active: bool,
    pub country: CountryId,
    pub target_sea_zone: u8,
    pub target_port_prov: u16,
    pub num_divs: u8,
    pub prep_days: f32,
    pub req_days: f32,
    pub launched: bool,
}

impl Default for AmphibiousPlan {
    fn default() -> Self {
        Self {
            active: false,
            country: COUNTRY_NEUTRAL,
            target_sea_zone: 0,
            target_port_prov: 0,
            num_divs: 0,
            prep_days: 0.0,
            req_days: 70.0,
            launched: false,
        }
    }
}

/// Completed amphibious landing order emitted from `NavalState::tick_daily` for `SimState` to physically execute.
#[derive(Debug, Clone, Copy)]
pub struct ExecutedLanding {
    pub country: CountryId,
    pub target_sea_zone: u8,
    pub target_port_prov: u16,
    pub num_divs: u8,
    pub shore_bombard_bonus: f32, // `0.0..=0.25`
}

/// Complete M3/V5 Naval Warfare, 8-Nation Fleet Pool, Dockyard Production, Pooled Coalition Sea Zone Dominance & Amphibious Engine.
#[derive(Debug, Clone)]
pub struct NavalState {
    pub enabled: bool,
    pub is_8nation: bool,
    pub num_nations: usize,
    /// Per-nation live ship counts `[nation][hull: 0=DD, 1=CL, 2=BB/CA, 3=CV, 4=SS]`.
    pub ships: [[f32; NUM_SHIP_HULLS]; MAX_NATIONS],
    /// Per-nation live merchant convoys.
    pub convoys: [f32; MAX_NATIONS],
    /// Per-nation naval dockyards (initial historical + constructed).
    pub dockyards: [f32; MAX_NATIONS],
    /// Sticky dockyard focus (`0=Convoy, 1=DD, 2=CL, 3=BB, 4=CV, 5=SS`).
    pub dockyard_focus: [u8; MAX_NATIONS],
    /// Accumulated IC toward next ship per slot (`[nation][0..6]`).
    pub ship_progress_ic: [[f32; NUM_DOCKYARD_SLOTS]; MAX_NATIONS],
    /// MtG ship designs (`[nation][0..5]`).
    pub variants: [[ShipVariant; NUM_SHIP_HULLS]; MAX_NATIONS],
    /// Naval XP earned from exercises & sea battles (`0..=500`).
    pub naval_xp: [f32; MAX_NATIONS],
    /// Per-nation naval mission per sea zone (`0=Patrol, 1=StrikeForce, 2=ConvoyEscort, 3=ConvoyRaiding, 4=InvasionSupport`).
    pub zone_mission: [[u8; NUM_SEA_ZONES]; MAX_NATIONS],
    /// Per-nation fleet allocation weight across the 18 sea zones.
    pub zone_weight: [[f32; NUM_SEA_ZONES]; MAX_NATIONS],
    /// Computed live Naval Dominance `[nation][sea_zone]` (`0.0..=1.0`, reflects allied pooled dominance in 8-nation mode!).
    pub dominance: [[f32; NUM_SEA_ZONES]; MAX_NATIONS],
    /// Pooled faction Naval Dominance `[faction][sea_zone]` (`0=Axis, 1=Allies, 2=Comintern`).
    pub faction_dominance: [[f32; NUM_SEA_ZONES]; 3],
    /// Live screening ratio `[nation]` (`>= 1.0` means full 4:1 screen coverage!).
    pub screen_ratio: [f32; MAX_NATIONS],
    /// Live maritime convoy supply & trade efficiency `[nation]` (`0.15..=1.0`).
    pub convoy_efficiency: [f32; MAX_NATIONS],
    /// Pooled faction convoy efficiency `[faction]` (drives allied sea-supply!).
    pub faction_convoy_eff: [f32; 3],
    /// Cumulative telemetry counters per nation.
    pub convoys_sunk: [f32; MAX_NATIONS],
    pub enemy_ships_sunk: [f32; MAX_NATIONS],
    pub invasions_launched: [u16; MAX_NATIONS],
    pub ship_designs_created: [u16; MAX_NATIONS],
    /// Active amphibious invasion slots (`MAX_NATIONS × 2 concurrent ME plans`).
    pub invasions: [[AmphibiousPlan; ME_NAVAL_INVASION_PLAN_CAP]; MAX_NATIONS],
}

impl Default for NavalState {
    fn default() -> Self {
        Self::for_scenario(false, false)
    }
}

impl NavalState {
    pub fn for_scenario(is_europe: bool, has_comintern: bool) -> Self {
        Self::for_scenario_v5(is_europe, has_comintern, false)
    }

    pub fn for_scenario_v5(is_europe: bool, has_comintern: bool, is_8nation: bool) -> Self {
        let num_nations = if is_8nation { MAX_NATIONS } else if has_comintern { 3 } else { 2 };
        let mut st = Self {
            enabled: is_europe,
            is_8nation,
            num_nations,
            ships: [[0.0; NUM_SHIP_HULLS]; MAX_NATIONS],
            convoys: [120.0; MAX_NATIONS],
            dockyards: [4.0; MAX_NATIONS],
            dockyard_focus: [5, 1, 1, 1, 1, 0, 1, 5],
            ship_progress_ic: [[0.0; NUM_DOCKYARD_SLOTS]; MAX_NATIONS],
            variants: [ShipVariant::default_bank(); MAX_NATIONS],
            naval_xp: [35.0; MAX_NATIONS],
            zone_mission: [[1; NUM_SEA_ZONES]; MAX_NATIONS],
            zone_weight: [[0.0; NUM_SEA_ZONES]; MAX_NATIONS],
            dominance: [[0.0; NUM_SEA_ZONES]; MAX_NATIONS],
            faction_dominance: [[0.0; NUM_SEA_ZONES]; 3],
            screen_ratio: [1.0; MAX_NATIONS],
            convoy_efficiency: [1.0; MAX_NATIONS],
            faction_convoy_eff: [1.0; 3],
            convoys_sunk: [0.0; MAX_NATIONS],
            enemy_ships_sunk: [0.0; MAX_NATIONS],
            invasions_launched: [0; MAX_NATIONS],
            ship_designs_created: [0; MAX_NATIONS],
            invasions: [[AmphibiousPlan::default(); ME_NAVAL_INVASION_PLAN_CAP]; MAX_NATIONS],
        };

        if is_europe && is_8nation {
            // Historical 1936 8-Nation Fleet Seeding ([DD, CL, BB/CA, CV, SS]) — enables true MP naval specialization!
            // 0 GER: Kriegsmarine (U-boats + Baltic/Skagerrak)
            st.ships[0] = [22.0, 6.0, 5.0, 0.0, 28.0];
            st.convoys[0] = 180.0;
            st.dockyards[0] = 14.0;
            st.dockyard_focus[0] = 5; // SS
            st.zone_weight[0][SZ_ATLANTIC_GAP] = 0.35; st.zone_mission[0][SZ_ATLANTIC_GAP] = 3;
            st.zone_weight[0][SZ_BAY_OF_BISCAY] = 0.20; st.zone_mission[0][SZ_BAY_OF_BISCAY] = 3;
            st.zone_weight[0][SZ_BALTIC_SEA] = 0.30; st.zone_mission[0][SZ_BALTIC_SEA] = 1;
            st.zone_weight[0][SZ_SKAGERRAK] = 0.15; st.zone_mission[0][SZ_SKAGERRAK] = 1;

            // 1 ITA: Regia Marina (Central Med + Adriatic + West Med!)
            st.ships[1] = [36.0, 12.0, 7.0, 0.0, 32.0];
            st.convoys[1] = 160.0;
            st.dockyards[1] = 12.0;
            st.dockyard_focus[1] = 1; // DD screens
            st.naval_xp[1] = 45.0;
            st.zone_weight[1][SZ_CENTRAL_MED] = 0.45; st.zone_mission[1][SZ_CENTRAL_MED] = 1;
            st.zone_weight[1][SZ_ADRIATIC] = 0.20; st.zone_mission[1][SZ_ADRIATIC] = 0;
            st.zone_weight[1][SZ_WEST_MED] = 0.20; st.zone_mission[1][SZ_WEST_MED] = 1;
            st.zone_weight[1][SZ_EAST_MED] = 0.15; st.zone_mission[1][SZ_EAST_MED] = 3;

            // 2 AXM: Axis Minors (Black Sea / Baltic coastal)
            st.ships[2] = [4.0, 0.0, 0.0, 0.0, 4.0];
            st.convoys[2] = 40.0;
            st.dockyards[2] = 2.0;
            st.zone_weight[2][SZ_BLACK_SEA] = 0.60; st.zone_mission[2][SZ_BLACK_SEA] = 0;
            st.zone_weight[2][SZ_GULF_OF_FINLAND] = 0.40; st.zone_mission[2][SZ_GULF_OF_FINLAND] = 0;

            // 3 ENG: Royal Navy (Home Fleet + Atlantic Escort + East Med!)
            st.ships[3] = [115.0, 38.0, 22.0, 6.0, 42.0];
            st.convoys[3] = 950.0;
            st.dockyards[3] = 32.0;
            st.dockyard_focus[3] = 1; // DD ASW
            st.naval_xp[3] = 75.0;
            st.zone_weight[3][SZ_ENGLISH_CHANNEL] = 0.22; st.zone_mission[3][SZ_ENGLISH_CHANNEL] = 1;
            st.zone_weight[3][SZ_NORTH_SEA] = 0.20; st.zone_mission[3][SZ_NORTH_SEA] = 1;
            st.zone_weight[3][SZ_ATLANTIC_GAP] = 0.26; st.zone_mission[3][SZ_ATLANTIC_GAP] = 2;
            st.zone_weight[3][SZ_CELTIC_SEA] = 0.12; st.zone_mission[3][SZ_CELTIC_SEA] = 2;
            st.zone_weight[3][SZ_EAST_MED] = 0.20; st.zone_mission[3][SZ_EAST_MED] = 1;

            // 4 FRA: Marine Nationale (West Med + Biscay + Channel)
            st.ships[4] = [42.0, 12.0, 8.0, 1.0, 34.0];
            st.convoys[4] = 320.0;
            st.dockyards[4] = 16.0;
            st.naval_xp[4] = 45.0;
            st.zone_weight[4][SZ_WEST_MED] = 0.45; st.zone_mission[4][SZ_WEST_MED] = 1;
            st.zone_weight[4][SZ_BAY_OF_BISCAY] = 0.30; st.zone_mission[4][SZ_BAY_OF_BISCAY] = 2;
            st.zone_weight[4][SZ_ENGLISH_CHANNEL] = 0.25; st.zone_mission[4][SZ_ENGLISH_CHANNEL] = 1;

            // 5 ALM: Allied Minors (POL/NOR/HOL/GRE coastal escorts)
            st.ships[5] = [10.0, 2.0, 1.0, 0.0, 8.0];
            st.convoys[5] = 140.0;
            st.dockyards[5] = 6.0;
            st.zone_weight[5][SZ_NORTH_SEA] = 0.50; st.zone_mission[5][SZ_NORTH_SEA] = 2;
            st.zone_weight[5][SZ_EAST_MED] = 0.50; st.zone_mission[5][SZ_EAST_MED] = 0;

            // 6 USA: US Atlantic Fleet (Offshore superpower — enters active combat Dec 1941!)
            st.ships[6] = [88.0, 24.0, 15.0, 5.0, 36.0];
            st.convoys[6] = 1100.0;
            st.dockyards[6] = 28.0;
            st.dockyard_focus[6] = 1; // DD + Convoys + Carriers
            st.naval_xp[6] = 60.0;
            st.zone_weight[6][SZ_ATLANTIC_GAP] = 0.40; st.zone_mission[6][SZ_ATLANTIC_GAP] = 2;
            st.zone_weight[6][SZ_CELTIC_SEA] = 0.20; st.zone_mission[6][SZ_CELTIC_SEA] = 2;
            st.zone_weight[6][SZ_WEST_MED] = 0.20; st.zone_mission[6][SZ_WEST_MED] = 4;
            st.zone_weight[6][SZ_ENGLISH_CHANNEL] = 0.20; st.zone_mission[6][SZ_ENGLISH_CHANNEL] = 4;

            // 7 SOV: Soviet Navy (Baltic + Gulf of Finland + Black Sea + Barents)
            st.ships[7] = [36.0, 10.0, 6.0, 0.0, 68.0];
            st.convoys[7] = 160.0;
            st.dockyards[7] = 14.0;
            st.dockyard_focus[7] = 5; // SS
            st.naval_xp[7] = 25.0;
            st.zone_weight[7][SZ_GULF_OF_FINLAND] = 0.30; st.zone_mission[7][SZ_GULF_OF_FINLAND] = 1;
            st.zone_weight[7][SZ_BALTIC_SEA] = 0.20; st.zone_mission[7][SZ_BALTIC_SEA] = 3;
            st.zone_weight[7][SZ_BLACK_SEA] = 0.35; st.zone_mission[7][SZ_BLACK_SEA] = 1;
            st.zone_weight[7][SZ_BARENTS_SEA] = 0.15; st.zone_mission[7][SZ_BARENTS_SEA] = 2;
        } else if is_europe {
            // Legacy 2/3-Faction Historical 1936 European Fleet Seeding (bit-exact parity!)
            st.convoys[0] = 320.0; st.dockyards[0] = 24.0; st.dockyard_focus[0] = 5; st.naval_xp[0] = 35.0;
            st.convoys[1] = 1250.0; st.dockyards[1] = 48.0; st.dockyard_focus[1] = 1; st.naval_xp[1] = 65.0;
            st.convoys[2] = 60.0; st.dockyards[2] = 4.0; st.dockyard_focus[2] = 5; st.naval_xp[2] = 25.0;
            st.ships[0] = [48.0, 16.0, 12.0, 0.0, 42.0];
            st.ships[1] = [142.0, 48.0, 28.0, 7.0, 58.0];
            if has_comintern {
                st.ships[2] = [36.0, 10.0, 6.0, 0.0, 68.0];
                st.convoys[2] = 160.0;
                st.dockyards[2] = 14.0;
            }
            st.zone_weight[0][SZ_ATLANTIC_GAP] = 0.25; st.zone_mission[0][SZ_ATLANTIC_GAP] = 3;
            st.zone_weight[0][SZ_BAY_OF_BISCAY] = 0.15; st.zone_mission[0][SZ_BAY_OF_BISCAY] = 3;
            st.zone_weight[0][SZ_BALTIC_SEA] = 0.20; st.zone_mission[0][SZ_BALTIC_SEA] = 1;
            st.zone_weight[0][SZ_SKAGERRAK] = 0.10; st.zone_mission[0][SZ_SKAGERRAK] = 1;
            st.zone_weight[0][SZ_CENTRAL_MED] = 0.20; st.zone_mission[0][SZ_CENTRAL_MED] = 1;
            st.zone_weight[0][SZ_ADRIATIC] = 0.10; st.zone_mission[0][SZ_ADRIATIC] = 0;

            st.zone_weight[1][SZ_ENGLISH_CHANNEL] = 0.20; st.zone_mission[1][SZ_ENGLISH_CHANNEL] = 1;
            st.zone_weight[1][SZ_NORTH_SEA] = 0.18; st.zone_mission[1][SZ_NORTH_SEA] = 1;
            st.zone_weight[1][SZ_ATLANTIC_GAP] = 0.22; st.zone_mission[1][SZ_ATLANTIC_GAP] = 2;
            st.zone_weight[1][SZ_CELTIC_SEA] = 0.10; st.zone_mission[1][SZ_CELTIC_SEA] = 2;
            st.zone_weight[1][SZ_WEST_MED] = 0.15; st.zone_mission[1][SZ_WEST_MED] = 1;
            st.zone_weight[1][SZ_EAST_MED] = 0.15; st.zone_mission[1][SZ_EAST_MED] = 1;

            st.zone_weight[2][SZ_GULF_OF_FINLAND] = 0.30; st.zone_mission[2][SZ_GULF_OF_FINLAND] = 1;
            st.zone_weight[2][SZ_BALTIC_SEA] = 0.20; st.zone_mission[2][SZ_BALTIC_SEA] = 3;
            st.zone_weight[2][SZ_BLACK_SEA] = 0.35; st.zone_mission[2][SZ_BLACK_SEA] = 1;
            st.zone_weight[2][SZ_BARENTS_SEA] = 0.15; st.zone_mission[2][SZ_BARENTS_SEA] = 2;
        } else {
            st.convoys[0] = 120.0; st.dockyards[0] = 8.0; st.dockyard_focus[0] = 5;
            st.convoys[1] = 200.0; st.dockyards[1] = 12.0; st.dockyard_focus[1] = 1;
            st.convoys[2] = 60.0; st.dockyards[2] = 4.0; st.dockyard_focus[2] = 5;
            st.ships[0] = [16.0, 6.0, 5.0, 0.0, 20.0];
            st.ships[1] = [4.0, 0.0, 0.0, 0.0, 5.0];
            st.zone_weight[0][SZ_BALTIC_SEA] = 1.0;
            st.zone_weight[1][SZ_BALTIC_SEA] = 1.0;
        }

        st.recompute_screen_ratios();
        st.recompute_dominance(false, false);
        st
    }

    /// Exact HOI4 4:1 Screening Ratio (`screens / (4 * capitals)`).
    #[inline]
    pub fn compute_screen_ratio(dd: f32, cl: f32, bb_ca: f32, cv: f32) -> f32 {
        let screens = (dd + cl).max(0.0);
        let capitals = (bb_ca + cv).max(0.0);
        if capitals < 0.5 {
            1.0
        } else {
            (screens / (HOI4_SCREEN_RATIO_REQUIRED * capitals)).clamp(0.0, 1.0)
        }
    }

    #[inline]
    pub fn recompute_screen_ratios(&mut self) {
        for f in 0..self.num_nations.min(MAX_NATIONS) {
            self.screen_ratio[f] = Self::compute_screen_ratio(
                self.ships[f][0],
                self.ships[f][1],
                self.ships[f][2],
                self.ships[f][3],
            );
        }
    }

    /// Exact Magna Europa Strike-Force Multi-Region Dominance Decay (`1.0 - 0.025 * (n_regions - 1)`).
    #[inline]
    pub fn strike_force_multiregion_mult(active_strike_zones: usize) -> f32 {
        if active_strike_zones <= 1 {
            1.0
        } else {
            (1.0 - ME_NAVAL_DOMINANCE_STRIKE_DECAY * (active_strike_zones as f32 - 1.0)).max(0.45)
        }
    }

    pub fn set_mission(&mut self, country: CountryId, zone: u8, mission: u8, weight: f32) {
        let f = country as usize;
        let z = zone as usize;
        if f >= self.num_nations || z >= NUM_SEA_ZONES {
            return;
        }
        self.zone_mission[f][z] = mission.min(4);
        self.zone_weight[f][z] = weight.clamp(0.0, 1.0);
        let sum: f32 = self.zone_weight[f].iter().sum();
        if sum > 1.001 {
            let inv = 1.0 / sum;
            for w in &mut self.zone_weight[f] {
                *w *= inv;
            }
        }
    }

    pub fn design_ship_variant(
        &mut self,
        country: CountryId,
        hull_slot: u8,
        battery_id: u8,
        armor_id: u8,
        engine_tier: u8,
        special_id: u8,
    ) -> bool {
        let f = country as usize;
        let h = hull_slot as usize;
        if f >= self.num_nations || h >= NUM_SHIP_HULLS {
            return false;
        }
        const XP_COST: f32 = 15.0;
        if self.naval_xp[f] < XP_COST {
            return false;
        }
        self.naval_xp[f] -= XP_COST;
        self.variants[f][h] = ShipVariant::build(hull_slot, battery_id, armor_id, engine_tier, special_id);
        self.ship_designs_created[f] = self.ship_designs_created[f].saturating_add(1);
        true
    }

    pub fn set_dockyard_focus(&mut self, country: CountryId, hull_slot: u8) {
        let f = country as usize;
        if f < self.num_nations && (hull_slot as usize) < NUM_DOCKYARD_SLOTS {
            self.dockyard_focus[f] = hull_slot;
        }
    }

    /// Queue a legal amphibious invasion (enforcing ME `NAVAL_INVASION_PLAN_CAP = 2` & `DIVISION_CAP = 10`).
    pub fn queue_amphibious_invasion(
        &mut self,
        country: CountryId,
        target_sea_zone: u8,
        target_port_prov: u16,
        num_divs: u8,
    ) -> bool {
        let f = country as usize;
        if f >= self.num_nations || (target_sea_zone as usize) >= NUM_SEA_ZONES || num_divs == 0 {
            return false;
        }
        let capped_divs = num_divs.min(ME_NAVAL_INVASION_DIV_CAP);
        let req_convoys = capped_divs as f32 * 8.0;
        if self.convoys[f] < req_convoys {
            return false;
        }
        if let Some(slot) = self.invasions[f].iter_mut().find(|p| !p.active) {
            *slot = AmphibiousPlan {
                active: true,
                country,
                target_sea_zone,
                target_port_prov,
                num_divs: capped_divs,
                prep_days: 0.0,
                req_days: (capped_divs as f32 * 7.0).max(14.0),
                launched: false,
            };
            true
        } else {
            false
        }
    }

    /// Recompute live Naval Dominance across all 18 sea zones (pools allied coalition fleets per faction!).
    pub fn recompute_dominance(&mut self, has_magnetron_0: bool, has_magnetron_1: bool) {
        let mut has_mag = [false; MAX_NATIONS];
        has_mag[0] = has_magnetron_0;
        has_mag[1] = has_magnetron_1;
        if self.is_8nation {
            has_mag[3] = has_magnetron_1;
            has_mag[6] = has_magnetron_1;
        }
        self.recompute_dominance_nations(&has_mag, &[true; MAX_NATIONS]);
    }

    pub fn recompute_dominance_nations(&mut self, has_mag: &[bool; MAX_NATIONS], active_mask: &[bool; MAX_NATIONS]) {
        let nn = self.num_nations.min(MAX_NATIONS);
        let mut strike_counts = [0usize; MAX_NATIONS];
        let mut total_fleet_dom = [0.0f32; MAX_NATIONS];
        for n in 0..nn {
            if !active_mask[n] {
                continue;
            }
            for z in 0..NUM_SEA_ZONES {
                if self.zone_weight[n][z] > 0.02 && self.zone_mission[n][z] == 1 {
                    strike_counts[n] += 1;
                }
            }
            let mut pwr = 0.0f32;
            for h in 0..NUM_SHIP_HULLS {
                pwr += self.ships[n][h] * self.variants[n][h].dominance_power;
            }
            pwr *= 0.70 + 0.30 * self.screen_ratio[n];
            let r_bon = if has_mag[n] { 1.18 } else { 1.0 };
            total_fleet_dom[n] = pwr * r_bon;
        }

        for z in 0..NUM_SEA_ZONES {
            let mut zp = [0.0f32; 3];
            for n in 0..nn {
                if !active_mask[n] {
                    continue;
                }
                let w = self.zone_weight[n][z];
                if w <= 0.005 {
                    continue;
                }
                let mission_mult = match self.zone_mission[n][z] {
                    0 => 0.90,
                    1 => Self::strike_force_multiregion_mult(strike_counts[n]),
                    2 => 0.75,
                    3 => 0.40,
                    4 => 1.10,
                    _ => 0.80,
                };
                let fac = nation_faction(n as CountryId, self.is_8nation) as usize;
                if fac < 3 {
                    zp[fac] += total_fleet_dom[n] * w * mission_mult;
                }
            }
            let sum = zp[0] + zp[1] + zp[2];
            if sum > 1.0 {
                for f in 0..3 {
                    self.faction_dominance[f][z] = zp[f] / sum;
                }
            } else {
                for f in 0..3 {
                    self.faction_dominance[f][z] = 0.0;
                }
            }
            for n in 0..nn {
                let fac = nation_faction(n as CountryId, self.is_8nation) as usize;
                self.dominance[n][z] = if fac < 3 { self.faction_dominance[fac][z] } else { 0.0 };
            }
        }
    }

    /// Daily Naval Simulation Tick supporting both legacy 2/3-faction and V5 8-Nation pooled coalition warfare!
    pub fn tick_daily(
        &mut self,
        at_war: &[[bool; 3]; 3],
        fuel_ratios: [f32; 3],
        dockyard_output_mults: [f32; 3],
        has_magnetron: [bool; 3],
        has_snorkel: [bool; 3],
        air_naval_strike: [f32; 3],
    ) -> Vec<ExecutedLanding> {
        let mut fr = [1.0f32; MAX_NATIONS];
        let mut dm = [1.0f32; MAX_NATIONS];
        let mut hm = [false; MAX_NATIONS];
        let mut hs = [false; MAX_NATIONS];
        let mut an = [0.0f32; MAX_NATIONS];
        for i in 0..3 {
            fr[i] = fuel_ratios[i];
            dm[i] = dockyard_output_mults[i];
            hm[i] = has_magnetron[i];
            hs[i] = has_snorkel[i];
            an[i] = air_naval_strike[i];
        }
        self.tick_daily_nations(at_war, &fr, &dm, &hm, &hs, &an, &[true; MAX_NATIONS], &[true; MAX_NATIONS])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tick_daily_nations(
        &mut self,
        at_war: &[[bool; 3]; 3],
        fuel_ratios: &[f32; MAX_NATIONS],
        dockyard_output_mults: &[f32; MAX_NATIONS],
        has_magnetron: &[bool; MAX_NATIONS],
        has_snorkel: &[bool; MAX_NATIONS],
        air_naval_strike: &[f32; MAX_NATIONS],
        active_mask: &[bool; MAX_NATIONS],
        war_ready_mask: &[bool; MAX_NATIONS],
    ) -> Vec<ExecutedLanding> {
        let nn = self.num_nations.min(MAX_NATIONS);
        let mut landings = Vec::new();
        self.recompute_screen_ratios();

        // 1. Daily Dockyard Production per active nation
        for n in 0..nn {
            if !active_mask[n] {
                continue;
            }
            let dy = self.dockyards[n];
            if dy < 0.5 {
                continue;
            }
            let daily_ic = dy * 2.5 * dockyard_output_mults[n].clamp(0.5, 2.5);
            let focus = (self.dockyard_focus[n] as usize).min(NUM_DOCKYARD_SLOTS - 1);
            let conv_share = if focus == 0 {
                1.0
            } else if self.convoys[n] < 350.0 {
                0.25
            } else {
                0.08
            };
            self.ship_progress_ic[n][0] += daily_ic * conv_share;
            while self.ship_progress_ic[n][0] >= 70.0 {
                self.ship_progress_ic[n][0] -= 70.0;
                self.convoys[n] += 1.0;
            }
            if focus > 0 {
                let hull = focus - 1;
                self.ship_progress_ic[n][focus] += daily_ic * (1.0 - conv_share);
                let cost = self.variants[n][hull].ic_cost.max(400.0);
                while self.ship_progress_ic[n][focus] >= cost {
                    self.ship_progress_ic[n][focus] -= cost;
                    self.ships[n][hull] += 1.0;
                }
            }
            self.naval_xp[n] = (self.naval_xp[n] + 0.08 + 0.002 * dy).min(500.0);
        }

        // 2. Recompute live 18-zone Pooled Naval Dominance
        self.recompute_dominance_nations(has_magnetron, war_ready_mask);

        if !self.enabled {
            return landings;
        }

        // 3. Daily Pooled Sea Battles & Convoy Raiding across all hostile faction pairs
        let mut raid_pressure = [0.0f32; 3];
        let mut escort_power = [0.0f32; 3];

        for z in 0..NUM_SEA_ZONES {
            let mut fac_atk = [0.0f32; 3];
            let mut fac_w = [0.0f32; 3];
            let mut fac_scr_sum = [0.0f32; 3];
            let mut nat_share = [0.0f32; MAX_NATIONS];
            let is_shipping_lane = matches!(
                z,
                SZ_ATLANTIC_GAP
                    | SZ_BAY_OF_BISCAY
                    | SZ_CELTIC_SEA
                    | SZ_NORWEGIAN_SEA
                    | SZ_BARENTS_SEA
                    | SZ_WEST_MED
                    | SZ_CENTRAL_MED
                    | SZ_EAST_MED
                    | SZ_BALTIC_SEA
                    | SZ_SKAGERRAK
            );

            for n in 0..nn {
                if !active_mask[n] || !war_ready_mask[n] {
                    continue;
                }
                let w = self.zone_weight[n][z];
                if w <= 0.01 {
                    continue;
                }
                let f = nation_faction(n as CountryId, self.is_8nation) as usize;
                if f >= 3 {
                    continue;
                }
                let fuel_m = 0.35 + 0.65 * fuel_ratios[n].clamp(0.0, 1.0);
                if self.zone_mission[n][z] == 2 || self.zone_mission[n][z] == 0 {
                    let dd_asw = self.ships[n][0] * self.variants[n][0].asw_atk;
                    let cl_asw = self.ships[n][1] * self.variants[n][1].asw_atk * 0.5;
                    let rad_m = if has_magnetron[n] { 1.35 } else { 1.0 };
                    escort_power[f] += w * (dd_asw + cl_asw) * fuel_m * rad_m;
                }
                if is_shipping_lane && w > 0.02 && self.zone_mission[n][z] == 3 {
                    let snk = if has_snorkel[n] { 1.35 } else { 1.0 };
                    let sub_pwr = self.ships[n][4] * self.variants[n][4].torpedo_atk * w * fuel_m * snk;
                    for e in 0..3 {
                        if e != f && at_war[f][e] {
                            raid_pressure[e] += sub_pwr * 0.018;
                        }
                    }
                }
                if w > 0.02 {
                    let surf_pwr = (self.ships[n][2] * self.variants[n][2].surface_atk
                        + self.ships[n][3] * self.variants[n][3].surface_atk * 1.25
                        + self.ships[n][1] * self.variants[n][1].surface_atk
                        + (self.ships[n][0] * self.variants[n][0].torpedo_atk
                            + self.ships[n][4] * self.variants[n][4].torpedo_atk * 0.35)
                            * 0.15
                        + air_naval_strike[n] * 0.4)
                        * w
                        * fuel_m;
                    fac_atk[f] += surf_pwr;
                    fac_w[f] += w;
                    fac_scr_sum[f] += self.screen_ratio[n] * w;
                    nat_share[n] = w;
                }
            }

            for a in 0..3 {
                for b in (a + 1)..3 {
                    if !at_war[a][b] || fac_w[a] <= 0.02 || fac_w[b] <= 0.02 {
                        continue;
                    }
                    let scr_a = (fac_scr_sum[a] / fac_w[a].max(1e-4)).clamp(0.0, 1.0);
                    let scr_b = (fac_scr_sum[b] / fac_w[b].max(1e-4)).clamp(0.0, 1.0);
                    let torp_crit_on_b = 1.0 + 3.0 * (1.0 - scr_b);
                    let torp_crit_on_a = 1.0 + 3.0 * (1.0 - scr_a);
                    let dmg_to_b = (fac_atk[a] * (0.85 + 0.15 * torp_crit_on_b) * 0.000085).min(0.45);
                    let dmg_to_a = (fac_atk[b] * (0.85 + 0.15 * torp_crit_on_a) * 0.000085).min(0.45);

                    let mut sunk_b_tot = 0.0f32;
                    let mut sunk_a_tot = 0.0f32;
                    for n in 0..nn {
                        if nat_share[n] <= 0.0 {
                            continue;
                        }
                        let nf = nation_faction(n as CountryId, self.is_8nation) as usize;
                        if nf == b {
                            let frac = nat_share[n] / fac_w[b].max(1e-4);
                            sunk_b_tot += self.apply_fleet_attrition(n, dmg_to_b * frac, torp_crit_on_b);
                        } else if nf == a {
                            let frac = nat_share[n] / fac_w[a].max(1e-4);
                            sunk_a_tot += self.apply_fleet_attrition(n, dmg_to_a * frac, torp_crit_on_a);
                        }
                    }
                    for n in 0..nn {
                        if nat_share[n] <= 0.0 {
                            continue;
                        }
                        let nf = nation_faction(n as CountryId, self.is_8nation) as usize;
                        if nf == a {
                            let frac = nat_share[n] / fac_w[a].max(1e-4);
                            self.enemy_ships_sunk[n] += sunk_b_tot * frac;
                            self.naval_xp[n] = (self.naval_xp[n] + sunk_b_tot * frac * 1.8).min(500.0);
                        } else if nf == b {
                            let frac = nat_share[n] / fac_w[b].max(1e-4);
                            self.enemy_ships_sunk[n] += sunk_a_tot * frac;
                            self.naval_xp[n] = (self.naval_xp[n] + sunk_a_tot * frac * 1.8).min(500.0);
                        }
                    }
                }
            }
        }

        // 4. Resolve Daily Convoy Losses & Live Maritime Supply/Trade Efficiency (`0.15..=1.0`) per faction & nation
        for f in 0..3 {
            let mut fac_convoys = 0.0f32;
            for n in 0..nn {
                if active_mask[n] && nation_faction(n as CountryId, self.is_8nation) as usize == f {
                    fac_convoys += self.convoys[n];
                }
            }
            let rp = raid_pressure[f];
            let fac_eff = if rp > 0.05 {
                let esc = (escort_power[f] * 0.015).max(0.1);
                let net_raid = (rp / (rp + esc)).clamp(0.0, 0.90);
                let lost = (net_raid * 2.8 * (fac_convoys / 400.0).clamp(0.25, 2.0)).min(fac_convoys);
                if fac_convoys > 1e-3 {
                    for n in 0..nn {
                        if active_mask[n] && nation_faction(n as CountryId, self.is_8nation) as usize == f {
                            let share = self.convoys[n] / fac_convoys;
                            self.convoys[n] = (self.convoys[n] - lost * share).max(0.0);
                        }
                    }
                }
                // Credit convoy kills & ASW sub losses proportionally across ALL warring enemy factions' subs!
                let mut sub_tot = 0.0f32;
                for en in 0..nn {
                    let ef = nation_faction(en as CountryId, self.is_8nation) as usize;
                    if ef < 3 && ef != f && at_war[f][ef] && active_mask[en] && war_ready_mask[en] {
                        sub_tot += self.ships[en][4];
                    }
                }
                if sub_tot > 0.1 {
                    for en in 0..nn {
                        let ef = nation_faction(en as CountryId, self.is_8nation) as usize;
                        if ef < 3 && ef != f && at_war[f][ef] && active_mask[en] && war_ready_mask[en] {
                            let sh = self.ships[en][4] / sub_tot;
                            self.convoys_sunk[en] += lost * sh;
                            let sub_loss = (esc * 0.006 * sh).min(self.ships[en][4] * 0.03);
                            self.ships[en][4] = (self.ships[en][4] - sub_loss).max(0.0);
                        }
                    }
                }
                let convoy_stock_m = (fac_convoys / 250.0).clamp(0.20, 1.0);
                ((1.0 - net_raid * 0.65) * convoy_stock_m).clamp(0.15, 1.0)
            } else {
                let target = (fac_convoys / 180.0).clamp(0.30, 1.0);
                (self.faction_convoy_eff[f] * 0.92 + target * 0.08).clamp(0.15, 1.0)
            };
            self.faction_convoy_eff[f] = fac_eff;
            for n in 0..nn {
                if nation_faction(n as CountryId, self.is_8nation) as usize == f {
                    self.convoy_efficiency[n] = fac_eff;
                }
            }
        }

        // 5. Advance & Execute Amphibious Invasions (`>= 50%` Coalition Naval Dominance + Shore Bombardment!)
        for n in 0..nn {
            if !active_mask[n] || !war_ready_mask[n] {
                continue;
            }
            let fac = nation_faction(n as CountryId, self.is_8nation) as usize;
            if fac >= 3 {
                continue;
            }
            let shore_bombard = ((self.ships[n][2] * 0.012) + (self.ships[n][1] * 0.003)).clamp(0.0, 0.25);
            for slot in &mut self.invasions[n] {
                if !slot.active {
                    continue;
                }
                let z = slot.target_sea_zone as usize;
                slot.prep_days += 1.0;
                let any_war = at_war[fac].iter().any(|&w| w);
                if any_war
                    && slot.prep_days >= slot.req_days
                    && self.faction_dominance[fac][z] >= HOI4_INVASION_DOMINANCE_REQ
                    && self.convoys[n] >= slot.num_divs as f32 * 6.0
                {
                    self.convoys[n] = (self.convoys[n] - slot.num_divs as f32 * 1.5).max(0.0);
                    self.invasions_launched[n] = self.invasions_launched[n].saturating_add(1);
                    landings.push(ExecutedLanding {
                        country: n as CountryId,
                        target_sea_zone: slot.target_sea_zone,
                        target_port_prov: slot.target_port_prov,
                        num_divs: slot.num_divs,
                        shore_bombard_bonus: shore_bombard,
                    });
                    slot.active = false;
                    slot.launched = true;
                } else if slot.prep_days > slot.req_days + 180.0 {
                    slot.active = false;
                }
            }
        }

        self.recompute_screen_ratios();
        landings
    }

    fn apply_fleet_attrition(&mut self, f: usize, dmg: f32, torp_crit: f32) -> f32 {
        let mut total_sunk = 0.0f32;
        // Screens absorb bulk of light fire; unscreened capitals take amplified torpedo crits!
        let weights = [
            0.48,                          // DD
            0.22,                          // CL
            0.12 * torp_crit.min(2.5),     // BB/CA (exposed if unscreened!)
            0.05 * torp_crit.min(2.5),     // CV
            0.13,                          // SS
        ];
        for h in 0..NUM_SHIP_HULLS {
            let loss = (dmg * weights[h]).min(self.ships[f][h]);
            self.ships[f][h] = (self.ships[f][h] - loss).max(0.0);
            total_sunk += loss;
        }
        total_sunk
    }

    /// Compact M3/V5 RL Naval Strategic Action (`op: 1..=16`) — invoked by Layer 3 `FactorizedEventHead`!
    pub fn apply_rl_op(&mut self, country: CountryId, op: u8, best_enemy_port: Option<(u8, u16)>) -> bool {
        let f = country as usize;
        if f >= self.num_nations || op == 0 {
            return false;
        }
        match op {
            // 1..=6: Dockyard Sticky Focus (`Convoy / DD / CL / BB / CV / SS`)
            1..=6 => {
                self.set_dockyard_focus(country, op - 1);
                true
            }
            // 7: Atlantic U-Boat Wolfpack Posture (Convoy Raiding Atlantic + Biscay)
            7 => {
                self.set_mission(country, SZ_ATLANTIC_GAP as u8, 3, 0.35);
                self.set_mission(country, SZ_BAY_OF_BISCAY as u8, 3, 0.20);
                true
            }
            // 8: Atlantic & Home Waters Escort Posture (Escort Atlantic + Celtic + Channel Strike)
            8 => {
                self.set_mission(country, SZ_ATLANTIC_GAP as u8, 2, 0.30);
                self.set_mission(country, SZ_CELTIC_SEA as u8, 2, 0.15);
                self.set_mission(country, SZ_ENGLISH_CHANNEL as u8, 1, 0.25);
                true
            }
            // 9: English Channel / North Sea Strike Force (Sealion / Home Fleet!)
            9 => {
                self.set_mission(country, SZ_ENGLISH_CHANNEL as u8, 4, 0.35);
                self.set_mission(country, SZ_NORTH_SEA as u8, 1, 0.25);
                true
            }
            // 10: Baltic & Skagerrak Iron-Ore Supremacy
            10 => {
                self.set_mission(country, SZ_BALTIC_SEA as u8, 1, 0.30);
                self.set_mission(country, SZ_SKAGERRAK as u8, 1, 0.20);
                true
            }
            // 11: Mediterranean Contest (Central + West + East Med!)
            11 => {
                self.set_mission(country, SZ_CENTRAL_MED as u8, 1, 0.25);
                self.set_mission(country, SZ_WEST_MED as u8, 1, 0.20);
                self.set_mission(country, SZ_EAST_MED as u8, 1, 0.20);
                true
            }
            // 12: Black Sea / Arctic Convoy Escort
            12 => {
                self.set_mission(country, SZ_BLACK_SEA as u8, 1, 0.25);
                self.set_mission(country, SZ_NORWEGIAN_SEA as u8, 2, 0.20);
                true
            }
            // 13: Upgrade DD ASW/Sonar Variant (MtG Ship Designer)
            13 => {
                let cur = self.variants[f][0];
                self.design_ship_variant(country, 0, (cur.battery_id + 1).min(3), cur.armor_id, (cur.engine_tier + 1).min(3), 1)
            }
            // 14: Upgrade SS Torpedo/Snorkel Variant (MtG Ship Designer)
            14 => {
                let cur = self.variants[f][4];
                self.design_ship_variant(country, 4, (cur.battery_id + 1).min(3), 0, (cur.engine_tier + 1).min(3), 2)
            }
            // 15: Upgrade BB/CV Capital Variant (MtG Ship Designer)
            15 => {
                let h = if self.ships[f][3] >= 2.0 { 3 } else { 2 };
                let cur = self.variants[f][h];
                self.design_ship_variant(country, h as u8, (cur.battery_id + 1).min(3), (cur.armor_id + 1).min(3), (cur.engine_tier + 1).min(3), 3)
            }
            // 16: Queue Real Amphibious Naval Invasion (10-div ME max cap!)
            16 => {
                if let Some((sz, port_prov)) = best_enemy_port {
                    self.set_mission(country, sz, 4, 0.40);
                    self.queue_amphibious_invasion(country, sz, port_prov, ME_NAVAL_INVASION_DIV_CAP)
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// Active amphibious invasions count for `country`.
    #[inline]
    pub fn active_invasion_count(&self, f: usize) -> u8 {
        if f >= self.num_nations {
            return 0;
        }
        self.invasions[f].iter().filter(|p| p.active).count() as u8
    }

    /// Total surface+sub ships for `country`.
    #[inline]
    pub fn total_ships(&self, f: usize) -> f32 {
        if f >= self.num_nations {
            0.0
        } else {
            self.ships[f].iter().sum()
        }
    }

    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        for f in 0..self.num_nations.min(MAX_NATIONS) {
            for s in &self.ships[f] {
                h ^= (*s * 100.0) as u64;
                h = h.wrapping_mul(PRIME);
            }
            h ^= ((self.convoys[f] * 10.0) as u64)
                | (((self.convoy_efficiency[f] * 1000.0) as u64) << 24)
                | ((self.dockyard_focus[f] as u64) << 40)
                | ((self.invasions_launched[f] as u64) << 48);
            h = h.wrapping_mul(PRIME);
            for z in 0..NUM_SEA_ZONES {
                h ^= ((self.dominance[f][z] * 1000.0) as u64) | ((self.zone_mission[f][z] as u64) << 16);
                h = h.wrapping_mul(PRIME);
            }
        }
        h
    }
}
