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

/// Complete M3 Naval Warfare, Fleet Pool, Dockyard Production, Sea Zone Dominance & Amphibious Engine.
#[derive(Debug, Clone)]
pub struct NavalState {
    pub enabled: bool,
    /// Per-faction live ship counts `[faction][hull: 0=DD, 1=CL, 2=BB/CA, 3=CV, 4=SS]`.
    pub ships: [[f32; NUM_SHIP_HULLS]; 3],
    /// Per-faction live merchant convoys.
    pub convoys: [f32; 3],
    /// Per-faction naval dockyards (initial historical + constructed).
    pub dockyards: [f32; 3],
    /// Sticky dockyard focus (`0=Convoy, 1=DD, 2=CL, 3=BB, 4=CV, 5=SS`).
    pub dockyard_focus: [u8; 3],
    /// Accumulated IC toward next ship per slot (`[faction][0..6]`).
    pub ship_progress_ic: [[f32; NUM_DOCKYARD_SLOTS]; 3],
    /// MtG ship designs (`[faction][0..5]`).
    pub variants: [[ShipVariant; NUM_SHIP_HULLS]; 3],
    /// Naval XP earned from exercises & sea battles (`0..=500`).
    pub naval_xp: [f32; 3],
    /// Per-faction naval mission per sea zone (`0=Patrol, 1=StrikeForce, 2=ConvoyEscort, 3=ConvoyRaiding, 4=InvasionSupport`).
    pub zone_mission: [[u8; NUM_SEA_ZONES]; 3],
    /// Per-faction fleet allocation weight across the 18 sea zones.
    pub zone_weight: [[f32; NUM_SEA_ZONES]; 3],
    /// Computed live Naval Dominance `[faction][sea_zone]` (`0.0..=1.0`, sums <= 1.0 per zone).
    pub dominance: [[f32; NUM_SEA_ZONES]; 3],
    /// Live screening ratio `[faction]` (`>= 1.0` means full 4:1 screen coverage!).
    pub screen_ratio: [f32; 3],
    /// Live maritime convoy supply & trade efficiency (`0.15..=1.0`) — physically throttles UK resources & US Lend-Lease!
    pub convoy_efficiency: [f32; 3],
    /// Cumulative telemetry counters for RL & `me-diff` audit.
    pub convoys_sunk: [f32; 3],
    pub enemy_ships_sunk: [f32; 3],
    pub invasions_launched: [u16; 3],
    pub ship_designs_created: [u16; 3],
    /// Active amphibious invasion slots (`3 factions × 2 concurrent ME plans`).
    pub invasions: [[AmphibiousPlan; ME_NAVAL_INVASION_PLAN_CAP]; 3],
}

impl Default for NavalState {
    fn default() -> Self {
        Self::for_scenario(false, false)
    }
}

impl NavalState {
    pub fn for_scenario(is_europe: bool, has_comintern: bool) -> Self {
        let mut st = Self {
            enabled: is_europe,
            ships: [[0.0; NUM_SHIP_HULLS]; 3],
            convoys: [120.0, 200.0, 60.0],
            dockyards: [8.0, 12.0, 4.0],
            dockyard_focus: [5, 1, 5], // GER -> SS/DD, ENG -> DD/Convoy, SOV -> SS
            ship_progress_ic: [[0.0; NUM_DOCKYARD_SLOTS]; 3],
            variants: [
                ShipVariant::default_bank(),
                ShipVariant::default_bank(),
                ShipVariant::default_bank(),
            ],
            naval_xp: [35.0, 65.0, 25.0],
            zone_mission: [[1; NUM_SEA_ZONES]; 3],
            zone_weight: [[0.0; NUM_SEA_ZONES]; 3],
            dominance: [[0.0; NUM_SEA_ZONES]; 3],
            screen_ratio: [1.0; 3],
            convoy_efficiency: [1.0; 3],
            convoys_sunk: [0.0; 3],
            enemy_ships_sunk: [0.0; 3],
            invasions_launched: [0; 3],
            ship_designs_created: [0; 3],
            invasions: [[AmphibiousPlan::default(); ME_NAVAL_INVASION_PLAN_CAP]; 3],
        };

        if is_europe {
            // Historical 1936 European Fleet Seeding (Kriegsmarine+Regia Marina / Royal Navy+Marine Nationale / Soviet Navy)
            // [DD, CL, BB/CA, CV, SS]
            st.ships[0] = [48.0, 16.0, 12.0, 0.0, 42.0];
            st.convoys[0] = 320.0;
            st.dockyards[0] = 24.0;

            st.ships[1] = [142.0, 48.0, 28.0, 7.0, 58.0];
            st.convoys[1] = 1250.0;
            st.dockyards[1] = 48.0;

            if has_comintern {
                st.ships[2] = [36.0, 10.0, 6.0, 0.0, 68.0];
                st.convoys[2] = 160.0;
                st.dockyards[2] = 14.0;
            }

            // Sensible starting theater naval posture:
            // Axis: U-boat raiding in Atlantic/Biscay, Surface Fleet in Baltic/Skagerrak & Central Med (Regia Marina!)
            st.zone_weight[0][SZ_ATLANTIC_GAP] = 0.25;
            st.zone_mission[0][SZ_ATLANTIC_GAP] = 3; // Convoy Raiding
            st.zone_weight[0][SZ_BAY_OF_BISCAY] = 0.15;
            st.zone_mission[0][SZ_BAY_OF_BISCAY] = 3;
            st.zone_weight[0][SZ_BALTIC_SEA] = 0.20;
            st.zone_mission[0][SZ_BALTIC_SEA] = 1; // Strike Force (protects Swedish Iron!)
            st.zone_weight[0][SZ_SKAGERRAK] = 0.10;
            st.zone_mission[0][SZ_SKAGERRAK] = 1;
            st.zone_weight[0][SZ_CENTRAL_MED] = 0.20;
            st.zone_mission[0][SZ_CENTRAL_MED] = 1;
            st.zone_weight[0][SZ_ADRIATIC] = 0.10;
            st.zone_mission[0][SZ_ADRIATIC] = 0;

            // Allies: Home Fleet (Channel / North Sea), Atlantic Escort, Med (West & East Med)
            st.zone_weight[1][SZ_ENGLISH_CHANNEL] = 0.20;
            st.zone_mission[1][SZ_ENGLISH_CHANNEL] = 1;
            st.zone_weight[1][SZ_NORTH_SEA] = 0.18;
            st.zone_mission[1][SZ_NORTH_SEA] = 1;
            st.zone_weight[1][SZ_ATLANTIC_GAP] = 0.22;
            st.zone_mission[1][SZ_ATLANTIC_GAP] = 2; // Convoy Escort
            st.zone_weight[1][SZ_CELTIC_SEA] = 0.10;
            st.zone_mission[1][SZ_CELTIC_SEA] = 2;
            st.zone_weight[1][SZ_WEST_MED] = 0.15;
            st.zone_mission[1][SZ_WEST_MED] = 1;
            st.zone_weight[1][SZ_EAST_MED] = 0.15;
            st.zone_mission[1][SZ_EAST_MED] = 1;

            // Comintern: Baltic + Gulf of Finland + Black Sea + Barents
            st.zone_weight[2][SZ_GULF_OF_FINLAND] = 0.30;
            st.zone_mission[2][SZ_GULF_OF_FINLAND] = 1;
            st.zone_weight[2][SZ_BALTIC_SEA] = 0.20;
            st.zone_mission[2][SZ_BALTIC_SEA] = 3;
            st.zone_weight[2][SZ_BLACK_SEA] = 0.35;
            st.zone_mission[2][SZ_BLACK_SEA] = 1;
            st.zone_weight[2][SZ_BARENTS_SEA] = 0.15;
            st.zone_mission[2][SZ_BARENTS_SEA] = 2;
        } else {
            // Minimal Baltic coastal naval presence for Poland 1939 theater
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
        for f in 0..3 {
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
        if f >= 3 || z >= NUM_SEA_ZONES {
            return;
        }
        self.zone_mission[f][z] = mission.min(4);
        self.zone_weight[f][z] = weight.clamp(0.0, 1.0);
        // Normalize weights if total exceeds 1.0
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
        if f >= 3 || h >= NUM_SHIP_HULLS {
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
        if f < 3 && (hull_slot as usize) < NUM_DOCKYARD_SLOTS {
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
        if f >= 3 || (target_sea_zone as usize) >= NUM_SEA_ZONES || num_divs == 0 {
            return false;
        }
        let capped_divs = num_divs.min(ME_NAVAL_INVASION_DIV_CAP);
        let req_convoys = capped_divs as f32 * 8.0;
        if self.convoys[f] < req_convoys {
            return false;
        }
        // Find free slot among the 2 ME concurrent invasion plans
        if let Some(slot) = self.invasions[f].iter_mut().find(|p| !p.active) {
            *slot = AmphibiousPlan {
                active: true,
                country,
                target_sea_zone,
                target_port_prov,
                num_divs: capped_divs,
                prep_days: 0.0,
                req_days: (capped_divs as f32 * 7.0).max(14.0), // Exact HOI4 7 days/div!
                launched: false,
            };
            true
        } else {
            false
        }
    }

    /// Recompute live Naval Dominance across all 18 sea zones using exact ME Strike-Force Multi-Region Decay!
    pub fn recompute_dominance(&mut self, has_magnetron_0: bool, has_magnetron_1: bool) {
        let radar_bonus = [
            if has_magnetron_0 { 1.18 } else { 1.0 },
            if has_magnetron_1 { 1.18 } else { 1.0 },
            1.0,
        ];
        // Count active strike-force zones per faction for exact ME 0.025 decay
        let mut strike_counts = [0usize; 3];
        for f in 0..3 {
            for z in 0..NUM_SEA_ZONES {
                if self.zone_weight[f][z] > 0.02 && self.zone_mission[f][z] == 1 {
                    strike_counts[f] += 1;
                }
            }
        }
        let mut total_fleet_dom = [0.0f32; 3];
        for f in 0..3 {
            let mut pwr = 0.0f32;
            for h in 0..NUM_SHIP_HULLS {
                pwr += self.ships[f][h] * self.variants[f][h].dominance_power;
            }
            // Screening penalty on surface fleet dominance if capitals are unscreened
            pwr *= 0.70 + 0.30 * self.screen_ratio[f];
            total_fleet_dom[f] = pwr * radar_bonus[f];
        }

        for z in 0..NUM_SEA_ZONES {
            let mut zp = [0.0f32; 3];
            for f in 0..3 {
                let w = self.zone_weight[f][z];
                if w <= 0.005 {
                    continue;
                }
                let mission_mult = match self.zone_mission[f][z] {
                    0 => 0.90, // Patrol
                    1 => Self::strike_force_multiregion_mult(strike_counts[f]), // Strike Force with exact ME decay!
                    2 => 0.75, // Convoy Escort
                    3 => 0.40, // Convoy Raiding (subs project less surface dominance)
                    4 => 1.10, // Invasion Support
                    _ => 0.80,
                };
                zp[f] = total_fleet_dom[f] * w * mission_mult;
            }
            let sum = zp[0] + zp[1] + zp[2];
            if sum > 1.0 {
                for f in 0..3 {
                    self.dominance[f][z] = zp[f] / sum;
                }
            } else {
                for f in 0..3 {
                    self.dominance[f][z] = 0.0;
                }
            }
        }
    }

    /// Daily Naval Simulation Tick:
    /// 1) Sticky Dockyard construction (`2.5 IC/day/dockyard` × `mefo/tech` bonus)
    /// 2) Sea Zone Dominance (`ME 0.025` multi-region strike decay)
    /// 3) Surface + Carrier + Submarine Battles with exact 4:1 Screening Ratio torpedo crit mechanics
    /// 4) Convoy Raiding vs Escort driving real `convoy_efficiency[0..3]`
    /// 5) Amphibious Invasion preparation & execution (`>=50%` dominance + Shore Bombardment bonus!)
    pub fn tick_daily(
        &mut self,
        at_war: &[[bool; 3]; 3],
        fuel_ratios: [f32; 3],
        dockyard_output_mults: [f32; 3],
        has_magnetron: [bool; 3],
        has_snorkel: [bool; 3],
        air_naval_strike: [f32; 3],
    ) -> Vec<ExecutedLanding> {
        let mut landings = Vec::new();
        self.recompute_screen_ratios();

        // 1. Daily Dockyard Production (sticky focus + 25% baseline Convoy replenishment)
        for f in 0..3 {
            let dy = self.dockyards[f];
            if dy < 0.5 {
                continue;
            }
            let daily_ic = dy * 2.5 * dockyard_output_mults[f].clamp(0.5, 2.5);
            // Always route 20% of dockyards to Convoys if convoys < 400 (or 100% if focus == 0)
            let focus = (self.dockyard_focus[f] as usize).min(NUM_DOCKYARD_SLOTS - 1);
            let conv_share = if focus == 0 {
                1.0
            } else if self.convoys[f] < 350.0 {
                0.25
            } else {
                0.08
            };
            self.ship_progress_ic[f][0] += daily_ic * conv_share;
            while self.ship_progress_ic[f][0] >= 70.0 {
                self.ship_progress_ic[f][0] -= 70.0;
                self.convoys[f] += 1.0;
            }
            if focus > 0 {
                let hull = focus - 1;
                self.ship_progress_ic[f][focus] += daily_ic * (1.0 - conv_share);
                let cost = self.variants[f][hull].ic_cost.max(400.0);
                while self.ship_progress_ic[f][focus] >= cost {
                    self.ship_progress_ic[f][focus] -= cost;
                    self.ships[f][hull] += 1.0;
                }
            }
            // Peacetime naval exercises yield gradual Naval XP
            self.naval_xp[f] = (self.naval_xp[f] + 0.08 + 0.002 * dy).min(500.0);
        }

        // 2. Recompute live 18-zone Naval Dominance
        self.recompute_dominance(has_magnetron[0], has_magnetron[1]);

        if !self.enabled {
            return landings;
        }

        // 3. Daily Sea Battles & Convoy Raiding across all hostile faction pairs
        let mut raid_pressure = [0.0f32; 3];
        let mut escort_power = [0.0f32; 3];

        for z in 0..NUM_SEA_ZONES {
            for f in 0..3 {
                let w = self.zone_weight[f][z];
                if w <= 0.01 {
                    continue;
                }
                let fuel_m = 0.35 + 0.65 * fuel_ratios[f].clamp(0.0, 1.0);
                // Convoy escort & ASW strength in vital shipping lanes
                if self.zone_mission[f][z] == 2 || self.zone_mission[f][z] == 0 {
                    let dd_asw = self.ships[f][0] * self.variants[f][0].asw_atk;
                    let cl_asw = self.ships[f][1] * self.variants[f][1].asw_atk * 0.5;
                    let rad_m = if has_magnetron[f] { 1.35 } else { 1.0 };
                    escort_power[f] += w * (dd_asw + cl_asw) * fuel_m * rad_m;
                }
            }

            // Hostile engagements per zone
            for a in 0..3 {
                for b in (a + 1)..3 {
                    if !at_war[a][b] {
                        continue;
                    }
                    let wa = self.zone_weight[a][z];
                    let wb = self.zone_weight[b][z];
                    if wa <= 0.01 && wb <= 0.01 {
                        continue;
                    }
                    let fuel_a = 0.35 + 0.65 * fuel_ratios[a].clamp(0.0, 1.0);
                    let fuel_b = 0.35 + 0.65 * fuel_ratios[b].clamp(0.0, 1.0);

                    // Convoy Raiding pressure on enemy shipping lanes (Atlantic / Biscay / Celtic / Med / Barents / Baltic)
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
                    if is_shipping_lane {
                        if wa > 0.02 && self.zone_mission[a][z] == 3 {
                            let snk = if has_snorkel[a] { 1.35 } else { 1.0 };
                            let sub_pwr = self.ships[a][4] * self.variants[a][4].torpedo_atk * wa * fuel_a * snk;
                            raid_pressure[b] += sub_pwr * 0.018;
                        }
                        if wb > 0.02 && self.zone_mission[b][z] == 3 {
                            let snk = if has_snorkel[b] { 1.35 } else { 1.0 };
                            let sub_pwr = self.ships[b][4] * self.variants[b][4].torpedo_atk * wb * fuel_b * snk;
                            raid_pressure[a] += sub_pwr * 0.018;
                        }
                    }

                    // Surface + Carrier + Torpedo Clash when both fleets actively contest zone
                    if wa > 0.02 && wb > 0.02 {
                        // Exact HOI4 4:1 Screening Ratio Penalty: unscreened capitals take 4x torpedo damage!
                        let torp_crit_on_b = 1.0 + 3.0 * (1.0 - self.screen_ratio[b]);
                        let torp_crit_on_a = 1.0 + 3.0 * (1.0 - self.screen_ratio[a]);

                        let atk_a = (self.ships[a][2] * self.variants[a][2].surface_atk
                            + self.ships[a][3] * self.variants[a][3].surface_atk * 1.25
                            + self.ships[a][1] * self.variants[a][1].surface_atk
                            + (self.ships[a][0] * self.variants[a][0].torpedo_atk
                                + self.ships[a][4] * self.variants[a][4].torpedo_atk * 0.35)
                                * torp_crit_on_b * 0.15
                            + air_naval_strike[a] * 0.4)
                            * wa * fuel_a;

                        let atk_b = (self.ships[b][2] * self.variants[b][2].surface_atk
                            + self.ships[b][3] * self.variants[b][3].surface_atk * 1.25
                            + self.ships[b][1] * self.variants[b][1].surface_atk
                            + (self.ships[b][0] * self.variants[b][0].torpedo_atk
                                + self.ships[b][4] * self.variants[b][4].torpedo_atk * 0.35)
                                * torp_crit_on_a * 0.15
                            + air_naval_strike[b] * 0.4)
                            * wb * fuel_b;

                        // Daily gradual battle attrition (scales realistically across 10-year war!)
                        let dmg_to_b = (atk_a * 0.000085).min(0.45);
                        let dmg_to_a = (atk_b * 0.000085).min(0.45);

                        let sunk_b = self.apply_fleet_attrition(b, dmg_to_b, torp_crit_on_b);
                        let sunk_a = self.apply_fleet_attrition(a, dmg_to_a, torp_crit_on_a);
                        self.enemy_ships_sunk[a] += sunk_b;
                        self.enemy_ships_sunk[b] += sunk_a;

                        // Combat Naval XP
                        self.naval_xp[a] = (self.naval_xp[a] + sunk_b * 1.8).min(500.0);
                        self.naval_xp[b] = (self.naval_xp[b] + sunk_a * 1.8).min(500.0);
                    }
                }
            }
        }

        // 4. Resolve Daily Convoy Losses & Live Maritime Supply/Trade Efficiency (`0.15..=1.0`)
        for f in 0..3 {
            let rp = raid_pressure[f];
            if rp > 0.05 {
                let esc = (escort_power[f] * 0.015).max(0.1);
                let net_raid = (rp / (rp + esc)).clamp(0.0, 0.90);
                let lost = (net_raid * 2.8 * (self.convoys[f] / 400.0).clamp(0.25, 2.0)).min(self.convoys[f]);
                self.convoys[f] = (self.convoys[f] - lost).max(0.0);
                // Credit convoy kills to active warring enemy
                for e in 0..3 {
                    if e != f && at_war[f][e] {
                        self.convoys_sunk[e] += lost;
                        // Escorts also hunt raiding subs!
                        let sub_loss = (esc * 0.006).min(self.ships[e][4] * 0.03);
                        self.ships[e][4] = (self.ships[e][4] - sub_loss).max(0.0);
                        self.enemy_ships_sunk[f] += sub_loss;
                        break;
                    }
                }
                let convoy_stock_m = (self.convoys[f] / 250.0).clamp(0.20, 1.0);
                self.convoy_efficiency[f] = ((1.0 - net_raid * 0.65) * convoy_stock_m).clamp(0.15, 1.0);
            } else {
                // Smooth recovery back toward full convoy efficiency when seas are quiet
                let target = (self.convoys[f] / 180.0).clamp(0.30, 1.0);
                self.convoy_efficiency[f] = (self.convoy_efficiency[f] * 0.92 + target * 0.08).clamp(0.15, 1.0);
            }
        }

        // 5. Advance & Execute Amphibious Invasions (`>= 50%` Naval Dominance + Shore Bombardment!)
        for f in 0..3 {
            let shore_bombard = ((self.ships[f][2] * 0.012) + (self.ships[f][1] * 0.003)).clamp(0.0, 0.25);
            for slot in &mut self.invasions[f] {
                if !slot.active {
                    continue;
                }
                let z = slot.target_sea_zone as usize;
                slot.prep_days += 1.0;
                let any_war = at_war[f].iter().any(|&w| w);
                if any_war
                    && slot.prep_days >= slot.req_days
                    && self.dominance[f][z] >= HOI4_INVASION_DOMINANCE_REQ
                    && self.convoys[f] >= slot.num_divs as f32 * 6.0
                {
                    // Consume small assault landing craft convoy attrition
                    self.convoys[f] = (self.convoys[f] - slot.num_divs as f32 * 1.5).max(0.0);
                    self.invasions_launched[f] = self.invasions_launched[f].saturating_add(1);
                    landings.push(ExecutedLanding {
                        country: f as CountryId,
                        target_sea_zone: slot.target_sea_zone,
                        target_port_prov: slot.target_port_prov,
                        num_divs: slot.num_divs,
                        shore_bombard_bonus: shore_bombard,
                    });
                    slot.active = false;
                    slot.launched = true;
                } else if slot.prep_days > slot.req_days + 180.0 {
                    // Cancel stale blocked invasion after 180d waiting for naval superiority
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

    /// Compact M3 RL Naval Strategic Action (`op: 1..=16`) — invoked by Layer 3 `FactorizedEventHead`!
    pub fn apply_rl_op(&mut self, country: CountryId, op: u8, best_enemy_port: Option<(u8, u16)>) -> bool {
        let f = country as usize;
        if f >= 3 || op == 0 {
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

    /// Active amphibious invasions count for `faction`.
    #[inline]
    pub fn active_invasion_count(&self, f: usize) -> u8 {
        if f >= 3 {
            return 0;
        }
        self.invasions[f].iter().filter(|p| p.active).count() as u8
    }

    /// Total surface+sub ships for `faction`.
    #[inline]
    pub fn total_ships(&self, f: usize) -> f32 {
        if f >= 3 {
            0.0
        } else {
            self.ships[f].iter().sum()
        }
    }

    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        for f in 0..3 {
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
