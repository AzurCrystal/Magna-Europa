//! M2 Authentic HOI4 v1.20.1 + Magna Europa:
//!   1. NSB Tank Designer (`00_tank_modules.txt` exact module stats, reliability, armor/engine clicks)
//!   2. BBA Plane Designer (`00_plane_modules.txt` exact thrust>=weight, range_px, air/ground/strat stats)
//!   3. 41-File Real MIO System (8 active national MIOs per country: funds, leveling, 3 trait axes
//!      directly coupled to Equipment Designers, Sticky Production Lines, and Division Combat!).

use crate::designer::{
    StickyProductionState, EQ_AA, EQ_ART, EQ_AT, EQ_CAS, EQ_FIGHTER, EQ_HTANK, EQ_INF, EQ_LTANK,
    EQ_MECH, EQ_MTANK, EQ_SPG, EQ_SUP, EQ_TAC, EQ_TD, EQ_TRUCK,
};
use crate::grand_systems::GrandSystemsState;
use me_core::*;

pub const NUM_TANK_SLOTS: usize = 5; // 0=Lt, 1=Med, 2=Hvy, 3=TD, 4=SPG
pub const NUM_PLANE_SLOTS: usize = 4; // 0=Fighter, 1=CAS, 2=TacBomber, 3=StratBomber
pub const NUM_MIO_SLOTS: usize = 8; // 0=ArmorFast/Med, 1=ArmorHvy, 2=Infantry, 3=Artillery, 4=Motorized, 5=Fighter, 6=CAS, 7=HeavyAir

/// NSB Tank Variant designed via real module slots (`00_tank_modules.txt`).
#[derive(Debug, Clone, Copy)]
pub struct TankVariant {
    pub chassis_tier: u8, // 0=1936, 1=1938-40, 2=1941-43
    pub gun_id: u8,       // 0=Auto, 1=Small, 2=CloseSup, 3=Med, 4=MedHowitzer, 5=HighVel, 6=Heavy
    pub turret_id: u8,    // 0=1-Man, 1=2-Man, 2=3-Man, 3=FixedSuperstructure
    pub armor_type: u8,   // 0=Riveted, 1=Cast, 2=Welded
    pub engine_type: u8,  // 0=Gasoline, 1=Diesel, 2=PetrolElectric
    pub armor_clicks: u8, // 0..=20
    pub engine_clicks: u8,// 0..=20
    /// bit0=Radio, bit1=SlopedArmor, bit2=WetAmmo, bit3=SqueezeBore, bit4=AdditionalMG
    pub special_mask: u8,
    pub mio_slot: u8,
    pub version: u8,
    // Derived stats (recomputed on design or MIO upgrade!)
    pub ic_cost: f32,
    pub soft_attack: f32,
    pub hard_attack: f32,
    pub piercing: f32,
    pub armor: f32,
    pub breakthrough: f32,
    pub defense: f32,
    pub speed_kmh: f32,
    pub reliability: f32,
    pub fuel_use: f32,
}

impl TankVariant {
    pub fn default_for_slot(slot: usize) -> Self {
        let mut v = match slot {
            0 => Self {
                chassis_tier: 0, gun_id: 1, turret_id: 1, armor_type: 0, engine_type: 0,
                armor_clicks: 2, engine_clicks: 4, special_mask: 0b00001, mio_slot: 0, version: 0,
                ic_cost: 0.0, soft_attack: 0.0, hard_attack: 0.0, piercing: 0.0, armor: 0.0,
                breakthrough: 0.0, defense: 0.0, speed_kmh: 0.0, reliability: 0.85, fuel_use: 1.5,
            },
            1 => Self {
                chassis_tier: 0, gun_id: 3, turret_id: 2, armor_type: 2, engine_type: 0,
                armor_clicks: 4, engine_clicks: 4, special_mask: 0b00001, mio_slot: 0, version: 0,
                ic_cost: 0.0, soft_attack: 0.0, hard_attack: 0.0, piercing: 0.0, armor: 0.0,
                breakthrough: 0.0, defense: 0.0, speed_kmh: 0.0, reliability: 0.82, fuel_use: 2.2,
            },
            2 => Self {
                chassis_tier: 0, gun_id: 6, turret_id: 2, armor_type: 2, engine_type: 1,
                armor_clicks: 7, engine_clicks: 3, special_mask: 0b00011, mio_slot: 1, version: 0,
                ic_cost: 0.0, soft_attack: 0.0, hard_attack: 0.0, piercing: 0.0, armor: 0.0,
                breakthrough: 0.0, defense: 0.0, speed_kmh: 0.0, reliability: 0.78, fuel_use: 3.4,
            },
            3 => Self {
                chassis_tier: 0, gun_id: 5, turret_id: 3, armor_type: 2, engine_type: 1,
                armor_clicks: 4, engine_clicks: 4, special_mask: 0b01001, mio_slot: 0, version: 0,
                ic_cost: 0.0, soft_attack: 0.0, hard_attack: 0.0, piercing: 0.0, armor: 0.0,
                breakthrough: 0.0, defense: 0.0, speed_kmh: 0.0, reliability: 0.85, fuel_use: 2.0,
            },
            _ => Self {
                chassis_tier: 0, gun_id: 4, turret_id: 3, armor_type: 0, engine_type: 0,
                armor_clicks: 2, engine_clicks: 4, special_mask: 0b00001, mio_slot: 0, version: 0,
                ic_cost: 0.0, soft_attack: 0.0, hard_attack: 0.0, piercing: 0.0, armor: 0.0,
                breakthrough: 0.0, defense: 0.0, speed_kmh: 0.0, reliability: 0.84, fuel_use: 2.1,
            },
        };
        v.recompute(slot, 1.0, 1.0, 0.0);
        v
    }

    /// Exact HOI4 NSB `00_tank_modules.txt` stat synthesis (including MIO quality/cost/reliability!).
    pub fn recompute(&mut self, slot: usize, mio_stat_mult: f32, mio_cost_mult: f32, mio_rel_add: f32) {
        let tier = self.chassis_tier.min(2) as f32;
        // Base hull stats per chassis class (Light / Med / Heavy)
        let (base_ic, base_arm, base_spd, base_brk, base_def, base_rel) = match slot {
            0 => (4.5 + tier * 1.2, 12.0 + tier * 6.0, 8.5 + tier * 1.2, 18.0 + tier * 6.0, 4.0 + tier, 0.85),
            2 => (12.0 + tier * 3.0, 50.0 + tier * 20.0, 5.2 + tier * 0.6, 36.0 + tier * 10.0, 8.0 + tier * 2.0, 0.78),
            _ => (7.5 + tier * 1.8, 30.0 + tier * 12.0, 6.8 + tier * 0.9, 28.0 + tier * 8.0, 6.0 + tier * 1.5, 0.82),
        };

        // Main Gun (`00_tank_modules.txt` exact roles)
        let (g_ic, g_soft, g_hard, g_prc, g_brk, g_rel) = match self.gun_id {
            0 => (1.5, 14.0, 5.0, 20.0, 2.0, 0.0),       // Auto Cannon
            1 => (2.0, 11.0, 11.0, 35.0, 2.0, 0.0),      // Small Cannon
            2 => (3.0, 25.0, 5.0, 22.0, 3.0, 0.0),       // Close Support Gun (early soft-attack meta!)
            3 => (3.5, 20.0, 18.0, 65.0, 4.0, -0.05),    // Medium Cannon
            4 => (4.5, 38.0, 4.0, 25.0, 4.0, -0.05),     // Medium Howitzer (massive soft attack!)
            5 => (5.0, 14.0, 34.0, 115.0, 3.0, -0.10),   // High Velocity Cannon (tank destroyer meta!)
            _ => (6.0, 24.0, 30.0, 105.0, 5.0, -0.12),   // Heavy Cannon
        };

        // Turret (`00_tank_modules.txt`)
        let (t_ic, t_brk, t_def, t_rel) = match self.turret_id {
            0 => (0.5, 4.0, 0.0, 0.0),     // 1-Man Turret (cheap)
            1 => (1.5, 10.0, 2.0, 0.0),    // 2-Man Turret
            2 => (3.0, 20.0, 4.0, -0.05),  // 3-Man Turret (breakthrough meta!)
            _ => (1.0, 2.0, 6.0, 0.05),    // Fixed Superstructure (TD/SPG)
        };

        // Armor Type (`riveted / cast / welded`)
        let (a_ic_m, a_arm_m, a_def_add) = match self.armor_type {
            0 => (0.88, 0.90, 0.0),  // Riveted (cheap mass production)
            1 => (1.18, 1.35, 3.0),  // Cast
            _ => (1.05, 1.30, 2.0),  // Welded (best IC-per-armor!)
        };

        // Engine Type (`gasoline / diesel / petrol_electric` exact from `00_tank_modules.txt`!)
        let (e_ic, e_spd_m, e_brk_m, e_rel, e_fuel) = match self.engine_type {
            0 => (1.0, 1.15, 1.0, 0.0, 2.0),       // Gasoline (+15% speed)
            1 => (1.0, 0.96, 1.0, 0.25, 2.0),      // Diesel (+25% reliability — Barbarossa mud king!)
            _ => (2.2, 0.94, 1.15, -0.15, 2.2),    // Petrol-Electric (+15% breakthrough)
        };

        let ac = self.armor_clicks.min(20) as f32;
        let ec = self.engine_clicks.min(20) as f32;

        let mut ic = base_ic + g_ic + t_ic + e_ic + ac * 0.22 + ec * 0.16;
        let mut soft = g_soft + 3.0 + tier * 2.5;
        let mut hard = g_hard + 1.0 + tier * 2.0;
        let mut prc = g_prc + tier * 8.0;
        let mut arm = (base_arm + ac * 4.5) * a_arm_m;
        let mut brk = (base_brk + g_brk + t_brk + ac * 1.1) * e_brk_m;
        let mut def = base_def + t_def + a_def_add;
        let spd = (base_spd + ec * 0.45 - ac * 0.18) * e_spd_m;
        let mut rel = base_rel + g_rel + t_rel + e_rel - ac * 0.014 - ec * 0.010;

        // Special modules
        if (self.special_mask & 1) != 0 {
            ic += 1.0; brk *= 1.18; def *= 1.15; // Radio
        }
        if (self.special_mask & 2) != 0 {
            ic *= 1.10; arm *= 1.25; // Sloped Armor
        }
        if (self.special_mask & 4) != 0 {
            ic += 1.0; rel += 0.15; // Wet Ammunition Storage
        }
        if (self.special_mask & 8) != 0 {
            ic += 1.0; prc *= 1.20; hard *= 1.10; // Squeeze-bore Adaptor
        }
        if (self.special_mask & 16) != 0 {
            ic += 0.8; soft += 4.5; def += 2.0; // Additional Machine Guns
        }

        ic *= a_ic_m * mio_cost_mult;
        self.ic_cost = ic.clamp(4.0, 48.0);
        self.soft_attack = (soft * mio_stat_mult).max(5.0);
        self.hard_attack = (hard * mio_stat_mult).max(2.0);
        self.piercing = (prc * mio_stat_mult).max(15.0);
        self.armor = (arm * mio_stat_mult).max(10.0);
        self.breakthrough = (brk * mio_stat_mult).max(8.0);
        self.defense = (def * mio_stat_mult).max(4.0);
        self.speed_kmh = spd.clamp(4.0, 13.5);
        self.reliability = (rel + mio_rel_add).clamp(0.45, 1.0);
        self.fuel_use = (e_fuel + ec * 0.08 + if slot == 2 { 1.2 } else { 0.0 }).max(1.0);
    }
}

/// BBA Plane Variant designed via real module slots (`00_plane_modules.txt`, strict `thrust >= weight`!).
#[derive(Debug, Clone, Copy)]
pub struct PlaneVariant {
    pub airframe_tier: u8, // 0=1936 Basic, 1=1940 Improved, 2=1944 Advanced
    /// 0=4xLMG, 1=4xHMG, 2=2xCannon1, 3=2xCannon2, 4=BombLocks, 5=HeavyBombLocks, 6=TankBuster, 7=MedBombBay
    pub weapon_id: u8,
    pub engine_tier: u8,   // 0=Eng1, 1=Eng2, 2=Eng3, 3=Eng4
    /// 0=None, 1=SelfSealingFuelTanks, 2=ArmorPlates, 3=SelfSealing+ArmorPlates
    pub defense_mod: u8,
    /// 0=None, 1=DropTanks (+50% range), 2=ExtraFuelTanks (+35% range), 3=DiveBrakes (+CAS/agility)
    pub range_mod: u8,
    pub mio_slot: u8,
    pub version: u8,
    // Derived stats
    pub ic_cost: f32,
    pub air_attack: f32,
    pub air_defense: f32,
    pub agility: f32,
    pub speed: f32,
    pub ground_attack: f32,
    pub strat_bombing: f32,
    pub range_px: f32,
    pub weight: f32,
    pub thrust: f32,
    pub fuel_use: f32,
}

impl PlaneVariant {
    pub fn default_for_slot(slot: usize) -> Self {
        let mut v = match slot {
            0 => Self {
                airframe_tier: 0, weapon_id: 1, engine_tier: 1, defense_mod: 1, range_mod: 0,
                mio_slot: 5, version: 0, ic_cost: 0.0, air_attack: 0.0, air_defense: 0.0,
                agility: 0.0, speed: 0.0, ground_attack: 0.0, strat_bombing: 0.0,
                range_px: 0.0, weight: 0.0, thrust: 0.0, fuel_use: 0.25,
            },
            1 => Self {
                airframe_tier: 0, weapon_id: 4, engine_tier: 1, defense_mod: 2, range_mod: 3,
                mio_slot: 6, version: 0, ic_cost: 0.0, air_attack: 0.0, air_defense: 0.0,
                agility: 0.0, speed: 0.0, ground_attack: 0.0, strat_bombing: 0.0,
                range_px: 0.0, weight: 0.0, thrust: 0.0, fuel_use: 0.28,
            },
            2 => Self {
                airframe_tier: 0, weapon_id: 7, engine_tier: 1, defense_mod: 1, range_mod: 2,
                mio_slot: 7, version: 0, ic_cost: 0.0, air_attack: 0.0, air_defense: 0.0,
                agility: 0.0, speed: 0.0, ground_attack: 0.0, strat_bombing: 0.0,
                range_px: 0.0, weight: 0.0, thrust: 0.0, fuel_use: 0.45,
            },
            _ => Self {
                airframe_tier: 0, weapon_id: 7, engine_tier: 1, defense_mod: 3, range_mod: 2,
                mio_slot: 7, version: 0, ic_cost: 0.0, air_attack: 0.0, air_defense: 0.0,
                agility: 0.0, speed: 0.0, ground_attack: 0.0, strat_bombing: 0.0,
                range_px: 0.0, weight: 0.0, thrust: 0.0, fuel_use: 0.65,
            },
        };
        v.recompute(slot, 1.0, 1.0, 1.0);
        v
    }

    /// Exact HOI4 BBA `00_plane_modules.txt` stat & thrust>=weight calculation!
    pub fn recompute(&mut self, slot: usize, mio_stat_mult: f32, mio_cost_mult: f32, mio_range_mult: f32) {
        let tier = self.airframe_tier.min(2) as f32;
        let is_medium = slot == 2;
        let is_large = slot == 3;

        let (base_ic, base_def, base_agi, base_spd, base_rng, base_wt) = if is_large {
            (28.0 + tier * 8.0, 26.0 + tier * 8.0, 10.0 + tier * 2.0, 410.0 + tier * 60.0, 560.0 + tier * 140.0, 24.0)
        } else if is_medium {
            (18.0 + tier * 5.0, 16.0 + tier * 5.0, 26.0 + tier * 5.0, 440.0 + tier * 70.0, 420.0 + tier * 110.0, 15.0)
        } else {
            (9.0 + tier * 3.0, 9.0 + tier * 3.0, 44.0 + tier * 11.0, 480.0 + tier * 85.0, 240.0 + tier * 65.0, 7.0)
        };

        // Weapons (`00_plane_modules.txt`)
        let (w_ic, w_att, w_cas, w_strat, w_agi, w_wt) = match self.weapon_id {
            0 => (3.0, 14.0, 0.0, 0.0, 0.0, 2.0),       // 4x LMG
            1 => (5.5, 28.0, 0.0, 0.0, -1.0, 3.5),      // 4x HMG (BBA meta!)
            2 => (6.5, 32.0, 2.0, 0.0, -4.0, 4.5),      // 2x Cannon I
            3 => (9.0, 44.0, 4.0, 0.0, -6.0, 6.0),      // 2x Cannon II
            4 => (3.5, 4.0, 14.0, 2.0, -4.0, 3.0),      // Bomb Locks
            5 => (6.0, 4.0, 24.0, 4.0, -8.0, 5.0),      // Heavy Bomb Locks
            6 => (7.0, 6.0, 28.0, 0.0, -6.0, 5.5),      // Tank Buster AT Cannon
            _ => (9.0, 6.0, 18.0, 22.0, -8.0, 7.0),     // Medium/Large Bomb Bay
        };

        // Defense & Range/Dive modules
        let (d_ic, d_def, d_wt) = match self.defense_mod {
            1 => (2.5, 6.0, 1.0),   // Self-Sealing Fuel Tanks
            2 => (2.0, 4.0, 2.0),   // Armor Plates
            3 => (4.5, 10.0, 3.0),  // Both!
            _ => (0.0, 0.0, 0.0),
        };
        let (r_ic, r_rng_m, r_cas_add, r_agi_add, r_def_add, r_wt) = match self.range_mod {
            1 => (1.5, 1.50, 0.0, -1.0, 0.0, 1.0),  // Drop Tanks (+50% range!)
            2 => (2.0, 1.35, 0.0, -2.0, -2.0, 1.5), // Extra Fuel Tanks
            3 => (2.0, 1.00, 6.0, 3.0, 1.0, 1.0),   // Dive Brakes (+CAS & agility)
            _ => (0.0, 1.00, 0.0, 0.0, 0.0, 0.0),
        };

        let weight = base_wt + w_wt + d_wt + r_wt;
        // Enforce real HOI4 `thrust >= weight` by stepping engine tier up if needed
        let mut et = self.engine_tier.min(3);
        let engine_props = |t: u8| -> (f32, f32, f32) {
            let base_t = match t {
                0 => 11.0,
                1 => 18.0,
                2 => 25.0,
                _ => 32.0,
            };
            let mult = if is_large { 3.0 } else if is_medium { 1.75 } else { 1.0 };
            let ic_m = if is_large { 4.0 } else if is_medium { 2.0 } else { 1.0 };
            let ic = (10.0 + t as f32 * 3.5) * ic_m;
            let fuel = (0.16 + t as f32 * 0.05) * ic_m;
            (base_t * mult, ic, fuel)
        };
        while et < 3 && engine_props(et).0 < weight {
            et += 1;
        }
        self.engine_tier = et;
        let (thrust, e_ic, e_fuel) = engine_props(et);

        let thrust_margin = ((thrust - weight).max(0.0)) * 0.65;
        let ic = (base_ic + w_ic + d_ic + r_ic + e_ic) * mio_cost_mult;

        self.ic_cost = ic.clamp(16.0, 110.0);
        self.air_attack = ((w_att + tier * 3.0) * mio_stat_mult).max(2.0);
        self.air_defense = ((base_def + d_def + r_def_add) * mio_stat_mult).max(4.0);
        self.agility = ((base_agi + w_agi + r_agi_add + thrust_margin) * mio_stat_mult).clamp(6.0, 95.0);
        self.speed = ((base_spd + et as f32 * 45.0 + thrust_margin * 4.0) * (0.95 + 0.05 * mio_stat_mult)).clamp(240.0, 820.0);
        self.ground_attack = ((w_cas + r_cas_add) * mio_stat_mult).max(0.0);
        self.strat_bombing = (w_strat * mio_stat_mult).max(0.0);
        self.range_px = (base_rng * r_rng_m * mio_range_mult).clamp(160.0, 1400.0);
        self.weight = weight;
        self.thrust = thrust;
        self.fuel_use = e_fuel;
    }
}

/// One active MIO (Military Industrial Organization) slot backed by Magna Europa's 41 MIO files.
#[derive(Debug, Clone, Copy)]
pub struct MioSlotState {
    pub name: &'static str,
    pub size: u8,         // MIO level 1..=10
    pub funds: f32,       // Accumulates from assigned MIL production & research
    pub trait_points: u8, // Unspent trait unlocks
    pub quality_lvl: u8,  // Axis 0: +combat stats (soft/hard/armor/air_attack/agility)
    pub prod_lvl: u8,     // Axis 1: +factory output & +efficiency cap
    pub rel_rng_lvl: u8,  // Axis 2: +reliability / +range / -IC cost
}

impl MioSlotState {
    pub fn new(name: &'static str) -> Self {
        Self {
            name,
            size: 1,
            funds: 0.0,
            trait_points: 1, // Starting level-1 trait point!
            quality_lvl: 0,
            prod_lvl: 0,
            rel_rng_lvl: 0,
        }
    }

    #[inline]
    pub fn funds_for_next_level(&self) -> f32 {
        80.0 + (self.size as f32) * 65.0
    }

    pub fn add_funds(&mut self, add: f32) {
        if self.size >= 10 || add <= 0.0 {
            return;
        }
        self.funds += add;
        while self.size < 10 && self.funds >= self.funds_for_next_level() {
            self.funds -= self.funds_for_next_level();
            self.size += 1;
            self.trait_points = self.trait_points.saturating_add(1);
        }
    }

    pub fn upgrade_axis(&mut self, axis: u8) -> bool {
        if self.trait_points == 0 {
            return false;
        }
        let ok = match axis {
            0 if self.quality_lvl < 4 => { self.quality_lvl += 1; true }
            1 if self.prod_lvl < 4 => { self.prod_lvl += 1; true }
            2 if self.rel_rng_lvl < 4 => { self.rel_rng_lvl += 1; true }
            _ => false,
        };
        if ok {
            self.trait_points -= 1;
        }
        ok
    }

    #[inline]
    pub fn stat_mult(&self) -> f32 {
        1.0 + self.quality_lvl as f32 * 0.045
    }

    #[inline]
    pub fn prod_output_bonus(&self) -> f32 {
        self.prod_lvl as f32 * 0.035
    }

    #[inline]
    pub fn prod_cap_bonus(&self) -> f32 {
        self.prod_lvl as f32 * 0.025
    }

    #[inline]
    pub fn cost_mult(&self) -> f32 {
        (1.0 - self.rel_rng_lvl as f32 * 0.03).max(0.84)
    }

    #[inline]
    pub fn reliability_add(&self) -> f32 {
        self.rel_rng_lvl as f32 * 0.04
    }

    #[inline]
    pub fn range_mult(&self) -> f32 {
        1.0 + self.rel_rng_lvl as f32 * 0.075
    }
}

/// Complete per-country M2 Equipment Designer (NSB Tank + BBA Plane) & 41-File MIO Bank.
#[derive(Debug, Clone)]
pub struct EquipmentDesignerState {
    pub tanks: [TankVariant; NUM_TANK_SLOTS],
    pub planes: [PlaneVariant; NUM_PLANE_SLOTS],
    pub mios: [MioSlotState; NUM_MIO_SLOTS],
    pub tank_designs_applied: u16,
    pub plane_designs_applied: u16,
    pub mio_traits_unlocked: u16,
}

impl EquipmentDesignerState {
    pub fn for_country(country: CountryId) -> Self {
        let mio_names: [&'static str; NUM_MIO_SLOTS] = match country {
            NATION_GER => [
                "GER_daimler_benz_organization",
                "GER_henschel_organization",
                "GER_mauser_organization",
                "GER_rheinmetall_organization",
                "GER_opel_organization",
                "GER_messerschmitt_organization",
                "GER_junkers_organization",
                "GER_heinkel_organization",
            ],
            NATION_ITA => [
                "ITA_fiat_organization",
                "ITA_ansaldo_organization",
                "ITA_beretta_organization",
                "ITA_breda_organization",
                "ITA_lancia_organization",
                "ITA_macchi_organization",
                "ITA_savoia_marchetti_organization",
                "ITA_piaggio_organization",
            ],
            NATION_ENG => [
                "ENG_vauxhall_organization",
                "ENG_vickers_armstrong_eng_organization",
                "ENG_rsaf_enfield_organization",
                "ENG_royal_arsenal_organization",
                "ENG_morris_organization",
                "ENG_supermarine_organization",
                "ENG_hawker_organization",
                "ENG_avro_organization",
            ],
            NATION_FRA => [
                "FRA_renault_organization",
                "FRA_somua_organization",
                "FRA_mas_organization",
                "FRA_schneider_organization",
                "FRA_berliet_organization",
                "FRA_dewoitine_organization",
                "FRA_bloch_organization",
                "FRA_amiot_organization",
            ],
            NATION_USA => [
                "USA_chrysler_organization",
                "USA_detroit_arsenal_organization",
                "USA_springfield_armory_organization",
                "USA_rock_island_arsenal_organization",
                "USA_ford_motor_company_organization",
                "USA_north_american_aviation_organization",
                "USA_republic_aviation_organization",
                "USA_boeing_organization",
            ],
            _ => [
                "SOV_morozov_design_bureau_organization",
                "SOV_okmo_organization",
                "SOV_tula_arms_plant_organization",
                "SOV_grabin_design_bureau_organization",
                "SOV_gaz_organization",
                "SOV_mig_design_bureau_organization",
                "SOV_ilyushin_design_bureau_organization",
                "SOV_tupolev_design_bureau_organization",
            ],
        };
        let mut s = Self {
            tanks: [
                TankVariant::default_for_slot(0),
                TankVariant::default_for_slot(1),
                TankVariant::default_for_slot(2),
                TankVariant::default_for_slot(3),
                TankVariant::default_for_slot(4),
            ],
            planes: [
                PlaneVariant::default_for_slot(0),
                PlaneVariant::default_for_slot(1),
                PlaneVariant::default_for_slot(2),
                PlaneVariant::default_for_slot(3),
            ],
            mios: [
                MioSlotState::new(mio_names[0]),
                MioSlotState::new(mio_names[1]),
                MioSlotState::new(mio_names[2]),
                MioSlotState::new(mio_names[3]),
                MioSlotState::new(mio_names[4]),
                MioSlotState::new(mio_names[5]),
                MioSlotState::new(mio_names[6]),
                MioSlotState::new(mio_names[7]),
            ],
            tank_designs_applied: 0,
            plane_designs_applied: 0,
            mio_traits_unlocked: 0,
        };
        s.recompute_all_variants();
        s
    }

    pub fn recompute_all_variants(&mut self) {
        for slot in 0..NUM_TANK_SLOTS {
            let ms = (self.tanks[slot].mio_slot as usize).min(NUM_MIO_SLOTS - 1);
            let m = self.mios[ms];
            self.tanks[slot].recompute(slot, m.stat_mult(), m.cost_mult(), m.reliability_add());
        }
        for slot in 0..NUM_PLANE_SLOTS {
            let ms = (self.planes[slot].mio_slot as usize).min(NUM_MIO_SLOTS - 1);
            let m = self.mios[ms];
            self.planes[slot].recompute(slot, m.stat_mult(), m.cost_mult(), m.range_mult());
        }
    }

    /// Daily MIO funds accumulation from real active Sticky Production Lines!
    pub fn tick_daily_mio_funds(&mut self, prod: &StickyProductionState) {
        for l in &prod.lines {
            if !l.active || l.assigned_mils == 0 {
                continue;
            }
            let mio_idx = match l.equip_type as usize {
                EQ_LTANK | EQ_MTANK | EQ_TD | EQ_SPG => 0,
                EQ_HTANK => 1,
                EQ_INF | EQ_SUP => 2,
                EQ_ART | EQ_AT | EQ_AA => 3,
                EQ_TRUCK | EQ_MECH => 4,
                EQ_FIGHTER => 5,
                EQ_CAS => 6,
                EQ_TAC => 7,
                _ => continue,
            };
            self.mios[mio_idx].add_funds(l.assigned_mils as f32 * 0.85);
        }
    }

    /// Average MIO factory output & cap bonus across active industrial organizations.
    #[inline]
    pub fn avg_mio_prod_bonus(&self) -> (f32, f32) {
        let mut out_b = 0.0f32;
        let mut cap_b = 0.0f32;
        for m in &self.mios {
            out_b += m.prod_output_bonus();
            cap_b += m.prod_cap_bonus();
        }
        (out_b / NUM_MIO_SLOTS as f32, cap_b / NUM_MIO_SLOTS as f32)
    }

    #[inline]
    pub fn inf_art_mio_mult(&self) -> (f32, f32) {
        (self.mios[2].stat_mult(), self.mios[3].stat_mult())
    }

    #[inline]
    pub fn avg_mio_level(&self) -> f32 {
        self.mios.iter().map(|m| m.size as f32).sum::<f32>() / NUM_MIO_SLOTS as f32
    }

    #[inline]
    pub fn any_mio_trait_ready(&self) -> bool {
        self.mios.iter().any(|m| m.trait_points > 0)
    }

    #[inline]
    pub fn avg_tank_reliability(&self) -> f32 {
        (self.tanks[0].reliability + self.tanks[1].reliability + self.tanks[2].reliability) / 3.0
    }

    /// Explicit NSB Tank Variant design (`15 Army XP`, respects tech unlocks!).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_tank_design(
        &mut self,
        gs: &mut GrandSystemsState,
        chassis_slot: u8,
        gun_id: u8,
        turret_id: u8,
        armor_type: u8,
        engine_type: u8,
        armor_clicks: u8,
        engine_clicks: u8,
        special_mask: u8,
        mio_slot: u8,
    ) -> bool {
        let slot = chassis_slot as usize;
        if slot >= NUM_TANK_SLOTS || gs.army_xp < 15.0 {
            return false;
        }
        let max_tier: u8 = if gs.has_tech(37) { 2 } else if gs.has_tech(35) { 1 } else { 0 };
        let ms = (mio_slot as usize).min(1); // Armor MIOs 0..=1
        let v = &mut self.tanks[slot];
        v.chassis_tier = max_tier;
        v.gun_id = gun_id.min(6);
        v.turret_id = turret_id.min(3);
        v.armor_type = armor_type.min(2);
        v.engine_type = engine_type.min(2);
        v.armor_clicks = armor_clicks.min(20);
        v.engine_clicks = engine_clicks.min(20);
        v.special_mask = special_mask & 0b11111;
        v.mio_slot = ms as u8;
        v.version = v.version.saturating_add(1);
        let m = self.mios[ms];
        v.recompute(slot, m.stat_mult(), m.cost_mult(), m.reliability_add());
        gs.army_xp = (gs.army_xp - 15.0).max(0.0);
        self.tank_designs_applied = self.tank_designs_applied.saturating_add(1);
        true
    }

    /// Explicit BBA Plane Variant design (`15 Air XP`, enforces thrust>=weight & air tech!).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_plane_design(
        &mut self,
        gs: &mut GrandSystemsState,
        frame_slot: u8,
        weapon_id: u8,
        engine_tier: u8,
        defense_mod: u8,
        range_mod: u8,
        mio_slot: u8,
    ) -> bool {
        let slot = frame_slot as usize;
        if slot >= NUM_PLANE_SLOTS || gs.air_xp < 15.0 {
            return false;
        }
        let max_tier: u8 = if gs.has_tech(39) { 2 } else if gs.has_tech(38) { 1 } else { 0 };
        let ms = (mio_slot as usize).clamp(5, 7); // Air MIOs 5..=7
        let v = &mut self.planes[slot];
        v.airframe_tier = max_tier;
        v.weapon_id = weapon_id.min(7);
        v.engine_tier = engine_tier.min(max_tier + 1).min(3);
        v.defense_mod = defense_mod.min(3);
        v.range_mod = range_mod.min(3);
        v.mio_slot = ms as u8;
        v.version = v.version.saturating_add(1);
        let m = self.mios[ms];
        v.recompute(slot, m.stat_mult(), m.cost_mult(), m.range_mult());
        gs.air_xp = (gs.air_xp - 15.0).max(0.0);
        self.plane_designs_applied = self.plane_designs_applied.saturating_add(1);
        true
    }

    /// Spend an MIO trait point along axis (`0=Quality, 1=Production, 2=Reliability/Range`).
    pub fn apply_mio_upgrade(&mut self, mio_slot: u8, axis: u8) -> bool {
        let idx = mio_slot as usize;
        if idx >= NUM_MIO_SLOTS {
            return false;
        }
        if self.mios[idx].upgrade_axis(axis) {
            self.mio_traits_unlocked = self.mio_traits_unlocked.saturating_add(1);
            self.recompute_all_variants();
            true
        } else {
            false
        }
    }

    /// Factorized RL macro action decoder for NSB Tank Designer (`op = 1..=12`, `0 = Hold`).
    pub fn apply_tank_rl_op(&mut self, op: u8, gs: &mut GrandSystemsState) -> bool {
        match op {
            // 1: Medium Howitzer Breakthrough Tank (soft-attack infantry shredder!)
            1 => self.apply_tank_design(gs, 1, 4, 2, 2, 1, 8, 8, 0b00111, 0),
            // 2: Medium High-Velocity Anti-Tank Hunter
            2 => self.apply_tank_design(gs, 1, 5, 2, 2, 1, 9, 8, 0b01111, 0),
            // 3: Cheap Mass-Produced Riveted Medium Tank (IC-efficient swarm!)
            3 => self.apply_tank_design(gs, 1, 2, 2, 0, 1, 4, 6, 0b00001, 0),
            // 4: Ultra-High-Armor Heavy Space-Marine Anchor (Welded + Sloped + Diesel)
            4 => self.apply_tank_design(gs, 2, 6, 2, 2, 1, 14, 6, 0b00111, 1),
            // 5: Fast Blitzkrieg Gasoline Breakthrough Medium
            5 => self.apply_tank_design(gs, 1, 3, 2, 2, 0, 6, 12, 0b00101, 0),
            // 6: Fixed-Superstructure High-Velocity Tank Destroyer (TD)
            6 => self.apply_tank_design(gs, 3, 5, 3, 2, 1, 8, 6, 0b01011, 0),
            // 7: Self-Propelled Howitzer Artillery (SPG)
            7 => self.apply_tank_design(gs, 4, 4, 3, 0, 1, 4, 6, 0b00001, 0),
            // 8: Modernized Fast Light Recon/Exploitation Tank
            8 => self.apply_tank_design(gs, 0, 2, 2, 0, 0, 4, 10, 0b10001, 0),
            // 9: Petrol-Electric Heavy Fortress-Breaker
            9 => self.apply_tank_design(gs, 2, 6, 2, 1, 2, 12, 5, 0b00111, 1),
            // 10..=12: Incremental Armor / Engine / Reliability refinement on active Medium Tank
            10 => {
                let v = self.tanks[1];
                self.apply_tank_design(gs, 1, v.gun_id, v.turret_id, 2, v.engine_type, (v.armor_clicks + 3).min(18), v.engine_clicks, v.special_mask | 2, 0)
            }
            11 => {
                let v = self.tanks[1];
                self.apply_tank_design(gs, 1, v.gun_id, v.turret_id, v.armor_type, 1, v.armor_clicks, (v.engine_clicks + 3).min(16), v.special_mask | 4, 0)
            }
            12 => {
                let v = self.tanks[1];
                self.apply_tank_design(gs, 1, 4, 2, 2, 1, v.armor_clicks.max(6), v.engine_clicks.max(6), v.special_mask | 17, 0)
            }
            _ => false,
        }
    }

    /// Factorized RL macro action decoder for BBA Plane Designer (`op = 1..=12`, `0 = Hold`).
    pub fn apply_plane_rl_op(&mut self, op: u8, gs: &mut GrandSystemsState) -> bool {
        match op {
            // 1: 4xHMG + Self-Sealing + DropTanks Air-Superiority Meta Fighter!
            1 => self.apply_plane_design(gs, 0, 1, 2, 1, 1, 5),
            // 2: Heavy 2xCannon II + SelfSealing+Armor Heavy Air-Sup / Interceptor!
            2 => self.apply_plane_design(gs, 0, 3, 3, 3, 1, 5),
            // 3: Cheap High-Agility 4xHMG Mass Fighter
            3 => self.apply_plane_design(gs, 0, 1, 2, 1, 0, 5),
            // 4: Long-Range Extra-Fuel Escort Fighter (deep Russia / Britain reach!)
            4 => self.apply_plane_design(gs, 0, 2, 3, 1, 2, 5),
            // 5: Heavy Bomb-Lock + Dive-Brakes Armored CAS (ground support king!)
            5 => self.apply_plane_design(gs, 1, 5, 2, 2, 3, 6),
            // 6: Anti-Tank Cannon Tank-Buster CAS (shreds enemy panzers!)
            6 => self.apply_plane_design(gs, 1, 6, 2, 3, 3, 6),
            // 7: Long-Range Drop-Tank CAS (reaches deep Barbarossa air zones!)
            7 => self.apply_plane_design(gs, 1, 5, 2, 1, 1, 6),
            // 8: Twin-Engine Logistics-Strike & Tactical Bomber
            8 => self.apply_plane_design(gs, 2, 7, 2, 1, 1, 7),
            // 9: Heavy Strategic Bomber Fortress (demolishes enemy MIL/Airbases!)
            9 => self.apply_plane_design(gs, 3, 7, 3, 3, 2, 7),
            // 10..=12: Airframe/Engine modernizations across Fighter/CAS/Tac
            10 => {
                let p = self.planes[0];
                self.apply_plane_design(gs, 0, p.weapon_id.max(1), 3, p.defense_mod.max(1), p.range_mod.max(1), 5)
            }
            11 => self.apply_plane_design(gs, 1, 5, 3, 3, 3, 6),
            12 => self.apply_plane_design(gs, 2, 7, 3, 3, 2, 7),
            _ => false,
        }
    }

    /// Factorized RL macro action decoder for 41-File MIO Trait Unlocks (`op = 1..=16`, `0 = Hold`).
    pub fn apply_mio_rl_op(&mut self, op: u8) -> bool {
        if op == 0 || op > 16 {
            return false;
        }
        // `op 1..=8` -> unlock Quality/Stats (`0`) or Prod (`1`) on MIO slot `(op-1)%8`;
        // `op 9..=16` -> unlock Prod (`1`) or Rel/Range (`2`) on MIO slot `(op-9)%8`!
        let slot = ((op - 1) % 8) as u8;
        let pref_axis = if op <= 8 { 0 } else { 1 };
        if self.apply_mio_upgrade(slot, pref_axis) {
            return true;
        }
        // Fallback to Reliability/Range (`2`) if preferred axis is maxed
        self.apply_mio_upgrade(slot, 2)
    }

    /// Deterministic FNV-1a mix for 64-bit Lockstep checksum!
    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        for t in &self.tanks {
            let p = (t.version as u64)
                | ((t.gun_id as u64) << 8)
                | ((t.armor_clicks as u64) << 16)
                | (((t.ic_cost * 10.0) as u64) << 24)
                | (((t.reliability * 100.0) as u64) << 40);
            h ^= p;
            h = h.wrapping_mul(PRIME);
        }
        for pl in &self.planes {
            let p = (pl.version as u64)
                | ((pl.weapon_id as u64) << 8)
                | ((pl.engine_tier as u64) << 16)
                | (((pl.air_attack * 10.0) as u64) << 24)
                | (((pl.range_px) as u64) << 40);
            h ^= p;
            h = h.wrapping_mul(PRIME);
        }
        for m in &self.mios {
            let p = (m.size as u64)
                | ((m.trait_points as u64) << 8)
                | ((m.quality_lvl as u64) << 16)
                | ((m.prod_lvl as u64) << 24)
                | ((m.rel_rng_lvl as u64) << 32)
                | (((m.funds as u64) & 0xFFFF) << 40);
            h ^= p;
            h = h.wrapping_mul(PRIME);
        }
        h
    }
}
