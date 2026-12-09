//! M1 Authentic HOI4 Army & Field Marshal Command Chain (`EDO_defines.lua`: 48 / 72 cap),
//! General 4-Stat Skills & Terrain Traits, Command Power (CP) Abilities, and Specialized Army Routing.

use serde::{Deserialize, Serialize};

pub const MAX_ARMIES_PER_SIDE: usize = 6;

pub const ABILITY_FORCE_ATTACK: u8 = 0;
pub const ABILITY_LAST_STAND: u8 = 1;
pub const ABILITY_MAKESHIFT_BRIDGES: u8 = 2;
pub const ABILITY_STAFF_OFFICE_PLAN: u8 = 3;

pub const TRAIT_PANZER_LEADER: u8 = 1 << 0;
pub const TRAIT_MOUNTAINEER: u8 = 1 << 1;
pub const TRAIT_FORTRESS_BUSTER: u8 = 1 << 2;
pub const TRAIT_LOGISTICS_WIZARD: u8 = 1 << 3;
pub const TRAIT_TRICKSTER: u8 = 1 << 4;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GeneralStats {
    pub attack: u8,
    pub defense: u8,
    pub planning: u8,
    pub logistics: u8,
    pub traits: u8,
    pub xp: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ArmyGroup {
    pub id: u8,
    /// `0=LineInf, 1=PanzerSpearhead, 2=MountainAssault, 3=MobileReserve, 4=FortressGuard, 5=MarineRiver`
    pub role: u8,
    pub general: GeneralStats,
    pub assigned_divs: u16,
    /// Remaining hours for active CP abilities `[ForceAttack, LastStand, MakeshiftBridges, StaffOfficePlan]`.
    pub ability_hours: [u16; 4],
}

impl ArmyGroup {
    #[inline]
    pub fn force_attack_active(&self) -> bool {
        self.ability_hours[ABILITY_FORCE_ATTACK as usize] > 0
    }
    #[inline]
    pub fn last_stand_active(&self) -> bool {
        self.ability_hours[ABILITY_LAST_STAND as usize] > 0
    }
    #[inline]
    pub fn makeshift_bridges_active(&self) -> bool {
        self.ability_hours[ABILITY_MAKESHIFT_BRIDGES as usize] > 0
    }
    #[inline]
    pub fn staff_office_active(&self) -> bool {
        self.ability_hours[ABILITY_STAFF_OFFICE_PLAN as usize] > 0
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct UnitCommandBonus {
    pub attack_mult: f32,
    pub defense_mult: f32,
    pub supply_mult: f32,
    pub planning_speed_mult: f32,
    pub max_planning_add: f32,
    pub river_bonus: f32,
    pub fort_bonus: f32,
    pub mountain_bonus: f32,
    pub force_attack: bool,
    pub last_stand: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandChainState {
    pub field_marshal: GeneralStats,
    pub armies: [ArmyGroup; MAX_ARMIES_PER_SIDE],
    pub command_power: f32,
    pub max_command_power: f32,
    pub abilities_used: u16,
}

impl Default for CommandChainState {
    fn default() -> Self {
        Self::new_historical_for_tag("GER")
    }
}

impl CommandChainState {
    /// Historically grounded officer corps across major nations (GER/ITA/ENG/FRA/USA/SOV/minors).
    pub fn new_historical_for_tag(tag_name: &str) -> Self {
        let (fm, specs) = match tag_name {
            "GER" => (
                GeneralStats { attack: 4, defense: 4, planning: 5, logistics: 4, traits: TRAIT_LOGISTICS_WIZARD, xp: 0.0 },
                [
                    (0, GeneralStats { attack: 4, defense: 4, planning: 4, logistics: 3, traits: 0, xp: 0.0 }),
                    (1, GeneralStats { attack: 5, defense: 3, planning: 5, logistics: 4, traits: TRAIT_PANZER_LEADER | TRAIT_TRICKSTER, xp: 0.0 }),
                    (2, GeneralStats { attack: 4, defense: 3, planning: 3, logistics: 3, traits: TRAIT_MOUNTAINEER, xp: 0.0 }),
                    (3, GeneralStats { attack: 4, defense: 3, planning: 4, logistics: 3, traits: TRAIT_PANZER_LEADER, xp: 0.0 }),
                    (4, GeneralStats { attack: 3, defense: 5, planning: 3, logistics: 4, traits: TRAIT_FORTRESS_BUSTER, xp: 0.0 }),
                    (5, GeneralStats { attack: 4, defense: 3, planning: 4, logistics: 3, traits: TRAIT_TRICKSTER, xp: 0.0 }),
                ],
            ),
            "ENG" => (
                GeneralStats { attack: 4, defense: 4, planning: 5, logistics: 5, traits: TRAIT_LOGISTICS_WIZARD, xp: 0.0 },
                [
                    (0, GeneralStats { attack: 3, defense: 4, planning: 4, logistics: 4, traits: 0, xp: 0.0 }),
                    (1, GeneralStats { attack: 4, defense: 4, planning: 5, logistics: 4, traits: TRAIT_PANZER_LEADER, xp: 0.0 }),
                    (2, GeneralStats { attack: 3, defense: 4, planning: 4, logistics: 4, traits: TRAIT_MOUNTAINEER, xp: 0.0 }),
                    (3, GeneralStats { attack: 4, defense: 4, planning: 4, logistics: 4, traits: TRAIT_TRICKSTER, xp: 0.0 }),
                    (4, GeneralStats { attack: 3, defense: 5, planning: 4, logistics: 4, traits: TRAIT_FORTRESS_BUSTER, xp: 0.0 }),
                    (5, GeneralStats { attack: 4, defense: 3, planning: 4, logistics: 4, traits: TRAIT_TRICKSTER, xp: 0.0 }),
                ],
            ),
            "USA" => (
                GeneralStats { attack: 4, defense: 4, planning: 5, logistics: 5, traits: TRAIT_LOGISTICS_WIZARD, xp: 0.0 },
                [
                    (0, GeneralStats { attack: 4, defense: 4, planning: 4, logistics: 5, traits: TRAIT_LOGISTICS_WIZARD, xp: 0.0 }),
                    (1, GeneralStats { attack: 5, defense: 3, planning: 4, logistics: 4, traits: TRAIT_PANZER_LEADER | TRAIT_TRICKSTER, xp: 0.0 }),
                    (2, GeneralStats { attack: 4, defense: 3, planning: 4, logistics: 4, traits: TRAIT_MOUNTAINEER, xp: 0.0 }),
                    (3, GeneralStats { attack: 4, defense: 4, planning: 4, logistics: 5, traits: TRAIT_PANZER_LEADER, xp: 0.0 }),
                    (4, GeneralStats { attack: 4, defense: 4, planning: 4, logistics: 4, traits: TRAIT_FORTRESS_BUSTER, xp: 0.0 }),
                    (5, GeneralStats { attack: 4, defense: 4, planning: 5, logistics: 4, traits: TRAIT_TRICKSTER, xp: 0.0 }),
                ],
            ),
            "FRA" => (
                GeneralStats { attack: 3, defense: 5, planning: 4, logistics: 3, traits: TRAIT_FORTRESS_BUSTER, xp: 0.0 },
                [
                    (0, GeneralStats { attack: 3, defense: 5, planning: 3, logistics: 3, traits: 0, xp: 0.0 }),
                    (1, GeneralStats { attack: 4, defense: 3, planning: 4, logistics: 3, traits: TRAIT_PANZER_LEADER, xp: 0.0 }),
                    (2, GeneralStats { attack: 3, defense: 4, planning: 3, logistics: 3, traits: TRAIT_MOUNTAINEER, xp: 0.0 }),
                    (3, GeneralStats { attack: 3, defense: 4, planning: 3, logistics: 3, traits: 0, xp: 0.0 }),
                    (4, GeneralStats { attack: 2, defense: 5, planning: 3, logistics: 4, traits: TRAIT_FORTRESS_BUSTER, xp: 0.0 }),
                    (5, GeneralStats { attack: 3, defense: 4, planning: 3, logistics: 3, traits: 0, xp: 0.0 }),
                ],
            ),
            _ => (
                GeneralStats { attack: 4, defense: 5, planning: 4, logistics: 4, traits: TRAIT_LOGISTICS_WIZARD, xp: 0.0 },
                [
                    (0, GeneralStats { attack: 3, defense: 5, planning: 3, logistics: 4, traits: 0, xp: 0.0 }),
                    (1, GeneralStats { attack: 5, defense: 4, planning: 4, logistics: 3, traits: TRAIT_PANZER_LEADER, xp: 0.0 }),
                    (2, GeneralStats { attack: 4, defense: 4, planning: 3, logistics: 3, traits: TRAIT_MOUNTAINEER, xp: 0.0 }),
                    (3, GeneralStats { attack: 4, defense: 4, planning: 4, logistics: 3, traits: TRAIT_TRICKSTER, xp: 0.0 }),
                    (4, GeneralStats { attack: 3, defense: 5, planning: 3, logistics: 4, traits: TRAIT_FORTRESS_BUSTER, xp: 0.0 }),
                    (5, GeneralStats { attack: 3, defense: 4, planning: 3, logistics: 3, traits: 0, xp: 0.0 }),
                ],
            ),
        };
        let mut armies = [ArmyGroup {
            id: 0,
            role: 0,
            general: fm,
            assigned_divs: 0,
            ability_hours: [0; 4],
        }; MAX_ARMIES_PER_SIDE];
        for (i, &(role, gen)) in specs.iter().enumerate() {
            armies[i] = ArmyGroup {
                id: i as u8,
                role,
                general: gen,
                assigned_divs: 0,
                ability_hours: [0; 4],
            };
        }
        Self {
            field_marshal: fm,
            armies,
            command_power: 45.0,
            max_command_power: 200.0,
            abilities_used: 0,
        }
    }

    /// Hourly CP regeneration & ability timer countdown.
    pub fn tick_hour(&mut self, war_active: bool) {
        let daily_cp = if war_active { 0.45 } else { 0.30 };
        self.command_power = (self.command_power + daily_cp / 24.0).min(self.max_command_power);
        for a in &mut self.armies {
            for h in &mut a.ability_hours {
                if *h > 0 {
                    *h -= 1;
                }
            }
        }
    }

    /// Activate an authentic HOI4 Command Power ability on `army_id` (`15 CP`, `168h = 7 days`).
    pub fn try_activate_ability(&mut self, army_id: u8, ability_id: u8) -> bool {
        let ai = army_id as usize;
        let ab = ability_id as usize;
        if ai >= MAX_ARMIES_PER_SIDE || ab >= 4 {
            return false;
        }
        if self.command_power < 15.0 || self.armies[ai].ability_hours[ab] > 24 {
            return false;
        }
        self.command_power -= 15.0;
        self.armies[ai].ability_hours[ab] = 168;
        self.abilities_used = self.abilities_used.saturating_add(1);
        true
    }

    /// Compute exact HOI4 General + Field Marshal + Over-Cap + CP Ability combat modifiers for a division!
    #[inline]
    pub fn unit_bonus(&self, army_id: u8, is_armor: bool, corps_cap: u16) -> UnitCommandBonus {
        let a = &self.armies[(army_id as usize).min(MAX_ARMIES_PER_SIDE - 1)];
        let cap = corps_cap.max(24) as f32;
        let over_pen = if (a.assigned_divs as f32) > cap {
            (cap / a.assigned_divs as f32).clamp(0.25, 1.0)
        } else {
            1.0
        };
        let fm = &self.field_marshal;
        let g = &a.general;
        let eff_att = (g.attack as f32 + 0.5 * fm.attack as f32) * over_pen;
        let eff_def = (g.defense as f32 + 0.5 * fm.defense as f32) * over_pen;
        let eff_pln = (g.planning as f32 + 0.5 * fm.planning as f32) * over_pen;
        let eff_log = (g.logistics as f32 + 0.5 * fm.logistics as f32) * over_pen;

        // Relative to baseline skill 3 (so baseline = 1.0x -> preserves me-diff 0.0% formula calibration!)
        let mut att_m = 1.0 + (eff_att - 4.5).max(-3.0) * 0.025;
        let mut def_m = 1.0 + (eff_def - 4.5).max(-3.0) * 0.025;
        if is_armor && (g.traits & TRAIT_PANZER_LEADER) != 0 {
            att_m += 0.10;
        }
        let mut sup_m = (1.0 - (eff_log - 3.5).max(0.0) * 0.025).clamp(0.75, 1.0);
        if ((g.traits | fm.traits) & TRAIT_LOGISTICS_WIZARD) != 0 {
            sup_m *= 0.90;
        }
        let fa = a.force_attack_active();
        let ls = a.last_stand_active();
        if fa {
            att_m += 0.20;
        }
        if ls {
            def_m += 0.20;
        }
        UnitCommandBonus {
            attack_mult: att_m,
            defense_mult: def_m,
            supply_mult: sup_m,
            planning_speed_mult: if a.staff_office_active() { 4.0 } else { 1.0 },
            max_planning_add: ((eff_pln - 3.0).max(0.0) * 0.02).min(0.15),
            river_bonus: if a.makeshift_bridges_active() { 0.40 } else { 0.0 },
            fort_bonus: if (g.traits & TRAIT_FORTRESS_BUSTER) != 0 { 0.15 } else { 0.0 },
            mountain_bonus: if (g.traits & TRAIT_MOUNTAINEER) != 0 { 0.10 } else { 0.0 },
            force_attack: fa,
            last_stand: ls,
        }
    }

    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        h ^= (self.command_power * 100.0) as u64;
        h = h.wrapping_mul(PRIME);
        for a in &self.armies {
            h ^= (a.assigned_divs as u64)
                | ((a.ability_hours[0] as u64) << 16)
                | ((a.ability_hours[1] as u64) << 32)
                | ((a.ability_hours[2] as u64) << 48);
            h = h.wrapping_mul(PRIME);
        }
        h
    }
}
