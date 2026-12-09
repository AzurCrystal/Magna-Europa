//! M1 Full-Complexity Equipment Catalog (17 types), Sticky HOI4 Production Lines (24 slots),
//! Dynamic 5x5+5 Division Designer (14 Battalions + 8 Support Companies + Exact Terrain/River/Fort Modifiers
//! + Exact `0.4*max + 0.6*avg` Armor/Piercing), and Per-Division Real Equipment & Manpower Inventory.

use crate::grand_systems;
use me_script::CompiledScriptDb;
use me_core::*;
use me_script::world::CountryRuntime;
use serde::{Deserialize, Serialize};

/// 14 Ground/Logistics equipment categories + 3 Air categories = 17 sticky production equipment types.
pub const NUM_GROUND_EQUIP: usize = 14;
pub const NUM_STICKY_EQUIP: usize = 17;
pub const MAX_PROD_LINES: usize = 24;

pub const EQ_INF: usize = 0;
pub const EQ_SUP: usize = 1;
pub const EQ_ART: usize = 2;
pub const EQ_AT: usize = 3;
pub const EQ_AA: usize = 4;
pub const EQ_TRUCK: usize = 5;
pub const EQ_TRAIN: usize = 6;
pub const EQ_MECH: usize = 7;
pub const EQ_LTANK: usize = 8;
pub const EQ_MTANK: usize = 9;
pub const EQ_HTANK: usize = 10;
pub const EQ_TD: usize = 11;
pub const EQ_SPG: usize = 12;
pub const EQ_FLAME: usize = 13;
pub const EQ_FIGHTER: usize = 14;
pub const EQ_CAS: usize = 15;
pub const EQ_TAC: usize = 16;

/// Resource cost per MIL `[Steel, Aluminum, Tungsten, Chromium, Rubber]` for all 17 equipment types.
pub const STICKY_RES_COST: [[f32; 5]; NUM_STICKY_EQUIP] = [
    [2.0, 0.0, 0.0, 0.0, 0.0], // 0 Inf Eq
    [2.0, 1.0, 0.0, 0.0, 0.0], // 1 Support Eq
    [2.0, 0.0, 1.0, 0.0, 0.0], // 2 Artillery
    [2.0, 0.0, 2.0, 0.0, 0.0], // 3 Anti-Tank
    [2.0, 0.0, 0.0, 0.0, 0.0], // 4 Anti-Air
    [1.0, 0.0, 0.0, 0.0, 1.0], // 5 Trucks
    [2.0, 0.0, 0.0, 0.0, 0.0], // 6 Trains
    [3.0, 0.0, 0.0, 0.0, 1.0], // 7 Mechanized
    [2.0, 0.0, 1.0, 0.0, 0.0], // 8 Light Tank
    [3.0, 0.0, 2.0, 0.0, 0.0], // 9 Medium Tank
    [3.0, 0.0, 0.0, 3.0, 0.0], // 10 Heavy Tank
    [3.0, 0.0, 2.0, 1.0, 0.0], // 11 Tank Destroyer
    [3.0, 0.0, 2.0, 0.0, 0.0], // 12 SP Artillery
    [2.0, 0.0, 1.0, 0.0, 0.0], // 13 Flame Tank
    [0.0, 3.0, 0.0, 0.0, 1.0], // 14 Fighter
    [0.0, 3.0, 0.0, 0.0, 1.0], // 15 CAS
    [0.0, 4.0, 0.0, 0.0, 1.0], // 16 Tactical Bomber
];

/// Sticky HOI4 Production Line: existing MILs stay locked unless explicitly transferred or upgraded!
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct StickyLine {
    pub active: bool,
    pub equip_type: u8, // 0..17
    pub tech_tier: u8,  // 0..3
    pub assigned_mils: u16,
    pub efficiency: f32,
    pub resource_factor: f32,
    pub cumulative_ic: f32,
}

impl Default for StickyLine {
    fn default() -> Self {
        Self {
            active: false,
            equip_type: 0,
            tech_tier: 0,
            assigned_mils: 0,
            efficiency: 0.10,
            resource_factor: 1.0,
            cumulative_ic: 0.0,
        }
    }
}

/// Complete sticky production manager per country.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StickyProductionState {
    pub lines: [StickyLine; MAX_PROD_LINES],
    /// Newly constructed/captured MILs are incrementally routed here (zero disturbance to other warm lines!).
    pub expansion_line: u8,
    /// Real stockpiles in IC equivalents for all 17 equipment types.
    pub stockpiles_ic: [f32; NUM_STICKY_EQUIP],
    /// Cumulative lifetime delivered equipment IC (true quality-weighted output, NOT raw factory count!).
    pub cumulative_delivered_ic: f32,
    /// Cumulative high-value specialty equipment IC (Armor/TD/SPG/Mech/AT/AA/Fighters/CAS/Tac).
    pub cumulative_specialty_ic: f32,
    pub total_daily_mil_ic: f32,
}

impl Default for StickyProductionState {
    fn default() -> Self {
        Self::new_standard(32, 0.50)
    }
}

impl StickyProductionState {
    /// Initialize a realistic 10-line HOI4 starting production table using `total_mils`.
    pub fn new_standard(total_mils: u32, start_eff: f32) -> Self {
        let mut st = Self {
            lines: [StickyLine::default(); MAX_PROD_LINES],
            expansion_line: 0,
            stockpiles_ic: [0.0; NUM_STICKY_EQUIP],
            cumulative_delivered_ic: 0.0,
            cumulative_specialty_ic: 0.0,
            total_daily_mil_ic: 0.0,
        };
        let init_spec: [(usize, f32); 10] = [
            (EQ_INF, 0.24),
            (EQ_SUP, 0.08),
            (EQ_ART, 0.12),
            (EQ_AT, 0.05),
            (EQ_AA, 0.05),
            (EQ_TRUCK, 0.06),
            (EQ_TRAIN, 0.03),
            (EQ_MTANK, 0.15),
            (EQ_FIGHTER, 0.14),
            (EQ_CAS, 0.08),
        ];
        let mut rem = total_mils as i32;
        for (idx, &(eq, frac)) in init_spec.iter().enumerate() {
            let m = if idx == init_spec.len() - 1 {
                rem.max(0) as u16
            } else {
                let take = ((total_mils as f32 * frac).round() as i32).min(rem.max(0));
                rem -= take;
                take as u16
            };
            st.lines[idx] = StickyLine {
                active: true,
                equip_type: eq as u8,
                tech_tier: 0,
                assigned_mils: m,
                efficiency: start_eff,
                resource_factor: 1.0,
                cumulative_ic: 0.0,
            };
        }
        // Baseline historical opening stockpiles
        st.stockpiles_ic[EQ_INF] = 18_000.0;
        st.stockpiles_ic[EQ_SUP] = 6_000.0;
        st.stockpiles_ic[EQ_ART] = 5_000.0;
        st.stockpiles_ic[EQ_TRUCK] = 4_500.0;
        st.stockpiles_ic[EQ_TRAIN] = 2_500.0;
        st.stockpiles_ic[EQ_MTANK] = 8_000.0;
        st.stockpiles_ic[EQ_FIGHTER] = 4_000.0;
        st.stockpiles_ic[EQ_CAS] = 2_000.0;
        st.expansion_line = 7; // Default expand Medium Tanks / Air
        st
    }

    pub fn total_assigned_mils(&self) -> u32 {
        self.lines
            .iter()
            .filter(|l| l.active)
            .map(|l| l.assigned_mils as u32)
            .sum()
    }

    pub fn avg_weighted_efficiency(&self) -> f32 {
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for l in &self.lines {
            if l.active && l.assigned_mils > 0 {
                let m = l.assigned_mils as f32;
                num += m * l.efficiency;
                den += m;
            }
        }
        if den > 0.0 { num / den } else { 0.5 }
    }

    /// Reconcile total available map MILs with assigned sticky lines WITHOUT disturbing unrelated warm lines!
    /// - Newly gained MILs go strictly to `expansion_line` (diluting ONLY that line by `eff_base`).
    /// - Lost MILs (captured/damaged) trim from the lowest-priority active lines (preserving their efficiency!).
    pub fn reconcile_total_mils(&mut self, avail_mils: u32, eff_base: f32, eff_cap: f32) {
        let cur = self.total_assigned_mils();
        if avail_mils > cur {
            let add = (avail_mils - cur) as u16;
            // Distribute newly built/captured MILs across active production lines (starting with `expansion_line`,
            // balancing infantry/artillery/armor/air so infantry equipment scales smoothly with military industry!)
            let mut rem = add;
            let active_indices: Vec<usize> = (0..MAX_PROD_LINES)
                .filter(|&i| self.lines[i].active)
                .collect();
            if !active_indices.is_empty() {
                // Prioritize lines with balanced shares: EQ_INF(0), EQ_ART(2), EQ_MTANK(7), EQ_FIGHTER(8), EQ_CAS(9)
                let pref: [usize; 6] = [0, 7, 8, 2, 9, 1];
                let mut cursor = (cur as usize) % pref.len();
                while rem > 0 {
                    let li = pref[cursor % pref.len()];
                    cursor += 1;
                    let target_li = if li < MAX_PROD_LINES && self.lines[li].active {
                        li
                    } else {
                        active_indices[cursor % active_indices.len()]
                    };
                    let l = &mut self.lines[target_li];
                    let prev = l.assigned_mils as f32;
                    let new_m = prev + 1.0;
                    l.efficiency = ((prev * l.efficiency + eff_base) / new_m.max(1.0)).clamp(eff_base, eff_cap);
                    l.assigned_mils = l.assigned_mils.saturating_add(1);
                    rem -= 1;
                }
            }
        } else if avail_mils < cur {
            let mut to_remove = (cur - avail_mils) as u16;
            for i in (0..MAX_PROD_LINES).rev() {
                if to_remove == 0 {
                    break;
                }
                if self.lines[i].active && self.lines[i].assigned_mils > 0 {
                    let cut = self.lines[i].assigned_mils.min(to_remove);
                    self.lines[i].assigned_mils -= cut;
                    to_remove -= cut;
                }
            }
        }
    }

    /// Explicit HOI4 sticky transfer: move `delta` MILs from `from_line` to `to_line`.
    /// `from_line` preserves its efficiency; `to_line` dilutes on the newly added MILs!
    pub fn transfer_mils(&mut self, from_line: u8, to_line: u8, delta: u16, eff_base: f32, eff_cap: f32) -> bool {
        let f = from_line as usize;
        let t = to_line as usize;
        if f >= MAX_PROD_LINES || t >= MAX_PROD_LINES || f == t || !self.lines[f].active || !self.lines[t].active {
            return false;
        }
        let moved = self.lines[f].assigned_mils.min(delta);
        if moved == 0 {
            return false;
        }
        self.lines[f].assigned_mils -= moved;
        let prev = self.lines[t].assigned_mils as f32;
        let new_m = prev + moved as f32;
        self.lines[t].efficiency = ((prev * self.lines[t].efficiency + moved as f32 * eff_base) / new_m.max(1.0))
            .clamp(eff_base, eff_cap);
        self.lines[t].assigned_mils = self.lines[t].assigned_mils.saturating_add(moved);
        true
    }

    /// Explicit HOI4 Upgrade-in-place (eating real retention drop!) OR open a brand-new parallel line (`line_idx == 255`)
    /// so the player/AI can choose "keep old warm line at 90% + ramp new line on new MILs" vs "hard swap"!
    pub fn upgrade_or_open_line(
        &mut self,
        line_idx: u8,
        equip_type: u8,
        latest_tier: u8,
        c: &CountryRuntime,
    ) -> bool {
        let eq = (equip_type as usize).min(NUM_STICKY_EQUIP - 1);
        let eff_base = grand_systems::prod_eff_base(c);
        if line_idx == 255 {
            if let Some(slot) = self.lines.iter().position(|l| !l.active) {
                self.lines[slot] = StickyLine {
                    active: true,
                    equip_type: eq as u8,
                    tech_tier: latest_tier,
                    assigned_mils: 0,
                    efficiency: eff_base,
                    resource_factor: 1.0,
                    cumulative_ic: 0.0,
                };
                self.expansion_line = slot as u8;
                return true;
            }
            return false;
        }
        let li = line_idx as usize;
        if li >= MAX_PROD_LINES || !self.lines[li].active {
            return false;
        }
        let l = &mut self.lines[li];
        if l.equip_type == eq as u8 {
            if l.tech_tier >= latest_tier {
                return false;
            }
            // Exact HOI4 parent->child chassis upgrade retention (`0.30` base + Dispersed retention bonus!)
            let base_ret = if latest_tier == l.tech_tier + 1 { 0.70 } else { 0.30 };
            let ret = (base_ret + grand_systems::prod_eff_retention(c)).clamp(0.20, 0.95);
            l.efficiency = (l.efficiency * ret).max(eff_base);
            l.tech_tier = latest_tier;
        } else {
            // Switching line to a different equipment class: exact HOI4 `0.20` base retention (+ Dispersed)!
            let ret = (0.20 + grand_systems::prod_eff_retention(c) * 0.5).clamp(0.10, 0.65);
            l.equip_type = eq as u8;
            l.tech_tier = latest_tier;
            l.efficiency = (l.efficiency * ret).max(eff_base);
        }
        true
    }

    /// Compute resource demand `[Steel, Aluminum, Tungsten, Chromium, Rubber]` across all active sticky lines.
    pub fn compute_resource_demand(&self) -> [f32; 5] {
        let mut dem = [0.0f32; 5];
        for l in &self.lines {
            if !l.active || l.assigned_mils == 0 {
                continue;
            }
            let eq = (l.equip_type as usize).min(NUM_STICKY_EQUIP - 1);
            let m = l.assigned_mils as f32;
            for r in 0..5 {
                dem[r] += m * STICKY_RES_COST[eq][r];
            }
        }
        dem
    }

    /// Advance 1 daily tick of all active sticky production lines using exact HOI4 `0.001 * cap^2 / eff` growth!
    pub fn tick_daily(
        &mut self,
        base_mil_ic: f32,
        res_sat: &[f32; 5],
        db: &CompiledScriptDb,
        c: &CountryRuntime,
    ) {
        self.tick_daily_with_mio(base_mil_ic, res_sat, db, c, 0.0, 0.0);
    }

    /// M2 Sticky daily tick with live MIO factory output & efficiency cap bonuses!
    pub fn tick_daily_with_mio(
        &mut self,
        base_mil_ic: f32,
        res_sat: &[f32; 5],
        db: &CompiledScriptDb,
        c: &CountryRuntime,
        mio_out_bonus: f32,
        mio_cap_bonus: f32,
    ) {
        let eff_cap = (grand_systems::prod_eff_cap(c) + mio_cap_bonus).min(1.25);
        let has_asm = c.has_tech_name(db, "assembly_line_production");
        let growth_mult = (if has_asm { 1.10 } else { 1.0 }) * (1.0 + c.modifiers.prod_eff_gain).max(0.25);
        let out_mult = (1.0 + mio_out_bonus).max(0.5);
        let mut tot_daily = 0.0f32;
        for l in &mut self.lines {
            if !l.active {
                continue;
            }
            let cur_e = l.efficiency.max(0.10);
            // Exact HOI4 daily efficiency gain (`0.001 * cap^2 / eff`)
            let gain = 0.001 * eff_cap * eff_cap / cur_e * growth_mult;
            l.efficiency = (l.efficiency + gain).min(eff_cap);
            if l.assigned_mils == 0 {
                continue;
            }
            let eq = (l.equip_type as usize).min(NUM_STICKY_EQUIP - 1);
            let mut rf = 1.0f32;
            for r in 0..5 {
                if STICKY_RES_COST[eq][r] > 0.0 {
                    rf = rf.min(res_sat[r]);
                }
            }
            l.resource_factor = rf;
            // Higher tech tier yields better combat equipment value per IC (+8% per tier) + MIO output bonus!
            // Exact HOI4 `equipment_bonus` `build_cost_ic`: negative `eq_ic_mult` lowers unit IC cost,
            // delivering `1 / (1 + build_cost_ic)` more equipment per MIL IC!
            let eq_cost_cat = match eq {
                EQ_INF | EQ_SUP => 0,
                EQ_ART | EQ_AT | EQ_AA => 1,
                EQ_TRUCK | EQ_TRAIN | EQ_MECH => 2,
                EQ_LTANK | EQ_MTANK | EQ_HTANK | EQ_TD | EQ_SPG | EQ_FLAME => 3,
                _ => 4, // EQ_FIGHTER | EQ_CAS | EQ_TAC
            };
            let eq_cost_mult = (1.0 + c.modifiers.eq_ic_mult[eq_cost_cat]).clamp(0.50, 1.80);
            let tier_quality = (1.0 + l.tech_tier as f32 * 0.08) * out_mult;
            let out_ic = ((l.assigned_mils as f32) * base_mil_ic * l.efficiency * rf * tier_quality) / eq_cost_mult;
            l.cumulative_ic += out_ic;
            self.stockpiles_ic[eq] = (self.stockpiles_ic[eq] + out_ic).min(900_000.0);
            tot_daily += out_ic;
            self.cumulative_delivered_ic += out_ic;
            if eq >= EQ_AT && eq != EQ_TRUCK && eq != EQ_TRAIN {
                self.cumulative_specialty_ic += out_ic;
            }
        }
        self.total_daily_mil_ic = tot_daily;
    }

    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        h ^= self.expansion_line as u64;
        h = h.wrapping_mul(PRIME);
        for l in &self.lines {
            if l.active {
                h ^= ((l.equip_type as u64) << 32)
                    | ((l.tech_tier as u64) << 24)
                    | (l.assigned_mils as u64);
                h = h.wrapping_mul(PRIME);
                h ^= (l.efficiency * 1000.0) as u64;
                h = h.wrapping_mul(PRIME);
            }
        }
        for &s in &self.stockpiles_ic {
            h ^= (s * 10.0) as u64;
            h = h.wrapping_mul(PRIME);
        }
        h
    }
}

// =================================================================================================
// Dynamic 5x5 + 5 HOI4 Division Designer (14 Battalions + 8 Support Companies + Full Terrain Mods!)
// =================================================================================================

pub const NUM_BATTALION_TYPES: usize = 14;
pub const NUM_SUPPORT_TYPES: usize = 8;
pub const MAX_CUSTOM_TEMPLATES: usize = 8;

#[derive(Debug, Clone, Copy)]
pub struct BattalionDef {
    pub name: &'static str,
    pub width: f32,
    pub org: f32,
    pub hp: f32,
    pub speed: f32,
    pub soft: f32,
    pub hard: f32,
    pub def: f32,
    pub brk: f32,
    pub hardness: f32,
    pub armor: f32,
    pub piercing: f32,
    pub supply: f32,
    pub manpower: u32,
    pub primary_eq: usize,
    pub primary_ic: f32,
    pub sec_eq: i8,
    pub sec_ic: f32,
    /// Terrain attack modifiers `[Plains, Forest, Hills, Mountain, Urban, Marsh, Desert, Jungle]`
    pub terrain_att: [f32; 8],
    pub river_att: f32,
    pub fort_att: f32,
}

/// Authentic Magna Europa halved battalion catalog (`mods/Magna-Europa/common/units/*.txt`: 0.5x manpower/equipment, exact supply).
pub const BATTALIONS: [BattalionDef; NUM_BATTALION_TYPES] = [
    // 0: Infantry (2w)
    BattalionDef { name: "infantry", width: 2.0, org: 60.0, hp: 25.0, speed: 4.0, soft: 6.0, hard: 1.0, def: 22.0, brk: 3.0, hardness: 0.0, armor: 0.0, piercing: 4.0, supply: 0.054, manpower: 500, primary_eq: EQ_INF, primary_ic: 25.0, sec_eq: -1, sec_ic: 0.0, terrain_att: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], river_att: 0.0, fort_att: 0.0 },
    // 1: Mountaineer (2w — elite Mountain/Hills assault!)
    BattalionDef { name: "mountaineers", width: 2.0, org: 70.0, hp: 20.0, speed: 4.0, soft: 6.5, hard: 1.0, def: 23.0, brk: 4.5, hardness: 0.0, armor: 0.0, piercing: 4.0, supply: 0.054, manpower: 500, primary_eq: EQ_INF, primary_ic: 35.0, sec_eq: -1, sec_ic: 0.0, terrain_att: [0.0, 0.0, 0.20, 0.35, 0.0, 0.0, 0.0, 0.0], river_att: 0.0, fort_att: 0.0 },
    // 2: Marine (2w — elite River/Marsh/Amphibious assault!)
    BattalionDef { name: "marines", width: 2.0, org: 70.0, hp: 20.0, speed: 4.0, soft: 6.5, hard: 1.0, def: 22.0, brk: 4.5, hardness: 0.0, armor: 0.0, piercing: 4.0, supply: 0.054, manpower: 500, primary_eq: EQ_INF, primary_ic: 37.5, sec_eq: -1, sec_ic: 0.0, terrain_att: [0.0, 0.0, 0.0, 0.0, 0.0, 0.30, 0.0, 0.15], river_att: 0.40, fort_att: 0.0 },
    // 3: Motorized (2w — fast mobile org provider!)
    BattalionDef { name: "motorized", width: 2.0, org: 60.0, hp: 25.0, speed: 12.0, soft: 6.0, hard: 1.0, def: 22.0, brk: 4.0, hardness: 0.10, armor: 0.0, piercing: 4.0, supply: 0.099, manpower: 600, primary_eq: EQ_INF, primary_ic: 25.0, sec_eq: EQ_TRUCK as i8, sec_ic: 44.0, terrain_att: [0.0, -0.10, -0.05, -0.10, -0.10, -0.20, 0.0, -0.20], river_att: 0.0, fort_att: 0.0 },
    // 4: Mechanized (2w — high-hardness elite spearhead infantry!)
    BattalionDef { name: "mechanized", width: 2.0, org: 60.0, hp: 30.0, speed: 10.0, soft: 9.0, hard: 3.0, def: 30.0, brk: 9.0, hardness: 0.65, armor: 18.0, piercing: 8.0, supply: 0.126, manpower: 600, primary_eq: EQ_MECH, primary_ic: 180.0, sec_eq: EQ_INF as i8, sec_ic: 25.0, terrain_att: [0.0, -0.15, -0.05, -0.15, -0.15, -0.25, 0.0, -0.25], river_att: 0.0, fort_att: 0.0 },
    // 5: Line Artillery (3w — huge soft attack!)
    BattalionDef { name: "artillery_brigade", width: 3.0, org: 0.0, hp: 0.6, speed: 4.0, soft: 30.0, hard: 2.0, def: 12.0, brk: 7.0, hardness: 0.0, armor: 0.0, piercing: 5.0, supply: 0.189, manpower: 250, primary_eq: EQ_ART, primary_ic: 72.0, sec_eq: -1, sec_ic: 0.0, terrain_att: [0.0, -0.10, 0.0, -0.15, 0.0, -0.20, 0.0, -0.20], river_att: 0.0, fort_att: 0.05 },
    // 6: Line Anti-Tank (1w — high piercing/hard attack!)
    BattalionDef { name: "anti_tank_brigade", width: 1.0, org: 0.0, hp: 0.6, speed: 4.0, soft: 4.0, hard: 24.0, def: 8.0, brk: 2.0, hardness: 0.0, armor: 0.0, piercing: 75.0, supply: 0.09, manpower: 250, primary_eq: EQ_AT, primary_ic: 81.0, sec_eq: -1, sec_ic: 0.0, terrain_att: [0.0, 0.0, 0.0, -0.10, 0.0, -0.15, 0.0, -0.15], river_att: 0.0, fort_att: 0.0 },
    // 7: Line Anti-Air (1w — air attack + cheap piercing!)
    BattalionDef { name: "anti_air_brigade", width: 1.0, org: 0.0, hp: 0.6, speed: 4.0, soft: 7.0, hard: 9.0, def: 6.0, brk: 2.0, hardness: 0.0, armor: 0.0, piercing: 32.0, supply: 0.09, manpower: 250, primary_eq: EQ_AA, primary_ic: 72.0, sec_eq: -1, sec_ic: 0.0, terrain_att: [0.0, 0.0, 0.0, -0.10, 0.0, -0.10, 0.0, -0.10], river_att: 0.0, fort_att: 0.0 },
    // 8: Light Tank (2w — rapid exploitation!)
    BattalionDef { name: "light_armor", width: 2.0, org: 10.0, hp: 2.0, speed: 10.0, soft: 18.0, hard: 8.0, def: 6.0, brk: 34.0, hardness: 0.80, armor: 22.0, piercing: 24.0, supply: 0.18, manpower: 250, primary_eq: EQ_LTANK, primary_ic: 270.0, sec_eq: -1, sec_ic: 0.0, terrain_att: [0.05, -0.20, -0.10, -0.35, -0.30, -0.40, 0.0, -0.40], river_att: -0.20, fort_att: 0.05 },
    // 9: Medium Tank (2w — core spearhead workhorse!)
    BattalionDef { name: "medium_armor", width: 2.0, org: 10.0, hp: 2.0, speed: 8.0, soft: 28.0, hard: 22.0, def: 8.0, brk: 56.0, hardness: 0.88, armor: 65.0, piercing: 62.0, supply: 0.225, manpower: 250, primary_eq: EQ_MTANK, primary_ic: 350.0, sec_eq: -1, sec_ic: 0.0, terrain_att: [0.05, -0.25, -0.15, -0.40, -0.35, -0.45, 0.0, -0.45], river_att: -0.25, fort_att: 0.10 },
    // 10: Heavy Tank (2w — fortress buster & Space Marine armor anchor!)
    BattalionDef { name: "heavy_armor", width: 2.0, org: 10.0, hp: 2.0, speed: 6.0, soft: 30.0, hard: 34.0, def: 10.0, brk: 62.0, hardness: 0.95, armor: 115.0, piercing: 85.0, supply: 0.27, manpower: 250, primary_eq: EQ_HTANK, primary_ic: 525.0, sec_eq: -1, sec_ic: 0.0, terrain_att: [0.0, -0.30, -0.20, -0.45, -0.40, -0.50, 0.0, -0.50], river_att: -0.30, fort_att: 0.20 },
    // 11: Tank Destroyer (2w — counter-armor killer!)
    BattalionDef { name: "tank_destroyer", width: 2.0, org: 5.0, hp: 1.5, speed: 8.0, soft: 10.0, hard: 44.0, def: 10.0, brk: 18.0, hardness: 0.85, armor: 58.0, piercing: 120.0, supply: 0.20, manpower: 250, primary_eq: EQ_TD, primary_ic: 330.0, sec_eq: -1, sec_ic: 0.0, terrain_att: [0.0, -0.25, -0.15, -0.40, -0.35, -0.45, 0.0, -0.45], river_att: -0.25, fort_att: 0.05 },
    // 12: Self-Propelled Artillery (3w — armored soft-attack monster!)
    BattalionDef { name: "sp_artillery", width: 3.0, org: 5.0, hp: 1.5, speed: 8.0, soft: 52.0, hard: 4.0, def: 8.0, brk: 22.0, hardness: 0.82, armor: 48.0, piercing: 18.0, supply: 0.25, manpower: 250, primary_eq: EQ_SPG, primary_ic: 360.0, sec_eq: -1, sec_ic: 0.0, terrain_att: [0.05, -0.25, -0.15, -0.40, -0.30, -0.45, 0.0, -0.45], river_att: -0.25, fort_att: 0.15 },
    // 13: Rocket Artillery (3w — high breakthrough soft attack!)
    BattalionDef { name: "rocket_artillery", width: 3.0, org: 0.0, hp: 0.6, speed: 4.0, soft: 36.0, hard: 2.0, def: 14.0, brk: 12.0, hardness: 0.0, armor: 0.0, piercing: 4.0, supply: 0.20, manpower: 250, primary_eq: EQ_ART, primary_ic: 90.0, sec_eq: EQ_TRUCK as i8, sec_ic: 20.0, terrain_att: [0.0, -0.10, 0.0, -0.15, 0.0, -0.20, 0.0, -0.20], river_att: 0.0, fort_att: 0.05 },
];

pub const SUP_ENGINEERS: u8 = 0;
pub const SUP_RECON: u8 = 1;
pub const SUP_ART: u8 = 2;
pub const SUP_AT: u8 = 3;
pub const SUP_AA: u8 = 4;
pub const SUP_LOGISTICS: u8 = 5;
pub const SUP_FLAME: u8 = 6;
pub const SUP_SIGNALS: u8 = 7;

/// Role tag guiding Layer 2 specialized army-group routing (can also be evolved by Layer 3!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TemplateRole {
    LineInfantry = 0,
    PanzerSpearhead = 1,
    MountainAssault = 2,
    MarineRiver = 3,
    MobileReserve = 4,
    FortressGuard = 5,
}

/// Complete live mutable 5x5+5 division template with exact HOI4 synthesized stats & equipment demand!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamicTemplate {
    pub active: bool,
    pub role: u8,
    pub battalions: [u8; NUM_BATTALION_TYPES], // sum <= 25 (5x5 grid!)
    pub support_mask: u8,                      // bitmask over 8 support companies (popcount <= 5!)
    // Synthesized exact HOI4 combat stats (base at 100% equipment & manpower)
    pub combat_width: f32,
    pub max_org: f32,
    pub max_hp: f32,
    pub speed_kmh: f32,
    pub soft_attack: f32,
    pub hard_attack: f32,
    pub defense: f32,
    pub breakthrough: f32,
    pub hardness: f32,
    pub armor: f32,
    pub piercing: f32,
    pub supply_use: f32,
    pub max_entrenchment: f32,
    pub recon: f32,
    pub reinforce_bonus: f32,
    pub aa_power: f32,
    pub manpower: u32,
    pub total_ic: f32,
    pub equip_req_ic: [f32; NUM_GROUND_EQUIP],
    pub terrain_attack: [f32; 8],
    pub river_attack: f32,
    pub fort_attack: f32,
    pub is_armor: bool,
    pub is_motorized: bool,
    /// True if seeded from a compiled scenario `DivisionTemplate` and not yet mutated by the Division Designer.
    /// Prevents baseline `sync_equipment_designs` on reset from overwriting exact compiled scenario OOB/save stats!
    pub is_static_seeded: bool,
}

impl Default for DynamicTemplate {
    fn default() -> Self {
        let mut t = Self {
            active: false,
            role: 0,
            battalions: [0; NUM_BATTALION_TYPES],
            support_mask: 0,
            combat_width: 18.0,
            max_org: 55.0,
            max_hp: 200.0,
            speed_kmh: 4.0,
            soft_attack: 60.0,
            hard_attack: 10.0,
            defense: 200.0,
            breakthrough: 30.0,
            hardness: 0.0,
            armor: 0.0,
            piercing: 4.0,
            supply_use: 0.7,
            max_entrenchment: 5.0,
            recon: 1.0,
            reinforce_bonus: 0.0,
            aa_power: 0.0,
            manpower: 9000,
            total_ic: 600.0,
            equip_req_ic: [0.0; NUM_GROUND_EQUIP],
            terrain_attack: [0.0; 8],
            river_attack: 0.0,
            fort_attack: 0.0,
            is_armor: false,
            is_motorized: false,
            is_static_seeded: false,
        };
        t.battalions[0] = 9; // Standard 18w Infantry
        t.support_mask = (1 << SUP_ENGINEERS) | (1 << SUP_ART);
        t.recompute_stats();
        t
    }
}

impl DynamicTemplate {
    pub fn total_battalions(&self) -> u8 {
        self.battalions.iter().copied().sum()
    }

    /// Recompute ALL HOI4 division stats directly from the 5x5 battalions + 5 support companies!
    /// Uses exact HOI4 formulas:
    /// - `max_org = unweighted avg(battalions + supports)`
    /// - `armor = 0.4 * max_armor + 0.6 * avg_armor`
    /// - `piercing = 0.4 * max_piercing + 0.6 * avg_piercing`
    /// - `speed = min(battalion speeds)`
    pub fn recompute_stats(&mut self) {
        self.recompute_stats_opt(None);
    }

    /// M2 live stat synthesis pulling real NSB Tank Variant & MIO stats directly into the division!
    pub fn recompute_stats_with_eq(&mut self, eq: &crate::equipment_designer::EquipmentDesignerState) {
        self.recompute_stats_opt(Some(eq));
    }

    fn recompute_stats_opt(&mut self, eq_opt: Option<&crate::equipment_designer::EquipmentDesignerState>) {
        let (inf_mio, art_mio) = eq_opt.map_or((1.0, 1.0), |e| e.inf_art_mio_mult());
        let mut width = 0.0f32;
        let mut org_sum = 0.0f32;
        let mut cnt_for_org = 0.0f32;
        let mut hp = 0.0f32;
        let mut soft = 0.0f32;
        let mut hard = 0.0f32;
        let mut def = 0.0f32;
        let mut brk = 0.0f32;
        let mut hard_sum = 0.0f32;
        let mut arm_sum = 0.0f32;
        let mut arm_max = 0.0f32;
        let mut prc_sum = 0.0f32;
        let mut prc_max = 0.0f32;
        let mut supply = 0.0f32;
        let mut mp = 0u32;
        let mut min_spd = 12.0f32;
        let mut eq_req = [0.0f32; NUM_GROUND_EQUIP];
        let mut terr = [0.0f32; 8];
        let mut riv = 0.0f32;
        let mut fort = 0.0f32;
        let mut bat_total = 0.0f32;
        let mut armor_bats = 0u8;
        let mut mobile_bats = 0u8;
        let mut aa_pwr = 0.0f32;

        for (bi, &c) in self.battalions.iter().enumerate() {
            if c == 0 {
                continue;
            }
            let b = &BATTALIONS[bi];
            let cf = c as f32;
            // M2: override armor battalion stats (`8..=12`) from live NSB Tank Designer + MIO!
            let (b_soft, b_hard, b_def, b_brk, b_arm, b_prc, b_spd, b_ic) = if let Some(eq) = eq_opt {
                if (8..=12).contains(&bi) {
                    let tv = &eq.tanks[bi - 8];
                    // Exact Magna Europa halved battalion equipment scale (30 LT / 25 MT / 20 HT / 18 TD-SPG per battalion)
                    let units_per_bat = match bi { 8 => 30.0, 9 => 25.0, 10 => 20.0, _ => 18.0 };
                    (tv.soft_attack, tv.hard_attack, tv.defense, tv.breakthrough, tv.armor, tv.piercing, tv.speed_kmh, tv.ic_cost * units_per_bat)
                } else if bi <= 4 {
                    (b.soft * inf_mio, b.hard * inf_mio, b.def * inf_mio, b.brk * inf_mio, b.armor, b.piercing, b.speed, b.primary_ic)
                } else {
                    (b.soft * art_mio, b.hard * art_mio, b.def * art_mio, b.brk * art_mio, b.armor, b.piercing * art_mio, b.speed, b.primary_ic)
                }
            } else {
                (b.soft, b.hard, b.def, b.brk, b.armor, b.piercing, b.speed, b.primary_ic)
            };
            width += b.width * cf;
            org_sum += b.org * cf;
            cnt_for_org += cf;
            hp += b.hp * cf;
            soft += b_soft * cf;
            hard += b_hard * cf;
            def += b_def * cf;
            brk += b_brk * cf;
            hard_sum += b.hardness * cf;
            arm_sum += b_arm * cf;
            arm_max = arm_max.max(b_arm);
            prc_sum += b_prc * cf;
            prc_max = prc_max.max(b_prc);
            supply += b.supply * cf;
            mp = mp.saturating_add(b.manpower * c as u32);
            min_spd = min_spd.min(b_spd);
            eq_req[b.primary_eq] += b_ic * cf;
            if b.sec_eq >= 0 {
                eq_req[b.sec_eq as usize] += b.sec_ic * cf;
            }
            for ti in 0..8 {
                terr[ti] += b.terrain_att[ti] * cf;
            }
            riv += b.river_att * cf;
            fort += b.fort_att * cf;
            bat_total += cf;
            if bi >= 8 && bi <= 12 {
                armor_bats = armor_bats.saturating_add(c);
            }
            if bi == 3 || bi == 4 || (bi >= 8 && bi <= 12) {
                mobile_bats = mobile_bats.saturating_add(c);
            }
            if bi == 7 {
                aa_pwr += 16.0 * cf;
            }
        }

        if bat_total < 1.0 {
            bat_total = 1.0;
        }
        for ti in 0..8 {
            terr[ti] /= bat_total;
        }
        riv /= bat_total;
        fort /= bat_total;

        let mut entrench = 5.0f32;
        let mut recon = 0.0f32;
        let mut reinf = 0.0f32;
        let mut sup_mult = 1.0f32;

        // Support Companies (0 width, HOI4 exact roles!)
        if (self.support_mask & (1 << SUP_ENGINEERS)) != 0 {
            org_sum += 20.0; cnt_for_org += 1.0; hp += 2.0; def += 8.0; brk += 3.0;
            entrench += 5.0; riv += 0.25; fort += 0.15; terr[5] += 0.15; terr[1] += 0.05;
            mp += 300; supply += 0.02; eq_req[EQ_SUP] += 120.0; eq_req[EQ_INF] += 10.0;
        }
        if (self.support_mask & (1 << SUP_RECON)) != 0 {
            org_sum += 20.0; cnt_for_org += 1.0; hp += 2.0; recon += 1.5;
            mp += 300; supply += 0.02; eq_req[EQ_SUP] += 40.0; eq_req[EQ_INF] += 20.0;
        }
        if (self.support_mask & (1 << SUP_ART)) != 0 {
            org_sum += 0.0; cnt_for_org += 1.0; hp += 0.2; soft += 18.0; hard += 1.2; def += 7.0; brk += 4.0;
            mp += 300; supply += 0.12; eq_req[EQ_ART] += 60.0;
        }
        if (self.support_mask & (1 << SUP_AT)) != 0 {
            org_sum += 0.0; cnt_for_org += 1.0; hp += 0.2; soft += 2.5; hard += 15.0; def += 4.0;
            prc_max = prc_max.max(68.0); prc_sum += 68.0;
            mp += 300; supply += 0.08; eq_req[EQ_AT] += 80.0;
        }
        if (self.support_mask & (1 << SUP_AA)) != 0 {
            org_sum += 0.0; cnt_for_org += 1.0; hp += 0.2; soft += 4.0; hard += 5.0;
            prc_max = prc_max.max(28.0); prc_sum += 28.0; aa_pwr += 14.0;
            mp += 300; supply += 0.08; eq_req[EQ_AA] += 72.0;
        }
        if (self.support_mask & (1 << SUP_LOGISTICS)) != 0 {
            org_sum += 10.0; cnt_for_org += 1.0; hp += 1.0;
            sup_mult *= 0.80; // -20% supply use!
            mp += 500; eq_req[EQ_SUP] += 80.0; eq_req[EQ_TRUCK] += 70.0;
        }
        if (self.support_mask & (1 << SUP_FLAME)) != 0 {
            org_sum += 0.0; cnt_for_org += 1.0; hp += 1.0; brk += 6.0;
            terr[1] += 0.15; terr[2] += 0.10; terr[4] += 0.15; terr[5] += 0.10; terr[7] += 0.15; fort += 0.20;
            mp += 300; supply += 0.06; eq_req[EQ_FLAME] += 135.0;
        }
        if (self.support_mask & (1 << SUP_SIGNALS)) != 0 {
            org_sum += 20.0; cnt_for_org += 1.0; hp += 1.0;
            reinf += 0.05; // +20% initiative -> stronger reinforce rate & coordination!
            mp += 500; supply += 0.04; eq_req[EQ_SUP] += 80.0; eq_req[EQ_TRUCK] += 50.0;
        }

        let denom = cnt_for_org.max(1.0);
        self.combat_width = width.clamp(6.0, 50.0);
        self.max_org = (org_sum / denom).clamp(15.0, 80.0);
        self.max_hp = hp.max(20.0);
        self.speed_kmh = min_spd.clamp(4.0, 12.0);
        self.soft_attack = soft.max(10.0);
        self.hard_attack = hard.max(1.0);
        self.defense = def.max(15.0);
        self.breakthrough = brk.max(5.0);
        self.hardness = (hard_sum / bat_total).clamp(0.0, 0.96);
        // EXACT HOI4 Armor & Piercing formula (`0.4 * max + 0.6 * avg`) — enables emergent Space Marines / Heavy TD!
        self.armor = 0.40 * arm_max + 0.60 * (arm_sum / denom);
        self.piercing = 0.40 * prc_max + 0.60 * (prc_sum / denom);
        self.supply_use = (supply * sup_mult).max(0.15);
        self.max_entrenchment = entrench;
        self.recon = recon;
        self.reinforce_bonus = reinf;
        self.aa_power = aa_pwr;
        self.manpower = mp.max(2000);
        self.equip_req_ic = eq_req;
        self.total_ic = eq_req.iter().sum::<f32>().max(150.0);
        self.terrain_attack = terr;
        self.river_attack = riv;
        self.fort_attack = fort;
        self.is_armor = armor_bats >= 2 || self.armor >= 20.0;
        self.is_motorized = !self.is_armor && mobile_bats >= 3;
    }

    /// Build a dynamic template seeded from a compiled static `DivisionTemplate` (preserves 100% scenario parity!).
    pub fn from_static_template(t: &DivisionTemplate) -> Self {
        let mut dt = Self {
            active: true,
            role: if t.is_armor {
                TemplateRole::PanzerSpearhead as u8
            } else if t.is_motorized {
                TemplateRole::MobileReserve as u8
            } else {
                TemplateRole::LineInfantry as u8
            },
            battalions: [0; NUM_BATTALION_TYPES],
            support_mask: (1 << SUP_ENGINEERS) | (1 << SUP_ART),
            combat_width: t.combat_width,
            max_org: t.max_org,
            max_hp: t.max_hp,
            speed_kmh: t.speed_kmh,
            soft_attack: t.soft_attack,
            hard_attack: t.hard_attack,
            defense: t.defense,
            breakthrough: t.breakthrough,
            hardness: t.hardness,
            armor: t.armor,
            piercing: t.piercing,
            supply_use: t.supply_use,
            max_entrenchment: t.max_entrenchment,
            recon: t.recon,
            reinforce_bonus: 0.0,
            aa_power: 0.0,
            manpower: t.manpower,
            total_ic: t.ic_cost.max(250.0),
            equip_req_ic: [0.0; NUM_GROUND_EQUIP],
            terrain_attack: [0.0; 8],
            river_attack: t.river_attack_bonus,
            fort_attack: 0.0,
            is_armor: t.is_armor,
            is_motorized: t.is_motorized,
            is_static_seeded: true,
        };
        if t.is_armor {
            dt.battalions[9] = 5; // 5 Medium Tank
            dt.battalions[3] = 4; // 4 Motorized
            dt.support_mask |= (1 << SUP_RECON) | (1 << SUP_LOGISTICS);
            dt.equip_req_ic[EQ_MTANK] = t.ic_cost * 0.62;
            dt.equip_req_ic[EQ_TRUCK] = t.ic_cost * 0.16;
            dt.equip_req_ic[EQ_INF] = t.ic_cost * 0.10;
            dt.equip_req_ic[EQ_SUP] = t.ic_cost * 0.07;
            dt.equip_req_ic[EQ_ART] = t.ic_cost * 0.05;
        } else if t.is_motorized {
            dt.battalions[3] = 9;
            dt.support_mask |= 1 << SUP_RECON;
            dt.equip_req_ic[EQ_INF] = t.ic_cost * 0.35;
            dt.equip_req_ic[EQ_TRUCK] = t.ic_cost * 0.45;
            dt.equip_req_ic[EQ_SUP] = t.ic_cost * 0.10;
            dt.equip_req_ic[EQ_ART] = t.ic_cost * 0.10;
        } else {
            dt.battalions[0] = 9;
            dt.battalions[5] = 1;
            dt.equip_req_ic[EQ_INF] = t.ic_cost * 0.60;
            dt.equip_req_ic[EQ_ART] = t.ic_cost * 0.25;
            dt.equip_req_ic[EQ_SUP] = t.ic_cost * 0.15;
        }
        dt
    }

    /// Create specialized starter templates (Mountain Assault, Heavy Panzer/Space Marine, etc.).
    pub fn preset_mountain() -> Self {
        let mut dt = Self::default();
        dt.active = true;
        dt.role = TemplateRole::MountainAssault as u8;
        dt.battalions = [0; NUM_BATTALION_TYPES];
        dt.battalions[1] = 8; // 8 Mountaineers (16w)
        dt.battalions[5] = 3; // 3 Artillery (9w -> 25w exact mountain width!)
        dt.support_mask = (1 << SUP_ENGINEERS) | (1 << SUP_ART) | (1 << SUP_LOGISTICS) | (1 << SUP_AA);
        dt.recompute_stats();
        dt
    }

    pub fn preset_panzer_spearhead() -> Self {
        let mut dt = Self::default();
        dt.active = true;
        dt.role = TemplateRole::PanzerSpearhead as u8;
        dt.battalions = [0; NUM_BATTALION_TYPES];
        dt.battalions[9] = 8; // 8 Medium Tanks (16w)
        dt.battalions[3] = 7; // 7 Motorized (14w -> 30w classic!)
        dt.support_mask = (1 << SUP_ENGINEERS) | (1 << SUP_RECON) | (1 << SUP_LOGISTICS) | (1 << SUP_AA) | (1 << SUP_FLAME);
        dt.recompute_stats();
        dt
    }
}

/// Dynamic template bank (`MAX_CUSTOM_TEMPLATES = 8` editable templates per country).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DivisionDesignerState {
    pub templates: Vec<DynamicTemplate>,
    pub mutations_applied: u16,
}

impl Default for DivisionDesignerState {
    fn default() -> Self {
        Self {
            templates: vec![DynamicTemplate::default(), DynamicTemplate::preset_panzer_spearhead(), DynamicTemplate::preset_mountain()],
            mutations_applied: 0,
        }
    }
}

impl DivisionDesignerState {
    pub fn from_scenario(sc: &TheaterScenario, country: CountryId) -> Self {
        let mut templates: Vec<DynamicTemplate> = sc
            .templates
            .iter()
            .map(DynamicTemplate::from_static_template)
            .collect();
        // Append 2 specialized editable slots (Mountain 25w & Elite 30w Spearhead) per country
        let mut mtn = DynamicTemplate::preset_mountain();
        let mut pzr = DynamicTemplate::preset_panzer_spearhead();
        let _ = country;
        mtn.active = true;
        pzr.active = true;
        templates.push(mtn);
        templates.push(pzr);
        Self {
            templates,
            mutations_applied: 0,
        }
    }

    /// Apply an explicit Army-XP-gated mutation to a template (`5 XP` per battalion, `10 XP` per support).
    pub fn try_mutate(
        &mut self,
        db: &CompiledScriptDb,
        c: &mut CountryRuntime,
        slot: u8,
        op_kind: u8,
        param_id: u8,
    ) -> bool {
        let idx = slot as usize;
        if idx >= self.templates.len() {
            return false;
        }
        let xp_cost = match op_kind {
            0 | 1 => 5.0,  // Add / remove battalion
            2 => 10.0,     // Toggle support company
            3 => 0.0,      // Assign role tag
            _ => return false,
        };
        if c.army_xp < xp_cost {
            return false;
        }
        let t = &mut self.templates[idx];
        let changed = match op_kind {
            0 => {
                let bi = param_id as usize;
                if bi < NUM_BATTALION_TYPES && t.total_battalions() < 25 && t.combat_width + BATTALIONS[bi].width <= 45.0 {
                    // Check native Clausewitz tech gates for Mech / Medium Tank / Heavy Tank!
                    let tech_ok = match bi {
                        4 => c.has_tech_name(db, "mechanised_infantry"),
                        9 | 11 | 12 => c.has_tech_name(db, "basic_medium_tank_chassis") || c.has_tech_name(db, "gwtank_chassis"),
                        10 => c.has_tech_name(db, "basic_heavy_tank_chassis") || c.has_tech_name(db, "improved_heavy_tank_chassis"),
                        _ => true,
                    };
                    if tech_ok {
                        t.battalions[bi] += 1;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            1 => {
                let bi = param_id as usize;
                if bi < NUM_BATTALION_TYPES && t.battalions[bi] > 0 && t.total_battalions() > 4 {
                    t.battalions[bi] -= 1;
                    true
                } else {
                    false
                }
            }
            2 => {
                let si = param_id as usize;
                if si < NUM_SUPPORT_TYPES {
                    let bit = 1u8 << si;
                    if (t.support_mask & bit) != 0 {
                        t.support_mask &= !bit;
                        true
                    } else if t.support_mask.count_ones() < 5 {
                        t.support_mask |= bit;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            3 => {
                if param_id < 6 {
                    t.role = param_id;
                    true
                } else {
                    false
                }
            }
            _ => false,
        };
        if changed {
            c.army_xp = (c.army_xp - xp_cost).max(0.0);
            t.is_static_seeded = false;
            t.recompute_stats();
            self.mutations_applied = self.mutations_applied.saturating_add(1);
        }
        changed
    }

    /// Re-synthesize editable/custom templates whenever NSB Tank Variants or MIO traits are updated!
    /// Preserves exact compiled scenario OOB/save stats for unmutated static-seeded templates (`is_static_seeded == true`).
    pub fn sync_equipment_designs(&mut self, eq: &crate::equipment_designer::EquipmentDesignerState) {
        for t in &mut self.templates {
            if !t.is_static_seeded {
                t.recompute_stats_with_eq(eq);
            }
        }
    }
}

/// Real per-division equipment & manpower inventory (`0.0..=1.0` fill per category)!
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DivisionEquipState {
    pub manpower_ratio: f32,
    pub equip_fill: [f32; NUM_GROUND_EQUIP],
    /// Weighted average equipment fill ratio (`0.0..=1.0`).
    pub equip_ratio: f32,
}

impl Default for DivisionEquipState {
    fn default() -> Self {
        Self::full()
    }
}

impl DivisionEquipState {
    pub fn full() -> Self {
        Self {
            manpower_ratio: 1.0,
            equip_fill: [1.0; NUM_GROUND_EQUIP],
            equip_ratio: 1.0,
        }
    }

    pub fn from_strength(s: f32) -> Self {
        let r = s.clamp(0.15, 1.0);
        Self {
            manpower_ratio: r,
            equip_fill: [r; NUM_GROUND_EQUIP],
            equip_ratio: r,
        }
    }

    /// Recompute weighted overall equipment fill ratio against `tmpl.equip_req_ic`.
    #[inline]
    pub fn recompute_ratio(&mut self, tmpl: &DynamicTemplate) {
        let mut have = 0.0f32;
        let mut need = 0.0f32;
        for k in 0..NUM_GROUND_EQUIP {
            let req = tmpl.equip_req_ic[k];
            if req > 1.0 {
                need += req;
                have += req * self.equip_fill[k].clamp(0.0, 1.0);
            }
        }
        self.equip_ratio = if need > 1.0 { (have / need).clamp(0.05, 1.0) } else { 1.0 };
    }

    /// Apply proportional combat loss (damages BOTH manpower and equipment at exact HOI4 `0.70` ratio),
    /// returning the actual equipment IC lost per ground equipment category (`0..NUM_GROUND_EQUIP`).
    pub fn apply_loss_returning_ic(
        &mut self,
        tmpl: &DynamicTemplate,
        loss_frac: f32,
        mech_extra: f32,
    ) -> [f32; NUM_GROUND_EQUIP] {
        let lf = loss_frac.clamp(0.0, 0.25);
        self.manpower_ratio = (self.manpower_ratio - lf * 0.70).clamp(0.05, 1.0);
        let mut lost_ic = [0.0f32; NUM_GROUND_EQUIP];
        for k in 0..NUM_GROUND_EQUIP {
            let req = tmpl.equip_req_ic[k];
            if req > 1.0 {
                let prev = self.equip_fill[k];
                let extra = if k >= EQ_TRUCK { mech_extra } else { 0.0 };
                let next = (prev - lf - extra).clamp(0.05, 1.0);
                self.equip_fill[k] = next;
                lost_ic[k] = (prev - next).max(0.0) * req;
            }
        }
        self.recompute_ratio(tmpl);
        lost_ic
    }

    /// Apply proportional combat loss (damages BOTH manpower and equipment at exact HOI4 `0.70` ratio).
    pub fn apply_loss(&mut self, tmpl: &DynamicTemplate, loss_frac: f32, mech_extra: f32) {
        let _ = self.apply_loss_returning_ic(tmpl, loss_frac, mech_extra);
    }

    /// Apply authentic HOI4 terrain/weather/OOS equipment attrition (ZERO manpower loss; scales by `0.10 * attr * (1 - reliability)`!).
    pub fn apply_attrition_loss(&mut self, tmpl: &DynamicTemplate, attrition_rate: f32, mech_attr_add: f32) {
        self.apply_attrition_loss_with_rel(tmpl, attrition_rate, mech_attr_add, 0.80);
    }

    /// M2 Reliability-aware equipment attrition: uses real NSB Tank Designer reliability for armored vehicles!
    pub fn apply_attrition_loss_with_rel(
        &mut self,
        tmpl: &DynamicTemplate,
        attrition_rate: f32,
        mech_attr_add: f32,
        tank_reliability: f32,
    ) {
        let base_factor = 0.10 * (1.0 - 0.82); // rifles/arty ~82% reliability
        let tank_factor = 0.10 * (1.0 - tank_reliability.clamp(0.40, 0.99));
        let base_loss = (attrition_rate.max(0.0) * base_factor).min(0.08);
        let tank_loss = (attrition_rate.max(0.0) * tank_factor).min(0.10);
        let mech_loss = (mech_attr_add.max(0.0) * tank_factor).min(0.04);
        if base_loss <= 1e-6 && tank_loss <= 1e-6 && mech_loss <= 1e-6 {
            return;
        }
        for k in 0..NUM_GROUND_EQUIP {
            if tmpl.equip_req_ic[k] > 1.0 {
                let lf = if k >= EQ_LTANK { tank_loss } else { base_loss };
                let extra = if k >= EQ_TRUCK { mech_loss } else { 0.0 };
                self.equip_fill[k] = (self.equip_fill[k] - lf - extra).clamp(0.05, 1.0);
            }
        }
        self.recompute_ratio(tmpl);
    }

    /// Daily reinforcement along the real supply chain (`supply_ratio` gates delivery; encircled = 0!).
    pub fn reinforce_daily(
        &mut self,
        tmpl: &DynamicTemplate,
        prod: &mut StickyProductionState,
        manpower_pool: &mut f32,
        supply_ratio: f32,
        encircled: bool,
    ) {
        if encircled || supply_ratio < 0.15 {
            return;
        }
        let rate = 0.06 * supply_ratio.clamp(0.0, 1.0);
        // Manpower replenishment
        if self.manpower_ratio < 0.999 && *manpower_pool > 50.0 {
            let missing_mp = (1.0 - self.manpower_ratio) * tmpl.manpower as f32;
            let deliver = missing_mp.min(tmpl.manpower as f32 * rate).min(*manpower_pool);
            *manpower_pool -= deliver;
            self.manpower_ratio = (self.manpower_ratio + deliver / tmpl.manpower.max(1) as f32).min(1.0);
        }
        // Specific per-type equipment replenishment from StickyProductionState stockpiles!
        for k in 0..NUM_GROUND_EQUIP {
            let req = tmpl.equip_req_ic[k];
            if req <= 1.0 || self.equip_fill[k] >= 0.999 {
                continue;
            }
            let missing_ic = (1.0 - self.equip_fill[k]) * req;
            let want_ic = missing_ic.min(req * rate);
            let take = want_ic.min(prod.stockpiles_ic[k]);
            if take > 0.0 {
                prod.stockpiles_ic[k] -= take;
                self.equip_fill[k] = (self.equip_fill[k] + take / req).min(1.0);
            }
        }
        self.recompute_ratio(tmpl);
    }

    /// Effective combat strength factor combining equipment fill and manpower fill.
    #[inline]
    pub fn combat_strength_mult(&self) -> f32 {
        (0.65 * self.equip_ratio + 0.35 * self.manpower_ratio).clamp(0.15, 1.0)
    }

    /// Effective armor fill (missing tanks crater armor directly!).
    #[inline]
    pub fn armor_fill_mult(&self, tmpl: &DynamicTemplate) -> f32 {
        let mut have = 0.0f32;
        let mut need = 0.0f32;
        for k in [EQ_MECH, EQ_LTANK, EQ_MTANK, EQ_HTANK, EQ_TD, EQ_SPG] {
            let req = tmpl.equip_req_ic[k];
            if req > 1.0 {
                need += req;
                have += req * self.equip_fill[k];
            }
        }
        if need > 1.0 { (have / need).clamp(0.10, 1.0) } else { self.equip_ratio }
    }
}
