//! Native High-Speed Naval Warfare across ALL Real `map/strategicregions/` Sea Zones (76 zones),
//! ALL 19 Real `*_1936_naval_mtg.txt` Fleets, MtG Ship Designer, 4:1 Screening Ratio,
//! Convoy Raiding/Escort Lifeline, and Real Amphibious Invasions (`2 plans / 10 divs / 7d per div`)!

use me_core::*;
use me_script::world::ScriptWorld;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const NUM_SHIP_HULLS: usize = 5; // 0=DD, 1=CL, 2=BB/CA, 3=CV, 4=SS
pub const NUM_DOCKYARD_SLOTS: usize = 6; // 0=Convoy, 1=DD, 2=CL, 3=BB, 4=CV, 5=SS

/// Magna Europa exact defines (`EDO_defines.lua`).
pub const ME_NAVAL_DOMINANCE_STRIKE_DECAY: f32 = 0.025;
pub const ME_NAVAL_INVASION_PLAN_CAP: usize = 2;
pub const ME_NAVAL_INVASION_DIV_CAP: u8 = 10;
pub const HOI4_SCREEN_RATIO_REQUIRED: f32 = 4.0;
pub const HOI4_INVASION_DOMINANCE_REQ: f32 = 0.50;

/// MtG Ship Variant design (`DD=0, CL=1, BB/CA=2, CV=3, SS=4`), grounded in `00_ship_modules.txt`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ShipVariant {
    pub hull_slot: u8,
    pub battery_id: u8,
    pub armor_id: u8,
    pub engine_tier: u8,
    pub special_id: u8,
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
                0 => (1100.0, 3.5, 18.0, 16.0, 5.0, 40.0, 0.0, 36.0, 10.0, 12.0),
                1 => (3800.0, 18.0, 14.0, 8.0, 14.0, 130.0, 8.0, 32.0, 15.0, 38.0),
                2 => (12500.0, 62.0, 2.0, 0.0, 18.0, 380.0, 32.0, 26.0, 28.0, 135.0),
                3 => (13200.0, 38.0, 18.0, 6.0, 28.0, 290.0, 10.0, 30.0, 30.0, 165.0),
                _ => (650.0, 1.0, 26.0, 0.0, 0.0, 18.0, 0.0, 18.0, 14.0, 6.0),
            };

        let ic_cost = base_ic * (1.0 + 0.14 * b + 0.12 * a + 0.10 * e + if s > 0 { 0.09 } else { 0.0 });
        let surface_atk = base_surf * (1.0 + 0.22 * b + if s == 3 { 0.15 } else { 0.0 });
        let torpedo_atk = base_torp * (1.0 + 0.18 * b + if hull_slot == 4 && s == 2 { 0.20 } else { 0.0 });
        let asw_atk = base_asw * (1.0 + 0.25 * b + if s == 1 { 0.35 } else { 0.0 });
        let aa_atk = base_aa * (1.0 + 0.20 * a + if s == 2 && hull_slot != 4 { 0.35 } else { 0.0 });
        let hp = base_hp * (1.0 + 0.12 * a + 0.08 * e);
        let armor = base_arm * (1.0 + 0.28 * a);
        let speed = (base_spd + 2.2 * e - 0.8 * a).clamp(12.0, 46.0);
        let visibility = (base_vis - if hull_slot == 4 && s == 2 { 5.0 } else { 0.0 } - 0.6 * e).max(3.5);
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
            Self::build(0, 0, 0, 0, 1),
            Self::build(1, 0, 1, 0, 0),
            Self::build(2, 1, 1, 0, 0),
            Self::build(3, 0, 0, 0, 3),
            Self::build(4, 1, 0, 0, 0),
        ]
    }
}

/// Active amphibious naval invasion plan (HOI4 + Magna Europa `2` plans / `10` divs cap).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AmphibiousPlan {
    pub active: bool,
    pub country: CountryId,
    pub target_sea_zone: u16,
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
    pub target_sea_zone: u16,
    pub target_port_prov: u16,
    pub num_divs: u8,
    pub shore_bombard_bonus: f32,
}

/// Compact per-naval-nation state allocated only for tags that have fleets/dockyards/naval orders (~25-35 tags).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NationNavalState {
    pub tag: TagId,
    /// `[DD, CL, BB/CA, CV, SS]`
    pub ships: [f32; NUM_SHIP_HULLS],
    pub convoys: f32,
    pub dockyards: f32,
    pub dockyard_focus: u8, // 0=Convoy, 1=DD, 2=CL, 3=BB, 4=CV, 5=SS
    pub ship_progress_ic: [f32; NUM_DOCKYARD_SLOTS],
    pub variants: [ShipVariant; NUM_SHIP_HULLS],
    pub zone_mission: Vec<u8>,
    pub zone_weight: Vec<f32>,
    pub dominance: Vec<f32>,
    pub screen_ratio: f32,
    pub convoy_efficiency: f32,
    pub convoys_sunk: f32,
    pub enemy_ships_sunk: f32,
    pub invasions_launched: u16,
    pub ship_designs_created: u16,
    pub invasions: [AmphibiousPlan; ME_NAVAL_INVASION_PLAN_CAP],
}

impl NationNavalState {
    pub fn new(tag: TagId, num_sea_zones: usize) -> Self {
        Self {
            tag,
            ships: [0.0; NUM_SHIP_HULLS],
            convoys: 50.0,
            dockyards: 0.0,
            dockyard_focus: 1,
            ship_progress_ic: [0.0; NUM_DOCKYARD_SLOTS],
            variants: ShipVariant::default_bank(),
            zone_mission: vec![1; num_sea_zones],
            zone_weight: vec![0.0; num_sea_zones],
            dominance: vec![0.0; num_sea_zones],
            screen_ratio: 1.0,
            convoy_efficiency: 1.0,
            convoys_sunk: 0.0,
            enemy_ships_sunk: 0.0,
            invasions_launched: 0,
            ship_designs_created: 0,
            invasions: [AmphibiousPlan::default(); ME_NAVAL_INVASION_PLAN_CAP],
        }
    }

    #[inline]
    pub fn total_ships(&self) -> f32 {
        self.ships.iter().sum()
    }
}

/// Complete Native Naval Engine across ALL real `map/strategicregions/` sea zones & per-tag fleets!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NavalState {
    pub enabled: bool,
    pub num_sea_zones: usize,
    pub tag_to_slot: Vec<u16>,
    pub nations: Vec<NationNavalState>,
    /// Flat per-`TagId` cached convoy efficiency (`0.15..=1.0`) for O(1) supply/economy lookup!
    pub tag_convoy_eff: Vec<f32>,
}

impl NavalState {
    pub fn from_scenario(sc: &TheaterScenario, script: &ScriptWorld) -> Self {
        let n_sz = sc.sea_zones.len().max(1);
        let nt = sc.tags.len().max(1);
        let mut st = Self {
            enabled: !sc.sea_zones.is_empty(),
            num_sea_zones: n_sz,
            tag_to_slot: vec![u16::MAX; nt],
            nations: Vec::with_capacity(48),
            tag_convoy_eff: vec![1.0; nt],
        };

        // 1. Seed ALL real 1936 ships from `scenario.initial_ships` (all 19 `*_1936_naval_mtg.txt` files!)
        // Map compiler hull_class: 0=DD, 1=CL, 2=CA/BC, 3=BB, 4=SS, 5=CV -> naval slot 0=DD, 1=CL, 2=BB/CA, 3=CV, 4=SS!
        for sp in &sc.initial_ships {
            let slot = st.ensure_slot(sp.country);
            let h = match sp.hull_class {
                0 => 0,
                1 => 1,
                2 | 3 => 2,
                5 => 3,
                4 => 4,
                _ => 0,
            };
            st.nations[slot].ships[h] += sp.count as f32;
            let sz = (sp.home_sea_zone as usize).min(n_sz - 1);
            st.nations[slot].zone_weight[sz] += sp.count as f32;
        }

        // 2. Seed initial convoys & dockyards from `ScriptWorld` for all active countries with ships or dockyards!
        for &tid in &script.active_tags {
            let idx = tid as usize;
            let dock = script.cached_tag_dock.get(idx).copied().unwrap_or(0) as f32
                + script.countries[idx].offsite_dock.max(0) as f32;
            let conv = script.countries[idx].convoys as f32;
            if dock > 0.0 || conv > 0.0 || st.tag_to_slot[idx] != u16::MAX {
                let slot = st.ensure_slot(tid);
                let n = &mut st.nations[slot];
                n.dockyards = dock;
                n.convoys = conv.max(20.0);
                // Set realistic starting dockyard focus & normalize zone weights
                let tag_name = sc.tag_name(tid);
                n.dockyard_focus = match tag_name {
                    "GER" | "SOV" => 5, // U-boats / Submarines
                    _ => 1,             // Destroyers / Escorts
                };
                let wsum: f32 = n.zone_weight.iter().sum();
                if wsum > 0.0 {
                    for z in 0..n_sz {
                        n.zone_weight[z] /= wsum;
                        if n.zone_weight[z] > 0.0 {
                            n.zone_mission[z] = if tag_name == "GER" && sc.sea_zones[z].is_atlantic {
                                3 // Convoy Raiding
                            } else if matches!(tag_name, "ENG" | "USA") && sc.sea_zones[z].is_atlantic {
                                2 // Convoy Escort
                            } else {
                                1 // Strike Force
                            };
                        }
                    }
                } else {
                    // Fallback: assign home coastal sea zone if any
                    if let Some(p) = sc.provinces.iter().find(|p| p.initial_owner == tid && p.adjacent_sea_zone != u16::MAX) {
                        let z = (p.adjacent_sea_zone as usize).min(n_sz - 1);
                        n.zone_weight[z] = 1.0;
                        n.zone_mission[z] = 1;
                    }
                }
            }
        }

        st.recompute_screen_ratios();
        st
    }

    pub fn ensure_slot(&mut self, tag: TagId) -> usize {
        let idx = tag as usize;
        if idx >= self.tag_to_slot.len() {
            self.tag_to_slot.resize(idx + 1, u16::MAX);
            self.tag_convoy_eff.resize(idx + 1, 1.0);
        }
        let cur = self.tag_to_slot[idx];
        if cur != u16::MAX {
            return cur as usize;
        }
        let slot = self.nations.len();
        self.tag_to_slot[idx] = slot as u16;
        self.nations.push(NationNavalState::new(tag, self.num_sea_zones));
        slot
    }

    #[inline]
    pub fn slot_of(&self, tag: TagId) -> Option<usize> {
        let s = self.tag_to_slot.get(tag as usize).copied().unwrap_or(u16::MAX);
        if s == u16::MAX { None } else { Some(s as usize) }
    }

    #[inline]
    pub fn convoy_eff_of(&self, tag: TagId) -> f32 {
        self.tag_convoy_eff.get(tag as usize).copied().unwrap_or(1.0)
    }

    /// Exact HOI4 4:1 Screening Ratio (`screens / (4 * capitals)`).
    #[inline]
    pub fn compute_screen_ratio(dd: f32, cl: f32, bb: f32, cv: f32) -> f32 {
        let caps = bb + cv;
        if caps <= 0.05 {
            return 1.0;
        }
        ((dd + cl) / (HOI4_SCREEN_RATIO_REQUIRED * caps)).clamp(0.0, 1.0)
    }

    /// Exact Magna Europa `NAVAL_DOMINANCE_STRIKE_FORCE_MULTIREGION_DECAY = 0.025` per extra assigned zone.
    #[inline]
    pub fn strike_force_multiregion_mult(active_zones: usize) -> f32 {
        let extra = active_zones.saturating_sub(1) as f32;
        (1.0 - ME_NAVAL_DOMINANCE_STRIKE_DECAY * extra).clamp(0.40, 1.0)
    }

    pub fn recompute_screen_ratios(&mut self) {
        for n in &mut self.nations {
            n.screen_ratio = Self::compute_screen_ratio(n.ships[0], n.ships[1], n.ships[2], n.ships[3]);
        }
    }

    pub fn set_dockyard_focus(&mut self, country: TagId, slot: u8) {
        let s = self.ensure_slot(country);
        self.nations[s].dockyard_focus = slot.min((NUM_DOCKYARD_SLOTS - 1) as u8);
    }

    pub fn set_mission(&mut self, country: TagId, sea_zone: u16, mission: u8, weight: f32) {
        if (sea_zone as usize) >= self.num_sea_zones {
            return;
        }
        let s = self.ensure_slot(country);
        let n = &mut self.nations[s];
        n.zone_mission[sea_zone as usize] = mission.min(4);
        n.zone_weight[sea_zone as usize] = weight.clamp(0.0, 1.0);
        let sum: f32 = n.zone_weight.iter().sum();
        if sum > 1e-4 {
            for w in &mut n.zone_weight {
                *w /= sum;
            }
        }
    }

    /// MtG Ship Designer mutation (`15 Naval XP`, read/deducted directly from `ScriptWorld`!).
    pub fn design_ship_variant(
        &mut self,
        country: TagId,
        navy_xp: &mut f32,
        hull_slot: u8,
        battery_id: u8,
        armor_id: u8,
        engine_tier: u8,
        special_id: u8,
    ) -> bool {
        let h = hull_slot as usize;
        if h >= NUM_SHIP_HULLS || *navy_xp < 15.0 {
            return false;
        }
        let s = self.ensure_slot(country);
        *navy_xp -= 15.0;
        let n = &mut self.nations[s];
        n.variants[h] = ShipVariant::build(hull_slot, battery_id, armor_id, engine_tier, special_id);
        n.ship_designs_created = n.ship_designs_created.saturating_add(1);
        true
    }

    /// Queue a real Amphibious Naval Invasion (strictly enforces Magna Europa `2 plans` & `10 divs` cap + `7 days/div` prep!).
    pub fn queue_amphibious_invasion(
        &mut self,
        country: TagId,
        target_sea_zone: u16,
        target_port_prov: u16,
        num_divs: u8,
    ) -> bool {
        if (target_sea_zone as usize) >= self.num_sea_zones {
            return false;
        }
        let s = self.ensure_slot(country);
        let n = &mut self.nations[s];
        for slot in &mut n.invasions {
            if !slot.active {
                let d = num_divs.clamp(1, ME_NAVAL_INVASION_DIV_CAP);
                *slot = AmphibiousPlan {
                    active: true,
                    country,
                    target_sea_zone,
                    target_port_prov,
                    num_divs: d,
                    prep_days: 0.0,
                    req_days: d as f32 * 7.0, // Exact HOI4 70 days for 10 divisions!
                    launched: false,
                };
                return true;
            }
        }
        false
    }

    #[inline]
    pub fn active_invasion_count(&self, country: TagId) -> u8 {
        self.slot_of(country)
            .map_or(0, |s| self.nations[s].invasions.iter().filter(|p| p.active).count() as u8)
    }

    #[inline]
    pub fn total_ships(&self, country: TagId) -> f32 {
        self.slot_of(country).map_or(0.0, |s| self.nations[s].total_ships())
    }

    /// Daily naval tick: dockyard ship construction, pooled coalition dominance across all 76 sea zones,
    /// surface/sub clashes between warring tags, convoy raiding/escort, and amphibious landings!
    #[allow(clippy::too_many_arguments)]
    pub fn tick_daily(
        &mut self,
        db: &me_script::CompiledScriptDb,
        script: &mut ScriptWorld,
        tag_coalition: &[u16],
        country_slot: &[u16],
        economy: &[crate::economy::EconomyState],
    ) -> Vec<ExecutedLanding> {
        let mut landings = Vec::new();
        if !self.enabled {
            return landings;
        }

        let n_sz = self.num_sea_zones;
        let nn = self.nations.len();

        // 1. Sync live dockyards from `ScriptWorld` + produce convoys & ships via sticky dockyard queues
        for i in 0..nn {
            let tid = self.nations[i].tag;
            let ti = tid as usize;
            if ti >= script.countries.len() || !script.countries[ti].exists || script.countries[ti].capitulated {
                continue;
            }
            let live_dock = script.cached_tag_dock.get(ti).copied().unwrap_or(0) as f32
                + script.countries[ti].offsite_dock.max(0) as f32;
            self.nations[i].dockyards = live_dock;
            if live_dock <= 0.1 {
                continue;
            }
            let c_mods = &script.countries[ti].modifiers;
            let dock_out = (1.0 + c_mods.industrial_capacity_dockyard - c_mods.eq_ic_mult[5].clamp(-0.25, 0.25))
                .clamp(0.4, 2.5);
            let daily_ic = live_dock * 2.5 * dock_out;
            // Split 20% to convoys if below 200 convoys, remainder to active `dockyard_focus`
            let conv_share = if self.nations[i].convoys < 200.0 || self.nations[i].dockyard_focus == 0 {
                0.35
            } else {
                0.10
            };
            self.nations[i].ship_progress_ic[0] += daily_ic * conv_share;
            while self.nations[i].ship_progress_ic[0] >= 70.0 {
                self.nations[i].ship_progress_ic[0] -= 70.0;
                self.nations[i].convoys += 1.0;
            }
            let foc = (self.nations[i].dockyard_focus as usize).min(NUM_DOCKYARD_SLOTS - 1);
            if foc >= 1 {
                let h = foc - 1;
                let cost = self.nations[i].variants[h].ic_cost.max(400.0);
                self.nations[i].ship_progress_ic[foc] += daily_ic * (1.0 - conv_share);
                while self.nations[i].ship_progress_ic[foc] >= cost {
                    self.nations[i].ship_progress_ic[foc] -= cost;
                    self.nations[i].ships[h] += 1.0;
                }
            }
            script.countries[ti].convoys = self.nations[i].convoys.round().max(0.0) as u32;
        }

        self.recompute_screen_ratios();

        // 2. Compute coalition-pooled dominance per sea zone (only across active zones!)
        let mut zone_coal_power: Vec<BTreeMap<u16, f32>> = vec![BTreeMap::new(); n_sz];
        let mut nation_zone_surf = vec![vec![0.0f32; n_sz]; nn];
        let mut nation_zone_sub = vec![vec![0.0f32; n_sz]; nn];

        for i in 0..nn {
            let n = &self.nations[i];
            let tid = n.tag;
            let ti = tid as usize;
            if ti >= script.countries.len() || !script.countries[ti].exists || script.countries[ti].capitulated {
                continue;
            }
            let cid = tag_coalition.get(ti).copied().unwrap_or(u16::MAX);
            if cid == u16::MAX {
                continue;
            }
            let cslot = country_slot.get(ti).copied().unwrap_or(u16::MAX);
            let fuel_m = if cslot != u16::MAX && (cslot as usize) < economy.len() {
                0.25 + 0.75 * economy[cslot as usize].fuel_ratio
            } else {
                1.0
            };
            let sub_m = script.countries[ti].sp_bonus_mults(db).3;
            let nm = &script.countries[ti].modifiers;
            let surf_mod = (1.0
                + nm.naval_damage_factor
                + nm.naval_hit_chance * 0.5
                + nm.naval_coordination * 0.35
                + nm.positioning * 0.35
                + nm.screening_efficiency * 0.25
                + nm.navy_capital_attack_factor * 0.35
                + nm.navy_screen_attack_factor * 0.35
                + nm.eq_naval_attack.clamp(-0.20, 0.30))
            .clamp(0.55, 2.20);
            let sub_mod = (1.0
                + nm.navy_sub_attack_factor
                + nm.convoy_raiding_eff * 0.40
                - nm.eq_sub_visibility.clamp(-0.30, 0.30) * 0.5)
            .clamp(0.55, 2.20);

            let active_z = n.zone_weight.iter().filter(|&&w| w > 0.01).count().max(1);
            let decay_m = Self::strike_force_multiregion_mult(active_z);
            let mut surf_pow = 0.0f32;
            for h in 0..4 {
                surf_pow += n.ships[h] * n.variants[h].dominance_power;
            }
            surf_pow *= fuel_m * decay_m * surf_mod;
            let sub_pow = n.ships[4] * n.variants[4].dominance_power * fuel_m * sub_m * sub_mod;

            for z in 0..n_sz {
                let w = n.zone_weight[z];
                if w <= 1e-4 {
                    continue;
                }
                let sp = surf_pow * w;
                let sbp = sub_pow * w;
                nation_zone_surf[i][z] = sp;
                nation_zone_sub[i][z] = sbp;
                *zone_coal_power[z].entry(cid).or_insert(0.0) += sp + sbp * 0.45;
            }
        }

        // Write normalized dominance for every naval nation
        for i in 0..nn {
            let ti = self.nations[i].tag as usize;
            let cid = tag_coalition.get(ti).copied().unwrap_or(u16::MAX);
            for z in 0..n_sz {
                let my_p = zone_coal_power[z].get(&cid).copied().unwrap_or(0.0);
                let tot_p: f32 = zone_coal_power[z].values().sum();
                self.nations[i].dominance[z] = if tot_p > 1e-3 {
                    (my_p / tot_p).clamp(0.0, 1.0)
                } else {
                    0.5
                };
            }
        }

        // 3. Resolve Naval Surface & Submarine Clashes ONLY between genuinely warring nations!
        let mut raid_pressure = vec![0.0f32; nn];
        let mut escort_power = vec![0.0f32; nn];
        for i in 0..nn {
            let n = &self.nations[i];
            let ti = n.tag as usize;
            if ti >= script.countries.len() || !script.countries[ti].exists || script.countries[ti].capitulated {
                continue;
            }
            let c_mods = &script.countries[ti].modifiers;
            let esc_m = (1.0 + c_mods.convoy_escort_eff).clamp(0.4, 2.5);
            for z in 0..n_sz {
                if n.zone_mission[z] == 2 {
                    escort_power[i] += nation_zone_surf[i][z] * esc_m;
                }
            }
        }

        for a in 0..nn {
            let ta = self.nations[a].tag;
            let tai = ta as usize;
            if tai >= script.countries.len() || !script.countries[tai].exists || script.countries[tai].capitulated {
                continue;
            }
            let raid_m_a = (1.0 + script.countries[tai].modifiers.convoy_raiding_eff).clamp(0.4, 2.5);
            for b in (a + 1)..nn {
                let tb = self.nations[b].tag;
                let tbi = tb as usize;
                if tbi >= script.countries.len() || !script.countries[tbi].exists || script.countries[tbi].capitulated {
                    continue;
                }
                if !script.are_at_war(ta, tb) {
                    continue;
                }
                let raid_m_b = (1.0 + script.countries[tbi].modifiers.convoy_raiding_eff).clamp(0.4, 2.5);
                let mut dmg_to_b = 0.0f32;
                let mut dmg_to_a = 0.0f32;
                for z in 0..n_sz {
                    let pa = nation_zone_surf[a][z] + nation_zone_sub[a][z];
                    let pb = nation_zone_surf[b][z] + nation_zone_sub[b][z];
                    if pa > 5.0 && pb > 5.0 {
                        // Daily probabilistic skirmish proportional to contact density
                        dmg_to_b += (pa / (pb + 120.0)).min(2.5) * 0.035;
                        dmg_to_a += (pb / (pa + 120.0)).min(2.5) * 0.035;
                    }
                    if self.nations[a].zone_mission[z] == 3 && nation_zone_sub[a][z] > 1.0 {
                        raid_pressure[b] += nation_zone_sub[a][z] * 0.008 * raid_m_a;
                    }
                    if self.nations[b].zone_mission[z] == 3 && nation_zone_sub[b][z] > 1.0 {
                        raid_pressure[a] += nation_zone_sub[b][z] * 0.008 * raid_m_b;
                    }
                }
                if dmg_to_b > 0.001 {
                    let torp_crit_b = 1.0 + (1.0 - self.nations[b].screen_ratio) * 2.0;
                    let sunk = self.apply_fleet_attrition(b, dmg_to_b, torp_crit_b);
                    self.nations[a].enemy_ships_sunk += sunk;
                    script.countries[tai].navy_xp = (script.countries[tai].navy_xp + sunk * 0.8).min(500.0);
                }
                if dmg_to_a > 0.001 {
                    let torp_crit_a = 1.0 + (1.0 - self.nations[a].screen_ratio) * 2.0;
                    let sunk = self.apply_fleet_attrition(a, dmg_to_a, torp_crit_a);
                    self.nations[b].enemy_ships_sunk += sunk;
                    script.countries[tbi].navy_xp = (script.countries[tbi].navy_xp + sunk * 0.8).min(500.0);
                }
            }
        }

        // 4. Update Live Convoy Efficiency & Sunk Convoys
        for i in 0..nn {
            let tid = self.nations[i].tag;
            let ti = tid as usize;
            let rp = raid_pressure[i];
            let ce = if rp > 0.02 {
                let esc = (escort_power[i] * 0.015).max(0.10);
                let net_raid = (rp / (rp + esc)).clamp(0.0, 0.90);
                let lost = (net_raid * 2.2 * (self.nations[i].convoys / 350.0).clamp(0.25, 2.0))
                    .min(self.nations[i].convoys);
                self.nations[i].convoys = (self.nations[i].convoys - lost).max(0.0);
                let stock_m = (self.nations[i].convoys / 200.0).clamp(0.20, 1.0);
                ((1.0 - net_raid * 0.65) * stock_m).clamp(0.15, 1.0)
            } else {
                let target = (self.nations[i].convoys / 150.0).clamp(0.30, 1.0);
                (self.nations[i].convoy_efficiency * 0.92 + target * 0.08).clamp(0.15, 1.0)
            };
            self.nations[i].convoy_efficiency = ce;
            if ti < self.tag_convoy_eff.len() {
                self.tag_convoy_eff[ti] = ce;
            }
        }

        // 5. Advance & Execute Amphibious Invasions (`>= 50%` Dominance + Shore Bombardment!)
        for i in 0..nn {
            let tid = self.nations[i].tag;
            let ti = tid as usize;
            if ti >= script.countries.len() || !script.countries[ti].exists || script.countries[ti].capitulated {
                continue;
            }
            if !script.is_at_war(tid) {
                continue;
            }
            let shore_bombard = ((self.nations[i].ships[2] * 0.012) + (self.nations[i].ships[1] * 0.003)).clamp(0.0, 0.25);
            let n_inv = self.nations[i].invasions.len();
            for s_idx in 0..n_inv {
                if !self.nations[i].invasions[s_idx].active {
                    continue;
                }
                let z = (self.nations[i].invasions[s_idx].target_sea_zone as usize).min(n_sz - 1);
                self.nations[i].invasions[s_idx].prep_days += 1.0;
                let prep_days = self.nations[i].invasions[s_idx].prep_days;
                let req_days = self.nations[i].invasions[s_idx].req_days;
                let num_divs = self.nations[i].invasions[s_idx].num_divs;
                if prep_days >= req_days
                    && self.nations[i].dominance[z] >= HOI4_INVASION_DOMINANCE_REQ
                    && self.nations[i].convoys >= num_divs as f32 * 6.0
                {
                    let target_sea_zone = self.nations[i].invasions[s_idx].target_sea_zone;
                    let target_port_prov = self.nations[i].invasions[s_idx].target_port_prov;
                    self.nations[i].convoys = (self.nations[i].convoys - num_divs as f32 * 1.5).max(0.0);
                    self.nations[i].invasions_launched = self.nations[i].invasions_launched.saturating_add(1);
                    landings.push(ExecutedLanding {
                        country: tid,
                        target_sea_zone,
                        target_port_prov,
                        num_divs,
                        shore_bombard_bonus: shore_bombard,
                    });
                    self.nations[i].invasions[s_idx].active = false;
                    self.nations[i].invasions[s_idx].launched = true;
                } else if prep_days > req_days + 180.0 {
                    self.nations[i].invasions[s_idx].active = false;
                }
            }
        }

        self.recompute_screen_ratios();
        landings
    }

    fn apply_fleet_attrition(&mut self, i: usize, dmg: f32, torp_crit: f32) -> f32 {
        let mut total_sunk = 0.0f32;
        let weights = [
            0.48,
            0.22,
            0.12 * torp_crit.min(2.5),
            0.05 * torp_crit.min(2.5),
            0.13,
        ];
        for h in 0..NUM_SHIP_HULLS {
            let loss = (dmg * weights[h]).min(self.nations[i].ships[h]);
            self.nations[i].ships[h] = (self.nations[i].ships[h] - loss).max(0.0);
            total_sunk += loss;
        }
        total_sunk
    }

    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        for n in &self.nations {
            h ^= (n.tag as u64) | ((n.dockyard_focus as u64) << 16) | ((n.invasions_launched as u64) << 32);
            h = h.wrapping_mul(PRIME);
            for s in &n.ships {
                h ^= (*s * 100.0) as u64;
                h = h.wrapping_mul(PRIME);
            }
            h ^= ((n.convoys * 10.0) as u64) | (((n.convoy_efficiency * 1000.0) as u64) << 24);
            h = h.wrapping_mul(PRIME);
        }
        h
    }
}
