use me_core::*;
use rand::rngs::SmallRng;
use rand::Rng;

/// HOI4 v1.20.1 (`NIntel`) compliant 4-Channel Intelligence Ledger (`Civilian / Army / Air / Navy`),
/// Spy Agency Network & Cipher Decryption, Dynamic Radar Coverage (ME `100..1000 px`),
/// and zero-leak Fog of War spatial belief memory.
/// Optimized for zero hourly allocations and O(1) radar updates even on 21,000-province Full Europe!
#[derive(Debug, Clone)]
pub struct FogTracker {
    pub country: CountryId,
    /// Dynamic 4-channel HOI4 `NIntel` ledger over the opponent (`0.05..=1.0`).
    pub civilian_intel: f32,
    pub army_intel: f32,
    pub air_intel: f32,
    pub navy_intel: f32,
    /// M2 Spy Agency & Cryptology state (`0.0..=1.0`).
    pub spy_network: f32,
    pub cipher_progress: f32,
    pub decrypt_days_left: u16,
    /// Active infiltration bitmask (`bit0=Army, bit1=Air, bit2=Civ`) + counter-intel cooldown.
    pub infil_mask: u8,
    pub counter_intel_days: u16,
    pub intel_ops_launched: u16,
    /// 1 if province is currently visible (own territory, adjacent to friendly div, radar, or active combat).
    pub visible: Vec<u8>,
    /// Decayed/intel-graded estimate of enemy combat power in province.
    pub belief_enemy_strength: Vec<f32>,
    /// Decayed estimate of enemy armor presence (0..N, fuzzy at low intel).
    pub belief_enemy_armor: Vec<f32>,
    /// Hours since this province was last observed (capped at 720).
    pub hours_since_seen: Vec<u16>,
    /// Last confirmed controller known to this country (border map color visible in HOI4).
    pub known_controller: Vec<CountryId>,
    /// Precomputed radar footprints: `(state_local_id, state_rep_prov, radar_lvl, covered_provs)` for zero-scan O(covered) hourly updates.
    radar_footprints: Vec<(u16, u16, u8, Vec<u16>)>,
    /// Reusable scratch bitmask for active combat tiles (zero hourly Vec allocation).
    is_combat_tile: Vec<u8>,
}

impl FogTracker {
    pub fn new(scenario: &TheaterScenario, country: CountryId) -> Self {
        let n = scenario.provinces.len();
        let known_controller = scenario.provinces.iter().map(|p| p.initial_owner).collect();

        // Precompute radar pixel circles once at scenario init (100x faster on Full Europe!)
        let def = &scenario.defines;
        let mut state_rep: Vec<Option<u16>> = vec![None; scenario.states.len()];
        for p in &scenario.provinces {
            let si = p.state_local_id as usize;
            if si < state_rep.len() && state_rep[si].is_none() {
                state_rep[si] = Some(p.local_id);
            }
        }
        let mut radar_footprints = Vec::new();
        for (si, st) in scenario.states.iter().enumerate() {
            if st.radar_level == 0 {
                continue;
            }
            let Some(rep_p) = state_rep[si] else {
                continue;
            };
            let frac = (st.radar_level.saturating_sub(1) as f32 / 5.0).clamp(0.0, 1.0);
            let radius_px = def.radar_range_base
                + def.radar_range_min
                + frac * (def.radar_range_max - def.radar_range_min);
            let r2 = radius_px * radius_px;
            let mut covered = Vec::new();
            for p in &scenario.provinces {
                let dx = p.centroid_x - st.centroid_x;
                let dy = p.centroid_y - st.centroid_y;
                if dx * dx + dy * dy <= r2 {
                    covered.push(p.local_id);
                }
            }
            if !covered.is_empty() {
                radar_footprints.push((si as u16, rep_p, st.radar_level, covered));
            }
        }

        Self {
            country,
            civilian_intel: 0.25,
            army_intel: 0.30,
            air_intel: 0.25,
            navy_intel: 0.20,
            spy_network: 0.0,
            cipher_progress: 0.0,
            decrypt_days_left: 0,
            infil_mask: 0,
            counter_intel_days: 0,
            intel_ops_launched: 0,
            visible: vec![0; n],
            belief_enemy_strength: vec![0.0; n],
            belief_enemy_armor: vec![0.0; n],
            hours_since_seen: vec![720; n],
            known_controller,
            radar_footprints,
            is_combat_tile: vec![0; n],
        }
    }

    pub fn reset(&mut self, scenario: &TheaterScenario, initial_army_intel: f32) {
        let base = initial_army_intel.clamp(0.05, 0.95);
        self.civilian_intel = (base * 0.85).clamp(0.05, 0.95);
        self.army_intel = base;
        self.air_intel = (base * 0.85).clamp(0.05, 0.95);
        self.navy_intel = (base * 0.70).clamp(0.05, 0.95);
        self.spy_network = 0.0;
        self.cipher_progress = 0.0;
        self.decrypt_days_left = 0;
        self.infil_mask = 0;
        self.counter_intel_days = 0;
        self.intel_ops_launched = 0;
        self.visible.fill(0);
        self.belief_enemy_strength.fill(0.0);
        self.belief_enemy_armor.fill(0.0);
        self.hours_since_seen.fill(720);
        for (i, p) in scenario.provinces.iter().enumerate() {
            self.known_controller[i] = p.initial_owner;
        }
    }

    /// M2 Dynamic Radar sync: adds/expands ME `100..1000 px` radar footprint whenever a state builds/upgrades Radar!
    pub fn sync_live_radar(
        &mut self,
        scenario: &TheaterScenario,
        buildings: &crate::buildings::MapBuildingsState,
        state_rep_prov: &[u16],
    ) {
        let def = &scenario.defines;
        for (si, sb) in buildings.states.iter().enumerate() {
            if sb.radar == 0 {
                continue;
            }
            if let Some(pos) = self.radar_footprints.iter().position(|x| x.0 == si as u16) {
                if self.radar_footprints[pos].2 >= sb.radar {
                    continue;
                }
                self.radar_footprints.remove(pos);
            }
            let st = &scenario.states[si];
            let rep_p = state_rep_prov[si];
            let frac = (sb.radar.saturating_sub(1) as f32 / 5.0).clamp(0.0, 1.0);
            let radius_px = def.radar_range_base
                + def.radar_range_min
                + frac * (def.radar_range_max - def.radar_range_min);
            let r2 = radius_px * radius_px;
            let mut covered = Vec::new();
            for p in &scenario.provinces {
                let dx = p.centroid_x - st.centroid_x;
                let dy = p.centroid_y - st.centroid_y;
                if dx * dx + dy * dy <= r2 {
                    covered.push(p.local_id);
                }
            }
            if !covered.is_empty() {
                self.radar_footprints.push((si as u16, rep_p, sb.radar, covered));
            }
        }
    }

    /// Daily HOI4 `NIntel` 4-channel evolution + Spy Network + Cryptology Decryption!
    pub fn decay_daily(&mut self) {
        self.tick_daily_intel(0, 0, 0.0, 0.0, false);
    }

    /// Full M2 daily 4-channel `NIntel` & Spy Agency tick (`agency_level 0..3`, `radar_count`, opponent counter-spy!).
    pub fn tick_daily_intel(
        &mut self,
        agency_level: u8,
        own_radars: u32,
        opp_counter_spy: f32,
        opp_decrypt_tech: f32,
        war_active: bool,
    ) {
        let dec_surge = if self.decrypt_days_left > 0 {
            self.decrypt_days_left -= 1;
            0.30
        } else {
            0.0
        };
        if self.counter_intel_days > 0 {
            self.counter_intel_days -= 1;
        }
        // Passive spy network growth when agency exists (countered by opponent counter-intel & Secret Police)
        if agency_level > 0 {
            let net_gain = (0.004 * agency_level as f32) * (1.0 - opp_counter_spy.clamp(0.0, 0.65));
            self.spy_network = (self.spy_network + net_gain).clamp(0.0, 1.0);
            // Cipher decryption progress builds daily (`~0.35%/day * agency_level`)
            let c_gain = (0.0028 * agency_level as f32 + 0.002 * self.spy_network) * (1.0 - opp_decrypt_tech * 0.20).max(0.4);
            self.cipher_progress = (self.cipher_progress + c_gain).clamp(0.0, 1.0);
            // Auto-pop completed cipher decryption during active war if ready
            if war_active && self.cipher_progress >= 0.999 && self.decrypt_days_left == 0 {
                self.cipher_progress = 0.0;
                self.decrypt_days_left = 30;
            }
        } else {
            self.spy_network = (self.spy_network - 0.005).max(0.0);
        }

        let radar_f = (own_radars as f32 * 0.015).min(0.22);
        let net_f = self.spy_network * 0.35;

        let civ_floor = (0.14 + net_f * 0.90 + if (self.infil_mask & 4) != 0 { 0.18 } else { 0.0 } + dec_surge).clamp(0.08, 0.96);
        let arm_floor = (0.15 + net_f * 0.75 + radar_f * 0.7 + if (self.infil_mask & 1) != 0 { 0.20 } else { 0.0 } + dec_surge).clamp(0.08, 0.96);
        let air_floor = (0.14 + net_f * 0.65 + radar_f * 1.1 + if (self.infil_mask & 2) != 0 { 0.22 } else { 0.0 } + dec_surge).clamp(0.08, 0.96);
        let nav_floor = (0.12 + net_f * 0.55 + radar_f * 0.6 + dec_surge * 0.8).clamp(0.05, 0.95);

        self.civilian_intel = (civ_floor + (self.civilian_intel - civ_floor).max(0.0) * 0.985).clamp(0.05, 1.0);
        self.army_intel = (arm_floor + (self.army_intel - arm_floor).max(0.0) * 0.985).clamp(0.05, 1.0);
        self.air_intel = (air_floor + (self.air_intel - air_floor).max(0.0) * 0.985).clamp(0.05, 1.0);
        self.navy_intel = (nav_floor + (self.navy_intel - nav_floor).max(0.0) * 0.985).clamp(0.05, 1.0);
    }

    /// Execute an explicit Spy Agency / Cryptology op (`op_id 1..=6`, spends PP!).
    pub fn launch_intel_op(&mut self, op_id: u8, agency_level: u8, pp: &mut f32) -> bool {
        if op_id == 0 || op_id > 6 {
            return false;
        }
        if agency_level == 0 && op_id != 1 {
            return false;
        }
        match op_id {
            // 1: Build / Expand Spy Network (+20% network, 20 PP)
            1 if *pp >= 20.0 && self.spy_network < 0.95 => {
                *pp -= 20.0;
                self.spy_network = (self.spy_network + 0.22).min(1.0);
                self.intel_ops_launched = self.intel_ops_launched.saturating_add(1);
                true
            }
            // 2: Activate Cipher Decryption Surge (requires >= 60% cipher progress -> +15% combat +30% 4ch intel for 30d!)
            2 if self.cipher_progress >= 0.60 && self.decrypt_days_left == 0 => {
                self.cipher_progress = 0.0;
                self.decrypt_days_left = 30;
                self.civilian_intel = (self.civilian_intel + 0.25).min(0.98);
                self.army_intel = (self.army_intel + 0.25).min(0.98);
                self.air_intel = (self.air_intel + 0.25).min(0.98);
                self.navy_intel = (self.navy_intel + 0.25).min(0.98);
                self.intel_ops_launched = self.intel_ops_launched.saturating_add(1);
                true
            }
            // 3: Infiltrate Enemy Army (requires 30% spy_network + 30 PP)
            3 if *pp >= 30.0 && self.spy_network >= 0.30 && (self.infil_mask & 1) == 0 => {
                *pp -= 30.0;
                self.infil_mask |= 1;
                self.army_intel = (self.army_intel + 0.20).min(0.98);
                self.intel_ops_launched = self.intel_ops_launched.saturating_add(1);
                true
            }
            // 4: Infiltrate Enemy Air Force
            4 if *pp >= 30.0 && self.spy_network >= 0.30 && (self.infil_mask & 2) == 0 => {
                *pp -= 30.0;
                self.infil_mask |= 2;
                self.air_intel = (self.air_intel + 0.22).min(0.98);
                self.intel_ops_launched = self.intel_ops_launched.saturating_add(1);
                true
            }
            // 5: Infiltrate Civilian Administration
            5 if *pp >= 30.0 && self.spy_network >= 0.30 && (self.infil_mask & 4) == 0 => {
                *pp -= 30.0;
                self.infil_mask |= 4;
                self.civilian_intel = (self.civilian_intel + 0.22).min(0.98);
                self.intel_ops_launched = self.intel_ops_launched.saturating_add(1);
                true
            }
            // 6: Counter-Intelligence Sweep (60 days -35% enemy spy network growth)
            6 if *pp >= 25.0 && self.counter_intel_days < 15 => {
                *pp -= 25.0;
                self.counter_intel_days = 60;
                self.intel_ops_launched = self.intel_ops_launched.saturating_add(1);
                true
            }
            _ => false,
        }
    }

    #[inline]
    pub fn active_counter_intel_bonus(&self) -> f32 {
        if self.counter_intel_days > 0 { 0.35 } else { 0.0 }
    }

    #[inline]
    pub fn active_decrypt_combat_bonus(&self) -> f32 {
        if self.decrypt_days_left > 0 { 0.15 } else { 0.0 }
    }

    /// Gain Army Intel from active land battles per `NIntel.LAND_COMBAT_ARMY_INTEL_*`.
    pub fn record_combat_intel(&mut self, committed_enemy_divs: usize, avg_friendly_recon: f32) {
        let raw = (1.0 + 0.5 * committed_enemy_divs as f32) * 0.01 * (1.0 + 0.075 * avg_friendly_recon);
        let room = (0.85 - self.army_intel).max(0.0);
        self.army_intel = (self.army_intel + raw * room * 0.25).min(0.95);
    }

    /// Gain Multi-Channel Intel from Air Recon missions (`NIntel.RECON_PLANE_INTEL_BASE = 0.02`).
    pub fn record_air_recon_intel(&mut self, eff_recon_planes: f32) {
        let gain = (eff_recon_planes * 0.0005).min(0.02);
        let room_a = (0.80 - self.army_intel).max(0.0);
        self.army_intel = (self.army_intel + gain * room_a).min(0.95);
        let room_air = (0.85 - self.air_intel).max(0.0);
        self.air_intel = (self.air_intel + gain * 1.1 * room_air).min(0.95);
        let room_civ = (0.75 - self.civilian_intel).max(0.0);
        self.civilian_intel = (self.civilian_intel + gain * 0.6 * room_civ).min(0.95);
    }

    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        let p = ((self.civilian_intel * 1000.0) as u64)
            | (((self.army_intel * 1000.0) as u64) << 12)
            | (((self.air_intel * 1000.0) as u64) << 24)
            | (((self.spy_network * 1000.0) as u64) << 36)
            | ((self.decrypt_days_left as u64) << 48)
            | ((self.infil_mask as u64) << 56);
        h ^= p;
        h = h.wrapping_mul(PRIME);
        h
    }

    /// Compute HOI4 Army Intel combat bonus (`0.0..=0.15`, `MIN=5`, `MAX=50` advantage).
    pub fn combat_intel_bonus(&self, opponent_army_intel: f32) -> f32 {
        let diff_pct = (self.army_intel - opponent_army_intel) * 100.0;
        if diff_pct <= 5.0 {
            0.0
        } else {
            (((diff_pct - 5.0) / 45.0).clamp(0.0, 1.0)) * 0.15
        }
    }

    /// Update strict Fog of War after one hourly tick with HOI4 intel-graded uncertainty.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        scenario: &TheaterScenario,
        controllers: &[CountryId],
        friendly_unit_provs: &[u16],
        active_combat_provs: &[u16],
        enemy_power: &[f32],
        enemy_armor: &[f32],
        rng: &mut SmallRng,
    ) {
        self.update_dt(
            scenario,
            controllers,
            friendly_unit_provs,
            active_combat_provs,
            enemy_power,
            enemy_armor,
            rng,
            1,
        );
    }

    /// Update strict Fog of War across `dt_hours` (`1` for hourly replay, `4/6` for batched RL steps).
    /// Supports both legacy 2/3-faction (`is_8nation = false`) and V5 8-Nation shared-faction vision!
    #[allow(clippy::too_many_arguments)]
    pub fn update_dt(
        &mut self,
        scenario: &TheaterScenario,
        controllers: &[CountryId],
        friendly_unit_provs: &[u16],
        active_combat_provs: &[u16],
        enemy_power: &[f32],
        enemy_armor: &[f32],
        rng: &mut SmallRng,
        dt_hours: u16,
    ) {
        self.update_dt_faction(
            scenario,
            controllers,
            friendly_unit_provs,
            active_combat_provs,
            enemy_power,
            enemy_armor,
            rng,
            dt_hours,
            false,
        );
    }

    /// Coalition-aware Fog of War update (`self.country` is Faction ID `0/1/2` in 8-nation mode, so allies share vision & radar!).
    #[allow(clippy::too_many_arguments)]
    pub fn update_dt_faction(
        &mut self,
        scenario: &TheaterScenario,
        controllers: &[CountryId],
        friendly_unit_provs: &[u16],
        active_combat_provs: &[u16],
        enemy_power: &[f32],
        enemy_armor: &[f32],
        rng: &mut SmallRng,
        dt_hours: u16,
        is_8nation: bool,
    ) {
        let dt = dt_hours.max(1);
        let decay = if dt == 1 { 0.992f32 } else { 0.992f32.powi(dt as i32) };
        let n = controllers.len();
        let fac = self.country;
        let mut own_lut = [false; 32];
        for c in 0..32u8 {
            own_lut[c as usize] = if is_8nation {
                nation_faction(c, true) == fac
            } else {
                c == fac
            };
        }
        let is_own = |c: CountryId| -> bool {
            let idx = c as usize;
            idx < 32 && own_lut[idx]
        };
        self.known_controller.copy_from_slice(controllers);
        for i in 0..n {
            self.visible[i] = if is_own(controllers[i]) { 1 } else { 0 };
        }
        for &p in friendly_unit_provs {
            self.visible[p as usize] = 1;
            for e in scenario.neighbors(p) {
                self.visible[e.to as usize] = 1;
            }
        }
        // Precomputed O(covered) radar fog lift (shared across same-faction allies!)
        for (_, rep_p, _, covered) in &self.radar_footprints {
            if is_own(controllers[*rep_p as usize]) {
                for &cp in covered {
                    self.visible[cp as usize] = 1;
                }
            }
        }
        for &p in active_combat_provs {
            self.visible[p as usize] = 1;
            self.is_combat_tile[p as usize] = 1;
        }

        let noise_frac = if self.army_intel >= 0.70 {
            0.0
        } else {
            ((0.70 - self.army_intel) / 0.65).clamp(0.0, 1.0) * 0.40
        };
        let armor_visible = self.army_intel >= 0.30;

        for i in 0..n {
            let ci = controllers[i];
            if ci == COUNTRY_NEUTRAL {
                self.belief_enemy_strength[i] = 0.0;
                self.belief_enemy_armor[i] = 0.0;
                continue;
            }
            if self.visible[i] == 1 {
                let ep = enemy_power[i];
                if self.is_combat_tile[i] == 1 || is_own(ci) {
                    self.belief_enemy_strength[i] = ep;
                    self.belief_enemy_armor[i] = enemy_armor[i];
                } else if ep > 0.0 {
                    let jitter = if noise_frac > 0.0 {
                        1.0 + rng.gen_range(-noise_frac..=noise_frac)
                    } else {
                        1.0
                    };
                    let obs_pwr = (ep * jitter).max(1.0);
                    self.belief_enemy_strength[i] = if self.hours_since_seen[i] > 0 {
                        obs_pwr
                    } else {
                        self.belief_enemy_strength[i] * 0.75 + obs_pwr * 0.25
                    };
                    self.belief_enemy_armor[i] = if armor_visible {
                        enemy_armor[i]
                    } else {
                        0.0
                    };
                } else {
                    self.belief_enemy_strength[i] = 0.0;
                    self.belief_enemy_armor[i] = 0.0;
                }
                self.hours_since_seen[i] = 0;
            } else {
                self.hours_since_seen[i] = self.hours_since_seen[i].saturating_add(dt).min(720);
                if self.belief_enemy_strength[i] > 0.0 {
                    let ns = self.belief_enemy_strength[i] * decay;
                    self.belief_enemy_strength[i] = if ns < 0.02 { 0.0 } else { ns };
                }
                if self.belief_enemy_armor[i] > 0.0 {
                    let na = self.belief_enemy_armor[i] * decay;
                    self.belief_enemy_armor[i] = if na < 0.01 { 0.0 } else { na };
                }
            }
        }
        // Clear only active combat flags (O(combats) instead of O(N) fill!)
        for &p in active_combat_provs {
            self.is_combat_tile[p as usize] = 0;
        }
    }
}
