use crate::grand_systems::GrandSystemsState;
use crate::SimState;
use me_core::*;

/// M3 True 3-Faction (Axis / Allies / Comintern) Staged Historical Diplomacy & Capitulation Engine.
///
/// Backward-compatible with 2-side scenarios (`poland_1939`, `barbarossa_1941`, `europe_1936_10y`),
/// and unlocks full staged 1936-1946 3-faction WWII on `europe_1936_m3_3faction.bin`:
///   - 1936-02 -> 1939-08: Peace buildup + Anschluss (1938.3) + Munich/Czechoslovakia (1938.10/1939.3) + M-R Pact (1939.8)
///   - 1939-09-01: Axis <-> Allies War erupts (`at_war[0][1] = true`; Axis <-> Comintern STAYS AT PEACE!)
///   - 1940-04 / 1940-06: Weserübung + Fall of France (Vichy France!)
///   - 1941-06-22 (or Axis Barbarossa focus/decision): Operation Barbarossa (`at_war[0][2] = true` -> 3-faction Total War!)
///   - 1941-12: USA Transatlantic Lend-Lease (convoy-gated!)
#[derive(Debug, Clone)]
pub struct DiplomacyState {
    pub cap_provs: [Option<u16>; 6], // [POL, FRA, ITA, SOV, ENG, GER]
    pub cap_owner: [CountryId; 6],   // initial faction owning each nation
    pub capitulated: [bool; 6],
    /// Pending grand-strategy capitulation reward delta for GER/Axis (Side 0) since last step.
    pub pending_ger_milestone_reward: f32,
    /// True if scenario starts in 1936 peace buildup mode (`1936.1.1 -> 1939.8.31`).
    pub peace_buildup_scenario: bool,
    /// Hour when Axis<->Allies WWII erupts in 1936 grand campaign (`1939.9.1`).
    pub war_start_hour: u32,
    /// Hour when Operation Barbarossa erupts (`1941.6.22` ≈ day 1968 = 47,232h from 1936-02-01).
    pub barbarossa_hour: u32,
    /// True when scenario contains an independent 3rd Comintern faction (`COUNTRY_COMINTERN == 2`).
    pub has_comintern: bool,
    /// Exact 3x3 symmetric war state matrix (`0=Axis, 1=Allies, 2=Comintern`).
    pub at_war: [[bool; 3]; 3],
}

impl Default for DiplomacyState {
    fn default() -> Self {
        Self {
            cap_provs: [None; 6],
            cap_owner: [COUNTRY_NEUTRAL; 6],
            capitulated: [false; 6],
            pending_ger_milestone_reward: 0.0,
            peace_buildup_scenario: false,
            war_start_hour: 0,
            barbarossa_hour: 0,
            has_comintern: false,
            at_war: [[false; 3]; 3],
        }
    }
}

const CAP_MOD_IDS: [u32; 6] = [11800, 19865, 20009, 18646, 12038, 6184];
const CAP_REWARD_FOR_GER: [f32; 6] = [4.5, 6.5, -5.0, 14.0, 9.0, -15.0];

impl DiplomacyState {
    pub fn init(scenario: &TheaterScenario) -> Self {
        let mut st = Self::default();
        st.has_comintern = scenario
            .provinces
            .iter()
            .any(|p| p.initial_owner == COUNTRY_COMINTERN);
        for (idx, &mid) in CAP_MOD_IDS.iter().enumerate() {
            if let Some(p) = scenario.provinces.iter().find(|pr| pr.mod_prov_id == mid) {
                if p.initial_owner != COUNTRY_NEUTRAL {
                    st.cap_provs[idx] = Some(p.local_id);
                    st.cap_owner[idx] = p.initial_owner;
                }
            }
        }
        st.peace_buildup_scenario = scenario.start_date.starts_with("1936");
        st.war_start_hour = if scenario.start_date.starts_with("1936-02") {
            1308 * 24
        } else if scenario.start_date.starts_with("1936") {
            1338 * 24
        } else {
            0
        };
        st.barbarossa_hour = if scenario.start_date.starts_with("1936-02") {
            1968 * 24 // 1941-06-22!
        } else if scenario.start_date.starts_with("1936") {
            1998 * 24
        } else if scenario.start_date.starts_with("1941-06") {
            21 * 24 // 1941-06-01 -> 1941-06-22!
        } else {
            0
        };
        if !st.peace_buildup_scenario {
            st.at_war[0][1] = true;
            st.at_war[1][0] = true;
            if st.has_comintern && st.barbarossa_hour == 0 {
                st.at_war[0][2] = true;
                st.at_war[2][0] = true;
            }
        }
        st
    }

    /// Exact legal war relation check between any two `CountryId`s (`0=Axis, 1=Allies, 2=Comintern, 255=Neutral`).
    #[inline]
    pub fn is_at_war(&self, a: CountryId, b: CountryId, global_war_active: bool) -> bool {
        if a == b || a == COUNTRY_NEUTRAL || b == COUNTRY_NEUTRAL {
            return false;
        }
        let ia = a as usize;
        let ib = b as usize;
        if ia >= 3 || ib >= 3 {
            return false;
        }
        if !self.has_comintern {
            return global_war_active && ((ia == 0 && ib == 1) || (ia == 1 && ib == 0));
        }
        self.at_war[ia][ib]
    }

    pub fn declare_war(&mut self, a: CountryId, b: CountryId) {
        let ia = a as usize;
        let ib = b as usize;
        if ia < 3 && ib < 3 && ia != ib {
            self.at_war[ia][ib] = true;
            self.at_war[ib][ia] = true;
        }
    }

    pub fn capitulated_count_for(&self, attacker: CountryId) -> u8 {
        let mut cnt = 0u8;
        for i in 0..6 {
            if self.capitulated[i] && self.cap_owner[i] != attacker {
                cnt += 1;
            }
        }
        cnt
    }

    /// Daily staged historical timeline (Anschluss, Munich/Czechoslovakia, M-R Pact, WWII 1939.9,
    /// Vichy France, Operation Barbarossa 1941.6) + multi-country capitulation milestones!
    pub fn tick_daily(state: &mut SimState) {
        let cur_year = GrandSystemsState::current_year_float(&state.scenario.start_date, state.hour);
        let is_europe = state.scenario.provinces.len() >= 4000;

        // 1. Pre-war Historical Expansion Milestones (1938 Anschluss, Sudetenland, Fate of Czechoslovakia, M-R Pact)
        if is_europe {
            if !state.major_mech.anchluss_done && (cur_year >= 1938.20 || state.grand[0].has_focus(16)) {
                state.major_mech.anchluss_done = true;
                state.major_mech.gold_seized_count += 1;
                state.major_mech.mefo_cg_add = (state.major_mech.mefo_cg_add - 0.05).max(0.0);
                state.economy[0].manpower_pool = (state.economy[0].manpower_pool + 350_000.0).min(14_000_000.0);
                // Materialize Austrian industry onto Axis states
                for _ in 0..6 {
                    state.buildings.apply_completed_building(
                        &state.scenario, &state.controllers, &state.state_rep_prov,
                        &state.prov_op_cells, &state.theater_directive[0], COUNTRY_GER, &state.grand[0], 0, None,
                    );
                }
                for _ in 0..4 {
                    state.buildings.apply_completed_building(
                        &state.scenario, &state.controllers, &state.state_rep_prov,
                        &state.prov_op_cells, &state.theater_directive[0], COUNTRY_GER, &state.grand[0], 1, None,
                    );
                }
            }
            if !state.major_mech.sudeten_done && (cur_year >= 1938.75 || state.grand[0].has_focus(17)) {
                state.major_mech.sudeten_done = true;
                state.major_mech.gold_seized_count += 1;
                state.major_mech.mefo_cg_add = (state.major_mech.mefo_cg_add - 0.04).max(0.0);
            }
            if !state.major_mech.czech_done && (cur_year >= 1939.20 || state.grand[0].has_focus(18)) {
                state.major_mech.czech_done = true;
                state.major_mech.gold_seized_count += 1;
                state.major_mech.mefo_cg_add = (state.major_mech.mefo_cg_add - 0.06).max(0.0);
                // Seized Skoda/Bohemian tanks & rifles!
                state.sticky_prod[0].stockpiles_ic[crate::designer::EQ_INF] += 6_000.0;
                state.sticky_prod[0].stockpiles_ic[crate::designer::EQ_LTANK] += 5_500.0;
                for _ in 0..6 {
                    state.buildings.apply_completed_building(
                        &state.scenario, &state.controllers, &state.state_rep_prov,
                        &state.prov_op_cells, &state.theater_directive[0], COUNTRY_GER, &state.grand[0], 1, None,
                    );
                }
            }
            if !state.major_mech.molotov_ribbentrop_done && (cur_year >= 1939.64 || state.grand[0].has_focus(19)) {
                state.major_mech.molotov_ribbentrop_done = true;
            }
            if !state.major_mech.weserubung_done && cur_year >= 1940.27 && state.diplomacy.at_war[0][1] {
                state.major_mech.weserubung_done = true;
            }
        }

        // 2. Stage 1 WWII Outbreak (1939-09-01): Axis <-> Allies ONLY (Comintern stays at peace under M-R Pact!)
        if !state.war_active && state.hour >= state.diplomacy.war_start_hour {
            state.war_active = true;
            state.diplomacy.declare_war(COUNTRY_GER, COUNTRY_POL);
        }

        // 3. Stage 2 Operation Barbarossa (1941-06-22 or GER Barbarossa focus): Axis <-> Comintern erupts!
        if state.diplomacy.has_comintern && !state.diplomacy.at_war[0][2] {
            let barb_trigger = state.hour >= state.diplomacy.barbarossa_hour
                || (state.war_active && cur_year >= 1940.5 && state.grand[0].has_focus(20));
            if barb_trigger {
                state.war_active = true;
                state.diplomacy.declare_war(COUNTRY_GER, COUNTRY_COMINTERN);
                // Relocate Soviet industry to the Urals automatically on Barbarossa if not yet done
                if !state.major_mech.sov_urals_relocated {
                    state.major_mech.sov_urals_relocated = true;
                }
            }
        }

        if !state.war_active || !is_europe {
            return;
        }

        // 4. Multi-Country Capitulation Milestones (Poland, France -> Vichy, Italy -> BoP, USSR, UK, Germany)
        for i in 0..6 {
            if state.diplomacy.capitulated[i] {
                continue;
            }
            let Some(cp) = state.diplomacy.cap_provs[i] else {
                continue;
            };
            let init_side = state.diplomacy.cap_owner[i];
            let ctrl = state.controllers[cp as usize];
            if ctrl != init_side && ctrl != COUNTRY_NEUTRAL {
                let cx = state.scenario.provinces[cp as usize].centroid_x;
                let cy = state.scenario.provinces[cp as usize].centroid_y;
                let mut reg_tot = 0.0f32;
                let mut reg_lost = 0.0f32;
                for p in &state.scenario.provinces {
                    if p.initial_owner == init_side && p.vp > 0 {
                        let d = (p.centroid_x - cx).hypot(p.centroid_y - cy);
                        if d <= 180.0 {
                            reg_tot += p.vp as f32;
                            if state.controllers[p.local_id as usize] != init_side {
                                reg_lost += p.vp as f32;
                            }
                        }
                    }
                }
                if reg_tot <= 1.0 || (reg_lost / reg_tot) >= 0.60 {
                    state.diplomacy.capitulated[i] = true;
                    state.diplomacy.pending_ger_milestone_reward += CAP_REWARD_FOR_GER[i];
                    // Special historical outcomes: Fall of France -> Vichy France + Gold Seizure!
                    if i == 1 {
                        state.major_mech.vichy_formed = true;
                        state.major_mech.gold_seized_count += 1;
                        state.major_mech.mefo_cg_add = (state.major_mech.mefo_cg_add - 0.08).max(0.0);
                        state.major_mech.italy_bop = (state.major_mech.italy_bop + 0.15).min(1.0);
                    } else if i == 0 {
                        // Poland falls -> Gold seizure
                        state.major_mech.gold_seized_count += 1;
                        state.major_mech.mefo_cg_add = (state.major_mech.mefo_cg_add - 0.06).max(0.0);
                    } else if i == 2 {
                        // Rome falls -> Italy BoP collapse!
                        state.major_mech.italy_bop = -0.85;
                    }
                    // Transfer real equipment booty into sticky stockpiles!
                    let captor = ctrl as usize;
                    if captor < 3 {
                        state.sticky_prod[captor].stockpiles_ic[crate::designer::EQ_INF] += 18_000.0;
                        state.sticky_prod[captor].stockpiles_ic[crate::designer::EQ_LTANK] += 8_000.0;
                    }
                }
            }
        }
    }

    pub fn mix_lockstep_hash(&self, mut h: u64) -> u64 {
        const PRIME: u64 = 0x00000100000001B3;
        let mut wbits = 0u64;
        for i in 0..3 {
            for j in 0..3 {
                if self.at_war[i][j] {
                    wbits |= 1u64 << (i * 3 + j);
                }
            }
        }
        for i in 0..6 {
            if self.capitulated[i] {
                wbits |= 1u64 << (16 + i);
            }
        }
        h ^= wbits;
        h.wrapping_mul(PRIME)
    }
}
