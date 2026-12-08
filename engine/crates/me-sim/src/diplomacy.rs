use crate::grand_systems::GrandSystemsState;
use crate::SimState;
use me_core::*;

/// M3/V5 True 3-Faction / 8-Nation Staged Historical Diplomacy, Offshore USA Entry,
/// Mid-War Capitulation (Vichy / Poland / Italy), and Allied Liberation Engine!
///
/// Backward-compatible with 2-side & 3-faction scenarios (`poland_1939`, `barbarossa_1941`, `europe_1936_m3_3faction`),
/// and unlocks full 1936-1946 8-Nation WWII on `europe_1936_v5_8nation.bin`:
///   - 1936-02 -> 1939-08: Peace buildup + Anschluss (1938.3) + Munich/Czech (1938.10/1939.3) + M-R Pact (1939.8)
///   - 1939-09-01: Axis <-> Allies War erupts (`GER/ITA/AXM` vs `ENG/FRA/ALM`; `SOV` & `USA` stay at PEACE!)
///   - 1940-04 / 1940-06: Weserübung + Fall of France (Vichy France -> FRA sleeps; recapturing Paris LIBERATES FRA!)
///   - 1941-06-22 (or GER focus #20 at 1940.5+ OR SOV decision #4 at 1941.0+): Operation Barbarossa (`at_war[0][2] = true`)!
///   - 1941-12-07 (or USA Giant Wakes focus): USA enters active WWII (`nation_entered_war[USA] = true`), deploying expeditionaries & Overlord!
#[derive(Debug, Clone)]
pub struct DiplomacyState {
    pub is_8nation: bool,
    pub num_nations: usize,
    pub cap_provs: [Option<u16>; 6], // [POL, FRA, ITA, SOV, ENG, GER]
    pub cap_owner: [CountryId; 6],   // initial nation/faction owning each capital
    pub capitulated: [bool; 6],
    /// Per-nation capital province, initial VP, capitulation, liberation & war-entry status (V5 8-Nation).
    pub nation_cap_prov: [Option<u16>; MAX_NATIONS],
    pub nation_initial_vp: [f32; MAX_NATIONS],
    pub nation_capitulated: [bool; MAX_NATIONS],
    pub nation_ever_capitulated: [bool; MAX_NATIONS],
    pub nation_liberated: [bool; MAX_NATIONS],
    pub nation_entered_war: [bool; MAX_NATIONS],
    /// Legacy GER milestone reward delta (for 2-faction parity).
    pub pending_ger_milestone_reward: f32,
    /// Exact attribution-accurate 3-faction milestone reward deltas (`[Axis, Allies, Comintern]`)!
    pub pending_faction_milestone_reward: [f32; 3],
    /// Faction (`0/1/2`) that captured Berlin when Germany falls.
    pub berlin_captor_faction: Option<u8>,
    /// True if scenario starts in 1936 peace buildup mode (`1936.1.1 -> 1939.8.31`).
    pub peace_buildup_scenario: bool,
    /// Hour when Axis<->Allies WWII erupts (`1939.9.1`).
    pub war_start_hour: u32,
    /// Hour when Operation Weserübung (`DEN/NOR`) erupts (`1940.4.9` = day 1529 from 1936-02-01).
    pub weserubung_hour: u32,
    /// Hour when Case Yellow / Around Maginot (`BEL/HOL/LUX`) erupts (`1940.5.10` = day 1560 from 1936-02-01).
    pub benelux_hour: u32,
    /// Hour when Italy joins WWII (`1940.6.10` = day 1591 from 1936-02-01).
    pub italy_entry_hour: u32,
    /// Hour when Italian/Axis Balkans campaign (`YUG/GRE`, `AXM`) erupts (`1940.10.28` = day 1731 from 1936-02-01).
    pub balkans_hour: u32,
    /// Hour when Operation Barbarossa erupts (`1941.6.22` ≈ day 1968 = 47,232h from 1936-02-01).
    pub barbarossa_hour: u32,
    /// Hour when USA enters WWII (`1941.12.07` ≈ day 2136 = 51,264h from 1936-02-01).
    pub usa_entry_hour: u32,
    /// True when scenario contains an independent 3rd Comintern faction (`SOV`).
    pub has_comintern: bool,
    /// Exact 3x3 symmetric faction war state matrix (`0=Axis, 1=Allies, 2=Comintern`).
    pub at_war: [[bool; 3]; 3],
}

impl Default for DiplomacyState {
    fn default() -> Self {
        Self {
            is_8nation: false,
            num_nations: 2,
            cap_provs: [None; 6],
            cap_owner: [COUNTRY_NEUTRAL; 6],
            capitulated: [false; 6],
            nation_cap_prov: [None; MAX_NATIONS],
            nation_initial_vp: [1.0; MAX_NATIONS],
            nation_capitulated: [false; MAX_NATIONS],
            nation_ever_capitulated: [false; MAX_NATIONS],
            nation_liberated: [false; MAX_NATIONS],
            nation_entered_war: [true; MAX_NATIONS],
            pending_ger_milestone_reward: 0.0,
            pending_faction_milestone_reward: [0.0; 3],
            berlin_captor_faction: None,
            peace_buildup_scenario: false,
            war_start_hour: 0,
            weserubung_hour: 0,
            benelux_hour: 0,
            italy_entry_hour: 0,
            balkans_hour: 0,
            barbarossa_hour: 0,
            usa_entry_hour: 0,
            has_comintern: false,
            at_war: [[false; 3]; 3],
        }
    }
}

const CAP_MOD_IDS: [u32; 6] = [11800, 19865, 20009, 18646, 12038, 6184];
const CAP_REWARD_FOR_GER: [f32; 6] = [4.5, 6.5, -5.0, 14.0, 9.0, -15.0];
const CAP_MAGNITUDE: [f32; 6] = [4.5, 6.5, 5.0, 14.0, 9.0, 15.0];

impl DiplomacyState {
    pub fn init(scenario: &TheaterScenario) -> Self {
        let mut st = Self::default();
        st.is_8nation = scenario.is_8nation();
        st.num_nations = scenario.num_nations();
        st.has_comintern = st.is_8nation
            || scenario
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
        // Populate per-nation capitals & initial homeland VP totals for V5 8-Nation mode
        if st.is_8nation {
            // In 8-nation mode, cap_owner for [POL/ALM, FRA, ITA, SOV, ENG, GER] is canonical regardless of 1941 occupation!
            let canon_owners = [NATION_ALM, NATION_FRA, NATION_ITA, NATION_SOV, NATION_ENG, NATION_GER];
            for idx in 0..6 {
                if st.cap_provs[idx].is_some() {
                    st.cap_owner[idx] = canon_owners[idx];
                }
            }
            st.nation_cap_prov[NATION_GER as usize] = st.cap_provs[5]; // Berlin
            st.nation_cap_prov[NATION_ITA as usize] = st.cap_provs[2]; // Rome
            st.nation_cap_prov[NATION_ENG as usize] = st.cap_provs[4]; // London
            st.nation_cap_prov[NATION_FRA as usize] = st.cap_provs[1]; // Paris
            st.nation_cap_prov[NATION_ALM as usize] = st.cap_provs[0]; // Warsaw
            st.nation_cap_prov[NATION_USA as usize] = None;            // Offshore superpower
            st.nation_cap_prov[NATION_SOV as usize] = st.cap_provs[3]; // Moscow
            st.nation_cap_prov[NATION_AXM as usize] = scenario
                .provinces
                .iter()
                .filter(|p| p.initial_owner == NATION_AXM)
                .max_by_key(|p| p.vp)
                .map(|p| p.local_id);
            let mut nvp = [0.0f32; MAX_NATIONS];
            for p in &scenario.provinces {
                if (p.initial_owner as usize) < MAX_NATIONS {
                    nvp[p.initial_owner as usize] += p.vp as f32;
                }
            }
            for i in 0..MAX_NATIONS {
                st.nation_initial_vp[i] = nvp[i].max(1.0);
            }
            // In 1941 save, France/Poland may already be occupied -> detect initial capitulation cleanly
            if scenario.start_date.starts_with("1941") {
                if let Some(pp) = st.nation_cap_prov[NATION_FRA as usize] {
                    if scenario.provinces[pp as usize].initial_owner != NATION_FRA {
                        st.nation_capitulated[NATION_FRA as usize] = true;
                        st.nation_ever_capitulated[NATION_FRA as usize] = true;
                        st.capitulated[1] = true;
                    }
                }
                if let Some(wp) = st.cap_provs[0] {
                    if nation_faction(scenario.provinces[wp as usize].initial_owner, true) != FACTION_ALLIES {
                        st.capitulated[0] = true;
                    }
                }
            }
        } else {
            st.nation_cap_prov[0] = Some(scenario.ger_capital_prov);
            st.nation_cap_prov[1] = Some(scenario.pol_capital_prov);
            st.nation_cap_prov[2] = st.cap_provs[3];
        }

        st.peace_buildup_scenario = scenario.start_date.starts_with("1936");
        st.war_start_hour = if scenario.start_date.starts_with("1936-02") {
            1308 * 24 // 1939-09-01
        } else if scenario.start_date.starts_with("1936") {
            1338 * 24
        } else {
            0
        };
        st.weserubung_hour = if scenario.start_date.starts_with("1936-02") {
            1529 * 24 // 1940-04-09
        } else if scenario.start_date.starts_with("1936") {
            1559 * 24
        } else {
            0
        };
        st.benelux_hour = if scenario.start_date.starts_with("1936-02") {
            1560 * 24 // 1940-05-10
        } else if scenario.start_date.starts_with("1936") {
            1590 * 24
        } else {
            0
        };
        st.italy_entry_hour = if scenario.start_date.starts_with("1936-02") {
            1591 * 24 // 1940-06-10
        } else if scenario.start_date.starts_with("1936") {
            1621 * 24
        } else {
            0
        };
        st.balkans_hour = if scenario.start_date.starts_with("1936-02") {
            1731 * 24 // 1940-10-28
        } else if scenario.start_date.starts_with("1936") {
            1761 * 24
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
        st.usa_entry_hour = if scenario.start_date.starts_with("1936-02") {
            2136 * 24 // 1941-12-07 Pearl Harbor / USA Entry!
        } else if scenario.start_date.starts_with("1936") {
            2166 * 24
        } else if scenario.start_date.starts_with("1941-06") {
            189 * 24 // 1941-06-01 -> 1941-12-07!
        } else {
            0
        };

        if st.is_8nation {
            // USA starts neutral/isolationist until Dec 1941 (`usa_entry_hour`) or UK emergency!
            st.nation_entered_war[NATION_USA as usize] = st.usa_entry_hour == 0;
            // In 1936 8-Nation historical start, Italy (June 10, 1940) & Axis Minors (Oct 1940) start neutral until their historical entry!
            if st.peace_buildup_scenario && scenario.v5_meta.is_some() {
                st.nation_entered_war[NATION_ITA as usize] = false;
                st.nation_entered_war[NATION_AXM as usize] = false;
            }
        }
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

    /// Exact faction-pair war relation (`fa, fb ∈ {0=Axis, 1=Allies, 2=Comintern}`).
    #[inline]
    pub fn factions_at_war(&self, fa: u8, fb: u8, global_war_active: bool) -> bool {
        if fa == fb || fa >= 3 || fb >= 3 {
            return false;
        }
        if !self.has_comintern {
            return global_war_active && ((fa == 0 && fb == 1) || (fa == 1 && fb == 0));
        }
        self.at_war[fa as usize][fb as usize]
    }

    /// True if faction `f` is currently fighting at least one active enemy faction.
    #[inline]
    pub fn is_faction_at_war(&self, fac: u8, global_war_active: bool) -> bool {
        if fac >= 3 {
            return false;
        }
        if !self.has_comintern {
            return global_war_active && fac < 2;
        }
        let f = fac as usize;
        self.at_war[f][0] || self.at_war[f][1] || self.at_war[f][2]
    }

    /// True if nation `country` is actively in WWII (respects SOV M-R Pact peace pre-Barbarossa,
    /// USA isolationist peace pre-Dec 1941, and mid-war capitulated nations!).
    #[inline]
    pub fn is_nation_at_war(&self, country: CountryId, global_war_active: bool) -> bool {
        let ci = country as usize;
        if ci >= self.num_nations {
            return false;
        }
        if self.nation_capitulated[ci] || !self.nation_entered_war[ci] {
            return false;
        }
        let fac = nation_faction(country, self.is_8nation);
        self.is_faction_at_war(fac, global_war_active)
    }

    /// Exact legal war relation check between any two `CountryId`s (`0..8`, `255=Neutral`).
    #[inline]
    pub fn is_at_war(&self, a: CountryId, b: CountryId, global_war_active: bool) -> bool {
        if a == b || a == COUNTRY_NEUTRAL || b == COUNTRY_NEUTRAL {
            return false;
        }
        let ia = a as usize;
        let ib = b as usize;
        if ia >= self.num_nations || ib >= self.num_nations {
            return false;
        }
        if self.is_8nation
            && (!self.nation_entered_war[ia]
                || !self.nation_entered_war[ib]
                || self.nation_capitulated[ia]
                || self.nation_capitulated[ib])
        {
            return false;
        }
        let fa = nation_faction(a, self.is_8nation);
        let fb = nation_faction(b, self.is_8nation);
        self.factions_at_war(fa, fb, global_war_active)
    }

    pub fn declare_war(&mut self, a: CountryId, b: CountryId) {
        let fa = nation_faction(a, self.is_8nation) as usize;
        let fb = nation_faction(b, self.is_8nation) as usize;
        if fa < 3 && fb < 3 && fa != fb {
            self.at_war[fa][fb] = true;
            self.at_war[fb][fa] = true;
        }
    }

    pub fn capitulated_count_for(&self, attacker: CountryId) -> u8 {
        let att_fac = nation_faction(attacker, self.is_8nation);
        let mut cnt = 0u8;
        for i in 0..6 {
            if self.capitulated[i] && nation_faction(self.cap_owner[i], self.is_8nation) != att_fac {
                cnt += 1;
            }
        }
        cnt
    }

    /// Credit a capitulation milestone cleanly to both legacy `pending_ger_milestone_reward`
    /// and exact attribution-accurate `pending_faction_milestone_reward[3]`!
    fn credit_capitulation_milestone(&mut self, cap_idx: usize, victim_fac: u8, captor_fac: u8) {
        self.pending_ger_milestone_reward += CAP_REWARD_FOR_GER[cap_idx];
        let mag = CAP_MAGNITUDE[cap_idx];
        if (victim_fac as usize) < 3 {
            self.pending_faction_milestone_reward[victim_fac as usize] -= mag;
        }
        if (captor_fac as usize) < 3 && captor_fac != victim_fac {
            self.pending_faction_milestone_reward[captor_fac as usize] += mag;
        }
        // Anti-Axis strategic interdependence (`0.25x` co-belligerent coupling between Allies & Comintern!):
        // - If Allies/Comintern knocks out GER/ITA, the co-belligerent shares +0.25x strategic benefit.
        // - If GER knocks out USSR (or UK/FRA), the surviving anti-Axis partner suffers -0.25x strategic threat!
        if self.has_comintern {
            if victim_fac == FACTION_AXIS {
                let cobell = if captor_fac == FACTION_ALLIES {
                    Some(FACTION_COMINTERN)
                } else if captor_fac == FACTION_COMINTERN {
                    Some(FACTION_ALLIES)
                } else {
                    None
                };
                if let Some(cb) = cobell {
                    if self.at_war[FACTION_AXIS as usize][cb as usize] {
                        self.pending_faction_milestone_reward[cb as usize] += mag * 0.25;
                    }
                }
            } else if captor_fac == FACTION_AXIS {
                let cobell = if victim_fac == FACTION_ALLIES {
                    FACTION_COMINTERN
                } else {
                    FACTION_ALLIES
                };
                if self.at_war[FACTION_AXIS as usize][cobell as usize] {
                    self.pending_faction_milestone_reward[cobell as usize] -= mag * 0.25;
                }
            }
        }
    }

    /// Re-anchor `prev_fac_vp` / `prev_fac_hubs` by exact scripted delta so scripted territorial events
    /// (Anschluss, Sudetenland, Czech, Albania, Baltics, Weserübung, Benelux, Balkans, M-R Partition, Vichy armistice)
    /// NEVER create fake combat VP/hub reward spikes!
    fn reanchor_scripted_delta(state: &mut SimState, vp_before: [f32; 3], hubs_before: [i32; 3]) {
        let vp_after = state.faction_vp_held();
        let hubs_after = state.faction_hubs_held();
        for f in 0..3 {
            state.prev_fac_vp[f] += vp_after[f] - vp_before[f];
            state.prev_fac_hubs[f] += hubs_after[f] - hubs_before[f];
        }
        state.prev_ger_vp_held = state.prev_fac_vp[0];
        state.prev_pol_vp_held = state.prev_fac_vp[1];
        state.prev_ger_hubs = state.prev_fac_hubs[0];
        state.prev_pol_hubs = state.prev_fac_hubs[1];
    }

    /// Flip all `COUNTRY_NEUTRAL` provinces belonging to `tags` to `target_country` and optionally wake
    /// any `dormant_neutral` 1936 OOB divisions stationed on them (with exact reward delta re-anchoring!).
    fn wake_subtheater(
        state: &mut SimState,
        tags: &[[u8; 3]],
        target_country: CountryId,
        wake_units: bool,
    ) -> bool {
        let vp_before = state.faction_vp_held();
        let hubs_before = state.faction_hubs_held();
        let mut flipped = false;
        for p in &state.scenario.provinces {
            let si = p.state_local_id as usize;
            if let Some(tag) = state.scenario.state_owner_tag_real(si) {
                if tags.contains(&tag) && state.controllers[p.local_id as usize] == COUNTRY_NEUTRAL {
                    state.controllers[p.local_id as usize] = target_country;
                    flipped = true;
                }
            }
        }
        for u in &mut state.units {
            if !u.dormant_neutral {
                continue;
            }
            let si = state.scenario.provinces[u.prov as usize].state_local_id as usize;
            if let Some(tag) = state.scenario.state_owner_tag_real(si) {
                if tags.contains(&tag) {
                    u.dormant_neutral = false;
                    if wake_units {
                        let tc = (target_country as usize).min(MAX_NATIONS - 1);
                        let tmpl = &state.designer[tc].templates
                            [(u.template_id as usize).min(state.designer[tc].templates.len().saturating_sub(1))];
                        u.country = target_country;
                        u.alive = true;
                        u.target_prov = None;
                        u.retreating = false;
                        u.encircled = false;
                        u.org = tmpl.max_org;
                        u.hp = tmpl.max_hp;
                        u.equip = crate::designer::DivisionEquipState::full();
                    } else {
                        u.alive = false;
                        u.target_prov = None;
                    }
                }
            }
        }
        if flipped {
            state.supply_dirty = true;
            state.supply_dirty_mask = 0b111;
            Self::reanchor_scripted_delta(state, vp_before, hubs_before);
        }
        flipped
    }

    /// Compute fraction of `target_nation`'s metropolitan core VPs currently lost to hostile factions.
    fn core_vp_lost_fraction(state: &SimState, target_nation: CountryId) -> f32 {
        let tfac = nation_faction(target_nation, true);
        let (mut tot, mut lost) = (0.0f32, 0.0f32);
        for p in &state.scenario.provinces {
            if p.vp > 0 && state.scenario.is_state_core_for(p.state_local_id as usize, target_nation) {
                tot += p.vp as f32;
                let ctrl = state.controllers[p.local_id as usize];
                if ctrl != COUNTRY_NEUTRAL && nation_faction(ctrl, true) != tfac {
                    lost += p.vp as f32;
                }
            }
        }
        if tot > 1.0 { lost / tot } else { 0.0 }
    }

    /// Daily staged historical timeline (Focus-earned Anschluss/Sudetenland/Czech/Albania/M-R/Baltics,
    /// Staged WWII 1939.9 -> Weserübung 1940.4 -> Around Maginot 1940.5 -> Italy 1940.6 -> Balkans/AXM 1940.10
    /// -> Barbarossa 1941.6 -> Pearl Harbor/USA 1941.12) + multi-country capitulation & liberation!
    pub fn tick_daily(state: &mut SimState) {
        let cur_year = GrandSystemsState::current_year_float(&state.scenario.start_date, state.hour);
        let is_europe = state.scenario.provinces.len() >= 4000;
        let has_v5_meta = state.is_8nation && state.scenario.v5_meta.is_some();

        // 1. Focus-Earned Historical Territorial Events (in 8-Nation mode, strictly earned by taking the real HOI4 focus!)
        if is_europe {
            // 1a. GER_anschluss (Focus #16): cores Austria, annexes AUS states, absorbs 9 Austrian Bundesheer divs!
            let anschluss_trig = if has_v5_meta {
                state.grand[0].has_focus(16)
            } else {
                cur_year >= 1938.20 || state.grand[0].has_focus(16)
            };
            if !state.major_mech.anchluss_done && anschluss_trig {
                state.major_mech.anchluss_done = true;
                state.major_mech.gold_seize_avail = state.major_mech.gold_seize_avail.saturating_add(1);
                state.major_mech.mefo_cg_add = (state.major_mech.mefo_cg_add - 0.10).max(0.0);
                state.occupation.ger_anschluss_cored = true;
                if has_v5_meta {
                    Self::wake_subtheater(state, &[*b"AUS"], NATION_GER, false);
                    // Absorb Austrian Bundesheer (~9 infantry divisions spawned in Vienna — exact HOI4 `germany.4`!)
                    let vienna_opt = state
                        .scenario
                        .provinces
                        .iter()
                        .filter(|p| state.scenario.state_owner_tag_real(p.state_local_id as usize) == Some(*b"AUS"))
                        .max_by_key(|p| p.vp)
                        .map(|p| p.local_id);
                    if let Some(vienna) = vienna_opt {
                        let inf_tid = state.designer[0]
                            .templates
                            .iter()
                            .position(|t| t.active && !t.is_armor && !t.is_motorized)
                            .unwrap_or(0) as u16;
                        let tmpl_org = state.designer[0].templates[inf_tid as usize].max_org;
                        let tmpl_hp = state.designer[0].templates[inf_tid as usize].max_hp;
                        let mut spawned = 0usize;
                        for u in &mut state.units {
                            if !u.alive && !u.dormant_neutral && u.country == NATION_GER {
                                u.alive = true;
                                u.template_id = inf_tid;
                                u.prov = vienna;
                                u.target_prov = None;
                                u.retreating = false;
                                u.encircled = false;
                                u.org = tmpl_org;
                                u.hp = tmpl_hp;
                                u.equip = crate::designer::DivisionEquipState::full();
                                u.army_id = 0;
                                spawned += 1;
                                if spawned >= 9 {
                                    break;
                                }
                            }
                        }
                    }
                } else {
                    state.economy[0].manpower_pool = (state.economy[0].manpower_pool + 350_000.0).min(14_000_000.0);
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
            }

            // 1b. GER_demand_sudetenland (Focus #17): transfers exact 18 German-cored Sudetenland states from CZE!
            let sudeten_trig = if has_v5_meta {
                state.grand[0].has_focus(17)
            } else {
                cur_year >= 1938.75 || state.grand[0].has_focus(17)
            };
            if !state.major_mech.sudeten_done && sudeten_trig {
                state.major_mech.sudeten_done = true;
                state.major_mech.gold_seize_avail = state.major_mech.gold_seize_avail.saturating_add(1);
                state.major_mech.mefo_cg_add = (state.major_mech.mefo_cg_add - 0.08).max(0.0);
                state.occupation.ger_sudeten_cored = true;
                if has_v5_meta {
                    let vp_before = state.faction_vp_held();
                    let hubs_before = state.faction_hubs_held();
                    let mut flipped = false;
                    for p in &state.scenario.provinces {
                        let si = p.state_local_id as usize;
                        if state.scenario.state_owner_tag_real(si) == Some(*b"CZE")
                            && state.scenario.is_state_core_for(si, NATION_GER)
                            && state.controllers[p.local_id as usize] == COUNTRY_NEUTRAL
                        {
                            state.controllers[p.local_id as usize] = NATION_GER;
                            flipped = true;
                        }
                    }
                    if flipped {
                        state.supply_dirty = true;
                        state.supply_dirty_mask = 0b111;
                        Self::reanchor_scripted_delta(state, vp_before, hubs_before);
                    }
                }
            }

            // 1c. GER_fate_of_czechoslovakia (Focus #18): Bohemia-Moravia -> GER (non-core), Slovakia -> AXM + Skoda stockpile!
            let czech_trig = if has_v5_meta {
                state.grand[0].has_focus(18)
            } else {
                cur_year >= 1939.20 || state.grand[0].has_focus(18)
            };
            if !state.major_mech.czech_done && czech_trig {
                state.major_mech.czech_done = true;
                state.major_mech.gold_seize_avail = state.major_mech.gold_seize_avail.saturating_add(1);
                state.major_mech.mefo_cg_add = (state.major_mech.mefo_cg_add - 0.12).max(0.0);
                state.sticky_prod[0].stockpiles_ic[crate::designer::EQ_INF] += 6_000.0;
                state.sticky_prod[0].stockpiles_ic[crate::designer::EQ_LTANK] += 5_500.0;
                if has_v5_meta {
                    let vp_before = state.faction_vp_held();
                    let hubs_before = state.faction_hubs_held();
                    let mut flipped = false;
                    for p in &state.scenario.provinces {
                        let si = p.state_local_id as usize;
                        if state.scenario.state_owner_tag_real(si) == Some(*b"CZE")
                            && state.controllers[p.local_id as usize] == COUNTRY_NEUTRAL
                        {
                            state.controllers[p.local_id as usize] =
                                if state.scenario.is_state_core_for(si, NATION_AXM) {
                                    NATION_AXM // Slovakia & Carpatho-Ruthenia!
                                } else {
                                    NATION_GER // Protectorate of Bohemia & Moravia (non-core!)
                                };
                            flipped = true;
                        }
                    }
                    if flipped {
                        state.supply_dirty = true;
                        state.supply_dirty_mask = 0b111;
                        Self::reanchor_scripted_delta(state, vp_before, hubs_before);
                    }
                } else {
                    for _ in 0..6 {
                        state.buildings.apply_completed_building(
                            &state.scenario, &state.controllers, &state.state_rep_prov,
                            &state.prov_op_cells, &state.theater_directive[0], COUNTRY_GER, &state.grand[0], 1, None,
                        );
                    }
                }
            }

            // 1d. ITA_albanian_occupation (Focus #14): Italy peacefully annexes Albania!
            if has_v5_meta && !state.major_mech.albania_done && state.grand[NATION_ITA as usize].has_focus(14) {
                state.major_mech.albania_done = true;
                Self::wake_subtheater(state, &[*b"ALB"], NATION_ITA, false);
            }

            // 1e. GER_molotov_ribbentrop_pact (Focus #19): enables historical Poland partition & Baltic sphere!
            let mr_trig = if has_v5_meta {
                state.grand[0].has_focus(19)
            } else {
                cur_year >= 1939.64 || state.grand[0].has_focus(19)
            };
            if !state.major_mech.molotov_ribbentrop_done && mr_trig {
                state.major_mech.molotov_ribbentrop_done = true;
            }

            // 1f. SOV_claims_in_baltic_and_bessarabia (Focus #22 or 1940-06 M-R sphere): Baltics join USSR!
            if has_v5_meta
                && !state.major_mech.baltics_done
                && (state.grand[NATION_SOV as usize].has_focus(22)
                    || (cur_year >= 1940.46 && state.major_mech.molotov_ribbentrop_done))
            {
                state.major_mech.baltics_done = true;
                Self::wake_subtheater(state, &[*b"EST", *b"LAT", *b"LIT"], NATION_SOV, true);
            }
        }

        // 2. Stage 1 WWII Outbreak (`1939-09-01` or GER Focus #20 `Danzig or War`):
        // GER vs POL(ALM) + ENG + FRA ONLY! (DEN/NOR, BEL/HOL/LUX, YUG/GRE, ITA, AXM, SOV, USA stay neutral!)
        let ww2_trig = state.hour >= state.diplomacy.war_start_hour
            || (has_v5_meta && cur_year >= 1939.5 && state.grand[0].has_focus(20));
        if !state.war_active && ww2_trig {
            state.war_active = true;
            state.diplomacy.at_war[FACTION_AXIS as usize][FACTION_ALLIES as usize] = true;
            state.diplomacy.at_war[FACTION_ALLIES as usize][FACTION_AXIS as usize] = true;
            if has_v5_meta {
                let g_eng = &mut state.grand[NATION_ENG as usize];
                if !g_eng.eng_war_debuff_removed {
                    g_eng.eng_war_debuff_removed = true;
                    g_eng.conscription_factor = (g_eng.conscription_factor + 0.30).min(1.0);
                }
            }
            // Re-anchor VP/hub baselines at WWII outbreak so pre-war peaceful expansions never yield fake reward spikes!
            state.prev_fac_vp = state.faction_vp_held();
            state.prev_fac_hubs = state.faction_hubs_held();
            state.prev_ger_vp_held = state.prev_fac_vp[0];
            state.prev_pol_vp_held = state.prev_fac_vp[1];
            state.prev_ger_hubs = state.prev_fac_hubs[0];
            state.prev_pol_hubs = state.prev_fac_hubs[1];
        }

        // 2b. Stage 2 Operation Weserübung (`1940-04-09` or GER Focus #21): Denmark & Norway enter WWII!
        if is_europe && state.war_active && state.diplomacy.at_war[0][1] && !state.major_mech.weserubung_done {
            let weser_trig = (state.diplomacy.weserubung_hour > 0 && state.hour >= state.diplomacy.weserubung_hour)
                || (has_v5_meta && state.grand[0].has_focus(21))
                || (state.diplomacy.weserubung_hour == 0 && cur_year >= 1940.27);
            if weser_trig {
                state.major_mech.weserubung_done = true;
                if has_v5_meta {
                    Self::wake_subtheater(state, &[*b"DEN", *b"NOR"], NATION_ALM, true);
                }
            }
        }

        // 2c. Stage 3 Around Maginot / Case Yellow (`1940-05-10` or GER Focus #22): Belgium, Netherlands & Luxembourg enter!
        if is_europe && state.war_active && state.diplomacy.at_war[0][1] && !state.major_mech.benelux_done {
            let bnlx_trig = (state.diplomacy.benelux_hour > 0 && state.hour >= state.diplomacy.benelux_hour)
                || (has_v5_meta && state.grand[0].has_focus(22))
                || (state.diplomacy.benelux_hour == 0 && cur_year >= 1940.35);
            if bnlx_trig {
                state.major_mech.benelux_done = true;
                if has_v5_meta {
                    Self::wake_subtheater(state, &[*b"BEL", *b"HOL", *b"LUX"], NATION_ALM, true);
                }
            }
        }

        // 2d. Stage 4 Italy Enters WWII (`1940-06-10` or France losing >= 15% core VP!)
        if has_v5_meta
            && state.war_active
            && state.diplomacy.at_war[0][1]
            && !state.diplomacy.nation_entered_war[NATION_ITA as usize]
        {
            let fra_lost = Self::core_vp_lost_fraction(state, NATION_FRA);
            let ita_trig = (state.diplomacy.italy_entry_hour > 0 && state.hour >= state.diplomacy.italy_entry_hour)
                || fra_lost >= 0.15
                || state.diplomacy.nation_capitulated[NATION_FRA as usize];
            if ita_trig {
                state.diplomacy.nation_entered_war[NATION_ITA as usize] = true;
            }
        }

        // 2e. Stage 5 Balkans Campaign & Axis Minors Entry (`1940-10-28` or ITA Focus #16 `War with Greece`):
        // Yugoslavia & Greece wake for Allies; Axis Minors (`ROM/HUN/BUL/FIN/SLO`) join the Axis war effort!
        if has_v5_meta && state.war_active && state.diplomacy.at_war[0][1] && !state.major_mech.balkans_done {
            let balk_trig = (state.diplomacy.balkans_hour > 0 && state.hour >= state.diplomacy.balkans_hour)
                || state.grand[NATION_ITA as usize].has_focus(16)
                || (state.diplomacy.balkans_hour == 0 && cur_year >= 1940.82);
            if balk_trig {
                state.major_mech.balkans_done = true;
                state.diplomacy.nation_entered_war[NATION_ITA as usize] = true;
                state.diplomacy.nation_entered_war[NATION_AXM as usize] = true;
                if !state.major_mech.albania_done {
                    state.major_mech.albania_done = true;
                    Self::wake_subtheater(state, &[*b"ALB"], NATION_ITA, false);
                }
                Self::wake_subtheater(state, &[*b"YUG", *b"GRE"], NATION_ALM, true);
            }
        }

        // 3. Stage 6 Operation Barbarossa (`1941-06-22` OR GER Focus #23 `War with USSR` post-1940.8 OR SOV preemptive decision #8 post-1941.0!)
        if state.diplomacy.has_comintern && !state.diplomacy.at_war[0][2] {
            let barb_trigger = state.hour >= state.diplomacy.barbarossa_hour
                || (state.war_active && cur_year >= 1940.8 && state.grand[0].has_focus(23))
                || (cur_year >= 1941.0 && state.major_mech.sov_early_barbarossa_ordered);
            if barb_trigger {
                state.war_active = true;
                state.diplomacy.at_war[FACTION_AXIS as usize][FACTION_COMINTERN as usize] = true;
                state.diplomacy.at_war[FACTION_COMINTERN as usize][FACTION_AXIS as usize] = true;
                if has_v5_meta {
                    state.diplomacy.nation_entered_war[NATION_ITA as usize] = true;
                    state.diplomacy.nation_entered_war[NATION_AXM as usize] = true;
                }
            }
        }

        // 3b. Stage 7 USA War Entry (`1941-12-07` Pearl Harbor OR UK existential crisis >=60% core VP lost post-1941.0!)
        if state.is_8nation && !state.diplomacy.nation_entered_war[NATION_USA as usize] {
            let uk_crisis = has_v5_meta
                && state.war_active
                && cur_year >= 1941.0
                && Self::core_vp_lost_fraction(state, NATION_ENG) >= 0.60;
            let usa_trigger = state.hour >= state.diplomacy.usa_entry_hour || uk_crisis;
            if usa_trigger {
                state.diplomacy.nation_entered_war[NATION_USA as usize] = true;
                state.major_mech.us_lend_lease_active = true;
                let g_us = &mut state.grand[NATION_USA as usize];
                g_us.isolation_level = 0;
                if g_us.econ_law < 3 { g_us.econ_law = 3; }
                if g_us.conscription_law < 2 { g_us.conscription_law = 2; }
                g_us.war_support = g_us.war_support.max(0.75);
            }
        }

        if !state.war_active || !is_europe {
            return;
        }

        let is_8n = state.is_8nation;
        // 4. Multi-Country Capitulation Milestones (POL/ALM, FRA->Vichy, ITA->BoP, SOV, ENG, GER) + Liberation!
        for i in 0..6 {
            let Some(cp) = state.diplomacy.cap_provs[i] else {
                continue;
            };
            let init_owner = state.diplomacy.cap_owner[i];
            let init_fac = nation_faction(init_owner, is_8n);
            let ctrl = state.controllers[cp as usize];
            let ctrl_fac = nation_faction(ctrl, is_8n);

            // 4a. Check Allied Liberation of a previously capitulated nation (e.g. D-Day recaptures Paris -> FRA wakes!)
            if state.diplomacy.capitulated[i] {
                if is_8n && ctrl_fac == init_fac && (init_owner as usize) < MAX_NATIONS {
                    let ni = init_owner as usize;
                    if state.diplomacy.nation_capitulated[ni] {
                        state.diplomacy.nation_capitulated[ni] = false;
                        state.diplomacy.nation_liberated[ni] = true;
                        state.diplomacy.capitulated[i] = false;
                        // Spawn a Free liberation cadre (up to 6 dormant reserve divs, NEVER stealing dormant neutral OOB units!)
                        let mut spawned = 0usize;
                        for u in &mut state.units {
                            if !u.alive && !u.dormant_neutral && u.country == init_owner {
                                let tmpl = &state.designer[ni].templates[u.template_id as usize];
                                u.alive = true;
                                u.prov = cp;
                                u.target_prov = None;
                                u.retreating = false;
                                u.org = tmpl.max_org * 0.65;
                                u.hp = tmpl.max_hp * 0.85;
                                u.equip = crate::designer::DivisionEquipState::from_strength(0.85);
                                spawned += 1;
                                if spawned >= 6 {
                                    break;
                                }
                            }
                        }
                        if (init_fac as usize) < 3 {
                            state.diplomacy.pending_faction_milestone_reward[init_fac as usize] += 3.5;
                        }
                    }
                }
                continue;
            }

            if ctrl_fac != init_fac && ctrl != COUNTRY_NEUTRAL {
                let mut reg_tot = 0.0f32;
                let mut reg_lost = 0.0f32;
                let has_v5_meta = is_8n && state.scenario.v5_meta.is_some();
                let surrender_thresh = if has_v5_meta {
                    if i == 1 && state.grand[NATION_FRA as usize].fra_disjointed_gov {
                        0.30 // Exact HOI4 FRA `Disjointed Government` (-50% surrender limit -> 30%!)
                    } else if i == 2 && state.major_mech.italy_bop < -0.30 {
                        0.70 // Historical Italian Grand Council lower surrender threshold
                    } else {
                        0.80 // Exact HOI4 base surrender limit (`80%` of core VPs!)
                    }
                } else {
                    0.60
                };
                if has_v5_meta {
                    for p in &state.scenario.provinces {
                        if p.vp == 0 {
                            continue;
                        }
                        let si = p.state_local_id as usize;
                        let counts = if i == 0 {
                            // Poland sub-milestone ONLY checks Polish core VPs (does NOT knock out Benelux/Norway/Greece!)
                            matches!(state.scenario.state_owner_tag_real(si), Some(t) if t == *b"POL" || t == *b"DNZ")
                        } else {
                            state.scenario.is_state_core_for(si, init_owner)
                        };
                        if counts {
                            reg_tot += p.vp as f32;
                            if nation_faction(state.controllers[p.local_id as usize], true) != init_fac {
                                reg_lost += p.vp as f32;
                            }
                        }
                    }
                } else {
                    let cx = state.scenario.provinces[cp as usize].centroid_x;
                    let cy = state.scenario.provinces[cp as usize].centroid_y;
                    for p in &state.scenario.provinces {
                        if p.initial_owner == init_owner && p.vp > 0 {
                            let d = (p.centroid_x - cx).hypot(p.centroid_y - cy);
                            if d <= 180.0 || (is_8n && (init_owner == NATION_FRA || init_owner == NATION_ITA || init_owner == NATION_ENG)) {
                                reg_tot += p.vp as f32;
                                if nation_faction(state.controllers[p.local_id as usize], is_8n) != init_fac {
                                    reg_lost += p.vp as f32;
                                }
                            }
                        }
                    }
                }
                if reg_tot <= 1.0 || (reg_lost / reg_tot) >= surrender_thresh {
                    state.diplomacy.capitulated[i] = true;
                    state.diplomacy.credit_capitulation_milestone(i, init_fac, ctrl_fac);
                    if i == 5 {
                        state.diplomacy.berlin_captor_faction = Some(ctrl_fac);
                    }
                    // Mark independent nation capitulated in 8-nation mode!
                    // Note: i == 0 with v5_meta is Poland surrender only — transfer remaining POL states, keep ALM (Benelux/YUG/GRE) alive!
                    if is_8n && (init_owner as usize) < MAX_NATIONS && !(i == 0 && has_v5_meta) {
                        let ni = init_owner as usize;
                        state.diplomacy.nation_capitulated[ni] = true;
                        state.diplomacy.nation_ever_capitulated[ni] = true;
                        // Disband homeland units of capitulated nation (preserve overseas Free units on non-capitulated allied soil!)
                        for u in &mut state.units {
                            if u.alive && u.country == init_owner {
                                let up = u.prov as usize;
                                let u_si = state.scenario.provinces[up].state_local_id as usize;
                                let on_homeland = if has_v5_meta {
                                    state.scenario.is_state_core_for(u_si, init_owner)
                                } else {
                                    state.scenario.provinces[up].initial_owner == init_owner
                                };
                                if on_homeland
                                    || nation_faction(state.controllers[up], true) != init_fac
                                    || state.prov_encircled[up]
                                {
                                    u.alive = false;
                                    u.target_prov = None;
                                }
                            }
                        }
                    } else if i == 0 && has_v5_meta {
                        // Poland capitulated: apply historical Molotov-Ribbentrop Partition (Eastern Poland -> SOV if M-R active!)
                        // or transfer all remaining POL/DNZ provinces to captor, and disband trapped POL-homeland ALM units!
                        let vp_before = state.faction_vp_held();
                        let hubs_before = state.faction_hubs_held();
                        let mr_partition = state.major_mech.molotov_ribbentrop_done && !state.diplomacy.at_war[0][2];
                        let warsaw_x = state.scenario.provinces[cp as usize].centroid_x;
                        for p in &state.scenario.provinces {
                            let si = p.state_local_id as usize;
                            if matches!(state.scenario.state_owner_tag_real(si), Some(t) if t == *b"POL" || t == *b"DNZ") {
                                if mr_partition && p.centroid_x > warsaw_x + 18.0 {
                                    state.controllers[p.local_id as usize] = NATION_SOV;
                                } else if nation_faction(state.controllers[p.local_id as usize], true) == FACTION_ALLIES {
                                    state.controllers[p.local_id as usize] = ctrl;
                                }
                            }
                        }
                        for u in &mut state.units {
                            if u.alive && u.country == NATION_ALM {
                                let u_si = state.scenario.provinces[u.prov as usize].state_local_id as usize;
                                if matches!(state.scenario.state_owner_tag_real(u_si), Some(t) if t == *b"POL" || t == *b"DNZ") {
                                    u.alive = false;
                                    u.target_prov = None;
                                }
                            } else if mr_partition
                                && u.alive
                                && nation_faction(u.country, true) == FACTION_AXIS
                                && state.controllers[u.prov as usize] == NATION_SOV
                            {
                                // Historical M-R withdrawal: pull Axis units back west of the Bug River (Warsaw)!
                                u.prov = cp;
                                u.target_prov = None;
                                u.move_progress = 0.0;
                            }
                        }
                        state.supply_dirty = true;
                        state.supply_dirty_mask = 0b111;
                        Self::reanchor_scripted_delta(state, vp_before, hubs_before);
                    }
                    // Special historical outcomes: Fall of France -> Vichy Armistice + Gold Seizure!
                    if i == 1 {
                        if has_v5_meta {
                            // Armistice transfers remaining metropolitan core France to Axis/Vichy (overseas colonies remain Free France!)
                            let vp_before = state.faction_vp_held();
                            let hubs_before = state.faction_hubs_held();
                            for p in &state.scenario.provinces {
                                let si = p.state_local_id as usize;
                                if state.scenario.is_state_core_for(si, NATION_FRA)
                                    && nation_faction(state.controllers[p.local_id as usize], true) == FACTION_ALLIES
                                {
                                    state.controllers[p.local_id as usize] = ctrl;
                                }
                            }
                            // Dunkirk evacuation: relocate Allied expeditionaries caught on armistice-flipped French tiles to London!
                            if let Some(london) = state.diplomacy.nation_cap_prov[NATION_ENG as usize] {
                                if nation_faction(state.controllers[london as usize], true) == FACTION_ALLIES {
                                    for u in &mut state.units {
                                        if u.alive
                                            && u.country != NATION_FRA
                                            && nation_faction(u.country, true) == FACTION_ALLIES
                                            && nation_faction(state.controllers[u.prov as usize], true) != FACTION_ALLIES
                                        {
                                            u.prov = london;
                                            u.target_prov = None;
                                            u.move_progress = 0.0;
                                            u.retreating = false;
                                            u.org *= 0.55;
                                            u.hp = (u.hp * 0.85).max(1.0);
                                        }
                                    }
                                }
                            }
                            state.supply_dirty = true;
                            state.supply_dirty_mask = 0b111;
                            Self::reanchor_scripted_delta(state, vp_before, hubs_before);
                        }
                        state.major_mech.vichy_formed = true;
                        state.major_mech.gold_seize_avail = state.major_mech.gold_seize_avail.saturating_add(1);
                        state.major_mech.italy_bop = (state.major_mech.italy_bop + 0.15).min(1.0);
                    } else if i == 0 {
                        state.major_mech.gold_seize_avail = state.major_mech.gold_seize_avail.saturating_add(1);
                    } else if i == 2 {
                        state.major_mech.italy_bop = -0.85;
                    }
                    // Transfer real equipment booty into captor's sticky stockpiles!
                    let captor = ctrl as usize;
                    if captor < state.num_nations {
                        state.sticky_prod[captor].stockpiles_ic[crate::designer::EQ_INF] += 18_000.0;
                        state.sticky_prod[captor].stockpiles_ic[crate::designer::EQ_LTANK] += 8_000.0;
                    }
                }
            }
        }

        // 4b. Full Coalition Minor Capitulation Checks for `NATION_AXM` and `NATION_ALM` (core-VP >= 80%!)
        if is_8n && state.scenario.v5_meta.is_some() {
            for &coal_nat in &[NATION_AXM, NATION_ALM] {
                let ni = coal_nat as usize;
                let cfac = nation_faction(coal_nat, true);
                if state.diplomacy.nation_capitulated[ni] {
                    // Liberate if coalition recaptures >= 35% of its core VPs!
                    let (mut tot, mut held) = (0.0f32, 0.0f32);
                    for p in &state.scenario.provinces {
                        if p.vp > 0 && state.scenario.is_state_core_for(p.state_local_id as usize, coal_nat) {
                            tot += p.vp as f32;
                            if nation_faction(state.controllers[p.local_id as usize], true) == cfac {
                                held += p.vp as f32;
                            }
                        }
                    }
                    if tot > 1.0 && (held / tot) >= 0.35 {
                        state.diplomacy.nation_capitulated[ni] = false;
                        state.diplomacy.nation_liberated[ni] = true;
                    }
                } else {
                    // Do NOT prematurely capitulate all of `NATION_ALM` while Norway/Benelux/Balkans are still neutral!
                    if coal_nat == NATION_ALM
                        && !(state.major_mech.weserubung_done
                            && state.major_mech.benelux_done
                            && state.major_mech.balkans_done)
                    {
                        continue;
                    }
                    let (mut tot, mut lost) = (0.0f32, 0.0f32);
                    for p in &state.scenario.provinces {
                        if p.vp > 0
                            && state.controllers[p.local_id as usize] != COUNTRY_NEUTRAL
                            && state.scenario.is_state_core_for(p.state_local_id as usize, coal_nat)
                        {
                            tot += p.vp as f32;
                            if nation_faction(state.controllers[p.local_id as usize], true) != cfac {
                                lost += p.vp as f32;
                            }
                        }
                    }
                    if tot > 1.0 && (lost / tot) >= 0.80 {
                        state.diplomacy.nation_capitulated[ni] = true;
                        state.diplomacy.nation_ever_capitulated[ni] = true;
                        for u in &mut state.units {
                            if u.alive && u.country == coal_nat {
                                let up = u.prov as usize;
                                if state.scenario.is_state_core_for(state.scenario.provinces[up].state_local_id as usize, coal_nat)
                                    || nation_faction(state.controllers[up], true) != cfac
                                    || state.prov_encircled[up]
                                {
                                    u.alive = false;
                                    u.target_prov = None;
                                }
                            }
                        }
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
        for i in 0..MAX_NATIONS {
            if self.nation_capitulated[i] {
                wbits |= 1u64 << (24 + i);
            }
            if self.nation_entered_war[i] {
                wbits |= 1u64 << (32 + i);
            }
            if self.nation_liberated[i] {
                wbits |= 1u64 << (40 + i);
            }
        }
        h ^= wbits;
        h.wrapping_mul(PRIME)
    }
}
