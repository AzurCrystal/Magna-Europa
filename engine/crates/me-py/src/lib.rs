use me_core::*;
use me_sim::{
    battleplan::TheaterDirective,
    bot,
    economy::{
        compute_macro_archetype_policy, write_macro_action_masks, write_macro_features,
        write_macro_features_v5, MACRO_FEAT_DIM, MACRO_FEAT_DIM_V5,
    },
    grand_systems::{
        GrandSystemsState, MACRO_CONT_DIM, NUM_DECISIONS, NUM_FOCUSES, NUM_PROD_LINES, NUM_TECHS,
    },
    SimState, PROV_FEAT_DIM, UNIT_FEAT_DIM,
};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadwriteArray2, PyReadwriteArray3, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use serde::Deserialize;
use std::fs;
use std::sync::Arc;

#[derive(Debug, Deserialize)]
struct EaiDemoUnitIn {
    country: u8,
    is_armor: bool,
    is_motorized: bool,
    loc: u16,
    org: f32,
    hp: f32,
    move_progress: f32,
    strat_redeploy: bool,
    dig_in: f32,
    supply_grace: f32,
    path: Vec<u16>,
}

#[derive(Debug, Deserialize)]
struct EaiDemoSnapshotIn {
    controllers: Vec<u8>,
    units: Vec<EaiDemoUnitIn>,
}

#[derive(Debug, Deserialize)]
struct EaiDemoBundleIn {
    snapshots: Vec<EaiDemoSnapshotIn>,
}

#[pyclass]
pub struct MeVecEnv {
    scenario: Arc<TheaterScenario>,
    envs: Vec<SimState>,
    step_hours: u32,
    domain_randomize: bool,
    seed_counter: u64,
}

#[pymethods]
impl MeVecEnv {
    #[new]
    #[pyo3(signature = (scenario_path, num_envs=32, step_hours=6, seed=42, domain_randomize=true))]
    fn new(
        scenario_path: &str,
        num_envs: usize,
        step_hours: u32,
        seed: u64,
        domain_randomize: bool,
    ) -> PyResult<Self> {
        let bytes = fs::read(scenario_path).map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!("Failed reading {}: {}", scenario_path, e))
        })?;
        let sc = TheaterScenario::from_bytes(&bytes).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Failed deserializing scenario: {}", e))
        })?;
        let scenario = Arc::new(sc);
        let envs: Vec<SimState> = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                let mut s = SimState::new(scenario.clone(), seed + i as u64 * 1009);
                s.reset(seed + i as u64 * 1009, domain_randomize);
                s
            })
            .collect();

        Ok(Self {
            scenario,
            envs,
            step_hours,
            domain_randomize,
            seed_counter: seed + (num_envs as u64) * 1009,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }
    #[getter]
    fn num_provs(&self) -> usize {
        self.scenario.provinces.len()
    }
    #[getter]
    fn num_states(&self) -> usize {
        self.scenario.states.len()
    }
    #[getter]
    fn num_units(&self) -> usize {
        self.scenario.initial_units.len()
    }
    #[getter]
    fn max_degree(&self) -> usize {
        self.scenario.max_degree as usize
    }
    #[getter]
    fn prov_feat_dim(&self) -> usize {
        PROV_FEAT_DIM
    }
    #[getter]
    fn unit_feat_dim(&self) -> usize {
        UNIT_FEAT_DIM
    }

    #[getter]
    fn num_regions(&self) -> usize {
        self.scenario.regions.len()
    }
    #[getter]
    fn max_days(&self) -> u16 {
        self.scenario.max_days
    }
    #[getter]
    fn step_hours(&self) -> u32 {
        self.step_hours
    }
    #[getter]
    fn macro_feat_dim(&self) -> usize {
        MACRO_FEAT_DIM
    }
    #[getter]
    fn macro_feat_dim_v5(&self) -> usize {
        MACRO_FEAT_DIM_V5
    }
    #[getter]
    fn is_8nation(&self) -> bool {
        self.scenario.is_8nation()
    }
    #[getter]
    fn num_nations(&self) -> usize {
        self.scenario.num_nations()
    }
    #[getter]
    fn macro_cont_dim(&self) -> usize {
        MACRO_CONT_DIM
    }
    #[getter]
    fn num_focuses(&self) -> usize {
        NUM_FOCUSES
    }
    #[getter]
    fn num_techs(&self) -> usize {
        NUM_TECHS
    }
    #[getter]
    fn num_decisions(&self) -> usize {
        NUM_DECISIONS
    }

    /// Return static graph tensors once at startup for PyTorch GNN/Spatial-CNN construction.
    fn get_graph_tensors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let n = self.scenario.provinces.len();
        let e_cnt = self.scenario.edges.len();
        let d = self.scenario.max_degree as usize;

        let mut src = Vec::with_capacity(e_cnt);
        let mut dst = Vec::with_capacity(e_cnt);
        let mut e_attr = Vec::with_capacity(e_cnt * 4);
        let mut nb_table = vec![-1i64; n * d];
        let mut nb_attr = vec![0.0f32; n * d * 4];
        let mut prov_state = vec![0i64; n];
        let mut prov_region = vec![0i64; n];
        let mut prov_static = vec![0.0f32; n * 4];
        let mut prov_xy = vec![0.0f32; n * 2];
        let mut prov_tz = vec![0i32; n];

        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for p in &self.scenario.provinces {
            min_x = min_x.min(p.centroid_x);
            max_x = max_x.max(p.centroid_x);
            min_y = min_y.min(p.centroid_y);
            max_y = max_y.max(p.centroid_y);
        }
        let span_x = (max_x - min_x).max(1.0);
        let span_y = (max_y - min_y).max(1.0);

        for (i, p) in self.scenario.provinces.iter().enumerate() {
            prov_state[i] = p.state_local_id as i64;
            prov_region[i] = p.region_local_id as i64;
            let tdef = &self.scenario.terrains[p.terrain as usize];
            prov_static[i * 4] = (p.vp as f32 / 100.0).min(1.5);
            prov_static[i * 4 + 1] = if p.is_supply_hub { 1.0 } else { 0.0 };
            prov_static[i * 4 + 2] = tdef.attack_modifier;
            prov_static[i * 4 + 3] = (tdef.movement_cost - 1.0).clamp(0.0, 2.0);
            prov_xy[i * 2] = (p.centroid_x - min_x) / span_x;
            prov_xy[i * 2 + 1] = (p.centroid_y - min_y) / span_y;
            prov_tz[i] = (((p.centroid_x - 1900.0) / 360.0).round() as i32).clamp(-1, 2);

            let nbs = self.scenario.neighbors(i as u16);
            for (k, e) in nbs.iter().enumerate() {
                let d_norm = (e.distance_km / 60.0).min(2.0);
                let r_norm = (e.river as u8) as f32 / 2.0;
                let rail_norm = e.railway_level as f32 / 5.0;
                let strait = if e.is_strait { 1.0 } else { 0.0 };

                src.push(i as i64);
                dst.push(e.to as i64);
                e_attr.push(d_norm);
                e_attr.push(r_norm);
                e_attr.push(rail_norm);
                e_attr.push(strait);

                if k < d {
                    nb_table[i * d + k] = e.to as i64;
                    let ab = (i * d + k) * 4;
                    nb_attr[ab] = d_norm;
                    nb_attr[ab + 1] = r_norm;
                    nb_attr[ab + 2] = rail_norm;
                    nb_attr[ab + 3] = strait;
                }
            }
        }

        let dict = PyDict::new(py);
        dict.set_item("edge_index", PyArray2::from_vec2(py, &[src, dst])?)?;
        dict.set_item(
            "edge_attr",
            PyArray1::from_vec(py, e_attr).reshape([e_cnt, 4])?,
        )?;
        dict.set_item(
            "neighbor_table",
            PyArray1::from_vec(py, nb_table).reshape([n, d])?,
        )?;
        dict.set_item(
            "neighbor_attr",
            PyArray1::from_vec(py, nb_attr).reshape([n, d, 4])?,
        )?;
        dict.set_item("prov_state", PyArray1::from_vec(py, prov_state))?;
        dict.set_item("prov_region", PyArray1::from_vec(py, prov_region))?;
        dict.set_item(
            "prov_static",
            PyArray1::from_vec(py, prov_static).reshape([n, 4])?,
        )?;
        dict.set_item(
            "prov_xy",
            PyArray1::from_vec(py, prov_xy).reshape([n, 2])?,
        )?;
        dict.set_item("prov_tz", PyArray1::from_vec(py, prov_tz))?;
        Ok(dict)
    }

    #[pyo3(signature = (doctrine_ger=0, doctrine_pol=0))]
    fn reset_all(&mut self, doctrine_ger: u8, doctrine_pol: u8) {
        let base_seed = self.seed_counter;
        self.seed_counter += self.envs.len() as u64 * 17;
        let dr = self.domain_randomize;
        self.envs.par_iter_mut().enumerate().for_each(|(i, env)| {
            env.doctrine_mode[0] = doctrine_ger.min(1);
            env.doctrine_mode[1] = doctrine_pol.min(1);
            env.reset(base_seed + i as u64 * 17, dr);
        });
    }

    /// Reset a contiguous subset `[start..end)` of envs in parallel (enables unified single-MeVecEnv staggered horizons!).
    #[pyo3(signature = (start, end, doctrine_ger=0, doctrine_pol=0))]
    fn reset_range(&mut self, start: usize, end: usize, doctrine_ger: u8, doctrine_pol: u8) {
        let s = start.min(self.envs.len());
        let e = end.min(self.envs.len());
        if s >= e {
            return;
        }
        let base_seed = self.seed_counter;
        self.seed_counter += (e - s) as u64 * 17;
        let dr = self.domain_randomize;
        self.envs[s..e].par_iter_mut().enumerate().for_each(|(i, env)| {
            let mb = env.micro_budget;
            let rlm = env.rl_controlled_mask;
            env.doctrine_mode[0] = doctrine_ger.min(1);
            env.doctrine_mode[1] = doctrine_pol.min(1);
            env.reset(base_seed + i as u64 * 17, dr);
            env.micro_budget = mb;
            env.rl_controlled_mask = rlm;
        });
    }

    /// Set the bitmask of RL-controlled nations across all envs (`0xFF` = all 8 RL, `0b111` = 3-faction RL).
    fn set_rl_controlled_mask(&mut self, mask: u8) {
        for env in &mut self.envs {
            env.set_rl_controlled_mask(mask);
        }
    }

    /// Set per-env, per-nation micro_budget `[B, N]` (`1.0` = Full-Micro, `0.05..0.30` = Human-APM + Battleplan).
    fn set_micro_budget_all<'py>(&mut self, budgets: PyReadonlyArray2<'py, f32>) -> PyResult<()> {
        let shape = budgets.shape();
        let b = self.envs.len();
        if shape.len() != 2 || shape[0] != b {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Expected budgets shape [{}, N]",
                b
            )));
        }
        let ncols = shape[1];
        let s = budgets.as_slice()?;
        for (i, env) in self.envs.iter_mut().enumerate() {
            let row = &s[i * ncols..(i + 1) * ncols];
            for c in 0..ncols.min(MAX_NATIONS) {
                env.micro_budget[c] = row[c].clamp(0.0, 1.0);
            }
        }
        Ok(())
    }

    /// Extract batched strict-FoW Actor + privileged Critic + per-unit tensors in parallel across CPU cores.
    fn get_obs<'py>(&self, py: Python<'py>, country: u8) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let n = self.scenario.provinces.len();
        let u = self.scenario.initial_units.len();
        let act_dim = self.scenario.max_degree as usize + 1;

        let mut actor_prov = vec![0.0f32; b * n * PROV_FEAT_DIM];
        let mut critic_prov = vec![0.0f32; b * n * PROV_FEAT_DIM];
        let mut unit_feats = vec![0.0f32; b * u * UNIT_FEAT_DIM];
        let mut unit_provs = vec![0i32; b * u];
        let mut unit_target_slot = vec![0u8; b * u];
        let mut unit_alive = vec![0u8; b * u];
        let mut action_mask = vec![0u8; b * u * act_dim];

        actor_prov
            .par_chunks_mut(n * PROV_FEAT_DIM)
            .zip(critic_prov.par_chunks_mut(n * PROV_FEAT_DIM))
            .zip(unit_feats.par_chunks_mut(u * UNIT_FEAT_DIM))
            .zip(unit_provs.par_chunks_mut(u))
            .zip(unit_target_slot.par_chunks_mut(u))
            .zip(unit_alive.par_chunks_mut(u))
            .zip(action_mask.par_chunks_mut(u * act_dim))
            .enumerate()
            .for_each(|(i, ((((((ap, cp), uf), up), ut), ua), am))| {
                let env = &self.envs[i];
                env.write_actor_prov_features(country, ap);
                env.write_critic_full_prov_features(country, cp);
                env.write_unit_obs(country, uf, up, ut, ua, am);
            });

        pack_obs_dict(
            py,
            b,
            n,
            u,
            act_dim,
            actor_prov,
            critic_prov,
            unit_feats,
            unit_provs,
            unit_target_slot,
            unit_alive,
            action_mask,
        )
    }

    /// Single-pass fused dual-country observation extraction `[2*B, ...]` (first B = GER, second B = POL).
    /// Eliminates Python-side `torch.cat` copies and doubles Rayon parallelism in Dual-Side Self-Play!
    fn get_obs_both<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let b2 = b * 2;
        let n = self.scenario.provinces.len();
        let u = self.scenario.initial_units.len();
        let act_dim = self.scenario.max_degree as usize + 1;

        let mut actor_prov = vec![0.0f32; b2 * n * PROV_FEAT_DIM];
        let mut critic_prov = vec![0.0f32; b2 * n * PROV_FEAT_DIM];
        let mut unit_feats = vec![0.0f32; b2 * u * UNIT_FEAT_DIM];
        let mut unit_provs = vec![0i32; b2 * u];
        let mut unit_target_slot = vec![0u8; b2 * u];
        let mut unit_alive = vec![0u8; b2 * u];
        let mut action_mask = vec![0u8; b2 * u * act_dim];

        actor_prov
            .par_chunks_mut(n * PROV_FEAT_DIM)
            .zip(critic_prov.par_chunks_mut(n * PROV_FEAT_DIM))
            .zip(unit_feats.par_chunks_mut(u * UNIT_FEAT_DIM))
            .zip(unit_provs.par_chunks_mut(u))
            .zip(unit_target_slot.par_chunks_mut(u))
            .zip(unit_alive.par_chunks_mut(u))
            .zip(action_mask.par_chunks_mut(u * act_dim))
            .enumerate()
            .for_each(|(idx, ((((((ap, cp), uf), up), ut), ua), am))| {
                let country = if idx < b { COUNTRY_GER } else { COUNTRY_POL };
                let env_i = if idx < b { idx } else { idx - b };
                let env = &self.envs[env_i];
                env.write_actor_prov_features(country, ap);
                env.write_critic_full_prov_features(country, cp);
                env.write_unit_obs(country, uf, up, ut, ua, am);
            });

        pack_obs_dict(
            py,
            b2,
            n,
            u,
            act_dim,
            actor_prov,
            critic_prov,
            unit_feats,
            unit_provs,
            unit_target_slot,
            unit_alive,
            action_mask,
        )
    }

    /// Ultra-compact dynamic state snapshot (~2.5 MB for 128 envs vs 76.4 MB full obs — 30x smaller!)
    /// Releases the Python GIL during Rayon extraction; GPU builds exact Actor+Critic+Unit tensors in <0.2ms!
    fn get_compact_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        pack_compact_from_sims(py, &self.scenario, &self.envs)
    }

    /// V5 8-Nation / 3-Faction Ultra-Compact Snapshot (exports all 3 coalition FogTrackers,
    /// `reg_air_weather [B, R, 3]` incl. `comintern_air_sup`, `nation_flags [B, 8]`, & unit tensors!).
    fn get_compact_state_v5<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        pack_compact_v5_from_sims(py, &self.scenario, &self.envs)
    }

    /// Replay real Magna Europa + Expert AI (`ME EAI`) saves inside `SimState` to extract exact
    /// strict-FoW compact states + real EAI dense action targets (`actions_ger`, `actions_pol`)
    /// at the exact `step_hours` cadence for EAI-guided BC & RL distillation!
    #[pyo3(signature = (demo_json_path, steps_per_snap=6, augment=4))]
    fn extract_eai_demo_batch<'py>(
        &self,
        py: Python<'py>,
        demo_json_path: &str,
        steps_per_snap: usize,
        augment: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let raw = fs::read_to_string(demo_json_path).map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!("reading {}: {}", demo_json_path, e))
        })?;
        let bundle: EaiDemoBundleIn = serde_json::from_str(&raw).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("parsing {}: {}", demo_json_path, e))
        })?;
        let sc = &self.scenario;
        let n = sc.provinces.len();
        let u_cap = sc.initial_units.len();
        let step_h = self.step_hours;

        // Best matching scenario template IDs per (country, armor/mot/inf)
        let find_tid = |cid: u8, is_arm: bool, is_mot: bool| -> u16 {
            sc.templates
                .iter()
                .position(|t| t.country == cid && t.is_armor == is_arm && t.is_motorized == is_mot)
                .or_else(|| sc.templates.iter().position(|t| t.country == cid && t.is_armor == is_arm))
                .or_else(|| sc.templates.iter().position(|t| t.country == cid))
                .unwrap_or(0) as u16
        };

        let (sims_out, acts_ger, acts_pol, move_cnt, active_cnt) = py.allow_threads(|| {
            let mut sims_out: Vec<SimState> = Vec::new();
            let mut acts_ger: Vec<u8> = Vec::new();
            let mut acts_pol: Vec<u8> = Vec::new();
            let mut move_cnt: usize = 0;
            let mut active_cnt: usize = 0;

            for (si, snap) in bundle.snapshots.iter().enumerate() {
                if snap.controllers.len() != n {
                    continue;
                }
                for aug in 0..augment.max(1) {
                    let seed = 900_000 + (si as u64) * 997 + (aug as u64) * 37;
                    let mut sim = SimState::new(sc.clone(), seed);
                    sim.reset(seed, aug > 0);
                    sim.controllers.copy_from_slice(&snap.controllers);

                    // Country-aligned slot pools so unit slots preserve fixed side ownership (v6 active-unit compaction!)
                    let ger_slots: Vec<usize> = sc
                        .initial_units
                        .iter()
                        .enumerate()
                        .filter(|(_, u)| u.country == COUNTRY_GER)
                        .map(|(i, _)| i)
                        .collect();
                    let pol_slots: Vec<usize> = sc
                        .initial_units
                        .iter()
                        .enumerate()
                        .filter(|(_, u)| u.country == COUNTRY_POL)
                        .map(|(i, _)| i)
                        .collect();

                    for u in &mut sim.units {
                        u.alive = false;
                        u.target_prov = None;
                        u.retreating = false;
                    }
                    let mut unit_paths: Vec<Vec<u16>> = vec![Vec::new(); u_cap];
                    for (side_cid, slots) in [(COUNTRY_GER, &ger_slots), (COUNTRY_POL, &pol_slots)] {
                        let mut order: Vec<usize> = snap
                            .units
                            .iter()
                            .enumerate()
                            .filter(|(_, eu)| eu.country == side_cid)
                            .map(|(i, _)| i)
                            .collect();
                        // Prioritize units with active Expert AI movement/attack orders so no maneuver is dropped
                        order.sort_by_key(|&idx| if snap.units[idx].path.is_empty() { 1u8 } else { 0u8 });
                        let take_n = order.len().min(slots.len());
                        for k in 0..take_n {
                            let slot = slots[k];
                            let eu = &snap.units[order[k]];
                            if (eu.loc as usize) >= n {
                                continue;
                            }
                            let tid = find_tid(eu.country, eu.is_armor, eu.is_motorized);
                            let t = &sc.templates[tid as usize];
                            let u = &mut sim.units[slot];
                            u.country = side_cid;
                            u.template_id = tid;
                            u.prov = eu.loc;
                            u.org = eu.org.clamp(1.0, t.max_org);
                            u.hp = eu.hp.clamp(5.0, t.max_hp);
                            u.move_progress = eu.move_progress.clamp(0.0, 0.99);
                            u.strat_redeploy = eu.strat_redeploy;
                            u.entrenchment = eu.dig_in.clamp(0.0, t.max_entrenchment);
                            u.supply_grace_hours = eu.supply_grace.clamp(0.0, 108.0);
                            u.alive = true;
                            unit_paths[slot] = eu.path.clone();
                        }
                    }
                    sim.supply_dirty = true;
                    sim.refresh_supply();
                    sim.refresh_fog();

                    for _step in 0..steps_per_snap.max(1) {
                        let mut ag = vec![0u8; u_cap];
                        let mut ap = vec![0u8; u_cap];
                        for uid in 0..u_cap {
                            let u = &sim.units[uid];
                            if !u.alive || u.retreating {
                                continue;
                            }
                            active_cnt += 1;
                            // Advance path pointer if unit already reached the front hop
                            while unit_paths[uid].first().copied() == Some(u.prov) {
                                unit_paths[uid].remove(0);
                            }
                            let mut desired_slot = 0u8;
                            if let Some(&nxt) = unit_paths[uid].first() {
                                if sim.controllers[nxt as usize] != COUNTRY_NEUTRAL {
                                    if let Some(k) = sc.neighbors(u.prov).iter().position(|e| e.to == nxt) {
                                        desired_slot = (k + 1) as u8;
                                    }
                                }
                            }
                            if desired_slot > 0 {
                                move_cnt += 1;
                            }
                            if u.country == COUNTRY_GER {
                                ag[uid] = desired_slot;
                            } else if u.country == COUNTRY_POL {
                                ap[uid] = desired_slot;
                            }
                        }

                        sims_out.push(sim.clone());
                        acts_ger.extend_from_slice(&ag);
                        acts_pol.extend_from_slice(&ap);

                        sim.apply_dense_actions(COUNTRY_GER, &ag);
                        sim.apply_dense_actions(COUNTRY_POL, &ap);
                        sim.done = false;
                        sim.step_hours(step_h);
                    }
                }
            }
            (sims_out, acts_ger, acts_pol, move_cnt, active_cnt)
        });

        let k = sims_out.len();
        let compact = pack_compact_from_sims(py, sc, &sims_out)?;
        let out = PyDict::new(py);
        out.set_item("compact", compact)?;
        out.set_item("actions_ger", PyArray1::from_vec(py, acts_ger).reshape([k, u_cap])?)?;
        out.set_item("actions_pol", PyArray1::from_vec(py, acts_pol).reshape([k, u_cap])?)?;
        out.set_item("num_frames", k)?;
        out.set_item("move_actions", move_cnt)?;
        out.set_item("active_units", active_cnt)?;
        Ok(out)
    }

    /// Compute strict-FoW heuristic bot dense actions `[B, U]` in parallel (used for fast BC warm-start).
    fn get_bot_actions<'py>(&self, py: Python<'py>, country: u8) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let b = self.envs.len();
        let u = self.scenario.initial_units.len();
        let acts = py.allow_threads(|| {
            let mut acts = vec![0u8; b * u];
            acts.par_chunks_mut(u).enumerate().for_each(|(i, out)| {
                let env = &self.envs[i];
                for (uid, unit) in env.units.iter().enumerate() {
                    if !unit.alive || unit.country != country || unit.retreating {
                        out[uid] = 0;
                        continue;
                    }
                    let mut slot = 0u8;
                    if let Some(tp) = unit.target_prov {
                        if let Some(k) = env
                            .scenario
                            .neighbors(unit.prov)
                            .iter()
                            .position(|e| e.to == tp)
                        {
                            slot = (k + 1) as u8;
                        }
                    }
                    out[uid] = slot;
                }
                for cmd in bot::compute_heuristic_commands(env, country) {
                    match cmd {
                        me_core::protocol::PlayerCommand::MoveUnit {
                            unit_id,
                            target_prov,
                        }
                        | me_core::protocol::PlayerCommand::StratRedeployUnit {
                            unit_id,
                            target_prov,
                        } => {
                            let uid = unit_id as usize;
                            if uid < u {
                                let prov = env.units[uid].prov;
                                if let Some(k) = env
                                    .scenario
                                    .neighbors(prov)
                                    .iter()
                                    .position(|e| e.to == target_prov)
                                {
                                    out[uid] = (k + 1) as u8;
                                }
                            }
                        }
                        me_core::protocol::PlayerCommand::HaltUnit { unit_id } => {
                            let uid = unit_id as usize;
                            if uid < u {
                                out[uid] = 0;
                            }
                        }
                        _ => {}
                    }
                }
            });
            acts
        });

        Ok(PyArray1::from_vec(py, acts).reshape([b, u])?)
    }

    /// Step all environments in parallel with RL actions for BOTH Germany and Poland (Self-Play).
    /// Auto-resets finished episodes and returns terminal stats.
    fn step_both<'py>(
        &mut self,
        py: Python<'py>,
        actions_ger: PyReadonlyArray2<'py, u8>,
        actions_pol: PyReadonlyArray2<'py, u8>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let u = self.scenario.initial_units.len();
        let ag = actions_ger.as_slice()?;
        let ap = actions_pol.as_slice()?;
        if ag.len() != b * u || ap.len() != b * u {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Expected action shape [{}, {}]",
                b, u
            )));
        }

        let step_h = self.step_hours;
        let dr = self.domain_randomize;
        let base_seed = self.seed_counter;
        self.seed_counter += b as u64 * 31;

        let results: Vec<(f32, f32, u8, i8, f32, u16, u16, u16)> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    let s = i * u;
                    env.apply_dense_actions(COUNTRY_GER, &ag[s..s + u]);
                    env.apply_dense_actions(COUNTRY_POL, &ap[s..s + u]);
                    let sr = env.step_hours(step_h);
                    let mut pol_vp_ratio = 0.0f32;
                    let mut ger_enc = 0u16;
                    let mut pol_enc = 0u16;
                    let mut ep_days = (env.hour / 24) as u16;
                    let win_code: i8 = match sr.winner {
                        Some(COUNTRY_GER) => 0,
                        Some(COUNTRY_POL) => 1,
                        _ => -1,
                    };
                    if sr.done {
                        let (_, pvp) = env.vp_held();
                        pol_vp_ratio = pvp / env.pol_initial_vp;
                        ger_enc = env.ger_encircled_kills;
                        pol_enc = env.pol_encircled_kills;
                        ep_days = (env.hour / 24) as u16;
                        // Alternate Tryhard (0) and Historical (1) mode during self-play
                        let mode_pol = ((base_seed + i as u64) % 2) as u8;
                        env.doctrine_mode[0] = 0;
                        env.doctrine_mode[1] = mode_pol;
                        env.reset(base_seed + i as u64 * 31, dr);
                    }
                    (
                        sr.ger_reward,
                        sr.pol_reward,
                        if sr.done { 1 } else { 0 },
                        win_code,
                        pol_vp_ratio,
                        ger_enc,
                        pol_enc,
                        ep_days,
                    )
                })
                .collect()
        });

        pack_step_dict(py, results)
    }

    /// Step all environments where `rl_country` uses RL actions and opponent uses the Rust Fog-of-War heuristic bot.
    fn step_vs_bot<'py>(
        &mut self,
        py: Python<'py>,
        rl_country: u8,
        actions_rl: PyReadonlyArray2<'py, u8>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let u = self.scenario.initial_units.len();
        let ar = actions_rl.as_slice()?;
        if ar.len() != b * u {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Expected action shape [{}, {}]",
                b, u
            )));
        }

        let bot_country = 1 - rl_country;
        let step_h = self.step_hours;
        let dr = self.domain_randomize;
        let base_seed = self.seed_counter;
        self.seed_counter += b as u64 * 31;

        let results: Vec<(f32, f32, u8, i8, f32, u16, u16, u16)> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    let s = i * u;
                    let bot_cmds = bot::compute_heuristic_commands(env, bot_country);
                    env.apply_commands(&bot_cmds);
                    env.apply_dense_actions(rl_country, &ar[s..s + u]);
                    let sr = env.step_hours(step_h);
                    let mut pol_vp_ratio = 0.0f32;
                    let mut ger_enc = 0u16;
                    let mut pol_enc = 0u16;
                    let mut ep_days = (env.hour / 24) as u16;
                    let win_code: i8 = match sr.winner {
                        Some(COUNTRY_GER) => 0,
                        Some(COUNTRY_POL) => 1,
                        _ => -1,
                    };
                    if sr.done {
                        let (_, pvp) = env.vp_held();
                        pol_vp_ratio = pvp / env.pol_initial_vp;
                        ger_enc = env.ger_encircled_kills;
                        pol_enc = env.pol_encircled_kills;
                        ep_days = (env.hour / 24) as u16;
                        env.reset(base_seed + i as u64 * 31, dr);
                    }
                    (
                        sr.ger_reward,
                        sr.pol_reward,
                        if sr.done { 1 } else { 0 },
                        win_code,
                        pol_vp_ratio,
                        ger_enc,
                        pol_enc,
                        ep_days,
                    )
                })
                .collect()
        });

        pack_step_dict(py, results)
    }

    /// Extract 32-dim Macro Grand Strategy + Fog-of-War Opponent Intelligence Ledger `[B, 32]` for `country`.
    fn get_macro_obs<'py>(&self, py: Python<'py>, country: u8) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let b = self.envs.len();
        let data = py.allow_threads(|| {
            let mut out = vec![0.0f32; b * MACRO_FEAT_DIM];
            out.par_chunks_mut(MACRO_FEAT_DIM).enumerate().for_each(|(i, dst)| {
                write_macro_features(&self.envs[i], country, dst);
            });
            out
        });
        Ok(PyArray1::from_vec(py, data).reshape([b, MACRO_FEAT_DIM])?)
    }

    /// Extract fused dual-country 128-dim Macro + Intel Ledger `[2*B, 128]` (first B = Side0, next B = Side1).
    fn get_macro_obs_both<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let b = self.envs.len();
        let data = py.allow_threads(|| {
            let mut out = vec![0.0f32; 2 * b * MACRO_FEAT_DIM];
            out.par_chunks_mut(MACRO_FEAT_DIM).enumerate().for_each(|(idx, dst)| {
                let c = if idx < b { COUNTRY_GER } else { COUNTRY_POL };
                let ei = if idx < b { idx } else { idx - b };
                write_macro_features(&self.envs[ei], c, dst);
            });
            out
        });
        Ok(PyArray1::from_vec(py, data).reshape([2 * b, MACRO_FEAT_DIM])?)
    }

    /// V5 Fused All-Nation 160-dim Macro + Allied Ledger + Dual-Opponent Fog Intel `[N*B, 160]`!
    /// Slice `c*B .. (c+1)*B` corresponds to nation `c in 0..num_nations` across all `B` envs.
    fn get_macro_obs_all<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let b = self.envs.len();
        let nn = self.scenario.num_nations();
        let data = py.allow_threads(|| {
            let mut out = vec![0.0f32; nn * b * MACRO_FEAT_DIM_V5];
            out.par_chunks_mut(MACRO_FEAT_DIM_V5).enumerate().for_each(|(idx, dst)| {
                let c = (idx / b) as CountryId;
                let ei = idx % b;
                write_macro_features_v5(&self.envs[ei], c, dst);
            });
            out
        });
        Ok(PyArray1::from_vec(py, data).reshape([nn * b, MACRO_FEAT_DIM_V5])?)
    }

    /// V5 All-Nation discrete action masks (`focus_mask [N*B, 32]`, `tech_mask [N*B, 40]`,
    /// `decision_mask [N*B, 19]`) plus `[B, N]` `active_mask` and `at_war_mask`!
    fn get_macro_masks_all<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let nn = self.scenario.num_nations();
        let (f_m, t_m, d_m, act_m, war_m) = py.allow_threads(|| {
            let mut fm = vec![0u8; nn * b * NUM_FOCUSES];
            let mut tm = vec![0u8; nn * b * NUM_TECHS];
            let mut dm = vec![0u8; nn * b * NUM_DECISIONS];
            fm.par_chunks_mut(NUM_FOCUSES)
                .zip(tm.par_chunks_mut(NUM_TECHS))
                .zip(dm.par_chunks_mut(NUM_DECISIONS))
                .enumerate()
                .for_each(|(idx, ((f_dst, t_dst), d_dst))| {
                    let c = (idx / b) as CountryId;
                    let ei = idx % b;
                    write_macro_action_masks(&self.envs[ei], c, f_dst, t_dst, d_dst);
                });
            let mut act_m = vec![0u8; b * nn];
            let mut war_m = vec![0u8; b * nn];
            for (ei, env) in self.envs.iter().enumerate() {
                for c in 0..nn {
                    act_m[ei * nn + c] = if !env.diplomacy.nation_capitulated[c] { 1 } else { 0 };
                    war_m[ei * nn + c] = if env.diplomacy.is_nation_at_war(c as CountryId, env.war_active) { 1 } else { 0 };
                }
            }
            (fm, tm, dm, act_m, war_m)
        });
        let d = PyDict::new(py);
        d.set_item("focus_mask", PyArray1::from_vec(py, f_m).reshape([nn * b, NUM_FOCUSES])?)?;
        d.set_item("tech_mask", PyArray1::from_vec(py, t_m).reshape([nn * b, NUM_TECHS])?)?;
        d.set_item("decision_mask", PyArray1::from_vec(py, d_m).reshape([nn * b, NUM_DECISIONS])?)?;
        d.set_item("active_mask", PyArray1::from_vec(py, act_m).reshape([b, nn])?)?;
        d.set_item("at_war_mask", PyArray1::from_vec(py, war_m).reshape([b, nn])?)?;
        Ok(d)
    }

    /// Set per-env co-existing mode budget (`1.0` = 精细版 Full-Micro, `0.05..0.30` = 大脑版 Human-APM + Battleplan).
    fn set_micro_budget<'py>(
        &mut self,
        budgets_ger: PyReadonlyArray1<'py, f32>,
        budgets_pol: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<()> {
        let bg = budgets_ger.as_slice()?;
        let bp = budgets_pol.as_slice()?;
        for (i, env) in self.envs.iter_mut().enumerate() {
            if i < bg.len() {
                env.micro_budget[0] = bg[i].clamp(0.0, 1.0);
            }
            if i < bp.len() {
                env.micro_budget[1] = bp[i].clamp(0.0, 1.0);
            }
        }
        Ok(())
    }

    /// Extract legal discrete action masks (`focus_mask[2B, 32]`, `tech_mask[2B, 40]`, `decision_mask[2B, 19]`)
    /// for BOTH countries (`0..B` = Side 0, `B..2B` = Side 1).
    fn get_macro_masks_both<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let (f_m, t_m, d_m) = py.allow_threads(|| {
            let mut fm = vec![0u8; 2 * b * NUM_FOCUSES];
            let mut tm = vec![0u8; 2 * b * NUM_TECHS];
            let mut dm = vec![0u8; 2 * b * NUM_DECISIONS];
            fm.par_chunks_mut(NUM_FOCUSES)
                .zip(tm.par_chunks_mut(NUM_TECHS))
                .zip(dm.par_chunks_mut(NUM_DECISIONS))
                .enumerate()
                .for_each(|(idx, ((f_dst, t_dst), d_dst))| {
                    let c = if idx < b { COUNTRY_GER } else { COUNTRY_POL };
                    let ei = if idx < b { idx } else { idx - b };
                    write_macro_action_masks(&self.envs[ei], c, f_dst, t_dst, d_dst);
                });
            (fm, tm, dm)
        });
        let d = PyDict::new(py);
        d.set_item("focus_mask", PyArray1::from_vec(py, f_m).reshape([2 * b, NUM_FOCUSES])?)?;
        d.set_item("tech_mask", PyArray1::from_vec(py, t_m).reshape([2 * b, NUM_TECHS])?)?;
        d.set_item("decision_mask", PyArray1::from_vec(py, d_m).reshape([2 * b, NUM_DECISIONS])?)?;
        Ok(d)
    }

    /// Apply FULL-SYSTEM Layer 3 HOI4 Grand Strategy actions for `country`:
    /// - `macro_vec: [B, 17]` (`build[6] + prod[8] + recruit[3]`)
    /// - `focus_ids: [B] u8` (`0..32`, applied if no focus active and legal)
    /// - `tech_ids: [B] u8` (`0..40`, applied into an idle research slot if legal)
    /// - `decision_ids: [B] u8` (`0..19`, `0=Save PP`, `1..18=Laws/Advisors/Agency/Doctrines`)
    fn apply_full_macro_actions<'py>(
        &mut self,
        country: u8,
        macro_vec: PyReadonlyArray2<'py, f32>,
        focus_ids: PyReadonlyArray1<'py, u8>,
        tech_ids: PyReadonlyArray1<'py, u8>,
        decision_ids: PyReadonlyArray1<'py, u8>,
    ) -> PyResult<()> {
        let s = macro_vec.as_slice()?;
        let fids = focus_ids.as_slice()?;
        let tids = tech_ids.as_slice()?;
        let dids = decision_ids.as_slice()?;
        let b = self.envs.len();
        if s.len() != b * MACRO_CONT_DIM || fids.len() != b || tids.len() != b || dids.len() != b {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Expected macro_vec [{}, {}] and focus/tech/decision [{}]",
                b, MACRO_CONT_DIM, b
            )));
        }
        let cid = country as usize;
        for (i, env) in self.envs.iter_mut().enumerate() {
            if cid >= env.num_nations || env.diplomacy.nation_capitulated[cid] {
                continue;
            }
            let row = &s[i * MACRO_CONT_DIM..(i + 1) * MACRO_CONT_DIM];
            env.economy[cid].set_macro_policy(
                [row[0], row[1], row[2], row[3], row[4], row[5]],
                [row[6], row[7], row[8], row[9], row[10], row[11], row[12], row[13]],
                [row[14], row[15], row[16]],
            );
            env.steer_sticky_lines_toward_weights(cid);
            let cur_year = GrandSystemsState::current_year_float(&env.scenario.start_date, env.hour);
            let nation_war = env.diplomacy.is_nation_at_war(country, env.war_active);
            let (g_mut, e_mut) = (&mut env.grand[cid], &mut env.economy[cid]);
            g_mut.try_select_focus(country, fids[i], nation_war, cur_year);
            g_mut.try_select_research(tids[i]);
            g_mut.try_enact_decision_v5(e_mut, country, dids[i], nation_war, env.is_8nation);
        }
        Ok(())
    }

    /// Apply one of 5 FULL-SYSTEM HOI4 Meta Archetype Bots per env (Focuses + Techs + Laws + Build + Prod + Recruit!).
    /// When `only_peace=true`, envs already at war (`env.war_active`) are skipped untouched (prevents frozen-tick MIL churn!).
    #[pyo3(signature = (country, archetypes, only_peace=false))]
    fn apply_macro_archetype<'py>(
        &mut self,
        country: u8,
        archetypes: PyReadonlyArray1<'py, u8>,
        only_peace: bool,
    ) -> PyResult<()> {
        let arch = archetypes.as_slice()?;
        let cid = country as usize;
        for (i, env) in self.envs.iter_mut().enumerate() {
            if (only_peace && env.war_active) || cid >= env.num_nations || env.diplomacy.nation_capitulated[cid] {
                continue;
            }
            let a = arch.get(i).copied().unwrap_or(0);
            let (bw, pw, rw) = compute_macro_archetype_policy(env, country, a);
            env.economy[cid].set_macro_policy(bw, pw, rw);
            env.steer_sticky_lines_toward_weights(cid);
            let cur_year = GrandSystemsState::current_year_float(&env.scenario.start_date, env.hour);
            let nation_war = env.diplomacy.is_nation_at_war(country, env.war_active);
            let (g_mut, e_mut) = (&mut env.grand[cid], &mut env.economy[cid]);
            g_mut.auto_play_archetype(e_mut, country, a, nation_war, cur_year);
        }
        Ok(())
    }

    /// V5 Explicit Convoy-Gated Inter-Nation Lend-Lease Actions (`ops [B] u8`, `0=noop`, `1..=12=send eq/convoys`)!
    fn apply_lend_lease_actions<'py>(
        &mut self,
        country: u8,
        ops: PyReadonlyArray1<'py, u8>,
    ) -> PyResult<()> {
        let op_s = ops.as_slice()?;
        for (i, env) in self.envs.iter_mut().enumerate() {
            let op = op_s.get(i).copied().unwrap_or(0);
            if op > 0 {
                env.apply_lend_lease_op(country, op);
            }
        }
        Ok(())
    }

    /// Export full-system telemetry across all envs (Focuses, Techs, Laws, Doctrines, Efficiency, Resources).
    fn get_grand_telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let mut g_foc = Vec::with_capacity(b);
        let mut p_foc = Vec::with_capacity(b);
        let mut g_tech = Vec::with_capacity(b);
        let mut p_tech = Vec::with_capacity(b);
        let mut g_doc = Vec::with_capacity(b);
        let mut p_doc = Vec::with_capacity(b);
        let mut g_eff = Vec::with_capacity(b);
        let mut p_eff = Vec::with_capacity(b);
        let mut g_civ = Vec::with_capacity(b);
        let mut g_mil = Vec::with_capacity(b);
        let mut p_civ = Vec::with_capacity(b);
        let mut p_mil = Vec::with_capacity(b);
        let mut g_econ = Vec::with_capacity(b);
        let mut p_econ = Vec::with_capacity(b);
        let mut g_trade = Vec::with_capacity(b);
        let mut p_trade = Vec::with_capacity(b);
        let mut g_at = Vec::with_capacity(b);
        let mut p_at = Vec::with_capacity(b);
        let mut g_aa = Vec::with_capacity(b);
        let mut p_aa = Vec::with_capacity(b);
        let mut p_purge = Vec::with_capacity(b);
        let mut g_fuel = Vec::with_capacity(b);
        let mut p_fuel = Vec::with_capacity(b);
        for e in &self.envs {
            g_foc.push(e.grand[0].focus_done_mask.count_ones() as u8);
            p_foc.push(e.grand[1].focus_done_mask.count_ones() as u8);
            g_tech.push(e.grand[0].tech_done_mask.count_ones() as u8);
            p_tech.push(e.grand[1].tech_done_mask.count_ones() as u8);
            g_doc.push(e.grand[0].land_doctrine + e.grand[0].air_doctrine);
            p_doc.push(e.grand[1].land_doctrine + e.grand[1].air_doctrine);
            g_eff.push(e.economy[0].line_eff.iter().sum::<f32>() / NUM_PROD_LINES as f32);
            p_eff.push(e.economy[1].line_eff.iter().sum::<f32>() / NUM_PROD_LINES as f32);
            g_civ.push(e.economy[0].civ_factories);
            g_mil.push(e.economy[0].mil_factories);
            p_civ.push(e.economy[1].civ_factories);
            p_mil.push(e.economy[1].mil_factories);
            g_econ.push(e.grand[0].econ_law);
            p_econ.push(e.grand[1].econ_law);
            g_trade.push(e.grand[0].trade_law);
            p_trade.push(e.grand[1].trade_law);
            g_at.push(e.economy[0].at_level);
            p_at.push(e.economy[1].at_level);
            g_aa.push(e.economy[0].aa_level);
            p_aa.push(e.economy[1].aa_level);
            p_purge.push(e.grand[1].purge_level);
            g_fuel.push(e.economy[0].fuel_ratio);
            p_fuel.push(e.economy[1].fuel_ratio);
        }
        let d = PyDict::new(py);
        d.set_item("ger_focuses", PyArray1::from_vec(py, g_foc))?;
        d.set_item("pol_focuses", PyArray1::from_vec(py, p_foc))?;
        d.set_item("ger_techs", PyArray1::from_vec(py, g_tech))?;
        d.set_item("pol_techs", PyArray1::from_vec(py, p_tech))?;
        d.set_item("ger_doctrines", PyArray1::from_vec(py, g_doc))?;
        d.set_item("pol_doctrines", PyArray1::from_vec(py, p_doc))?;
        d.set_item("ger_avg_eff", PyArray1::from_vec(py, g_eff))?;
        d.set_item("pol_avg_eff", PyArray1::from_vec(py, p_eff))?;
        d.set_item("ger_civ", PyArray1::from_vec(py, g_civ))?;
        d.set_item("ger_mil", PyArray1::from_vec(py, g_mil))?;
        d.set_item("pol_civ", PyArray1::from_vec(py, p_civ))?;
        d.set_item("pol_mil", PyArray1::from_vec(py, p_mil))?;
        d.set_item("ger_econ_law", PyArray1::from_vec(py, g_econ))?;
        d.set_item("pol_econ_law", PyArray1::from_vec(py, p_econ))?;
        d.set_item("ger_trade_law", PyArray1::from_vec(py, g_trade))?;
        d.set_item("pol_trade_law", PyArray1::from_vec(py, p_trade))?;
        d.set_item("ger_at_lvl", PyArray1::from_vec(py, g_at))?;
        d.set_item("pol_at_lvl", PyArray1::from_vec(py, p_at))?;
        d.set_item("ger_aa_lvl", PyArray1::from_vec(py, g_aa))?;
        d.set_item("pol_aa_lvl", PyArray1::from_vec(py, p_aa))?;
        d.set_item("pol_purge", PyArray1::from_vec(py, p_purge))?;
        d.set_item("ger_fuel", PyArray1::from_vec(py, g_fuel))?;
        d.set_item("pol_fuel", PyArray1::from_vec(py, p_fuel))?;
        Ok(d)
    }

    /// Apply Layer 2 Theater Chief of Staff spatial directives (`[B, 384]` offensive & defensive `16x24` maps)
    /// and strategic air region priority weights (`[B, R]`).
    fn apply_theater_directives<'py>(
        &mut self,
        country: u8,
        off_map: PyReadonlyArray2<'py, f32>,
        def_map: PyReadonlyArray2<'py, f32>,
        air_prio: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<()> {
        let b = self.envs.len();
        let nr = self.scenario.regions.len();
        let om = off_map.as_slice()?;
        let dm = def_map.as_slice()?;
        let ap = air_prio.as_slice()?;
        if om.len() != b * 384 || dm.len() != b * 384 || ap.len() != b * nr {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Expected off/def [{}, 384] and air [{}, {}]",
                b, b, nr
            )));
        }
        let cid = country as usize;
        for (i, env) in self.envs.iter_mut().enumerate() {
            if cid >= env.num_nations {
                continue;
            }
            env.theater_directive[cid] = TheaterDirective {
                grid_h: 16,
                grid_w: 24,
                offensive_map: om[i * 384..(i + 1) * 384].to_vec(),
                defensive_map: dm[i * 384..(i + 1) * 384].to_vec(),
                armor_map: Vec::new(),
                spec_map: Vec::new(),
            };
            env.air_region_priority[cid].copy_from_slice(&ap[i * nr..(i + 1) * nr]);
        }
        Ok(())
    }

    /// M1 `mega_v4` Layer 2 Theater Transformer Directives: `24x36` (`864`) role-specialized maps
    /// (`off_inf`, `def_hold`, `off_armor`, `off_spec`), air region priorities `[B, R]`, and Army CP abilities `[B, 6]`.
    fn apply_theater_directives_v4<'py>(
        &mut self,
        country: u8,
        off_map: PyReadonlyArray2<'py, f32>,
        def_map: PyReadonlyArray2<'py, f32>,
        armor_map: PyReadonlyArray2<'py, f32>,
        spec_map: PyReadonlyArray2<'py, f32>,
        air_prio: PyReadonlyArray2<'py, f32>,
        cp_abilities: PyReadonlyArray2<'py, u8>,
    ) -> PyResult<()> {
        let b = self.envs.len();
        let nr = self.scenario.regions.len();
        let om = off_map.as_slice()?;
        let dm = def_map.as_slice()?;
        let am = armor_map.as_slice()?;
        let sm = spec_map.as_slice()?;
        let ap = air_prio.as_slice()?;
        let cp = cp_abilities.as_slice()?;
        if om.len() != b * 864 || dm.len() != b * 864 || am.len() != b * 864 || sm.len() != b * 864 || ap.len() != b * nr {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Expected 24x36 maps [{}, 864] and air [{}, {}]",
                b, b, nr
            )));
        }
        let cid = country as usize;
        for (i, env) in self.envs.iter_mut().enumerate() {
            if cid >= env.num_nations {
                continue;
            }
            let td = &mut env.theater_directive[cid];
            td.grid_h = 24;
            td.grid_w = 36;
            td.offensive_map.clear();
            td.offensive_map.extend_from_slice(&om[i * 864..(i + 1) * 864]);
            td.defensive_map.clear();
            td.defensive_map.extend_from_slice(&dm[i * 864..(i + 1) * 864]);
            td.armor_map.clear();
            td.armor_map.extend_from_slice(&am[i * 864..(i + 1) * 864]);
            td.spec_map.clear();
            td.spec_map.extend_from_slice(&sm[i * 864..(i + 1) * 864]);
            env.air_region_priority[cid].copy_from_slice(&ap[i * nr..(i + 1) * nr]);
            if cp.len() >= (i + 1) * 6 {
                for aid in 0..6 {
                    let ab = cp[i * 6 + aid];
                    if ab > 0 && ab <= 4 {
                        env.command[cid].try_activate_ability(aid as u8, ab - 1);
                    }
                }
            }
        }
        Ok(())
    }

    /// M1 `mega_v4` Layer 3 Explicit Sticky Production & Event-Triggered 5x5+5 Division Designer Actions:
    /// - `exp_line`: `[B] u8` (`0..24` sticky line receiving newly constructed/captured MILs)
    /// - `sticky_op`: `[B] u8` (`0=Hold`, `1..=10=Transfer 5 MILs from largest excess -> line (op-1)`, `11..=20=Upgrade line (op-11)`)
    /// - `design_op`: `[B] u8` (`0=Hold`, `1..=14=Add battalion (op-1) to spearhead/specialist slot`, `15..=22=Toggle support (op-15)`)
    fn apply_m1_sticky_and_designer<'py>(
        &mut self,
        country: u8,
        exp_line: PyReadonlyArray1<'py, u8>,
        sticky_op: PyReadonlyArray1<'py, u8>,
        design_op: PyReadonlyArray1<'py, u8>,
    ) -> PyResult<()> {
        let el = exp_line.as_slice()?;
        let so = sticky_op.as_slice()?;
        let dp = design_op.as_slice()?;
        let cid = country as usize;
        for (i, env) in self.envs.iter_mut().enumerate() {
            if cid >= env.num_nations || env.diplomacy.nation_capitulated[cid] {
                continue;
            }
            let li = (el.get(i).copied().unwrap_or(0) as usize).min(me_sim::designer::MAX_PROD_LINES - 1);
            if env.sticky_prod[cid].lines[li].active {
                env.sticky_prod[cid].expansion_line = li as u8;
            }
            let sop = so.get(i).copied().unwrap_or(0);
            if (1..=10).contains(&sop) {
                let target_l = sop - 1;
                // Transfer up to 5 MILs from the currently largest other active line
                let donor = env.sticky_prod[cid]
                    .lines
                    .iter()
                    .enumerate()
                    .filter(|&(idx, l)| idx as u8 != target_l && l.active && l.assigned_mils >= 4)
                    .max_by_key(|(_, l)| l.assigned_mils)
                    .map(|(idx, _)| idx as u8);
                if let Some(from_l) = donor {
                    let eb = env.grand[cid].prod_eff_base();
                    let ec = env.grand[cid].prod_eff_cap();
                    env.sticky_prod[cid].transfer_mils(from_l, target_l, 5, eb, ec);
                }
            } else if (11..=20).contains(&sop) {
                let target_l = sop - 11;
                let eq = env.sticky_prod[cid].lines[target_l as usize].equip_type;
                let tier = env.latest_tech_tier_for_equip(cid, eq);
                env.sticky_prod[cid].upgrade_or_open_line(target_l, eq, tier, &env.grand[cid]);
            }
            let dop = dp.get(i).copied().unwrap_or(0);
            if dop > 0 && env.grand[cid].army_xp >= 10.0 {
                let n_tmpl = env.designer[cid].templates.len();
                if n_tmpl >= 2 {
                    let slot = if dop % 2 == 0 { (n_tmpl - 1) as u8 } else { (n_tmpl - 2) as u8 };
                    if dop <= 14 {
                        env.designer[cid].try_mutate(&mut env.grand[cid], slot, 0, dop - 1);
                    } else if dop <= 22 {
                        env.designer[cid].try_mutate(&mut env.grand[cid], slot, 2, dop - 15);
                    }
                }
            }
        }
        Ok(())
    }

    /// Export M1 physical telemetry: sticky efficiency, cumulative delivered/specialty IC,
    /// average division equipment fill, template mutations, CP abilities used, and built frontline hubs/rail/forts!
    fn get_m1_telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let mut g_sticky_eff = Vec::with_capacity(b);
        let mut g_deliv_ic = Vec::with_capacity(b);
        let mut g_spec_ic = Vec::with_capacity(b);
        let mut g_eq_fill = Vec::with_capacity(b);
        let mut g_muts = Vec::with_capacity(b);
        let mut g_cp_used = Vec::with_capacity(b);
        let mut g_rail_hub = Vec::with_capacity(b);
        let mut g_forts = Vec::with_capacity(b);
        for e in &self.envs {
            g_sticky_eff.push(e.sticky_prod[0].avg_weighted_efficiency());
            g_deliv_ic.push(e.sticky_prod[0].cumulative_delivered_ic);
            g_spec_ic.push(e.sticky_prod[0].cumulative_specialty_ic);
            let mut eq_s = 0.0f32;
            let mut eq_n = 0u32;
            for u in &e.units {
                if u.alive && u.country == COUNTRY_GER {
                    eq_s += u.equip.equip_ratio;
                    eq_n += 1;
                }
            }
            g_eq_fill.push(if eq_n > 0 { eq_s / eq_n as f32 } else { 1.0 });
            g_muts.push(e.designer[0].mutations_applied);
            g_cp_used.push(e.command[0].abilities_used);
            g_rail_hub.push(e.buildings.built_counts[0][8] + e.buildings.built_counts[0][9]);
            g_forts.push(e.buildings.built_counts[0][7]);
        }
        let d = PyDict::new(py);
        d.set_item("ger_sticky_eff", PyArray1::from_vec(py, g_sticky_eff))?;
        d.set_item("ger_delivered_ic", PyArray1::from_vec(py, g_deliv_ic))?;
        d.set_item("ger_specialty_ic", PyArray1::from_vec(py, g_spec_ic))?;
        d.set_item("ger_div_eq_fill", PyArray1::from_vec(py, g_eq_fill))?;
        d.set_item("ger_template_mutations", PyArray1::from_vec(py, g_muts))?;
        d.set_item("ger_cp_abilities", PyArray1::from_vec(py, g_cp_used))?;
        d.set_item("ger_built_rail_hubs", PyArray1::from_vec(py, g_rail_hub))?;
        d.set_item("ger_built_forts", PyArray1::from_vec(py, g_forts))?;
        Ok(d)
    }

    /// M2 Factorized Binary-Gate sub-head actions:
    /// `tank_ops [B]` (0..=12), `plane_ops [B]` (0..=12), `mio_ops [B]` (0..=16), `occ_intel_ops [B]` (0..=14).
    fn apply_m2_actions<'py>(
        &mut self,
        country: u8,
        tank_ops: PyReadonlyArray1<'py, u8>,
        plane_ops: PyReadonlyArray1<'py, u8>,
        mio_ops: PyReadonlyArray1<'py, u8>,
        occ_intel_ops: PyReadonlyArray1<'py, u8>,
    ) -> PyResult<()> {
        let tk = tank_ops.as_slice()?;
        let pl = plane_ops.as_slice()?;
        let mo = mio_ops.as_slice()?;
        let oi = occ_intel_ops.as_slice()?;
        for (i, env) in self.envs.iter_mut().enumerate() {
            env.apply_m2_rl_actions(
                country,
                tk.get(i).copied().unwrap_or(0),
                pl.get(i).copied().unwrap_or(0),
                mo.get(i).copied().unwrap_or(0),
                oi.get(i).copied().unwrap_or(0),
            );
        }
        Ok(())
    }

    /// Export M2 physical telemetry: NSB Tank/BBA Plane designs, 41-file MIO levels/traits,
    /// Airbase crowding, Logistics Strike rail hits, Strategic Bombing dmg, Occupation resistance/garrison, & NIntel!
    fn get_m2_telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let mut g_tank_d = Vec::with_capacity(b);
        let mut g_plane_d = Vec::with_capacity(b);
        let mut g_mio_t = Vec::with_capacity(b);
        let mut g_mio_l = Vec::with_capacity(b);
        let mut g_tank_rel = Vec::with_capacity(b);
        let mut g_ftr_rng = Vec::with_capacity(b);
        let mut g_rail_hits = Vec::with_capacity(b);
        let mut g_strat_dmg = Vec::with_capacity(b);
        let mut g_occ_res = Vec::with_capacity(b);
        let mut g_occ_comp = Vec::with_capacity(b);
        let mut g_garr_mp = Vec::with_capacity(b);
        let mut g_spy_net = Vec::with_capacity(b);
        let mut g_intel_ops = Vec::with_capacity(b);
        let mut g_crowd = Vec::with_capacity(b);
        for e in &self.envs {
            g_tank_d.push(e.equip_designer[0].tank_designs_applied);
            g_plane_d.push(e.equip_designer[0].plane_designs_applied);
            g_mio_t.push(e.equip_designer[0].mio_traits_unlocked);
            g_mio_l.push(e.equip_designer[0].avg_mio_level());
            g_tank_rel.push(e.equip_designer[0].avg_tank_reliability());
            g_ftr_rng.push(e.equip_designer[0].planes[0].range_px);
            g_rail_hits.push(e.buildings.log_strike_rail_hits[0]);
            g_strat_dmg.push(e.buildings.strat_bomb_damage_dealt[0]);
            g_occ_res.push(e.occupation.avg_resistance[0]);
            g_occ_comp.push(e.occupation.avg_compliance[0]);
            g_garr_mp.push(e.occupation.garrison_manpower_lost[0]);
            g_spy_net.push(e.fog[0].spy_network);
            g_intel_ops.push(e.fog[0].intel_ops_launched);
            g_crowd.push(me_sim::air::avg_airbase_crowd_ratio(e, COUNTRY_GER));
        }
        let d = PyDict::new(py);
        d.set_item("ger_tank_designs", PyArray1::from_vec(py, g_tank_d))?;
        d.set_item("ger_plane_designs", PyArray1::from_vec(py, g_plane_d))?;
        d.set_item("ger_mio_traits", PyArray1::from_vec(py, g_mio_t))?;
        d.set_item("ger_mio_lvl", PyArray1::from_vec(py, g_mio_l))?;
        d.set_item("ger_tank_rel", PyArray1::from_vec(py, g_tank_rel))?;
        d.set_item("ger_ftr_rng", PyArray1::from_vec(py, g_ftr_rng))?;
        d.set_item("ger_rail_hits", PyArray1::from_vec(py, g_rail_hits))?;
        d.set_item("ger_strat_dmg", PyArray1::from_vec(py, g_strat_dmg))?;
        d.set_item("ger_occ_res", PyArray1::from_vec(py, g_occ_res))?;
        d.set_item("ger_occ_comp", PyArray1::from_vec(py, g_occ_comp))?;
        d.set_item("ger_garr_mp", PyArray1::from_vec(py, g_garr_mp))?;
        d.set_item("ger_spy_net", PyArray1::from_vec(py, g_spy_net))?;
        d.set_item("ger_intel_ops", PyArray1::from_vec(py, g_intel_ops))?;
        d.set_item("ger_airbase_crowd", PyArray1::from_vec(py, g_crowd))?;
        Ok(d)
    }

    /// M3 Factorized Binary-Gate sub-head actions:
    /// `naval_ops [B]` (0..=16), `diplo_proj_ops [B]` (0..=14: 1..=8=MajorDecision, 9..=14=SpecialProject).
    fn apply_m3_actions<'py>(
        &mut self,
        country: u8,
        naval_ops: PyReadonlyArray1<'py, u8>,
        diplo_proj_ops: PyReadonlyArray1<'py, u8>,
    ) -> PyResult<()> {
        let nv = naval_ops.as_slice()?;
        let dp = diplo_proj_ops.as_slice()?;
        for (i, env) in self.envs.iter_mut().enumerate() {
            env.apply_m3_rl_actions(
                country,
                nv.get(i).copied().unwrap_or(0),
                dp.get(i).copied().unwrap_or(0),
            );
        }
        Ok(())
    }

    /// Export M3 physical telemetry: 3-faction war matrix, Convoy Efficiency, Fleet Ships/Subs/Dockyards,
    /// Amphibious Invasions, MEFO CG, USA Lend-Lease IC, and Special Projects!
    fn get_m3_telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let mut g_conv_eff = Vec::with_capacity(b);
        let mut a_conv_eff = Vec::with_capacity(b);
        let mut g_ships = Vec::with_capacity(b);
        let mut a_ships = Vec::with_capacity(b);
        let mut s_ships = Vec::with_capacity(b);
        let mut g_subs = Vec::with_capacity(b);
        let mut g_proj = Vec::with_capacity(b);
        let mut a_proj = Vec::with_capacity(b);
        let mut g_inv = Vec::with_capacity(b);
        let mut a_inv = Vec::with_capacity(b);
        let mut g_mefo = Vec::with_capacity(b);
        let mut ll_ic = Vec::with_capacity(b);
        let mut barb_on = Vec::with_capacity(b);
        let mut g_maj_dec = Vec::with_capacity(b);
        for e in &self.envs {
            g_conv_eff.push(e.naval.convoy_efficiency[0]);
            a_conv_eff.push(e.naval.convoy_efficiency[1]);
            g_ships.push(e.naval.total_ships(0));
            a_ships.push(e.naval.total_ships(1));
            s_ships.push(e.naval.total_ships(2));
            g_subs.push(e.naval.ships[0][4]);
            g_proj.push(e.major_mech.projects[0].completed_count());
            a_proj.push(e.major_mech.projects[1].completed_count());
            g_inv.push(e.naval.invasions_launched[0]);
            a_inv.push(e.naval.invasions_launched[1]);
            g_mefo.push(e.major_mech.mefo_cg_add);
            ll_ic.push(e.major_mech.lend_lease_ic_delivered);
            barb_on.push(if e.diplomacy.at_war[0][2] { 1u8 } else { 0u8 });
            g_maj_dec.push(e.major_mech.major_decisions_taken[0]);
        }
        let d = PyDict::new(py);
        d.set_item("ger_convoy_eff", PyArray1::from_vec(py, g_conv_eff))?;
        d.set_item("allies_convoy_eff", PyArray1::from_vec(py, a_conv_eff))?;
        d.set_item("ger_ships", PyArray1::from_vec(py, g_ships))?;
        d.set_item("allies_ships", PyArray1::from_vec(py, a_ships))?;
        d.set_item("sov_ships", PyArray1::from_vec(py, s_ships))?;
        d.set_item("ger_subs", PyArray1::from_vec(py, g_subs))?;
        d.set_item("ger_projects", PyArray1::from_vec(py, g_proj))?;
        d.set_item("allies_projects", PyArray1::from_vec(py, a_proj))?;
        d.set_item("ger_invasions", PyArray1::from_vec(py, g_inv))?;
        d.set_item("allies_invasions", PyArray1::from_vec(py, a_inv))?;
        d.set_item("ger_mefo_cg", PyArray1::from_vec(py, g_mefo))?;
        d.set_item("lend_lease_ic", PyArray1::from_vec(py, ll_ic))?;
        d.set_item("barbarossa_active", PyArray1::from_vec(py, barb_on))?;
        d.set_item("ger_major_decisions", PyArray1::from_vec(py, g_maj_dec))?;
        Ok(d)
    }

    /// Fast-forward 1936->1939.8 Peace Buildup envs by `days` days (typically 14d per Layer 3 macro tick!).
    /// Envs already at war (or outside `env_indices` when specified) are skipped untouched.
    #[pyo3(signature = (days=14, env_indices=None))]
    fn step_peace_days<'py>(
        &mut self,
        py: Python<'py>,
        days: u32,
        env_indices: Option<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n_envs = self.envs.len();
        let selected: Option<Vec<bool>> = env_indices.map(|idxs| {
            let mut m = vec![false; n_envs];
            for idx in idxs {
                if idx < n_envs {
                    m[idx] = true;
                }
            }
            m
        });
        let res: Vec<(f32, f32, u8)> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    let allowed = selected.as_ref().map_or(true, |m| m[i]);
                    if !allowed || env.war_active || env.done {
                        (0.0, 0.0, if env.war_active { 1 } else { 0 })
                    } else {
                        let sr = env.step_macro_days(days);
                        (sr.ger_reward, sr.pol_reward, if env.war_active { 1 } else { 0 })
                    }
                })
                .collect()
        });
        let n = res.len();
        let mut rg = Vec::with_capacity(n);
        let mut rp = Vec::with_capacity(n);
        let mut wa = Vec::with_capacity(n);
        for (a, b, c) in res {
            rg.push(a);
            rp.push(b);
            wa.push(c);
        }
        let d = PyDict::new(py);
        d.set_item("reward_ger", PyArray1::from_vec(py, rg))?;
        d.set_item("reward_pol", PyArray1::from_vec(py, rp))?;
        d.set_item("war_active", PyArray1::from_vec(py, wa))?;
        Ok(d)
    }

    /// Return `[B]` `war_active` flags (1 = at war, 0 = in 1936-1939 peace buildup) and `[B]` current `hour`.
    fn get_war_clock<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let wa: Vec<u8> = self.envs.iter().map(|e| if e.war_active { 1 } else { 0 }).collect();
        let hr: Vec<u32> = self.envs.iter().map(|e| e.hour).collect();
        let d = PyDict::new(py);
        d.set_item("war_active", PyArray1::from_vec(py, wa))?;
        d.set_item("hour", PyArray1::from_vec(py, hr))?;
        Ok(d)
    }

    /// Return `[B]` deterministic Lockstep FNV-1a 64-bit state checksums for multiplayer sync verification.
    fn get_lockstep_checksums<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let hs: Vec<u64> = self
            .envs
            .iter()
            .map(|e| e.compute_lockstep_checksum().state_hash)
            .collect();
        Ok(PyArray1::from_vec(py, hs))
    }

    /// Dual-Mode Hierarchical Step (`精细版` Full-Micro + `大脑版` Human-APM + Battleplan + Strategic Redeploy).
    #[allow(clippy::too_many_arguments)]
    fn step_dual_mode<'py>(
        &mut self,
        py: Python<'py>,
        actions_ger: PyReadonlyArray2<'py, u8>,
        sr_ger: PyReadonlyArray2<'py, u8>,
        urg_ger: PyReadonlyArray2<'py, f32>,
        actions_pol: PyReadonlyArray2<'py, u8>,
        sr_pol: PyReadonlyArray2<'py, u8>,
        urg_pol: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let u = self.scenario.initial_units.len();
        let ag = actions_ger.as_slice()?;
        let sg = sr_ger.as_slice()?;
        let ug = urg_ger.as_slice()?;
        let ap = actions_pol.as_slice()?;
        let sp = sr_pol.as_slice()?;
        let up = urg_pol.as_slice()?;
        if ag.len() != b * u || ap.len() != b * u || sg.len() != b * u || sp.len() != b * u {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Expected dual-mode action shape [{}, {}]",
                b, u
            )));
        }
        let step_h = self.step_hours;
        let dr = self.domain_randomize;
        let base_seed = self.seed_counter;
        self.seed_counter += b as u64 * 37;

        let results: Vec<(f32, f32, u8, i8, f32, u16, u16, u16, u32, u32, u8)> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    let s = i * u;
                    env.apply_dual_mode_actions(COUNTRY_GER, &ag[s..s + u], &sg[s..s + u], &ug[s..s + u]);
                    env.apply_dual_mode_actions(COUNTRY_POL, &ap[s..s + u], &sp[s..s + u], &up[s..s + u]);
                    let sr = env.step_hours(step_h);
                    let mut pol_vp_ratio = 0.0f32;
                    let mut ger_enc = 0u16;
                    let mut pol_enc = 0u16;
                    let mut ep_days = (env.hour / 24) as u16;
                    let mut g_mil = env.economy[0].mil_factories;
                    let mut p_mil = env.economy[1].mil_factories;
                    let mut g_caps = env.diplomacy.capitulated_count_for(COUNTRY_GER);
                    let win_code: i8 = match sr.winner {
                        Some(COUNTRY_GER) => 0,
                        Some(COUNTRY_POL) => 1,
                        _ => -1,
                    };
                    if sr.done {
                        let (_, pvp) = env.vp_held();
                        pol_vp_ratio = pvp / env.pol_initial_vp;
                        ger_enc = env.ger_encircled_kills;
                        pol_enc = env.pol_encircled_kills;
                        ep_days = (env.hour / 24) as u16;
                        g_mil = env.economy[0].mil_factories;
                        p_mil = env.economy[1].mil_factories;
                        g_caps = env.diplomacy.capitulated_count_for(COUNTRY_GER);
                        let mb0 = env.micro_budget[0];
                        let mb1 = env.micro_budget[1];
                        env.reset(base_seed + i as u64 * 37, dr);
                        env.micro_budget[0] = mb0;
                        env.micro_budget[1] = mb1;
                    }
                    (
                        sr.ger_reward,
                        sr.pol_reward,
                        if sr.done { 1 } else { 0 },
                        win_code,
                        pol_vp_ratio,
                        ger_enc,
                        pol_enc,
                        ep_days,
                        g_mil,
                        p_mil,
                        g_caps,
                    )
                })
                .collect()
        });
        pack_mega_step_dict(py, results)
    }

    /// Dual-Mode Step vs Bot (bot uses strict-FoW heuristic + specified per-env macro archetype `0..4`).
    fn step_dual_mode_vs_bot<'py>(
        &mut self,
        py: Python<'py>,
        rl_country: u8,
        actions_rl: PyReadonlyArray2<'py, u8>,
        sr_rl: PyReadonlyArray2<'py, u8>,
        urg_rl: PyReadonlyArray2<'py, f32>,
        bot_archetypes: PyReadonlyArray1<'py, u8>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let u = self.scenario.initial_units.len();
        let ar = actions_rl.as_slice()?;
        let sr_s = sr_rl.as_slice()?;
        let ur = urg_rl.as_slice()?;
        let arch = bot_archetypes.as_slice()?;
        if ar.len() != b * u || sr_s.len() != b * u {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Expected action shape [{}, {}]",
                b, u
            )));
        }
        let bot_country = 1 - rl_country;
        let step_h = self.step_hours;
        let dr = self.domain_randomize;
        let base_seed = self.seed_counter;
        self.seed_counter += b as u64 * 37;

        let results: Vec<(f32, f32, u8, i8, f32, u16, u16, u16, u32, u32, u8)> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    let s = i * u;
                    let a_id = arch.get(i).copied().unwrap_or(0);
                    let (bw, pw, rw) = compute_macro_archetype_policy(env, bot_country, a_id);
                    env.economy[bot_country as usize].set_macro_policy(bw, pw, rw);
                    if env.hour % 24 == 0 {
                        let cur_year = GrandSystemsState::current_year_float(&env.scenario.start_date, env.hour);
                        let bc = bot_country as usize;
                        let (g_mut, e_mut) = (&mut env.grand[bc], &mut env.economy[bc]);
                        g_mut.auto_play_archetype(e_mut, bot_country, a_id, env.war_active, cur_year);
                    }
                    let bot_cmds = bot::compute_heuristic_commands(env, bot_country);
                    env.apply_commands(&bot_cmds);
                    env.apply_dual_mode_actions(rl_country, &ar[s..s + u], &sr_s[s..s + u], &ur[s..s + u]);
                    let sr = env.step_hours(step_h);
                    let mut pol_vp_ratio = 0.0f32;
                    let mut ger_enc = 0u16;
                    let mut pol_enc = 0u16;
                    let mut ep_days = (env.hour / 24) as u16;
                    let mut g_mil = env.economy[0].mil_factories;
                    let mut p_mil = env.economy[1].mil_factories;
                    let mut g_caps = env.diplomacy.capitulated_count_for(COUNTRY_GER);
                    let win_code: i8 = match sr.winner {
                        Some(COUNTRY_GER) => 0,
                        Some(COUNTRY_POL) => 1,
                        _ => -1,
                    };
                    if sr.done {
                        let (_, pvp) = env.vp_held();
                        pol_vp_ratio = pvp / env.pol_initial_vp;
                        ger_enc = env.ger_encircled_kills;
                        pol_enc = env.pol_encircled_kills;
                        ep_days = (env.hour / 24) as u16;
                        g_mil = env.economy[0].mil_factories;
                        p_mil = env.economy[1].mil_factories;
                        g_caps = env.diplomacy.capitulated_count_for(COUNTRY_GER);
                        let mb0 = env.micro_budget[0];
                        let mb1 = env.micro_budget[1];
                        env.reset(base_seed + i as u64 * 37, dr);
                        env.micro_budget[0] = mb0;
                        env.micro_budget[1] = mb1;
                    }
                    (
                        sr.ger_reward,
                        sr.pol_reward,
                        if sr.done { 1 } else { 0 },
                        win_code,
                        pol_vp_ratio,
                        ger_enc,
                        pol_enc,
                        ep_days,
                        g_mil,
                        p_mil,
                        g_caps,
                    )
                })
                .collect()
        });
        pack_mega_step_dict(py, results)
    }

    /// V5 True 8-Nation / 3-Faction Multi-Nation Step!
    /// - `actions [B, U]`, `sr_flags [B, U]`, `urgencies [B, U]`: merged per-unit commands (each unit belongs to 1 nation!)
    /// - `bot_mask [B] u8`: bit `c == 1` -> nation `c` runs strict-FoW heuristic bot + macro archetype instead of RL actions
    /// - `bot_archetypes [B, N] u8`: macro archetype (`0..5`) per nation when bit `c` is set in `bot_mask`
    /// - `auto_reset`: if true, auto-reset finished envs (preserving `micro_budget` & `rl_controlled_mask`)!
    #[pyo3(signature = (actions, sr_flags, urgencies, bot_mask, bot_archetypes, auto_reset=true))]
    fn step_multi_nation<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray2<'py, u8>,
        sr_flags: PyReadonlyArray2<'py, u8>,
        urgencies: PyReadonlyArray2<'py, f32>,
        bot_mask: PyReadonlyArray1<'py, u8>,
        bot_archetypes: PyReadonlyArray2<'py, u8>,
        auto_reset: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let u = self.scenario.initial_units.len();
        let nn = self.scenario.num_nations();
        let act_s = actions.as_slice()?;
        let sr_s = sr_flags.as_slice()?;
        let urg_s = urgencies.as_slice()?;
        let bm_s = bot_mask.as_slice()?;
        let ba_s = bot_archetypes.as_slice()?;
        if act_s.len() != b * u || sr_s.len() != b * u || urg_s.len() != b * u {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Expected merged action/sr/urg shape [{}, {}]",
                b, u
            )));
        }
        if bm_s.len() != b || ba_s.len() < b * nn {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Expected bot_mask [{}] and bot_archetypes [{}, {}]",
                b, b, nn
            )));
        }

        let step_h = self.step_hours;
        let dr = self.domain_randomize;
        let base_seed = self.seed_counter;
        self.seed_counter += b as u64 * 41;
        let ba_cols = bot_archetypes.shape()[1];

        let (
            fac_rew,
            nat_rew,
            dones,
            winners,
            win_facs,
            ep_days,
            ep_vp,
            ep_enc,
            ep_barb,
            ep_usa,
            ep_caps,
            ep_libs,
            ep_ll,
            cur_hours,
        ) = py.allow_threads(|| {
            let mut fac_rew = vec![0.0f32; b * 3];
            let mut nat_rew = vec![0.0f32; b * MAX_NATIONS];
            let mut dones = vec![0u8; b];
            let mut winners = vec![-1i8; b];
            let mut win_facs = vec![-1i8; b];
            let mut ep_days = vec![0u16; b];
            let mut ep_vp = vec![0.0f32; b * 3];
            let mut ep_enc = vec![0u16; b * 3];
            let mut ep_barb = vec![0u8; b];
            let mut ep_usa = vec![0u8; b];
            let mut ep_caps = vec![0u8; b];
            let mut ep_libs = vec![0u8; b];
            let mut ep_ll = vec![0.0f32; b];
            let mut cur_hours = vec![0u32; b];

            let per_env: Vec<_> = self
                .envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    let s = i * u;
                    let bmask = bm_s[i];
                    let is_8n = env.is_8nation;
                    for c in 0..env.num_nations {
                        if env.diplomacy.nation_capitulated[c] {
                            continue;
                        }
                        let cid = c as CountryId;
                        if (bmask & (1u8 << c)) != 0 {
                            let arch = ba_s[i * ba_cols + c];
                            if env.hour % 24 == 0 {
                                let (bw, pw, rw) = compute_macro_archetype_policy(env, cid, arch);
                                env.economy[c].set_macro_policy(bw, pw, rw);
                                env.steer_sticky_lines_toward_weights(c);
                                let cur_year = GrandSystemsState::current_year_float(&env.scenario.start_date, env.hour);
                                let nat_war = env.diplomacy.is_nation_at_war(cid, env.war_active);
                                let (g_mut, e_mut) = (&mut env.grand[c], &mut env.economy[c]);
                                g_mut.auto_play_archetype(e_mut, cid, arch, nat_war, cur_year);
                                let dec_order: &[u8] = if cid == NATION_GER {
                                    &[7, 6, 4, 3, 8, 1, 2]
                                } else if is_comintern_country(cid, env.is_8nation) {
                                    &[7, 4, 5, 6, 3, 1, 2]
                                } else {
                                    &[5, 6, 4, 3, 1, 2]
                                };
                                for &act in dec_order {
                                    if env.try_apply_real_decision(cid, act) {
                                        break;
                                    }
                                }
                            }
                            let cmds = bot::compute_heuristic_commands_cached(env, cid);
                            env.apply_commands(&cmds);
                        } else {
                            env.apply_dual_mode_actions(
                                cid,
                                &act_s[s..s + u],
                                &sr_s[s..s + u],
                                &urg_s[s..s + u],
                            );
                        }
                    }
                    let sr = env.step_hours(step_h);
                    let fvps = env.faction_vp_held();
                    let vp_r = [
                        fvps[0] / env.faction_initial_vp[0].max(1.0),
                        fvps[1] / env.faction_initial_vp[1].max(1.0),
                        fvps[2] / env.faction_initial_vp[2].max(1.0),
                    ];
                    let enc = env.faction_enc_kills;
                    let days = (env.hour / 24) as u16;
                    let barb = if env.diplomacy.at_war[0][2] { 1u8 } else { 0u8 };
                    let usa = if is_8n && env.diplomacy.nation_entered_war[NATION_USA as usize] { 1u8 } else { 0u8 };
                    let mut cap_m = 0u8;
                    let mut lib_m = 0u8;
                    for c in 0..env.num_nations.min(8) {
                        if env.diplomacy.nation_capitulated[c] { cap_m |= 1u8 << c; }
                        if env.diplomacy.nation_liberated[c] { lib_m |= 1u8 << c; }
                    }
                    let ll_ic = env.major_mech.lend_lease_ic_delivered;
                    let win_c: i8 = sr.winner.map_or(-1, |w| w as i8);
                    let win_f: i8 = sr.winner.map_or(-1, |w| nation_faction(w, is_8n) as i8);
                    let pre_reset_hour = env.hour;
                    if sr.done && auto_reset {
                        let mb = env.micro_budget;
                        let rlm = env.rl_controlled_mask;
                        env.reset(base_seed + i as u64 * 41, dr);
                        env.micro_budget = mb;
                        env.rl_controlled_mask = rlm;
                    }
                    (sr, win_c, win_f, days, vp_r, enc, barb, usa, cap_m, lib_m, ll_ic, pre_reset_hour)
                })
                .collect();

            for (i, (sr, wc, wf, days, vp_r, enc, barb, usa, cap_m, lib_m, ll_ic, hr)) in per_env.into_iter().enumerate() {
                fac_rew[i * 3..i * 3 + 3].copy_from_slice(&sr.faction_rewards);
                nat_rew[i * MAX_NATIONS..(i + 1) * MAX_NATIONS].copy_from_slice(&sr.nation_rewards);
                dones[i] = if sr.done { 1 } else { 0 };
                winners[i] = wc;
                win_facs[i] = wf;
                ep_days[i] = days;
                ep_vp[i * 3..i * 3 + 3].copy_from_slice(&vp_r);
                ep_enc[i * 3..i * 3 + 3].copy_from_slice(&enc);
                ep_barb[i] = barb;
                ep_usa[i] = usa;
                ep_caps[i] = cap_m;
                ep_libs[i] = lib_m;
                ep_ll[i] = ll_ic;
                cur_hours[i] = hr;
            }
            (fac_rew, nat_rew, dones, winners, win_facs, ep_days, ep_vp, ep_enc, ep_barb, ep_usa, ep_caps, ep_libs, ep_ll, cur_hours)
        });

        let d = PyDict::new(py);
        d.set_item("faction_rewards", PyArray1::from_vec(py, fac_rew).reshape([b, 3])?)?;
        d.set_item("nation_rewards", PyArray1::from_vec(py, nat_rew).reshape([b, MAX_NATIONS])?)?;
        d.set_item("done", PyArray1::from_vec(py, dones))?;
        d.set_item("winner", PyArray1::from_vec(py, winners))?;
        d.set_item("winner_faction", PyArray1::from_vec(py, win_facs))?;
        d.set_item("ep_days", PyArray1::from_vec(py, ep_days))?;
        d.set_item("ep_fac_vp_ratios", PyArray1::from_vec(py, ep_vp).reshape([b, 3])?)?;
        d.set_item("ep_fac_enc_kills", PyArray1::from_vec(py, ep_enc).reshape([b, 3])?)?;
        d.set_item("ep_barbarossa", PyArray1::from_vec(py, ep_barb))?;
        d.set_item("ep_usa_entered", PyArray1::from_vec(py, ep_usa))?;
        d.set_item("ep_caps_mask", PyArray1::from_vec(py, ep_caps))?;
        d.set_item("ep_libs_mask", PyArray1::from_vec(py, ep_libs))?;
        d.set_item("ep_lend_lease_ic", PyArray1::from_vec(py, ep_ll))?;
        d.set_item("cur_hours", PyArray1::from_vec(py, cur_hours))?;
        Ok(d)
    }

    /// Pool B Self-Played Fast-Forward (`1939.9 -> 1941.6` Barbarossa / `1941.12` USA Entry) in Rust!
    /// Advances `env_indices` up to `days` days (stopping early when `hour >= target_hour` or `done`),
    /// using live Battleplan directives (`use_battleplan=true`) or strict-FoW heuristic commanders + weekly macro!
    #[pyo3(signature = (env_indices, days=660, target_hour=47232, use_battleplan=true))]
    fn fast_forward_war_days<'py>(
        &mut self,
        py: Python<'py>,
        env_indices: Vec<usize>,
        days: u32,
        target_hour: u32,
        use_battleplan: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n_envs = self.envs.len();
        let mut selected = vec![false; n_envs];
        for idx in env_indices {
            if idx < n_envs {
                selected[idx] = true;
            }
        }
        let u_len = self.scenario.initial_units.len();
        let (hours_out, barb_out, done_out) = py.allow_threads(|| {
            let zeros_u = vec![0u8; u_len];
            let zeros_f = vec![0.0f32; u_len];
            self.envs
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, env)| {
                    if !selected[i] || env.done {
                        return;
                    }
                    let saved_mb = env.micro_budget;
                    if use_battleplan {
                        env.micro_budget = [0.0; MAX_NATIONS];
                    }
                    for d_i in 0..days {
                        if env.done || env.hour >= target_hour {
                            break;
                        }
                        if !env.war_active {
                            env.step_macro_days(1);
                            continue;
                        }
                        let cur_year = GrandSystemsState::current_year_float(&env.scenario.start_date, env.hour);
                        for c in 0..env.num_nations {
                            if env.diplomacy.nation_capitulated[c] {
                                continue;
                            }
                            let cid = c as CountryId;
                            if d_i % 7 == 0 {
                                let arch = if is_comintern_country(cid, env.is_8nation) { 5 } else { 0 };
                                let (bw, pw, rw) = compute_macro_archetype_policy(env, cid, arch);
                                env.economy[c].set_macro_policy(bw, pw, rw);
                                env.steer_sticky_lines_toward_weights(c);
                                let nat_war = env.diplomacy.is_nation_at_war(cid, env.war_active);
                                let (g_mut, e_mut) = (&mut env.grand[c], &mut env.economy[c]);
                                g_mut.auto_play_archetype(e_mut, cid, arch, nat_war, cur_year);
                                let dec_order: &[u8] = if cid == NATION_GER {
                                    &[7, 6, 4, 3, 8, 1, 2]
                                } else if is_comintern_country(cid, env.is_8nation) {
                                    &[7, 4, 5, 6, 3, 1, 2]
                                } else {
                                    &[5, 6, 4, 3, 1, 2]
                                };
                                for &act in dec_order {
                                    if env.try_apply_real_decision(cid, act) {
                                        break;
                                    }
                                }
                            }
                            if use_battleplan {
                                env.apply_dual_mode_actions(cid, &zeros_u, &zeros_u, &zeros_f);
                            } else {
                                let cmds = bot::compute_heuristic_commands_cached(env, cid);
                                env.apply_commands(&cmds);
                            }
                        }
                        env.step_hours(24);
                    }
                    env.micro_budget = saved_mb;
                });
            let hrs: Vec<u32> = self.envs.iter().map(|e| e.hour).collect();
            let brb: Vec<u8> = self.envs.iter().map(|e| if e.diplomacy.at_war[0][2] { 1 } else { 0 }).collect();
            let dns: Vec<u8> = self.envs.iter().map(|e| if e.done { 1 } else { 0 }).collect();
            (hrs, brb, dns)
        });
        let d = PyDict::new(py);
        d.set_item("hour", PyArray1::from_vec(py, hours_out))?;
        d.set_item("barbarossa_active", PyArray1::from_vec(py, barb_out))?;
        d.set_item("done", PyArray1::from_vec(py, done_out))?;
        Ok(d)
    }

    /// Export complete V5 8-Nation & 3-Faction Telemetry Dashboard across all envs!
    fn get_v5_telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let mut civ = vec![0u32; b * MAX_NATIONS];
        let mut mil = vec![0u32; b * MAX_NATIONS];
        let mut dy = vec![0.0f32; b * MAX_NATIONS];
        let mut ships = vec![0.0f32; b * MAX_NATIONS];
        let mut divs = vec![0u16; b * MAX_NATIONS];
        let mut foc = vec![0u8; b * MAX_NATIONS];
        let mut tech = vec![0u8; b * MAX_NATIONS];
        let mut ll_sent = vec![0.0f32; b * MAX_NATIONS];
        let mut ll_recv = vec![0.0f32; b * MAX_NATIONS];
        let mut cap = vec![0u8; b * MAX_NATIONS];
        let mut lib = vec![0u8; b * MAX_NATIONS];
        let mut entered = vec![0u8; b * MAX_NATIONS];
        let mut cas = vec![0u32; b * MAX_NATIONS];
        let mut fac_vp = vec![0.0f32; b * 3];
        let mut fac_conv = vec![0.0f32; b * 3];
        let mut fac_enc = vec![0u16; b * 3];
        let mut barb = vec![0u8; b];
        let mut cur_year = vec![0.0f32; b];

        for (i, e) in self.envs.iter().enumerate() {
            let base = i * MAX_NATIONS;
            let mut dcnt = [0u16; MAX_NATIONS];
            for u in &e.units {
                if u.alive && (u.country as usize) < MAX_NATIONS {
                    dcnt[u.country as usize] += 1;
                }
            }
            for c in 0..e.num_nations.min(MAX_NATIONS) {
                civ[base + c] = e.economy[c].civ_factories;
                mil[base + c] = e.economy[c].mil_factories;
                dy[base + c] = e.naval.dockyards[c];
                ships[base + c] = e.naval.total_ships(c);
                divs[base + c] = dcnt[c];
                foc[base + c] = e.grand[c].focus_done_mask.count_ones() as u8;
                tech[base + c] = e.grand[c].tech_done_mask.count_ones() as u8;
                ll_sent[base + c] = e.major_mech.lend_lease_sent_ic[c];
                ll_recv[base + c] = e.major_mech.lend_lease_recv_ic[c];
                cap[base + c] = if e.diplomacy.nation_capitulated[c] { 1 } else { 0 };
                lib[base + c] = if e.diplomacy.nation_liberated[c] { 1 } else { 0 };
                entered[base + c] = if e.diplomacy.nation_entered_war[c] { 1 } else { 0 };
                cas[base + c] = e.nation_casualties[c];
            }
            let fv = e.faction_vp_held();
            for f in 0..3 {
                fac_vp[i * 3 + f] = fv[f] / e.faction_initial_vp[f].max(1.0);
                fac_conv[i * 3 + f] = e.naval.faction_convoy_eff[f];
                fac_enc[i * 3 + f] = e.faction_enc_kills[f];
            }
            barb[i] = if e.diplomacy.at_war[0][2] { 1 } else { 0 };
            cur_year[i] = GrandSystemsState::current_year_float(&e.scenario.start_date, e.hour);
        }

        let d = PyDict::new(py);
        d.set_item("civ", PyArray1::from_vec(py, civ).reshape([b, MAX_NATIONS])?)?;
        d.set_item("mil", PyArray1::from_vec(py, mil).reshape([b, MAX_NATIONS])?)?;
        d.set_item("dockyards", PyArray1::from_vec(py, dy).reshape([b, MAX_NATIONS])?)?;
        d.set_item("ships", PyArray1::from_vec(py, ships).reshape([b, MAX_NATIONS])?)?;
        d.set_item("divs", PyArray1::from_vec(py, divs).reshape([b, MAX_NATIONS])?)?;
        d.set_item("focuses", PyArray1::from_vec(py, foc).reshape([b, MAX_NATIONS])?)?;
        d.set_item("techs", PyArray1::from_vec(py, tech).reshape([b, MAX_NATIONS])?)?;
        d.set_item("lend_lease_sent", PyArray1::from_vec(py, ll_sent).reshape([b, MAX_NATIONS])?)?;
        d.set_item("lend_lease_recv", PyArray1::from_vec(py, ll_recv).reshape([b, MAX_NATIONS])?)?;
        d.set_item("capitulated", PyArray1::from_vec(py, cap).reshape([b, MAX_NATIONS])?)?;
        d.set_item("liberated", PyArray1::from_vec(py, lib).reshape([b, MAX_NATIONS])?)?;
        d.set_item("entered_war", PyArray1::from_vec(py, entered).reshape([b, MAX_NATIONS])?)?;
        d.set_item("casualties", PyArray1::from_vec(py, cas).reshape([b, MAX_NATIONS])?)?;
        d.set_item("fac_vp_ratio", PyArray1::from_vec(py, fac_vp).reshape([b, 3])?)?;
        d.set_item("fac_convoy_eff", PyArray1::from_vec(py, fac_conv).reshape([b, 3])?)?;
        d.set_item("fac_enc_kills", PyArray1::from_vec(py, fac_enc).reshape([b, 3])?)?;
        d.set_item("barbarossa_active", PyArray1::from_vec(py, barb))?;
        d.set_item("cur_year", PyArray1::from_vec(py, cur_year))?;
        Ok(d)
    }

    /// Turbo V5 Batched Single-Call FFI: apply ALL 8 nations' Layer 3 actions in parallel via Rayon (1 call vs 40!).
    /// Shapes follow `[N*B, ...]` (`c*B + i`), with `skip_mask` skipping nations controlled by bots.
    /// When `only_peace=true`, envs already at war (`env.war_active`) are skipped untouched (prevents frozen-tick MIL churn!).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (macro_vec, focus_ids, tech_ids, decision_ids, exp_lines, sticky_ops, design_ops, m2_ops, m3_ops, ll_ops, skip_mask, only_peace=false))]
    fn apply_l3_all_nations<'py>(
        &mut self,
        py: Python<'py>,
        macro_vec: PyReadonlyArray2<'py, f32>,
        focus_ids: PyReadonlyArray1<'py, u8>,
        tech_ids: PyReadonlyArray1<'py, u8>,
        decision_ids: PyReadonlyArray1<'py, u8>,
        exp_lines: PyReadonlyArray1<'py, u8>,
        sticky_ops: PyReadonlyArray1<'py, u8>,
        design_ops: PyReadonlyArray1<'py, u8>,
        m2_ops: PyReadonlyArray2<'py, u8>,
        m3_ops: PyReadonlyArray2<'py, u8>,
        ll_ops: PyReadonlyArray1<'py, u8>,
        skip_mask: u8,
        only_peace: bool,
    ) -> PyResult<()> {
        let b = self.envs.len();
        let nn = self.scenario.num_nations();
        let mv = macro_vec.as_slice()?;
        let fa = focus_ids.as_slice()?;
        let ta = tech_ids.as_slice()?;
        let da = decision_ids.as_slice()?;
        let ex = exp_lines.as_slice()?;
        let so = sticky_ops.as_slice()?;
        let ds = design_ops.as_slice()?;
        let m2 = m2_ops.as_slice()?;
        let m3 = m3_ops.as_slice()?;
        let ll = ll_ops.as_slice()?;
        let nb = nn * b;
        if mv.len() != nb * MACRO_CONT_DIM || fa.len() != nb || m2.len() != nb * 4 || m3.len() != nb * 2 || ll.len() != nb {
            return Err(pyo3::exceptions::PyValueError::new_err("Invalid apply_l3_all_nations tensor shapes"));
        }
        py.allow_threads(|| {
            self.envs.par_iter_mut().enumerate().for_each(|(i, env)| {
                if only_peace && env.war_active {
                    return;
                }
                let cur_year = GrandSystemsState::current_year_float(&env.scenario.start_date, env.hour);
                for c in 0..env.num_nations.min(nn) {
                    if (skip_mask & (1u8 << c)) != 0 || env.diplomacy.nation_capitulated[c] {
                        continue;
                    }
                    let idx = c * b + i;
                    let country = c as CountryId;
                    let row = &mv[idx * MACRO_CONT_DIM..(idx + 1) * MACRO_CONT_DIM];
                    env.economy[c].set_macro_policy(
                        [row[0], row[1], row[2], row[3], row[4], row[5]],
                        [row[6], row[7], row[8], row[9], row[10], row[11], row[12], row[13]],
                        [row[14], row[15], row[16]],
                    );
                    env.steer_sticky_lines_toward_weights(c);
                    let nation_war = env.diplomacy.is_nation_at_war(country, env.war_active);
                    {
                        let (g_mut, e_mut) = (&mut env.grand[c], &mut env.economy[c]);
                        g_mut.try_select_focus(country, fa[idx], nation_war, cur_year);
                        g_mut.try_select_research(ta[idx]);
                        g_mut.try_enact_decision_v5(e_mut, country, da[idx], nation_war, env.is_8nation);
                    }
                    let li = (ex[idx] as usize).min(me_sim::designer::MAX_PROD_LINES - 1);
                    if env.sticky_prod[c].lines[li].active {
                        env.sticky_prod[c].expansion_line = li as u8;
                    }
                    let sop = so[idx];
                    if (1..=10).contains(&sop) {
                        let target_l = sop - 1;
                        let donor = env.sticky_prod[c]
                            .lines
                            .iter()
                            .enumerate()
                            .filter(|&(j, l)| j as u8 != target_l && l.active && l.assigned_mils >= 4)
                            .max_by_key(|(_, l)| l.assigned_mils)
                            .map(|(j, _)| j as u8);
                        if let Some(from_l) = donor {
                            let eb = env.grand[c].prod_eff_base();
                            let ec = env.grand[c].prod_eff_cap();
                            env.sticky_prod[c].transfer_mils(from_l, target_l, 5, eb, ec);
                        }
                    } else if (11..=20).contains(&sop) {
                        let target_l = sop - 11;
                        let eq = env.sticky_prod[c].lines[target_l as usize].equip_type;
                        let tier = env.latest_tech_tier_for_equip(c, eq);
                        env.sticky_prod[c].upgrade_or_open_line(target_l, eq, tier, &env.grand[c]);
                    }
                    let dop = ds[idx];
                    if dop > 0 && env.grand[c].army_xp >= 10.0 {
                        let n_tmpl = env.designer[c].templates.len();
                        if n_tmpl >= 2 {
                            let slot = if dop % 2 == 0 { (n_tmpl - 1) as u8 } else { (n_tmpl - 2) as u8 };
                            if dop <= 14 {
                                env.designer[c].try_mutate(&mut env.grand[c], slot, 0, dop - 1);
                            } else if dop <= 22 {
                                env.designer[c].try_mutate(&mut env.grand[c], slot, 2, dop - 15);
                            }
                        }
                    }
                    let m2b = idx * 4;
                    env.apply_m2_rl_actions(country, m2[m2b], m2[m2b + 1], m2[m2b + 2], m2[m2b + 3]);
                    let m3b = idx * 2;
                    env.apply_m3_rl_actions(country, m3[m3b], m3[m3b + 1]);
                    if ll[idx] > 0 {
                        env.apply_lend_lease_op(country, ll[idx]);
                    }
                }
            });
        });
        Ok(())
    }

    /// Turbo V5 Batched Single-Call FFI: apply ALL 8 nations' Layer 2 `24x36x4` directives in parallel (1 call vs 8!).
    /// `dir_maps`: `[B, N, 3456]` (`4 * 864`), `air_prios`: `[B, N, R]`, `cp_acts`: `[B, N, 6]`.
    fn apply_l2_all_nations<'py>(
        &mut self,
        py: Python<'py>,
        dir_maps: PyReadonlyArray3<'py, f32>,
        air_prios: PyReadonlyArray3<'py, f32>,
        cp_acts: PyReadonlyArray3<'py, u8>,
        skip_mask: u8,
    ) -> PyResult<()> {
        let b = self.envs.len();
        let nn = self.scenario.num_nations();
        let nr = self.scenario.regions.len();
        let dm = dir_maps.as_slice()?;
        let ap = air_prios.as_slice()?;
        let cp = cp_acts.as_slice()?;
        if dm.len() != b * nn * 3456 || ap.len() != b * nn * nr || cp.len() != b * nn * 6 {
            return Err(pyo3::exceptions::PyValueError::new_err("Invalid apply_l2_all_nations tensor shapes"));
        }
        py.allow_threads(|| {
            self.envs.par_iter_mut().enumerate().for_each(|(i, env)| {
                for c in 0..env.num_nations.min(nn) {
                    if (skip_mask & (1u8 << c)) != 0 {
                        continue;
                    }
                    let base_d = (i * nn + c) * 3456;
                    let td = &mut env.theater_directive[c];
                    td.grid_h = 24;
                    td.grid_w = 36;
                    td.offensive_map.clear();
                    td.offensive_map.extend_from_slice(&dm[base_d..base_d + 864]);
                    td.defensive_map.clear();
                    td.defensive_map.extend_from_slice(&dm[base_d + 864..base_d + 1728]);
                    td.armor_map.clear();
                    td.armor_map.extend_from_slice(&dm[base_d + 1728..base_d + 2592]);
                    td.spec_map.clear();
                    td.spec_map.extend_from_slice(&dm[base_d + 2592..base_d + 3456]);
                    let base_a = (i * nn + c) * nr;
                    env.air_region_priority[c].copy_from_slice(&ap[base_a..base_a + nr]);
                    let base_c = (i * nn + c) * 6;
                    for aid in 0..6 {
                        let ab = cp[base_c + aid];
                        if ab > 0 && ab <= 4 {
                            env.command[c].try_activate_ability(aid as u8, ab - 1);
                        }
                    }
                }
            });
        });
        Ok(())
    }

    /// Zero-Alloc Pinned-Buffer Direct Write for `compact_v5` (eliminates 14 per-step heap allocs + enables 0.77ms PCIe DMA!).
    #[allow(clippy::too_many_arguments)]
    fn write_compact_v5_into<'py>(
        &self,
        py: Python<'py>,
        mut controllers: PyReadwriteArray2<'py, u8>,
        mut prov_supply: PyReadwriteArray2<'py, u8>,
        mut prov_encircled: PyReadwriteArray2<'py, u8>,
        mut fog_visible: PyReadwriteArray3<'py, u8>,
        mut fog_known_ctrl: PyReadwriteArray3<'py, u8>,
        mut belief_str: PyReadwriteArray3<'py, u8>,
        mut belief_arm_age: PyReadwriteArray3<'py, u8>,
        mut reg_air_weather: PyReadwriteArray3<'py, f32>,
        mut env_scalars: PyReadwriteArray2<'py, f32>,
        mut nation_flags: PyReadwriteArray2<'py, u8>,
        mut doctrine_modes: PyReadwriteArray2<'py, u8>,
        mut unit_provs: PyReadwriteArray2<'py, i32>,
        mut unit_base: PyReadwriteArray3<'py, f32>,
        mut unit_meta: PyReadwriteArray3<'py, u8>,
    ) -> PyResult<()> {
        let n = self.scenario.provinces.len();
        let r = self.scenario.regions.len();
        let u = self.scenario.initial_units.len();
        let ctrl_s = controllers.as_slice_mut()?;
        let sup_s = prov_supply.as_slice_mut()?;
        let enc_s = prov_encircled.as_slice_mut()?;
        let fvis_s = fog_visible.as_slice_mut()?;
        let fkctrl_s = fog_known_ctrl.as_slice_mut()?;
        let bstr_s = belief_str.as_slice_mut()?;
        let baa_s = belief_arm_age.as_slice_mut()?;
        let raw_s = reg_air_weather.as_slice_mut()?;
        let esc_s = env_scalars.as_slice_mut()?;
        let nf_s = nation_flags.as_slice_mut()?;
        let dm_s = doctrine_modes.as_slice_mut()?;
        let up_s = unit_provs.as_slice_mut()?;
        let ub_s = unit_base.as_slice_mut()?;
        let um_s = unit_meta.as_slice_mut()?;

        py.allow_threads(|| {
            fill_compact_v5_slices(
                &self.envs, n, r, u,
                ctrl_s, sup_s, enc_s, fvis_s, fkctrl_s, bstr_s, baa_s,
                raw_s, esc_s, nf_s, dm_s, up_s, ub_s, um_s,
            );
        });
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_compact_v5_slices(
    sims: &[SimState],
    n: usize,
    r: usize,
    u: usize,
    controllers: &mut [u8],
    prov_supply: &mut [u8],
    prov_encircled: &mut [u8],
    fog_visible: &mut [u8],
    fog_known_ctrl: &mut [u8],
    belief_str: &mut [u8],
    belief_arm_age: &mut [u8],
    reg_air_weather: &mut [f32],
    env_scalars: &mut [f32],
    nation_flags: &mut [u8],
    doctrine_modes: &mut [u8],
    unit_provs: &mut [i32],
    unit_base: &mut [f32],
    unit_meta: &mut [u8],
) {
    controllers
        .par_chunks_mut(n)
        .zip(prov_supply.par_chunks_mut(n))
        .zip(prov_encircled.par_chunks_mut(n))
        .zip(fog_visible.par_chunks_mut(3 * n))
        .zip(fog_known_ctrl.par_chunks_mut(3 * n))
        .zip(belief_str.par_chunks_mut(3 * n))
        .zip(belief_arm_age.par_chunks_mut(3 * n))
        .zip(reg_air_weather.par_chunks_mut(r * 3))
        .zip(env_scalars.par_chunks_mut(12))
        .zip(nation_flags.par_chunks_mut(MAX_NATIONS))
        .zip(doctrine_modes.par_chunks_mut(MAX_NATIONS))
        .zip(unit_provs.par_chunks_mut(u))
        .zip(unit_base.par_chunks_mut(u * 12))
        .zip(unit_meta.par_chunks_mut(u * 4))
        .enumerate()
        .for_each(
            |(i, (((((((((((((ctrl, sup), enc), fvis), fkctrl), bstr), baa), raw), esc), nf), dm), up), ub), um))| {
                let env = &sims[i];
                ctrl.copy_from_slice(&env.controllers);
                for j in 0..n {
                    sup[j] = (env.prov_supply_ratio[j].clamp(0.0, 1.0) * 255.0) as u8;
                    enc[j] = if env.prov_encircled[j] { 1 } else { 0 };
                }
                for f in 0..3 {
                    let fg = &env.fog[f];
                    let off = f * n;
                    fvis[off..off + n].copy_from_slice(&fg.visible);
                    fkctrl[off..off + n].copy_from_slice(&fg.known_controller);
                    for j in 0..n {
                        bstr[off + j] = ((fg.belief_enemy_strength[j] / 1200.0).clamp(0.0, 1.0) * 255.0) as u8;
                        let a = ((fg.belief_enemy_armor[j] / 6.0).clamp(0.0, 1.0) * 15.0) as u8;
                        let h = (fg.hours_since_seen[j] / 16).min(15) as u8;
                        baa[off + j] = (a << 4) | h;
                    }
                }
                for (ri, rs) in env.regions.iter().enumerate() {
                    raw[ri * 3] = rs.ger_air_sup;
                    raw[ri * 3 + 1] = rs.comintern_air_sup;
                    raw[ri * 3 + 2] = rs.weather as f32 / 3.0;
                }
                let cur_year = GrandSystemsState::current_year_float(&env.scenario.start_date, env.hour);
                esc[0] = env.hour as f32;
                esc[1] = env.fog[0].army_intel;
                esc[2] = env.fog[1].army_intel;
                esc[3] = env.fog[2].army_intel;
                esc[4] = if env.war_active { 1.0 } else { 0.0 };
                esc[5] = if env.diplomacy.at_war[0][1] { 1.0 } else { 0.0 };
                esc[6] = if env.diplomacy.at_war[0][2] { 1.0 } else { 0.0 };
                esc[7] = if env.diplomacy.at_war[1][2] { 1.0 } else { 0.0 };
                esc[8] = if env.is_8nation && env.diplomacy.nation_entered_war[NATION_USA as usize] { 1.0 } else { 0.0 };
                esc[9] = if env.is_8nation { 1.0 } else { 0.0 };
                esc[10] = env.scenario.max_days as f32;
                esc[11] = cur_year;

                for c in 0..MAX_NATIONS {
                    let mut fl = 0u8;
                    if c < env.num_nations {
                        if !env.diplomacy.nation_capitulated[c] { fl |= 1; }
                        if env.diplomacy.nation_entered_war[c] { fl |= 2; }
                        if env.diplomacy.is_nation_at_war(c as CountryId, env.war_active) { fl |= 4; }
                        if env.diplomacy.nation_liberated[c] { fl |= 8; }
                    }
                    nf[c] = fl;
                    dm[c] = env.doctrine_mode[c];
                }

                for (uid, unit) in env.units.iter().enumerate() {
                    up[uid] = unit.prov as i32;
                    let mb = uid * 4;
                    um[mb] = unit.country;
                    let active = unit.alive && !unit.retreating;
                    um[mb + 1] = if active { 1 } else { 0 };
                    um[mb + 3] = if unit.alive { 1 } else { 0 };
                    let mut slot = 0u8;
                    if active {
                        if let Some(tp) = unit.target_prov {
                            if let Some(k) = env.scenario.neighbors(unit.prov).iter().position(|e| e.to == tp) {
                                slot = (k + 1) as u8;
                            }
                        }
                    }
                    um[mb + 2] = slot;

                    let fb = uid * 12;
                    if unit.alive {
                        let uc = (unit.country as usize).min(MAX_NATIONS - 1);
                        let t = &env.designer[uc].templates[unit.template_id as usize];
                        ub[fb] = unit.org / t.max_org.max(1.0);
                        ub[fb + 1] = unit.hp / t.max_hp.max(1.0);
                        ub[fb + 2] = unit.supply_ratio;
                        ub[fb + 3] = if unit.encircled { 1.0 } else { 0.0 };
                        ub[fb + 4] = if t.is_armor { 1.0 } else { 0.0 };
                        ub[fb + 5] = if t.is_motorized { 1.0 } else { 0.0 };
                        ub[fb + 6] = t.speed_kmh / 12.0;
                        ub[fb + 7] = (t.soft_attack + t.breakthrough) / 250.0;
                        ub[fb + 8] = unit.entrenchment / 10.0;
                        ub[fb + 9] = unit.planning / 0.30;
                        ub[fb + 10] = if unit.target_prov.is_some() { 1.0 } else { 0.0 };
                        ub[fb + 11] = unit.move_progress.clamp(0.0, 1.0);
                    } else {
                        ub[fb..fb + 12].fill(0.0);
                    }
                }
            },
        );
}

fn pack_compact_v5_from_sims<'py>(
    py: Python<'py>,
    scenario: &TheaterScenario,
    sims: &[SimState],
) -> PyResult<Bound<'py, PyDict>> {
    let b = sims.len();
    let n = scenario.provinces.len();
    let r = scenario.regions.len();
    let u = scenario.initial_units.len();

    let (
        controllers,
        prov_supply,
        prov_encircled,
        fog_visible,
        fog_known_ctrl,
        belief_str,
        belief_arm_age,
        reg_air_weather,
        env_scalars,
        nation_flags,
        doctrine_modes,
        unit_provs,
        unit_base,
        unit_meta,
    ) = py.allow_threads(|| {
        let mut controllers = vec![0u8; b * n];
        let mut prov_supply = vec![0u8; b * n];
        let mut prov_encircled = vec![0u8; b * n];
        let mut fog_visible = vec![0u8; b * 3 * n];
        let mut fog_known_ctrl = vec![0u8; b * 3 * n];
        let mut belief_str = vec![0u8; b * 3 * n];
        let mut belief_arm_age = vec![0u8; b * 3 * n];
        let mut reg_air_weather = vec![0.0f32; b * r * 3];
        let mut env_scalars = vec![0.0f32; b * 12];
        let mut nation_flags = vec![0u8; b * MAX_NATIONS];
        let mut doctrine_modes = vec![0u8; b * MAX_NATIONS];
        let mut unit_provs = vec![0i32; b * u];
        let mut unit_base = vec![0.0f32; b * u * 12];
        let mut unit_meta = vec![0u8; b * u * 4];

        controllers
            .par_chunks_mut(n)
            .zip(prov_supply.par_chunks_mut(n))
            .zip(prov_encircled.par_chunks_mut(n))
            .zip(fog_visible.par_chunks_mut(3 * n))
            .zip(fog_known_ctrl.par_chunks_mut(3 * n))
            .zip(belief_str.par_chunks_mut(3 * n))
            .zip(belief_arm_age.par_chunks_mut(3 * n))
            .zip(reg_air_weather.par_chunks_mut(r * 3))
            .zip(env_scalars.par_chunks_mut(12))
            .zip(nation_flags.par_chunks_mut(MAX_NATIONS))
            .zip(doctrine_modes.par_chunks_mut(MAX_NATIONS))
            .zip(unit_provs.par_chunks_mut(u))
            .zip(unit_base.par_chunks_mut(u * 12))
            .zip(unit_meta.par_chunks_mut(u * 4))
            .enumerate()
            .for_each(
                |(i, (((((((((((((ctrl, sup), enc), fvis), fkctrl), bstr), baa), raw), esc), nf), dm), up), ub), um))| {
                    let env = &sims[i];
                    ctrl.copy_from_slice(&env.controllers);
                    for j in 0..n {
                        sup[j] = (env.prov_supply_ratio[j].clamp(0.0, 1.0) * 255.0) as u8;
                        enc[j] = if env.prov_encircled[j] { 1 } else { 0 };
                    }
                    for f in 0..3 {
                        let fg = &env.fog[f];
                        let off = f * n;
                        fvis[off..off + n].copy_from_slice(&fg.visible);
                        fkctrl[off..off + n].copy_from_slice(&fg.known_controller);
                        for j in 0..n {
                            bstr[off + j] = ((fg.belief_enemy_strength[j] / 1200.0).clamp(0.0, 1.0) * 255.0) as u8;
                            let a = ((fg.belief_enemy_armor[j] / 6.0).clamp(0.0, 1.0) * 15.0) as u8;
                            let h = (fg.hours_since_seen[j] / 16).min(15) as u8;
                            baa[off + j] = (a << 4) | h;
                        }
                    }
                    for (ri, rs) in env.regions.iter().enumerate() {
                        raw[ri * 3] = rs.ger_air_sup;
                        raw[ri * 3 + 1] = rs.comintern_air_sup;
                        raw[ri * 3 + 2] = rs.weather as f32 / 3.0;
                    }
                    let cur_year = GrandSystemsState::current_year_float(&env.scenario.start_date, env.hour);
                    esc[0] = env.hour as f32;
                    esc[1] = env.fog[0].army_intel;
                    esc[2] = env.fog[1].army_intel;
                    esc[3] = env.fog[2].army_intel;
                    esc[4] = if env.war_active { 1.0 } else { 0.0 };
                    esc[5] = if env.diplomacy.at_war[0][1] { 1.0 } else { 0.0 };
                    esc[6] = if env.diplomacy.at_war[0][2] { 1.0 } else { 0.0 };
                    esc[7] = if env.diplomacy.at_war[1][2] { 1.0 } else { 0.0 };
                    esc[8] = if env.is_8nation && env.diplomacy.nation_entered_war[NATION_USA as usize] { 1.0 } else { 0.0 };
                    esc[9] = if env.is_8nation { 1.0 } else { 0.0 };
                    esc[10] = env.scenario.max_days as f32;
                    esc[11] = cur_year;

                    for c in 0..MAX_NATIONS {
                        let mut fl = 0u8;
                        if c < env.num_nations {
                            if !env.diplomacy.nation_capitulated[c] { fl |= 1; }
                            if env.diplomacy.nation_entered_war[c] { fl |= 2; }
                            if env.diplomacy.is_nation_at_war(c as CountryId, env.war_active) { fl |= 4; }
                            if env.diplomacy.nation_liberated[c] { fl |= 8; }
                        }
                        nf[c] = fl;
                        dm[c] = env.doctrine_mode[c];
                    }

                    for (uid, unit) in env.units.iter().enumerate() {
                        up[uid] = unit.prov as i32;
                        let mb = uid * 4;
                        um[mb] = unit.country;
                        let active = unit.alive && !unit.retreating;
                        um[mb + 1] = if active { 1 } else { 0 };
                        um[mb + 3] = if unit.alive { 1 } else { 0 };
                        let mut slot = 0u8;
                        if active {
                            if let Some(tp) = unit.target_prov {
                                if let Some(k) = env
                                    .scenario
                                    .neighbors(unit.prov)
                                    .iter()
                                    .position(|e| e.to == tp)
                                {
                                    slot = (k + 1) as u8;
                                }
                            }
                        }
                        um[mb + 2] = slot;

                        if unit.alive {
                            let uc = (unit.country as usize).min(MAX_NATIONS - 1);
                            let t = &env.designer[uc].templates[unit.template_id as usize];
                            let fb = uid * 12;
                            ub[fb] = unit.org / t.max_org.max(1.0);
                            ub[fb + 1] = unit.hp / t.max_hp.max(1.0);
                            ub[fb + 2] = unit.supply_ratio;
                            ub[fb + 3] = if unit.encircled { 1.0 } else { 0.0 };
                            ub[fb + 4] = if t.is_armor { 1.0 } else { 0.0 };
                            ub[fb + 5] = if t.is_motorized { 1.0 } else { 0.0 };
                            ub[fb + 6] = t.speed_kmh / 12.0;
                            ub[fb + 7] = (t.soft_attack + t.breakthrough) / 250.0;
                            ub[fb + 8] = unit.entrenchment / 10.0;
                            ub[fb + 9] = unit.planning / 0.30;
                            ub[fb + 10] = if unit.target_prov.is_some() { 1.0 } else { 0.0 };
                            ub[fb + 11] = unit.move_progress.clamp(0.0, 1.0);
                        }
                    }
                },
            );

        (
            controllers,
            prov_supply,
            prov_encircled,
            fog_visible,
            fog_known_ctrl,
            belief_str,
            belief_arm_age,
            reg_air_weather,
            env_scalars,
            nation_flags,
            doctrine_modes,
            unit_provs,
            unit_base,
            unit_meta,
        )
    });

    let dict = PyDict::new(py);
    dict.set_item("controllers", PyArray1::from_vec(py, controllers).reshape([b, n])?)?;
    dict.set_item("prov_supply", PyArray1::from_vec(py, prov_supply).reshape([b, n])?)?;
    dict.set_item("prov_encircled", PyArray1::from_vec(py, prov_encircled).reshape([b, n])?)?;
    dict.set_item("fog_visible", PyArray1::from_vec(py, fog_visible).reshape([b, 3, n])?)?;
    dict.set_item("fog_known_ctrl", PyArray1::from_vec(py, fog_known_ctrl).reshape([b, 3, n])?)?;
    dict.set_item("belief_str", PyArray1::from_vec(py, belief_str).reshape([b, 3, n])?)?;
    dict.set_item("belief_arm_age", PyArray1::from_vec(py, belief_arm_age).reshape([b, 3, n])?)?;
    dict.set_item("reg_air_weather", PyArray1::from_vec(py, reg_air_weather).reshape([b, r, 3])?)?;
    dict.set_item("env_scalars", PyArray1::from_vec(py, env_scalars).reshape([b, 12])?)?;
    dict.set_item("nation_flags", PyArray1::from_vec(py, nation_flags).reshape([b, MAX_NATIONS])?)?;
    dict.set_item("doctrine_modes", PyArray1::from_vec(py, doctrine_modes).reshape([b, MAX_NATIONS])?)?;
    dict.set_item("unit_provs", PyArray1::from_vec(py, unit_provs).reshape([b, u])?)?;
    dict.set_item("unit_base", PyArray1::from_vec(py, unit_base).reshape([b, u, 12])?)?;
    dict.set_item("unit_meta", PyArray1::from_vec(py, unit_meta).reshape([b, u, 4])?)?;
    Ok(dict)
}

fn pack_compact_from_sims<'py>(
    py: Python<'py>,
    scenario: &TheaterScenario,
    sims: &[SimState],
) -> PyResult<Bound<'py, PyDict>> {
    let b = sims.len();
    let n = scenario.provinces.len();
    let r = scenario.regions.len();
    let u = scenario.initial_units.len();

    let (
        controllers,
        prov_supply,
        prov_flags,
        belief_str,
        belief_arm_age,
        reg_air_weather,
        env_scalars,
        unit_provs,
        unit_base,
        unit_meta,
    ) = py.allow_threads(|| {
        let mut controllers = vec![0u8; b * n];
        let mut prov_supply = vec![0u8; b * n];
        let mut prov_flags = vec![0u8; b * n];
        let mut belief_str = vec![0u8; b * 2 * n];
        let mut belief_arm_age = vec![0u8; b * 2 * n];
        let mut reg_air_weather = vec![0.0f32; b * r * 2];
        let mut env_scalars = vec![0.0f32; b * 5];
        let mut unit_provs = vec![0i32; b * u];
        let mut unit_base = vec![0.0f32; b * u * 12];
        let mut unit_meta = vec![0u8; b * u * 4];

        controllers
            .par_chunks_mut(n)
            .zip(prov_supply.par_chunks_mut(n))
            .zip(prov_flags.par_chunks_mut(n))
            .zip(belief_str.par_chunks_mut(2 * n))
            .zip(belief_arm_age.par_chunks_mut(2 * n))
            .zip(reg_air_weather.par_chunks_mut(r * 2))
            .zip(env_scalars.par_chunks_mut(5))
            .zip(unit_provs.par_chunks_mut(u))
            .zip(unit_base.par_chunks_mut(u * 12))
            .zip(unit_meta.par_chunks_mut(u * 4))
            .enumerate()
            .for_each(
                |(i, (((((((((ctrl, sup), flg), bstr), baa), raw), esc), up), ub), um))| {
                    let env = &sims[i];
                    ctrl.copy_from_slice(&env.controllers);
                    let f0 = &env.fog[0];
                    let f1 = &env.fog[1];
                    for j in 0..n {
                        sup[j] = (env.prov_supply_ratio[j].clamp(0.0, 1.0) * 255.0) as u8;
                        let mut bf = 0u8;
                        if env.prov_encircled[j] {
                            bf |= 1;
                        }
                        if f0.visible[j] != 0 {
                            bf |= 2;
                        }
                        if f1.visible[j] != 0 {
                            bf |= 4;
                        }
                        let k0 = f0.known_controller[j];
                        if k0 == COUNTRY_POL || (k0 == COUNTRY_COMINTERN && env.diplomacy.at_war[0][2]) {
                            bf |= 8;
                        } else if k0 == COUNTRY_NEUTRAL || k0 == COUNTRY_COMINTERN {
                            bf |= 32;
                        }
                        let k1 = f1.known_controller[j];
                        if k1 == COUNTRY_POL {
                            bf |= 16;
                        } else if k1 == COUNTRY_NEUTRAL || k1 == COUNTRY_COMINTERN {
                            bf |= 64;
                        }
                        flg[j] = bf;

                        bstr[j] = ((f0.belief_enemy_strength[j] / 1200.0).clamp(0.0, 1.0)
                            * 255.0) as u8;
                        bstr[n + j] = ((f1.belief_enemy_strength[j] / 1200.0).clamp(0.0, 1.0)
                            * 255.0) as u8;

                        let a0 = ((f0.belief_enemy_armor[j] / 6.0).clamp(0.0, 1.0) * 15.0) as u8;
                        let h0 = (f0.hours_since_seen[j] / 16).min(15) as u8;
                        baa[j] = (a0 << 4) | h0;

                        let a1 = ((f1.belief_enemy_armor[j] / 6.0).clamp(0.0, 1.0) * 15.0) as u8;
                        let h1 = (f1.hours_since_seen[j] / 16).min(15) as u8;
                        baa[n + j] = (a1 << 4) | h1;
                    }
                    for (ri, rs) in env.regions.iter().enumerate() {
                        raw[ri * 2] = rs.ger_air_sup;
                        raw[ri * 2 + 1] = rs.weather as f32 / 3.0;
                    }
                    esc[0] = env.hour as f32;
                    esc[1] = f0.army_intel;
                    esc[2] = f1.army_intel;
                    esc[3] = env.doctrine_mode[0] as f32;
                    esc[4] = env.doctrine_mode[1] as f32;

                    for (uid, unit) in env.units.iter().enumerate() {
                        up[uid] = unit.prov as i32;
                        let mb = uid * 4;
                        um[mb] = unit.country;
                        let active = unit.alive && !unit.retreating;
                        um[mb + 1] = if active { 1 } else { 0 };
                        um[mb + 3] = if unit.alive { 1 } else { 0 };
                        let mut slot = 0u8;
                        if active {
                            if let Some(tp) = unit.target_prov {
                                if let Some(k) = env
                                    .scenario
                                    .neighbors(unit.prov)
                                    .iter()
                                    .position(|e| e.to == tp)
                                {
                                    slot = (k + 1) as u8;
                                }
                            }
                        }
                        um[mb + 2] = slot;

                        if unit.alive {
                            let uc = (unit.country as usize).min(MAX_NATIONS - 1);
                            let t = &env.designer[uc].templates[unit.template_id as usize];
                            let fb = uid * 12;
                            ub[fb] = unit.org / t.max_org.max(1.0);
                            ub[fb + 1] = unit.hp / t.max_hp.max(1.0);
                            ub[fb + 2] = unit.supply_ratio;
                            ub[fb + 3] = if unit.encircled { 1.0 } else { 0.0 };
                            ub[fb + 4] = if t.is_armor { 1.0 } else { 0.0 };
                            ub[fb + 5] = if t.is_motorized { 1.0 } else { 0.0 };
                            ub[fb + 6] = t.speed_kmh / 12.0;
                            ub[fb + 7] = (t.soft_attack + t.breakthrough) / 250.0;
                            ub[fb + 8] = unit.entrenchment / 10.0;
                            ub[fb + 9] = unit.planning / 0.30;
                            ub[fb + 10] = if unit.target_prov.is_some() { 1.0 } else { 0.0 };
                            ub[fb + 11] = unit.move_progress.clamp(0.0, 1.0);
                        }
                    }
                },
            );

        (
            controllers,
            prov_supply,
            prov_flags,
            belief_str,
            belief_arm_age,
            reg_air_weather,
            env_scalars,
            unit_provs,
            unit_base,
            unit_meta,
        )
    });

    let dict = PyDict::new(py);
    dict.set_item("controllers", PyArray1::from_vec(py, controllers).reshape([b, n])?)?;
    dict.set_item("prov_supply", PyArray1::from_vec(py, prov_supply).reshape([b, n])?)?;
    dict.set_item("prov_flags", PyArray1::from_vec(py, prov_flags).reshape([b, n])?)?;
    dict.set_item("belief_str", PyArray1::from_vec(py, belief_str).reshape([b, 2, n])?)?;
    dict.set_item(
        "belief_arm_age",
        PyArray1::from_vec(py, belief_arm_age).reshape([b, 2, n])?,
    )?;
    dict.set_item(
        "reg_air_weather",
        PyArray1::from_vec(py, reg_air_weather).reshape([b, r, 2])?,
    )?;
    dict.set_item("env_scalars", PyArray1::from_vec(py, env_scalars).reshape([b, 5])?)?;
    dict.set_item("unit_provs", PyArray1::from_vec(py, unit_provs).reshape([b, u])?)?;
    dict.set_item("unit_base", PyArray1::from_vec(py, unit_base).reshape([b, u, 12])?)?;
    dict.set_item("unit_meta", PyArray1::from_vec(py, unit_meta).reshape([b, u, 4])?)?;
    Ok(dict)
}

#[allow(clippy::too_many_arguments)]
fn pack_obs_dict<'py>(
    py: Python<'py>,
    b: usize,
    n: usize,
    u: usize,
    act_dim: usize,
    actor_prov: Vec<f32>,
    critic_prov: Vec<f32>,
    unit_feats: Vec<f32>,
    unit_provs: Vec<i32>,
    unit_target_slot: Vec<u8>,
    unit_alive: Vec<u8>,
    action_mask: Vec<u8>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item(
        "actor_prov",
        PyArray1::from_vec(py, actor_prov).reshape([b, n, PROV_FEAT_DIM])?,
    )?;
    dict.set_item(
        "critic_prov",
        PyArray1::from_vec(py, critic_prov).reshape([b, n, PROV_FEAT_DIM])?,
    )?;
    dict.set_item(
        "unit_feats",
        PyArray1::from_vec(py, unit_feats).reshape([b, u, UNIT_FEAT_DIM])?,
    )?;
    dict.set_item(
        "unit_provs",
        PyArray1::from_vec(py, unit_provs).reshape([b, u])?,
    )?;
    dict.set_item(
        "unit_target_slot",
        PyArray1::from_vec(py, unit_target_slot).reshape([b, u])?,
    )?;
    dict.set_item(
        "unit_alive",
        PyArray1::from_vec(py, unit_alive).reshape([b, u])?,
    )?;
    dict.set_item(
        "action_mask",
        PyArray1::from_vec(py, action_mask).reshape([b, u, act_dim])?,
    )?;
    Ok(dict)
}

fn pack_step_dict<'py>(
    py: Python<'py>,
    results: Vec<(f32, f32, u8, i8, f32, u16, u16, u16)>,
) -> PyResult<Bound<'py, PyDict>> {
    let n = results.len();
    let mut r_ger = Vec::with_capacity(n);
    let mut r_pol = Vec::with_capacity(n);
    let mut dones = Vec::with_capacity(n);
    let mut winners = Vec::with_capacity(n);
    let mut pol_vp = Vec::with_capacity(n);
    let mut ger_enc = Vec::with_capacity(n);
    let mut pol_enc = Vec::with_capacity(n);
    let mut ep_days = Vec::with_capacity(n);

    for (rg, rp, d, w, vp, ge, pe, days) in results {
        r_ger.push(rg);
        r_pol.push(rp);
        dones.push(d);
        winners.push(w);
        pol_vp.push(vp);
        ger_enc.push(ge);
        pol_enc.push(pe);
        ep_days.push(days);
    }

    let dict = PyDict::new(py);
    dict.set_item("reward_ger", PyArray1::from_vec(py, r_ger))?;
    dict.set_item("reward_pol", PyArray1::from_vec(py, r_pol))?;
    dict.set_item("done", PyArray1::from_vec(py, dones))?;
    dict.set_item("winner", PyArray1::from_vec(py, winners))?;
    dict.set_item("ep_pol_vp_ratio", PyArray1::from_vec(py, pol_vp))?;
    dict.set_item("ep_ger_enc_kills", PyArray1::from_vec(py, ger_enc))?;
    dict.set_item("ep_pol_enc_kills", PyArray1::from_vec(py, pol_enc))?;
    dict.set_item("ep_days", PyArray1::from_vec(py, ep_days))?;
    Ok(dict)
}

fn pack_mega_step_dict<'py>(
    py: Python<'py>,
    results: Vec<(f32, f32, u8, i8, f32, u16, u16, u16, u32, u32, u8)>,
) -> PyResult<Bound<'py, PyDict>> {
    let n = results.len();
    let mut r_ger = Vec::with_capacity(n);
    let mut r_pol = Vec::with_capacity(n);
    let mut dones = Vec::with_capacity(n);
    let mut winners = Vec::with_capacity(n);
    let mut pol_vp = Vec::with_capacity(n);
    let mut ger_enc = Vec::with_capacity(n);
    let mut pol_enc = Vec::with_capacity(n);
    let mut ep_days = Vec::with_capacity(n);
    let mut ger_mil = Vec::with_capacity(n);
    let mut pol_mil = Vec::with_capacity(n);
    let mut ger_caps = Vec::with_capacity(n);

    for (rg, rp, d, w, vp, ge, pe, days, gm, pm, gc) in results {
        r_ger.push(rg);
        r_pol.push(rp);
        dones.push(d);
        winners.push(w);
        pol_vp.push(vp);
        ger_enc.push(ge);
        pol_enc.push(pe);
        ep_days.push(days);
        ger_mil.push(gm);
        pol_mil.push(pm);
        ger_caps.push(gc);
    }

    let dict = PyDict::new(py);
    dict.set_item("reward_ger", PyArray1::from_vec(py, r_ger))?;
    dict.set_item("reward_pol", PyArray1::from_vec(py, r_pol))?;
    dict.set_item("done", PyArray1::from_vec(py, dones))?;
    dict.set_item("winner", PyArray1::from_vec(py, winners))?;
    dict.set_item("ep_pol_vp_ratio", PyArray1::from_vec(py, pol_vp))?;
    dict.set_item("ep_ger_enc_kills", PyArray1::from_vec(py, ger_enc))?;
    dict.set_item("ep_pol_enc_kills", PyArray1::from_vec(py, pol_enc))?;
    dict.set_item("ep_days", PyArray1::from_vec(py, ep_days))?;
    dict.set_item("ep_ger_mil", PyArray1::from_vec(py, ger_mil))?;
    dict.set_item("ep_pol_mil", PyArray1::from_vec(py, pol_mil))?;
    dict.set_item("ep_ger_caps", PyArray1::from_vec(py, ger_caps))?;
    Ok(dict)
}

#[pymodule]
fn me_sim_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MeVecEnv>()?;
    Ok(())
}
