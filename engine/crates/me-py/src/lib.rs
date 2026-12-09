//! `me-py` (`me_sim_py`): Native Single-Track `TagId(u16)` + Clausewitz IR PyO3 Environment for M5 Pointer RL!
//!
//! Zero handwritten strategic tables, zero `NATION_ALM`/`NATION_AXM` bundling:
//! - Configurable RL tag roster (default 6 Majors: `GER, ITA, ENG, FRA, USA, SOV`)
//! - 3 Historical Policy Modes (`0=StrictHistorical`, `1=HistoricalPoliticalRail`, `2=FullyOpen`)
//! - Dynamic Candidate-Set extraction `[B, N_rl, K, 32]` + legal masks + compiled AI teacher hints
//!   for Focus (`K=32`), Decision (`K=48`), Idea (`K=32`), Tech (`K=32`), Doctrine (`K=16`), Event (`K=6`)
//! - Bit-exact `capture_snapshot` / `restore_snapshot` for the Organic Snapshot Pool (`0`-desync verified!)

use me_core::*;
use me_script::ir::{CompiledScriptDb, DecisionId, DoctrineId, EventId, FocusId, IdeaId, TechId};
use me_script::vm;
use me_script::world::HistoricalPolicyMode;
use me_sim::{
    battleplan::TheaterDirective,
    bot,
    economy::{write_macro_features_v5, MACRO_FEAT_DIM_V5},
    grand_systems::{NUM_BUILD_TYPES, NUM_PROD_LINES, NUM_RECRUIT_TYPES},
    SimState, PROV_FEAT_DIM, UNIT_FEAT_DIM,
};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArray5, PyReadwriteArray2, PyReadwriteArray3,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use rayon::prelude::*;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

pub const K_FOCUS: usize = 32;
pub const K_DECISION: usize = 48;
pub const K_IDEA: usize = 32;
pub const K_TECH: usize = 32;
pub const K_DOCTRINE: usize = 16;
pub const K_EVENT: usize = 6;
pub const IR_FEAT_DIM: usize = 32;
pub const MACRO_CONT_DIM: usize = 22; // 6 build + 8 prod + 3 recruit + 4 trade/prio + 1 occ law

fn parse_policy_mode(mode: u8) -> HistoricalPolicyMode {
    match mode {
        0 => HistoricalPolicyMode::StrictHistorical,
        2 => HistoricalPolicyMode::FullyOpen,
        _ => HistoricalPolicyMode::HistoricalPoliticalRail,
    }
}

/// Map a country's live coalition into 3 stable visual fog channels (`0..3`) for GPU spatial tensors.
fn resolve_three_coalition_slots(sim: &SimState, rl_tags: &[TagId]) -> [usize; 3] {
    let mut coal_slots: [usize; 3] = [usize::MAX; 3];
    let mut used_coals: Vec<u16> = Vec::with_capacity(3);
    for &tid in rl_tags {
        let cid = sim.tag_coalition(tid);
        if !used_coals.contains(&cid) && used_coals.len() < 3 {
            let fslot = sim
                .tag_fog_slot
                .get(tid as usize)
                .copied()
                .map(|x| x as usize)
                .unwrap_or(usize::MAX);
            coal_slots[used_coals.len()] = fslot;
            used_coals.push(cid);
        }
    }
    coal_slots
}

#[pyclass]
pub struct MeVecEnv {
    scenario: Arc<TheaterScenario>,
    script_db: Arc<CompiledScriptDb>,
    envs: Vec<SimState>,
    rl_tags: Vec<TagId>,
    rl_tag_names: Vec<String>,
    policy_mode: HistoricalPolicyMode,
    step_hours: u32,
    domain_randomize: bool,
    seed_counter: u64,
    max_units: usize,
}

#[pymethods]
impl MeVecEnv {
    #[new]
    #[pyo3(signature = (
        scenario_path,
        scripts_path=None,
        num_envs=16,
        step_hours=6,
        seed=42,
        domain_randomize=true,
        rl_tags=None,
        historical_mode=1
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        scenario_path: &str,
        scripts_path: Option<&str>,
        num_envs: usize,
        step_hours: u32,
        seed: u64,
        domain_randomize: bool,
        rl_tags: Option<Vec<String>>,
        historical_mode: u8,
    ) -> PyResult<Self> {
        let sc_bytes = fs::read(scenario_path).map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!("Failed reading {}: {}", scenario_path, e))
        })?;
        let sc = TheaterScenario::from_bytes(&sc_bytes).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Failed deserializing scenario: {}", e))
        })?;
        let scenario = Arc::new(sc);

        let spath = if let Some(sp) = scripts_path {
            PathBuf::from(sp)
        } else {
            let mut pb = PathBuf::from(scenario_path);
            pb.set_file_name("magna_europa_scripts.bin");
            pb
        };
        let script_db = Arc::new(me_script::load_compiled_db(&spath).map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!(
                "Failed loading scripts {:?}: {}",
                spath, e
            ))
        })?);

        let tag_names = rl_tags.unwrap_or_else(|| {
            vec![
                "GER".to_string(),
                "ITA".to_string(),
                "ENG".to_string(),
                "FRA".to_string(),
                "USA".to_string(),
                "SOV".to_string(),
            ]
        });
        let mut resolved_tags = Vec::with_capacity(tag_names.len());
        let mut resolved_names = Vec::with_capacity(tag_names.len());
        for name in &tag_names {
            let tid = script_db.tag_id(name).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!("Unknown HOI4 country tag: {}", name))
            })?;
            resolved_tags.push(tid);
            resolved_names.push(name.clone());
        }
        if resolved_tags.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "rl_tags must contain at least one valid HOI4 tag",
            ));
        }

        let pmode = parse_policy_mode(historical_mode);
        let envs: Vec<SimState> = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                let s0 = seed.wrapping_add((i as u64) * 1009);
                let mut sim = SimState::new(scenario.clone(), script_db.clone(), pmode, s0);
                sim.set_rl_tags(resolved_tags.clone());
                sim.reset(s0, domain_randomize);
                sim
            })
            .collect();

        let max_units = scenario.initial_units.len().max(1500);
        Ok(Self {
            scenario,
            script_db,
            envs,
            rl_tags: resolved_tags,
            rl_tag_names: resolved_names,
            policy_mode: pmode,
            step_hours,
            domain_randomize,
            seed_counter: seed.wrapping_add((num_envs as u64) * 1009),
            max_units,
        })
    }

    // ---- Read-only environment properties ----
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
        self.max_units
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
        MACRO_FEAT_DIM_V5
    }
    #[getter]
    fn macro_feat_dim_v5(&self) -> usize {
        MACRO_FEAT_DIM_V5
    }
    #[getter]
    fn macro_cont_dim(&self) -> usize {
        MACRO_CONT_DIM
    }
    #[getter]
    fn num_nations(&self) -> usize {
        self.rl_tags.len()
    }
    #[getter]
    fn num_rl_tags(&self) -> usize {
        self.rl_tags.len()
    }
    #[getter]
    fn rl_tag_names(&self) -> Vec<String> {
        self.rl_tag_names.clone()
    }
    #[getter]
    fn rl_tag_ids(&self) -> Vec<u16> {
        self.rl_tags.clone()
    }
    #[getter]
    fn historical_mode(&self) -> u8 {
        match self.policy_mode {
            HistoricalPolicyMode::StrictHistorical => 0,
            HistoricalPolicyMode::HistoricalPoliticalRail => 1,
            HistoricalPolicyMode::FullyOpen => 2,
        }
    }
    #[getter]
    fn k_focus(&self) -> usize {
        K_FOCUS
    }
    #[getter]
    fn k_decision(&self) -> usize {
        K_DECISION
    }
    #[getter]
    fn k_idea(&self) -> usize {
        K_IDEA
    }
    #[getter]
    fn k_tech(&self) -> usize {
        K_TECH
    }
    #[getter]
    fn k_doctrine(&self) -> usize {
        K_DOCTRINE
    }
    #[getter]
    fn k_event(&self) -> usize {
        K_EVENT
    }
    #[getter]
    fn ir_feat_dim(&self) -> usize {
        IR_FEAT_DIM
    }
    #[getter]
    fn total_compiled_focuses(&self) -> usize {
        self.script_db.focuses.len()
    }
    #[getter]
    fn total_compiled_decisions(&self) -> usize {
        self.script_db.decisions.len()
    }
    #[getter]
    fn total_compiled_ideas(&self) -> usize {
        self.script_db.ideas.len()
    }
    #[getter]
    fn total_compiled_techs(&self) -> usize {
        self.script_db.techs.len()
    }
    #[getter]
    fn total_compiled_doctrines(&self) -> usize {
        self.script_db.doctrines.len()
    }
    #[getter]
    fn total_compiled_events(&self) -> usize {
        self.script_db.events.len()
    }

    // ---- Compiled IR name lookup helpers for auditing & interpretability ----
    fn get_focus_name(&self, fid: i32) -> String {
        if fid >= 0 && (fid as usize) < self.script_db.focuses.len() {
            self.script_db.focuses[fid as usize].name.clone()
        } else {
            String::new()
        }
    }
    fn get_decision_name(&self, did: i32) -> String {
        if did >= 0 && (did as usize) < self.script_db.decisions.len() {
            self.script_db.decisions[did as usize].name.clone()
        } else {
            String::new()
        }
    }
    fn get_idea_name(&self, iid: i32) -> String {
        if iid >= 0 && (iid as usize) < self.script_db.ideas.len() {
            self.script_db.ideas[iid as usize].name.clone()
        } else {
            String::new()
        }
    }
    fn get_tech_name(&self, tid: i32) -> String {
        if tid >= 0 && (tid as usize) < self.script_db.techs.len() {
            self.script_db.techs[tid as usize].name.clone()
        } else {
            String::new()
        }
    }
    fn get_doctrine_name(&self, did: i32) -> String {
        if did >= 0 && (did as usize) < self.script_db.doctrines.len() {
            self.script_db.doctrines[did as usize].name.clone()
        } else {
            String::new()
        }
    }
    fn get_event_name(&self, eid: i32) -> String {
        if eid >= 0 && (eid as usize) < self.script_db.events.len() {
            self.script_db.events[eid as usize].name.clone()
        } else {
            String::new()
        }
    }

    // ---- Mode & RL Tag configuration ----
    fn set_policy_mode(&mut self, historical_mode: u8) {
        let pm = parse_policy_mode(historical_mode);
        self.policy_mode = pm;
        for env in &mut self.envs {
            env.set_policy_mode(pm);
        }
    }

    fn set_rl_tags(&mut self, tags: Vec<String>) -> PyResult<()> {
        let mut ids = Vec::with_capacity(tags.len());
        for name in &tags {
            let tid = self.script_db.tag_id(name).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!("Unknown HOI4 tag: {}", name))
            })?;
            ids.push(tid);
        }
        self.rl_tags = ids.clone();
        self.rl_tag_names = tags;
        for env in &mut self.envs {
            env.set_rl_tags(ids.clone());
        }
        Ok(())
    }

    /// Set per-env, per-RL-tag micro_budget `[B, N_rl]` (`1.0` = Full-Micro, `0.05..0.30` = Human-APM + Battleplan).
    fn set_micro_budget_all<'py>(&mut self, budgets: PyReadonlyArray2<'py, f32>) -> PyResult<()> {
        let shape = budgets.shape();
        let b = self.envs.len();
        let n_rl = self.rl_tags.len();
        if shape.len() != 2 || shape[0] != b || shape[1] != n_rl {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Expected budgets shape [{}, {}], got {:?}",
                b, n_rl, shape
            )));
        }
        let s = budgets.as_slice()?;
        for (i, env) in self.envs.iter_mut().enumerate() {
            for (r, &tid) in self.rl_tags.iter().enumerate() {
                let slot = env.ensure_country_slot(tid);
                env.micro_budget[slot] = s[i * n_rl + r].clamp(0.0, 1.0);
            }
        }
        Ok(())
    }

    /// Static graph & province geometry tensors for PyTorch GNN / Spatial-FPN construction.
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
        dict.set_item("edge_attr", PyArray1::from_vec(py, e_attr).reshape([e_cnt, 4])?)?;
        dict.set_item("neighbor_table", PyArray1::from_vec(py, nb_table).reshape([n, d])?)?;
        dict.set_item("neighbor_attr", PyArray1::from_vec(py, nb_attr).reshape([n, d, 4])?)?;
        dict.set_item("prov_state", PyArray1::from_vec(py, prov_state))?;
        dict.set_item("prov_region", PyArray1::from_vec(py, prov_region))?;
        dict.set_item("prov_static", PyArray1::from_vec(py, prov_static).reshape([n, 4])?)?;
        dict.set_item("prov_xy", PyArray1::from_vec(py, prov_xy).reshape([n, 2])?)?;
        dict.set_item("prov_tz", PyArray1::from_vec(py, prov_tz))?;
        Ok(dict)
    }

    // ---- Resets ----
    fn reset_all(&mut self) {
        let base_seed = self.seed_counter;
        self.seed_counter = self.seed_counter.wrapping_add((self.envs.len() as u64) * 17);
        let dr = self.domain_randomize;
        let rl_tags = self.rl_tags.clone();
        let pm = self.policy_mode;
        self.envs.par_iter_mut().enumerate().for_each(|(i, env)| {
            env.set_policy_mode(pm);
            env.set_rl_tags(rl_tags.clone());
            env.reset(base_seed.wrapping_add((i as u64) * 17), dr);
        });
    }

    fn reset_range(&mut self, start: usize, end: usize) {
        let s = start.min(self.envs.len());
        let e = end.min(self.envs.len());
        if s >= e {
            return;
        }
        let base_seed = self.seed_counter;
        self.seed_counter = self.seed_counter.wrapping_add(((e - s) as u64) * 17);
        let dr = self.domain_randomize;
        let rl_tags = self.rl_tags.clone();
        let pm = self.policy_mode;
        self.envs[s..e].par_iter_mut().enumerate().for_each(|(i, env)| {
            env.set_policy_mode(pm);
            env.set_rl_tags(rl_tags.clone());
            env.reset(base_seed.wrapping_add((i as u64) * 17), dr);
        });
    }

    // ---- Bit-Exact Organic Snapshot Pool Serialization & Checksums ----
    fn capture_snapshot<'py>(&self, py: Python<'py>, env_idx: usize) -> PyResult<Bound<'py, PyBytes>> {
        let env = self.envs.get(env_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("env_idx {} out of range", env_idx))
        })?;
        let data = env.capture_snapshot();
        Ok(PyBytes::new(py, &data))
    }

    fn restore_snapshot(&mut self, env_idx: usize, data: &[u8]) -> PyResult<()> {
        let env = self.envs.get_mut(env_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("env_idx {} out of range", env_idx))
        })?;
        env.restore_snapshot(data)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    fn get_lockstep_checksum(&self, env_idx: usize) -> PyResult<u64> {
        let env = self.envs.get(env_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("env_idx {} out of range", env_idx))
        })?;
        Ok(env.compute_lockstep_checksum().state_hash)
    }

    fn get_lockstep_checksums<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let hashes: Vec<u64> = self
            .envs
            .par_iter()
            .map(|env| env.compute_lockstep_checksum().state_hash)
            .collect();
        Ok(PyArray1::from_vec(py, hashes))
    }

    // ---- Macro Observations `[N_rl * B, 160]` (Nation-major layout matching `TemporalMacroTransformerV5`!) ----
    fn get_macro_obs_all<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let b = self.envs.len();
        let n_rl = self.rl_tags.len();
        let dim = MACRO_FEAT_DIM_V5;
        let mut out = vec![0.0f32; n_rl * b * dim];
        let rl_tags = &self.rl_tags;
        py.allow_threads(|| {
            out.par_chunks_mut(b * dim).enumerate().for_each(|(r, chunk)| {
                let tid = rl_tags[r];
                for (i, env) in self.envs.iter().enumerate() {
                    write_macro_features_v5(env, tid, &mut chunk[i * dim..(i + 1) * dim]);
                }
            });
        });
        Ok(PyArray1::from_vec(py, out).reshape([n_rl * b, dim])?)
    }

    /// Extract ALL 6 dynamic Clausewitz IR candidate sets `[B, N_rl, K, 32]`, legal masks `[B, N_rl, K]`,
    /// compiled IDs `[B, N_rl, K]`, and compiled AI-plan / `ai_will_do` / `ai_chance` teacher pointers `[B, N_rl]`
    /// (`0` = NoOp, `1..=K` = candidate index)!
    fn get_l3_candidates<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let n_rl = self.rl_tags.len();
        let rl_tags = self.rl_tags.clone();

        let mut foc_feats = vec![0.0f32; b * n_rl * K_FOCUS * IR_FEAT_DIM];
        let mut foc_mask = vec![0u8; b * n_rl * K_FOCUS];
        let mut foc_ids = vec![-1i32; b * n_rl * K_FOCUS];
        let mut foc_teacher = vec![0u8; b * n_rl];

        let mut dec_feats = vec![0.0f32; b * n_rl * K_DECISION * IR_FEAT_DIM];
        let mut dec_mask = vec![0u8; b * n_rl * K_DECISION];
        let mut dec_ids = vec![-1i32; b * n_rl * K_DECISION];
        let mut dec_teacher = vec![0u8; b * n_rl];

        let mut idea_feats = vec![0.0f32; b * n_rl * K_IDEA * IR_FEAT_DIM];
        let mut idea_mask = vec![0u8; b * n_rl * K_IDEA];
        let mut idea_ids = vec![-1i32; b * n_rl * K_IDEA];
        let mut idea_teacher = vec![0u8; b * n_rl];

        let mut tech_feats = vec![0.0f32; b * n_rl * K_TECH * IR_FEAT_DIM];
        let mut tech_mask = vec![0u8; b * n_rl * K_TECH];
        let mut tech_ids = vec![-1i32; b * n_rl * K_TECH];
        let mut tech_teacher = vec![0u8; b * n_rl];

        let mut doc_feats = vec![0.0f32; b * n_rl * K_DOCTRINE * IR_FEAT_DIM];
        let mut doc_mask = vec![0u8; b * n_rl * K_DOCTRINE];
        let mut doc_ids = vec![-1i32; b * n_rl * K_DOCTRINE];
        let mut doc_teacher = vec![0u8; b * n_rl];

        let mut ev_feats = vec![0.0f32; b * n_rl * K_EVENT * IR_FEAT_DIM];
        let mut ev_mask = vec![0u8; b * n_rl * K_EVENT];
        let mut ev_ids = vec![-1i32; b * n_rl];
        let mut ev_teacher = vec![0u8; b * n_rl];

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(foc_feats.par_chunks_mut(n_rl * K_FOCUS * IR_FEAT_DIM))
                .zip(foc_mask.par_chunks_mut(n_rl * K_FOCUS))
                .zip(foc_ids.par_chunks_mut(n_rl * K_FOCUS))
                .zip(foc_teacher.par_chunks_mut(n_rl))
                .zip(dec_feats.par_chunks_mut(n_rl * K_DECISION * IR_FEAT_DIM))
                .zip(dec_mask.par_chunks_mut(n_rl * K_DECISION))
                .zip(dec_ids.par_chunks_mut(n_rl * K_DECISION))
                .zip(dec_teacher.par_chunks_mut(n_rl))
                .zip(idea_feats.par_chunks_mut(n_rl * K_IDEA * IR_FEAT_DIM))
                .zip(idea_mask.par_chunks_mut(n_rl * K_IDEA))
                .zip(idea_ids.par_chunks_mut(n_rl * K_IDEA))
                .zip(idea_teacher.par_chunks_mut(n_rl))
                .zip(tech_feats.par_chunks_mut(n_rl * K_TECH * IR_FEAT_DIM))
                .zip(tech_mask.par_chunks_mut(n_rl * K_TECH))
                .zip(tech_ids.par_chunks_mut(n_rl * K_TECH))
                .zip(tech_teacher.par_chunks_mut(n_rl))
                .zip(doc_feats.par_chunks_mut(n_rl * K_DOCTRINE * IR_FEAT_DIM))
                .zip(doc_mask.par_chunks_mut(n_rl * K_DOCTRINE))
                .zip(doc_ids.par_chunks_mut(n_rl * K_DOCTRINE))
                .zip(doc_teacher.par_chunks_mut(n_rl))
                .zip(ev_feats.par_chunks_mut(n_rl * K_EVENT * IR_FEAT_DIM))
                .zip(ev_mask.par_chunks_mut(n_rl * K_EVENT))
                .zip(ev_ids.par_chunks_mut(n_rl))
                .zip(ev_teacher.par_chunks_mut(n_rl))
                .for_each(
                    |((((((((((((((((((((((((env, ff), fm), fi), ft), df), dm), di), dt), idf), idm), idi), idt), tf), tm), ti), tt), dcf), dcm), dci), dct), ef), em), ei), et)| {
                        let db = &env.script_db;
                        for (r, &tag) in rl_tags.iter().enumerate() {
                            if !env.script.countries[tag as usize].exists {
                                continue;
                            }
                            // 1. Focuses
                            let (f_ids, f_fts, f_th) =
                                vm::extract_legal_focus_candidates_with_hint(db, &mut env.script, tag, K_FOCUS);
                            for (k, (&id, feat)) in f_ids.iter().zip(f_fts.iter()).enumerate() {
                                fm[r * K_FOCUS + k] = 1;
                                fi[r * K_FOCUS + k] = id as i32;
                                let off = (r * K_FOCUS + k) * IR_FEAT_DIM;
                                ff[off..off + IR_FEAT_DIM].copy_from_slice(feat);
                            }
                            ft[r] = f_th.map_or(0, |idx| (idx + 1) as u8);

                            // 2. Decisions
                            let (d_ids, d_fts, d_th) =
                                vm::extract_legal_decision_candidates_with_hint(db, &mut env.script, tag, K_DECISION);
                            for (k, (&id, feat)) in d_ids.iter().zip(d_fts.iter()).enumerate() {
                                dm[r * K_DECISION + k] = 1;
                                di[r * K_DECISION + k] = id as i32;
                                let off = (r * K_DECISION + k) * IR_FEAT_DIM;
                                df[off..off + IR_FEAT_DIM].copy_from_slice(feat);
                            }
                            dt[r] = d_th.map_or(0, |idx| (idx + 1) as u8);

                            // 3. Ideas / Laws / Advisors
                            let (i_ids, i_fts, i_th) =
                                vm::extract_legal_idea_candidates_with_hint(db, &mut env.script, tag, K_IDEA);
                            for (k, (&id, feat)) in i_ids.iter().zip(i_fts.iter()).enumerate() {
                                idm[r * K_IDEA + k] = 1;
                                idi[r * K_IDEA + k] = id as i32;
                                let off = (r * K_IDEA + k) * IR_FEAT_DIM;
                                idf[off..off + IR_FEAT_DIM].copy_from_slice(feat);
                            }
                            idt[r] = i_th.map_or(0, |idx| (idx + 1) as u8);

                            // 4. Technologies
                            let (t_ids, t_fts, t_th) =
                                vm::extract_legal_tech_candidates(db, &mut env.script, tag, K_TECH);
                            for (k, (&id, feat)) in t_ids.iter().zip(t_fts.iter()).enumerate() {
                                tm[r * K_TECH + k] = 1;
                                ti[r * K_TECH + k] = id as i32;
                                let off = (r * K_TECH + k) * IR_FEAT_DIM;
                                tf[off..off + IR_FEAT_DIM].copy_from_slice(feat);
                            }
                            tt[r] = t_th.map_or(0, |idx| (idx + 1) as u8);

                            // 5. Doctrines
                            let (dc_ids, dc_fts, dc_th) =
                                vm::extract_legal_doctrine_candidates(db, &mut env.script, tag, K_DOCTRINE);
                            for (k, (&id, feat)) in dc_ids.iter().zip(dc_fts.iter()).enumerate() {
                                dcm[r * K_DOCTRINE + k] = 1;
                                dci[r * K_DOCTRINE + k] = id as i32;
                                let off = (r * K_DOCTRINE + k) * IR_FEAT_DIM;
                                dcf[off..off + IR_FEAT_DIM].copy_from_slice(feat);
                            }
                            dct[r] = dc_th.map_or(0, |idx| (idx + 1) as u8);

                            // 6. Mode 2 Interactive Events
                            let (ev_opt, e_fts, e_th) =
                                vm::extract_pending_rl_event_candidates(db, &mut env.script, tag, K_EVENT);
                            if let Some(eid) = ev_opt {
                                ei[r] = eid as i32;
                                for (k, feat) in e_fts.iter().enumerate() {
                                    em[r * K_EVENT + k] = 1;
                                    let off = (r * K_EVENT + k) * IR_FEAT_DIM;
                                    ef[off..off + IR_FEAT_DIM].copy_from_slice(feat);
                                }
                                et[r] = e_th.map_or(0, |idx| (idx + 1) as u8);
                            }
                        }
                    },
                );
        });

        let dict = PyDict::new(py);
        dict.set_item("focus_feats", PyArray1::from_vec(py, foc_feats).reshape([b, n_rl, K_FOCUS, IR_FEAT_DIM])?)?;
        dict.set_item("focus_mask", PyArray1::from_vec(py, foc_mask).reshape([b, n_rl, K_FOCUS])?)?;
        dict.set_item("focus_ids", PyArray1::from_vec(py, foc_ids).reshape([b, n_rl, K_FOCUS])?)?;
        dict.set_item("focus_teacher", PyArray1::from_vec(py, foc_teacher).reshape([b, n_rl])?)?;

        dict.set_item("decision_feats", PyArray1::from_vec(py, dec_feats).reshape([b, n_rl, K_DECISION, IR_FEAT_DIM])?)?;
        dict.set_item("decision_mask", PyArray1::from_vec(py, dec_mask).reshape([b, n_rl, K_DECISION])?)?;
        dict.set_item("decision_ids", PyArray1::from_vec(py, dec_ids).reshape([b, n_rl, K_DECISION])?)?;
        dict.set_item("decision_teacher", PyArray1::from_vec(py, dec_teacher).reshape([b, n_rl])?)?;

        dict.set_item("idea_feats", PyArray1::from_vec(py, idea_feats).reshape([b, n_rl, K_IDEA, IR_FEAT_DIM])?)?;
        dict.set_item("idea_mask", PyArray1::from_vec(py, idea_mask).reshape([b, n_rl, K_IDEA])?)?;
        dict.set_item("idea_ids", PyArray1::from_vec(py, idea_ids).reshape([b, n_rl, K_IDEA])?)?;
        dict.set_item("idea_teacher", PyArray1::from_vec(py, idea_teacher).reshape([b, n_rl])?)?;

        dict.set_item("tech_feats", PyArray1::from_vec(py, tech_feats).reshape([b, n_rl, K_TECH, IR_FEAT_DIM])?)?;
        dict.set_item("tech_mask", PyArray1::from_vec(py, tech_mask).reshape([b, n_rl, K_TECH])?)?;
        dict.set_item("tech_ids", PyArray1::from_vec(py, tech_ids).reshape([b, n_rl, K_TECH])?)?;
        dict.set_item("tech_teacher", PyArray1::from_vec(py, tech_teacher).reshape([b, n_rl])?)?;

        dict.set_item("doctrine_feats", PyArray1::from_vec(py, doc_feats).reshape([b, n_rl, K_DOCTRINE, IR_FEAT_DIM])?)?;
        dict.set_item("doctrine_mask", PyArray1::from_vec(py, doc_mask).reshape([b, n_rl, K_DOCTRINE])?)?;
        dict.set_item("doctrine_ids", PyArray1::from_vec(py, doc_ids).reshape([b, n_rl, K_DOCTRINE])?)?;
        dict.set_item("doctrine_teacher", PyArray1::from_vec(py, doc_teacher).reshape([b, n_rl])?)?;

        dict.set_item("event_feats", PyArray1::from_vec(py, ev_feats).reshape([b, n_rl, K_EVENT, IR_FEAT_DIM])?)?;
        dict.set_item("event_mask", PyArray1::from_vec(py, ev_mask).reshape([b, n_rl, K_EVENT])?)?;
        dict.set_item("event_ids", PyArray1::from_vec(py, ev_ids).reshape([b, n_rl])?)?;
        dict.set_item("event_teacher", PyArray1::from_vec(py, ev_teacher).reshape([b, n_rl])?)?;

        Ok(dict)
    }

    /// Execute Layer 3 Dynamic Pointer actions + continuous economy/production/recruit weights across all `[B, N_rl]`!
    /// Pointer values follow `0 = NoOp`, `1..=K = candidate slot (ptr - 1)`.
    #[pyo3(signature = (
        macro_vec,
        focus_ptr,
        decision_ptr,
        idea_ptr,
        tech_ptr,
        doctrine_ptr,
        event_ptr,
        focus_ids,
        decision_ids,
        idea_ids,
        tech_ids,
        doctrine_ids,
        event_ids,
        skip_mask=None,
        only_peace=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn apply_l3_pointer_actions<'py>(
        &mut self,
        py: Python<'py>,
        macro_vec: PyReadonlyArray3<'py, f32>,
        focus_ptr: PyReadonlyArray2<'py, u8>,
        decision_ptr: PyReadonlyArray2<'py, u8>,
        idea_ptr: PyReadonlyArray2<'py, u8>,
        tech_ptr: PyReadonlyArray2<'py, u8>,
        doctrine_ptr: PyReadonlyArray2<'py, u8>,
        event_ptr: PyReadonlyArray2<'py, u8>,
        focus_ids: PyReadonlyArray3<'py, i32>,
        decision_ids: PyReadonlyArray3<'py, i32>,
        idea_ids: PyReadonlyArray3<'py, i32>,
        tech_ids: PyReadonlyArray3<'py, i32>,
        doctrine_ids: PyReadonlyArray3<'py, i32>,
        event_ids: PyReadonlyArray2<'py, i32>,
        skip_mask: Option<PyReadonlyArray1<'py, u8>>,
        only_peace: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let n_rl = self.rl_tags.len();
        let mdim = macro_vec.shape()[2];
        let mv = macro_vec.as_slice()?;
        let fp = focus_ptr.as_slice()?;
        let dp = decision_ptr.as_slice()?;
        let ip = idea_ptr.as_slice()?;
        let tp = tech_ptr.as_slice()?;
        let dcp = doctrine_ptr.as_slice()?;
        let ep = event_ptr.as_slice()?;
        let f_ids = focus_ids.as_slice()?;
        let d_ids = decision_ids.as_slice()?;
        let i_ids = idea_ids.as_slice()?;
        let t_ids = tech_ids.as_slice()?;
        let dc_ids = doctrine_ids.as_slice()?;
        let e_ids = event_ids.as_slice()?;
        let kf = focus_ids.shape()[2];
        let kd = decision_ids.shape()[2];
        let ki = idea_ids.shape()[2];
        let kt = tech_ids.shape()[2];
        let kdc = doctrine_ids.shape()[2];
        let skip: Vec<u8> = match skip_mask {
            Some(sm) => sm.as_slice()?.to_vec(),
            None => vec![0u8; b],
        };
        let rl_tags = self.rl_tags.clone();

        let counts: Vec<[u32; 6]> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, env)| {
                    let mut cnt = [0u32; 6];
                    if skip.get(i).copied().unwrap_or(0) != 0 {
                        return cnt;
                    }
                    let mut any_script_op = false;
                    for (r, &tag) in rl_tags.iter().enumerate() {
                        if !env.script.countries[tag as usize].exists {
                            continue;
                        }
                        if only_peace && env.script.is_at_war(tag) {
                            continue;
                        }
                        let slot = env.ensure_country_slot(tag);

                        // Apply continuous macro allocation weights (build / prod / recruit)
                        if mdim >= NUM_BUILD_TYPES + NUM_PROD_LINES + NUM_RECRUIT_TYPES {
                            let off = (i * n_rl + r) * mdim;
                            let row = &mv[off..off + mdim];
                            let mut bw = [0.0f32; NUM_BUILD_TYPES];
                            let mut bsum = 0.0f32;
                            for k in 0..NUM_BUILD_TYPES {
                                bw[k] = row[k].max(0.01);
                                bsum += bw[k];
                            }
                            for w in &mut bw {
                                *w /= bsum;
                            }
                            env.economy[slot].build_weights = bw;

                            let mut pw = [0.0f32; NUM_PROD_LINES];
                            let mut psum = 0.0f32;
                            for k in 0..NUM_PROD_LINES {
                                pw[k] = row[NUM_BUILD_TYPES + k].max(0.01);
                                psum += pw[k];
                            }
                            for w in &mut pw {
                                *w /= psum;
                            }
                            env.economy[slot].prod_weights = pw;

                            let mut rw = [0.0f32; NUM_RECRUIT_TYPES];
                            let mut rsum = 0.0f32;
                            for k in 0..NUM_RECRUIT_TYPES {
                                rw[k] = row[NUM_BUILD_TYPES + NUM_PROD_LINES + k].max(0.01);
                                rsum += rw[k];
                            }
                            for w in &mut rw {
                                *w /= rsum;
                            }
                            env.economy[slot].recruit_weights = rw;

                            // Optional construction/repair queue priority override in continuous macro vector (`mdim >= 19`):
                            // `row[17] >= 0.5` -> auto-repairs prioritized above normal builds; `row[18]` -> `repair_civ_ratio (0..1)`.
                            if mdim >= 19 {
                                let prio_rep = row[17] >= 0.5;
                                let rep_ratio = row[18].clamp(0.0, 1.0);
                                env.buildings.set_repair_policy(tag, prio_rep, rep_ratio);
                            }
                        }

                        let idx_bn = i * n_rl + r;
                        let db = &env.script_db;

                        // 1. Focus pointer
                        let f_act = fp[idx_bn] as usize;
                        if f_act >= 1 && f_act <= kf {
                            let cid = f_ids[idx_bn * kf + (f_act - 1)];
                            if cid >= 0 && vm::try_select_focus(db, &mut env.script, tag, cid as FocusId) {
                                cnt[0] += 1;
                                any_script_op = true;
                            }
                        }

                        // 2. Decision pointer
                        let d_act = dp[idx_bn] as usize;
                        if d_act >= 1 && d_act <= kd {
                            let cid = d_ids[idx_bn * kd + (d_act - 1)];
                            if cid >= 0 && vm::try_select_decision(db, &mut env.script, tag, cid as DecisionId) {
                                cnt[1] += 1;
                                any_script_op = true;
                            }
                        }

                        // 3. Idea / Law / Advisor pointer
                        let i_act = ip[idx_bn] as usize;
                        if i_act >= 1 && i_act <= ki {
                            let cid = i_ids[idx_bn * ki + (i_act - 1)];
                            if cid >= 0 && vm::try_select_idea(db, &mut env.script, tag, cid as IdeaId) {
                                cnt[2] += 1;
                                any_script_op = true;
                            }
                        }

                        // 4. Technology pointer
                        let t_act = tp[idx_bn] as usize;
                        if t_act >= 1 && t_act <= kt {
                            let cid = t_ids[idx_bn * kt + (t_act - 1)];
                            if cid >= 0 && vm::try_select_tech(db, &mut env.script, tag, cid as TechId) {
                                cnt[3] += 1;
                                any_script_op = true;
                            }
                        }

                        // 5. Doctrine pointer
                        let dc_act = dcp[idx_bn] as usize;
                        if dc_act >= 1 && dc_act <= kdc {
                            let cid = dc_ids[idx_bn * kdc + (dc_act - 1)];
                            if cid >= 0 && vm::try_select_doctrine(db, &mut env.script, tag, cid as DoctrineId) {
                                cnt[4] += 1;
                                any_script_op = true;
                            }
                        }

                        // 6. Mode 2 Interactive Event option pointer
                        let e_act = ep[idx_bn] as usize;
                        let eid = e_ids[idx_bn];
                        if eid >= 0 && e_act >= 1 {
                            if vm::answer_rl_event(db, &mut env.script, tag, eid as EventId, e_act - 1) {
                                cnt[5] += 1;
                                any_script_op = true;
                            }
                        }
                    }
                    if any_script_op {
                        env.drain_script_bridge_ops();
                    }
                    cnt
                })
                .collect()
        });

        let mut tot = [0u64; 6];
        for c in counts {
            for k in 0..6 {
                tot[k] += c[k] as u64;
            }
        }
        let dict = PyDict::new(py);
        dict.set_item("focus_ok", tot[0])?;
        dict.set_item("decision_ok", tot[1])?;
        dict.set_item("idea_ok", tot[2])?;
        dict.set_item("tech_ok", tot[3])?;
        dict.set_item("doctrine_ok", tot[4])?;
        dict.set_item("event_ok", tot[5])?;
        Ok(dict)
    }

    /// Apply Layer 2 Theater Operational Directives `[B, N_rl, 4, 24, 36]`, Air Priorities `[B, N_rl, R]`,
    /// and Command Power abilities `[B, N_rl]` across all RL tags!
    #[pyo3(signature = (dir_maps, air_prios, cp_acts, skip_mask=None))]
    fn apply_l2_all_tags<'py>(
        &mut self,
        dir_maps: PyReadonlyArray5<'py, f32>,
        air_prios: PyReadonlyArray3<'py, f32>,
        cp_acts: PyReadonlyArray2<'py, u8>,
        skip_mask: Option<PyReadonlyArray1<'py, u8>>,
    ) -> PyResult<()> {
        let b = self.envs.len();
        let n_rl = self.rl_tags.len();
        let r_cnt = self.scenario.regions.len();
        let dshape = dir_maps.shape();
        if dshape.len() != 5 || dshape[0] != b || dshape[1] != n_rl || dshape[2] != 4 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Expected dir_maps shape [{}, {}, 4, H, W], got {:?}",
                b, n_rl, dshape
            )));
        }
        let gh = dshape[3];
        let gw = dshape[4];
        let cells = gh * gw;
        let dm = dir_maps.as_slice()?;
        let ap = air_prios.as_slice()?;
        let cp = cp_acts.as_slice()?;
        let skip: Vec<u8> = match skip_mask {
            Some(sm) => sm.as_slice()?.to_vec(),
            None => vec![0u8; b],
        };
        let rl_tags = self.rl_tags.clone();

        self.envs.par_iter_mut().enumerate().for_each(|(i, env)| {
            if skip.get(i).copied().unwrap_or(0) != 0 {
                return;
            }
            for (r, &tag) in rl_tags.iter().enumerate() {
                if !env.script.countries[tag as usize].exists {
                    continue;
                }
                let slot = env.ensure_country_slot(tag);
                let base = (i * n_rl + r) * 4 * cells;
                env.theater_directive[slot] = TheaterDirective {
                    grid_h: gh,
                    grid_w: gw,
                    offensive_map: dm[base..base + cells].to_vec(),
                    defensive_map: dm[base + cells..base + 2 * cells].to_vec(),
                    armor_map: dm[base + 2 * cells..base + 3 * cells].to_vec(),
                    spec_map: dm[base + 3 * cells..base + 4 * cells].to_vec(),
                };
                let abase = (i * n_rl + r) * r_cnt;
                if abase + r_cnt <= ap.len() && env.air_region_priority[slot].len() == r_cnt {
                    env.air_region_priority[slot].copy_from_slice(&ap[abase..abase + r_cnt]);
                }
                let act = cp[i * n_rl + r];
                if act >= 1 && act <= 4 {
                    let _ = env.command[slot].try_activate_ability(0, act - 1);
                }
            }
        });
        Ok(())
    }

    /// Write live native compact state directly into pre-allocated pinned host buffers for zero-copy GPU obs!
    /// Dynamically projects real `TagId`s onto RL tag indices (`0..N_rl`, `255` = non-RL) and 3 live coalition fog slots!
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
        let u = self.max_units;
        let n_rl = nation_flags.shape()[1];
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
        let rl_tags = &self.rl_tags;

        py.allow_threads(|| {
            fill_compact_native_slices(
                &self.envs, rl_tags, n, r, u, n_rl,
                ctrl_s, sup_s, enc_s, fvis_s, fkctrl_s, bstr_s, baa_s,
                raw_s, esc_s, nf_s, dm_s, up_s, ub_s, um_s,
            );
        });
        Ok(())
    }

    /// Return native compact state as a dict of NumPy arrays (convenience wrapper around `write_compact_v5_into`).
    fn get_compact_state_native<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let n = self.scenario.provinces.len();
        let r = self.scenario.regions.len();
        let u = self.max_units;
        let n_rl = self.rl_tags.len();

        let mut controllers = vec![255u8; b * n];
        let mut prov_supply = vec![0u8; b * n];
        let mut prov_encircled = vec![0u8; b * n];
        let mut fog_visible = vec![0u8; b * 3 * n];
        let mut fog_known_ctrl = vec![255u8; b * 3 * n];
        let mut belief_str = vec![0u8; b * 3 * n];
        let mut belief_arm_age = vec![0u8; b * 3 * n];
        let mut reg_air_weather = vec![0.0f32; b * r * 3];
        let mut env_scalars = vec![0.0f32; b * 12];
        let mut nation_flags = vec![0u8; b * n_rl];
        let mut doctrine_modes = vec![0u8; b * n_rl];
        let mut unit_provs = vec![0i32; b * u];
        let mut unit_base = vec![0.0f32; b * u * 12];
        let mut unit_meta = vec![0u8; b * u * 4];
        let rl_tags = &self.rl_tags;

        py.allow_threads(|| {
            fill_compact_native_slices(
                &self.envs, rl_tags, n, r, u, n_rl,
                &mut controllers, &mut prov_supply, &mut prov_encircled,
                &mut fog_visible, &mut fog_known_ctrl, &mut belief_str, &mut belief_arm_age,
                &mut reg_air_weather, &mut env_scalars, &mut nation_flags, &mut doctrine_modes,
                &mut unit_provs, &mut unit_base, &mut unit_meta,
            );
        });

        let mut rl_coals = vec![0u16; b * n_rl];
        for (i, env) in self.envs.iter().enumerate() {
            for (k, &tid) in self.rl_tags.iter().enumerate() {
                rl_coals[i * n_rl + k] = env.tag_coalition(tid);
            }
        }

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
        dict.set_item("nation_flags", PyArray1::from_vec(py, nation_flags).reshape([b, n_rl])?)?;
        dict.set_item("doctrine_modes", PyArray1::from_vec(py, doctrine_modes).reshape([b, n_rl])?)?;
        dict.set_item("unit_provs", PyArray1::from_vec(py, unit_provs).reshape([b, u])?)?;
        dict.set_item("unit_base", PyArray1::from_vec(py, unit_base).reshape([b, u, 12])?)?;
        dict.set_item("unit_meta", PyArray1::from_vec(py, unit_meta).reshape([b, u, 4])?)?;
        dict.set_item("rl_coalitions", PyArray1::from_vec(py, rl_coals).reshape([b, n_rl])?)?;
        Ok(dict)
    }

    /// Advance all envs by `step_hours` hours with optional per-unit tactical actions `[B, U]`
    /// and per-RL-tag `bot_mask [B, N_rl]` (`1` = autonomous tactical bot for that tag).
    #[pyo3(signature = (actions=None, bot_mask=None, auto_reset=true))]
    fn step_multi_tag<'py>(
        &mut self,
        py: Python<'py>,
        actions: Option<PyReadonlyArray2<'py, u8>>,
        bot_mask: Option<PyReadonlyArray2<'py, u8>>,
        auto_reset: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let n_rl = self.rl_tags.len();
        let step_h = self.step_hours;
        let dr = self.domain_randomize;
        let base_seed = self.seed_counter;
        self.seed_counter = self.seed_counter.wrapping_add((b as u64) * 31);

        let acts_vec: Option<(Vec<u8>, usize)> = match actions {
            Some(a) => Some((a.as_slice()?.to_vec(), a.shape()[1])),
            None => None,
        };
        let bmask_vec: Option<Vec<u8>> = match bot_mask {
            Some(m) => Some(m.as_slice()?.to_vec()),
            None => None,
        };
        let rl_tags = self.rl_tags.clone();

        let mut rl_rewards = vec![0.0f32; b * n_rl];
        let mut done_arr = vec![0u8; b];
        let mut at_war_arr = vec![0u8; b * n_rl];
        let mut cap_arr = vec![0u8; b * n_rl];
        let mut cur_hours = vec![0u32; b];
        let mut cur_days = vec![0u32; b];
        let mut wt_arr = vec![0.0f32; b];
        let mut winner_tags = vec![-1i32; b];
        let mut rl_coals = vec![0u16; b * n_rl];

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(rl_rewards.par_chunks_mut(n_rl))
                .zip(done_arr.par_iter_mut())
                .zip(at_war_arr.par_chunks_mut(n_rl))
                .zip(cap_arr.par_chunks_mut(n_rl))
                .zip(cur_hours.par_iter_mut())
                .zip(cur_days.par_iter_mut())
                .zip(wt_arr.par_iter_mut())
                .zip(winner_tags.par_iter_mut())
                .zip(rl_coals.par_chunks_mut(n_rl))
                .enumerate()
                .for_each(|(i, (((((((((env, rews), dn), aw), cap), ch), cd), wt), win), rc))| {
                    for (r, &tid) in rl_tags.iter().enumerate() {
                        if !env.script.countries[tid as usize].exists
                            || env.script.countries[tid as usize].capitulated
                            || !env.script.is_at_war(tid)
                        {
                            continue;
                        }
                        let use_bot = bmask_vec
                            .as_ref()
                            .map_or(acts_vec.is_none(), |bm| bm[i * n_rl + r] != 0);
                        if use_bot {
                            let cmds = bot::compute_heuristic_commands_cached(env, tid);
                            if !cmds.is_empty() {
                                env.apply_commands(&cmds);
                            }
                        } else if let Some((ref av, u_stride)) = acts_vec {
                            let row = &av[i * u_stride..(i + 1) * u_stride];
                            env.apply_dual_mode_actions(tid, row);
                        }
                    }

                    let sr = env.step_hours(step_h);
                    for (r, &tid) in rl_tags.iter().enumerate() {
                        rews[r] = sr
                            .rl_rewards
                            .iter()
                            .find(|&&(t, _)| t == tid)
                            .map_or(0.0, |&(_, v)| v);
                        aw[r] = if env.script.is_at_war(tid) { 1 } else { 0 };
                        cap[r] = if env.script.countries[tid as usize].capitulated { 1 } else { 0 };
                        rc[r] = env.tag_coalition(tid);
                    }
                    *dn = if sr.done { 1 } else { 0 };
                    *ch = env.hour;
                    *cd = env.script.day;
                    *wt = env.script.world_tension;
                    *win = sr.winner.map_or(-1, |t| t as i32);

                    if sr.done && auto_reset {
                        env.reset(base_seed.wrapping_add((i as u64) * 31), dr);
                    }
                });
        });

        let dict = PyDict::new(py);
        dict.set_item("rl_rewards", PyArray1::from_vec(py, rl_rewards).reshape([b, n_rl])?)?;
        dict.set_item("done", PyArray1::from_vec(py, done_arr))?;
        dict.set_item("at_war", PyArray1::from_vec(py, at_war_arr).reshape([b, n_rl])?)?;
        dict.set_item("capitulated", PyArray1::from_vec(py, cap_arr).reshape([b, n_rl])?)?;
        dict.set_item("cur_hours", PyArray1::from_vec(py, cur_hours))?;
        dict.set_item("cur_days", PyArray1::from_vec(py, cur_days))?;
        dict.set_item("world_tension", PyArray1::from_vec(py, wt_arr))?;
        dict.set_item("winner_tags", PyArray1::from_vec(py, winner_tags))?;
        dict.set_item("rl_coalitions", PyArray1::from_vec(py, rl_coals).reshape([b, n_rl])?)?;
        Ok(dict)
    }

    /// Fast-forward all envs by `days` full macro days (24h/day) in parallel via Rayon!
    #[pyo3(signature = (days=1))]
    fn step_macro_days<'py>(&mut self, py: Python<'py>, days: u32) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let n_rl = self.rl_tags.len();
        let rl_tags = self.rl_tags.clone();

        let mut rl_rewards = vec![0.0f32; b * n_rl];
        let mut at_war_arr = vec![0u8; b * n_rl];
        let mut cur_days = vec![0u32; b];
        let mut wt_arr = vec![0.0f32; b];
        let mut pending_ev = vec![0u16; b * n_rl];

        py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .zip(rl_rewards.par_chunks_mut(n_rl))
                .zip(at_war_arr.par_chunks_mut(n_rl))
                .zip(cur_days.par_iter_mut())
                .zip(wt_arr.par_iter_mut())
                .zip(pending_ev.par_chunks_mut(n_rl))
                .for_each(|(((((env, rews), aw), cd), wt), pev)| {
                    let sr = env.step_macro_days(days);
                    for (r, &tid) in rl_tags.iter().enumerate() {
                        rews[r] = sr
                            .rl_rewards
                            .iter()
                            .find(|&&(t, _)| t == tid)
                            .map_or(0.0, |&(_, v)| v);
                        aw[r] = if env.script.is_at_war(tid) { 1 } else { 0 };
                        pev[r] = env
                            .script
                            .pending_rl_events
                            .iter()
                            .filter(|e| e.target_tag == tid)
                            .count() as u16;
                    }
                    *cd = env.script.day;
                    *wt = env.script.world_tension;
                });
        });

        let dict = PyDict::new(py);
        dict.set_item("rl_rewards", PyArray1::from_vec(py, rl_rewards).reshape([b, n_rl])?)?;
        dict.set_item("at_war", PyArray1::from_vec(py, at_war_arr).reshape([b, n_rl])?)?;
        dict.set_item("cur_days", PyArray1::from_vec(py, cur_days))?;
        dict.set_item("world_tension", PyArray1::from_vec(py, wt_arr))?;
        dict.set_item("pending_events", PyArray1::from_vec(py, pending_ev).reshape([b, n_rl])?)?;
        Ok(dict)
    }

    /// Human-identical Construction UI: queue a map-bound building (`above_repairs=False` sits below auto-repairs,
    /// matching HOI4 default; `above_repairs=True` places it manually ahead of auto-repairs).
    #[pyo3(signature = (env_idx, tag_idx, kind, target_id, above_repairs=false))]
    fn queue_construction(
        &mut self,
        env_idx: usize,
        tag_idx: usize,
        kind: u8,
        target_id: u16,
        above_repairs: bool,
    ) -> PyResult<bool> {
        let env = self.envs.get_mut(env_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("env_idx {} out of range", env_idx))
        })?;
        let &tag = self.rl_tags.get(tag_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("tag_idx {} out of range", tag_idx))
        })?;
        Ok(env.buildings.queue_order_with_priority(&self.scenario, tag, kind, target_id, above_repairs))
    }

    /// Human-identical Construction UI: drag/reorder a queued building from `from_idx` to `to_idx`.
    fn reorder_construction_queue(
        &mut self,
        env_idx: usize,
        tag_idx: usize,
        from_idx: usize,
        to_idx: usize,
    ) -> PyResult<bool> {
        let env = self.envs.get_mut(env_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("env_idx {} out of range", env_idx))
        })?;
        let &tag = self.rl_tags.get(tag_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("tag_idx {} out of range", tag_idx))
        })?;
        Ok(env.buildings.reorder_queue(tag, from_idx, to_idx))
    }

    /// Human-identical Construction UI: promote a queued building ABOVE auto-repairs (`above_repairs=True`)
    /// or demote it back below auto-repairs (`above_repairs=False`).
    #[pyo3(signature = (env_idx, tag_idx, idx, above_repairs=true))]
    fn promote_construction_order(
        &mut self,
        env_idx: usize,
        tag_idx: usize,
        idx: usize,
        above_repairs: bool,
    ) -> PyResult<bool> {
        let env = self.envs.get_mut(env_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("env_idx {} out of range", env_idx))
        })?;
        let &tag = self.rl_tags.get(tag_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("tag_idx {} out of range", tag_idx))
        })?;
        Ok(env.buildings.set_order_above_repairs(tag, idx, above_repairs))
    }

    /// Human-identical Construction UI: cancel/remove a queued building at `idx`.
    fn cancel_construction_order(
        &mut self,
        env_idx: usize,
        tag_idx: usize,
        idx: usize,
    ) -> PyResult<bool> {
        let env = self.envs.get_mut(env_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("env_idx {} out of range", env_idx))
        })?;
        let &tag = self.rl_tags.get(tag_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("tag_idx {} out of range", tag_idx))
        })?;
        Ok(env.buildings.cancel_order(tag, idx))
    }

    /// Human-identical Construction UI: toggle whether auto-repairs run before normal builds (`prioritize_repairs`)
    /// and adjust the max fraction of free CIVs allocated to auto-repairs (`repair_civ_ratio`, default `1.0`).
    #[pyo3(signature = (env_idx, tag_idx, prioritize_repairs=true, repair_civ_ratio=1.0))]
    fn set_repair_queue_policy(
        &mut self,
        env_idx: usize,
        tag_idx: usize,
        prioritize_repairs: bool,
        repair_civ_ratio: f32,
    ) -> PyResult<()> {
        let env = self.envs.get_mut(env_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("env_idx {} out of range", env_idx))
        })?;
        let &tag = self.rl_tags.get(tag_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("tag_idx {} out of range", tag_idx))
        })?;
        env.buildings.set_repair_policy(tag, prioritize_repairs, repair_civ_ratio);
        Ok(())
    }

    /// Batch RL control `[B, N_rl]` for auto-repair top-priority & allowed CIV repair ratio (`0.0..=1.0`).
    fn apply_repair_policies_all<'py>(
        &mut self,
        prioritize_repairs: PyReadonlyArray2<'py, u8>,
        repair_civ_ratio: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<()> {
        let b = self.envs.len();
        let n_rl = self.rl_tags.len();
        if prioritize_repairs.shape() != [b, n_rl] || repair_civ_ratio.shape() != [b, n_rl] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Expected shapes [{}, {}], got {:?} and {:?}",
                b, n_rl, prioritize_repairs.shape(), repair_civ_ratio.shape()
            )));
        }
        let pr = prioritize_repairs.as_slice()?;
        let rr = repair_civ_ratio.as_slice()?;
        for (i, env) in self.envs.iter_mut().enumerate() {
            for (r, &tag) in self.rl_tags.iter().enumerate() {
                let idx = i * n_rl + r;
                env.buildings.set_repair_policy(tag, pr[idx] != 0, rr[idx]);
            }
        }
        Ok(())
    }

    /// Inspect live Construction & Auto-Repair Queue state for `(env_idx, tag_idx)`.
    fn get_construction_queue<'py>(
        &self,
        py: Python<'py>,
        env_idx: usize,
        tag_idx: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let env = self.envs.get(env_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("env_idx {} out of range", env_idx))
        })?;
        let &tag = self.rl_tags.get(tag_idx).ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("tag_idx {} out of range", tag_idx))
        })?;
        let ti = tag as usize;
        let prio = env.buildings.repair_priority_top.get(ti).copied().unwrap_or(true);
        let ratio = env.buildings.repair_civ_ratio.get(ti).copied().unwrap_or(1.0);
        let dmg = env.buildings.total_damage_for_country(&env.controllers, &env.state_rep_prov, tag);
        let orders: Vec<(u8, u16, f32, f32, bool)> = env
            .buildings
            .build_queues
            .get(ti)
            .map(|q| {
                q.iter()
                    .map(|o| (o.kind, o.target_id, o.progress_ic, o.cost_ic, o.above_repairs))
                    .collect()
            })
            .unwrap_or_default();
        let dict = PyDict::new(py);
        dict.set_item("repair_priority_top", prio)?;
        dict.set_item("repair_civ_ratio", ratio)?;
        dict.set_item("damaged_total", dmg)?;
        dict.set_item("orders", orders)?;
        Ok(dict)
    }

    /// Return rich per-RL-tag strategic telemetry (`[B, N_rl]` arrays) for monitoring & eval!
    fn get_strategic_telemetry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = self.envs.len();
        let n_rl = self.rl_tags.len();
        let mut civ = vec![0i32; b * n_rl];
        let mut mil = vec![0i32; b * n_rl];
        let mut pp = vec![0.0f32; b * n_rl];
        let mut stab = vec![0.0f32; b * n_rl];
        let mut ws = vec![0.0f32; b * n_rl];
        let mut focuses_done = vec![0u16; b * n_rl];
        let mut techs_done = vec![0u16; b * n_rl];
        let mut doctrines_done = vec![0u16; b * n_rl];
        let mut active_focus_ids = vec![-1i32; b * n_rl];
        let mut divs_alive = vec![0u16; b * n_rl];
        let mut at_war = vec![0u8; b * n_rl];
        let mut cur_days = vec![0u32; b];
        let mut wt = vec![0.0f32; b];

        for (i, env) in self.envs.iter().enumerate() {
            cur_days[i] = env.script.day;
            wt[i] = env.script.world_tension;
            for (r, &tid) in self.rl_tags.iter().enumerate() {
                let idx = i * n_rl + r;
                let ti = tid as usize;
                let c = &env.script.countries[ti];
                civ[idx] = env.script.cached_tag_civ.get(ti).copied().unwrap_or(0) + c.offsite_civ as i32;
                mil[idx] = env.script.cached_tag_mil.get(ti).copied().unwrap_or(0) + c.offsite_mil as i32;
                pp[idx] = c.pp;
                stab[idx] = c.base_stability;
                ws[idx] = c.base_war_support;
                focuses_done[idx] = c.completed_focuses.len() as u16;
                techs_done[idx] = c.techs.len() as u16;
                doctrines_done[idx] = c.doctrines.len() as u16;
                active_focus_ids[idx] = c.active_focus.map_or(-1, |f| f as i32);
                divs_alive[idx] = env.units.iter().filter(|u| u.alive && u.country == tid).count() as u16;
                at_war[idx] = if env.script.is_at_war(tid) { 1 } else { 0 };
            }
        }

        let dict = PyDict::new(py);
        dict.set_item("civ", PyArray1::from_vec(py, civ).reshape([b, n_rl])?)?;
        dict.set_item("mil", PyArray1::from_vec(py, mil).reshape([b, n_rl])?)?;
        dict.set_item("pp", PyArray1::from_vec(py, pp).reshape([b, n_rl])?)?;
        dict.set_item("stability", PyArray1::from_vec(py, stab).reshape([b, n_rl])?)?;
        dict.set_item("war_support", PyArray1::from_vec(py, ws).reshape([b, n_rl])?)?;
        dict.set_item("focuses_done", PyArray1::from_vec(py, focuses_done).reshape([b, n_rl])?)?;
        dict.set_item("techs_done", PyArray1::from_vec(py, techs_done).reshape([b, n_rl])?)?;
        dict.set_item("doctrines_done", PyArray1::from_vec(py, doctrines_done).reshape([b, n_rl])?)?;
        dict.set_item("active_focus_ids", PyArray1::from_vec(py, active_focus_ids).reshape([b, n_rl])?)?;
        dict.set_item("divs_alive", PyArray1::from_vec(py, divs_alive).reshape([b, n_rl])?)?;
        dict.set_item("at_war", PyArray1::from_vec(py, at_war).reshape([b, n_rl])?)?;
        dict.set_item("cur_days", PyArray1::from_vec(py, cur_days))?;
        dict.set_item("world_tension", PyArray1::from_vec(py, wt))?;
        Ok(dict)
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_compact_native_slices(
    sims: &[SimState],
    rl_tags: &[TagId],
    n: usize,
    r: usize,
    u: usize,
    n_rl_buf: usize,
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
    let n_rl = rl_tags.len();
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
        .zip(nation_flags.par_chunks_mut(n_rl_buf))
        .zip(doctrine_modes.par_chunks_mut(n_rl_buf))
        .zip(unit_provs.par_chunks_mut(u))
        .zip(unit_base.par_chunks_mut(u * 12))
        .zip(unit_meta.par_chunks_mut(u * 4))
        .enumerate()
        .for_each(
            |(i, (((((((((((((ctrl, sup), enc), fvis), fkctrl), bstr), baa), raw), esc), nf), dm), up), ub), um))| {
                let env = &sims[i];
                let nt = env.script.countries.len();
                let mut tag_to_rl = vec![255u8; nt];
                for (k, &tid) in rl_tags.iter().enumerate() {
                    if (tid as usize) < nt {
                        tag_to_rl[tid as usize] = k as u8;
                    }
                }
                let map_ctrl = |c: CountryId| -> u8 {
                    let ci = c as usize;
                    if ci < nt { tag_to_rl[ci] } else { 255u8 }
                };

                for j in 0..n {
                    ctrl[j] = map_ctrl(env.controllers[j]);
                    sup[j] = (env.prov_supply_ratio[j].clamp(0.0, 1.0) * 255.0) as u8;
                    enc[j] = if env.prov_encircled[j] { 1 } else { 0 };
                }

                let coal_slots = resolve_three_coalition_slots(env, rl_tags);
                for f in 0..3 {
                    let off = f * n;
                    if let Some(fg) = (coal_slots[f] < env.fog_groups.len()).then(|| &env.fog_groups[coal_slots[f]]) {
                        fvis[off..off + n].copy_from_slice(&fg.visible);
                        for j in 0..n {
                            fkctrl[off + j] = map_ctrl(fg.known_controller[j]);
                            bstr[off + j] = ((fg.belief_enemy_strength[j] / 1200.0).clamp(0.0, 1.0) * 255.0) as u8;
                            let a = ((fg.belief_enemy_armor[j] / 6.0).clamp(0.0, 1.0) * 15.0) as u8;
                            let h = (fg.hours_since_seen[j] / 16).min(15) as u8;
                            baa[off + j] = (a << 4) | h;
                        }
                    } else {
                        fvis[off..off + n].fill(0);
                        fkctrl[off..off + n].fill(255);
                        bstr[off..off + n].fill(0);
                        baa[off..off + n].fill(0);
                    }
                }

                let coal0 = rl_tags.first().map_or(0, |&t| env.tag_coalition(t));
                let coal2 = rl_tags.last().map_or(0, |&t| env.tag_coalition(t));
                for (ri, rs) in env.regions.iter().enumerate() {
                    raw[ri * 3] = rs.air_sup_for(coal0);
                    raw[ri * 3 + 1] = rs.air_sup_for(coal2);
                    raw[ri * 3 + 2] = rs.weather as f32 / 3.0;
                }

                let cur_year = vm::current_year_float(env.script.date);
                let any_war = rl_tags.iter().any(|&t| env.script.is_at_war(t));
                esc[0] = env.hour as f32;
                esc[1] = coal_slots[0].lt(&env.fog_groups.len()).then(|| env.fog_groups[coal_slots[0]].army_intel).unwrap_or(0.3);
                esc[2] = coal_slots[1].lt(&env.fog_groups.len()).then(|| env.fog_groups[coal_slots[1]].army_intel).unwrap_or(0.3);
                esc[3] = coal_slots[2].lt(&env.fog_groups.len()).then(|| env.fog_groups[coal_slots[2]].army_intel).unwrap_or(0.3);
                esc[4] = if any_war { 1.0 } else { 0.0 };
                esc[5] = env.script.world_tension;
                esc[6] = env.script.wars.iter().filter(|w| w.active).count() as f32 / 10.0;
                esc[7] = env.script.factions.iter().filter(|f| f.active).count() as f32 / 6.0;
                esc[8] = n_rl as f32;
                esc[9] = 1.0;
                esc[10] = env.scenario.max_days as f32;
                esc[11] = cur_year;

                nf.fill(0);
                dm.fill(0);
                for k in 0..n_rl.min(n_rl_buf) {
                    let tid = rl_tags[k];
                    let c = &env.script.countries[tid as usize];
                    let mut fl = 0u8;
                    if c.exists && !c.capitulated { fl |= 1; }
                    if env.script.is_at_war(tid) { fl |= 6; }
                    nf[k] = fl;
                    if let Some(s) = env.tag_slot(tid) {
                        dm[k] = env.doctrine_mode[s];
                    }
                }

                up.fill(0);
                ub.fill(0.0);
                um.fill(0);
                for (uid, unit) in env.units.iter().enumerate().take(u) {
                    up[uid] = unit.prov as i32;
                    let mb = uid * 4;
                    um[mb] = map_ctrl(unit.country);
                    let active = unit.alive && !unit.retreating;
                    um[mb + 1] = if active { 1 } else { 0 };
                    um[mb + 2] = if unit.encircled { 1 } else { 0 };
                    um[mb + 3] = if env.is_unit_in_combat(uid) { 1 } else { 0 };
                    if unit.alive {
                        let (max_org, max_hp, sa, ha, brk, def, is_arm, is_mot) = env
                            .tag_slot(unit.country)
                            .and_then(|s| env.designer[s].templates.get(unit.template_id as usize))
                            .map_or((60.0, 200.0, 80.0, 10.0, 30.0, 120.0, false, false), |t| {
                                (t.max_org.max(1.0), t.max_hp.max(1.0), t.soft_attack, t.hard_attack, t.breakthrough, t.defense, t.is_armor, t.is_motorized)
                            });
                        let fb = uid * 12;
                        ub[fb] = (unit.org / max_org).clamp(0.0, 1.5);
                        ub[fb + 1] = (unit.hp / max_hp).clamp(0.0, 1.2);
                        ub[fb + 2] = unit.supply_ratio.clamp(0.0, 1.0);
                        ub[fb + 3] = (unit.entrenchment / 10.0).clamp(0.0, 2.0);
                        ub[fb + 4] = unit.planning.clamp(0.0, 1.0);
                        ub[fb + 5] = if is_arm { 1.0 } else { 0.0 };
                        ub[fb + 6] = if is_mot { 1.0 } else { 0.0 };
                        ub[fb + 7] = if unit.retreating { 1.0 } else { 0.0 };
                        ub[fb + 8] = (sa / 400.0).min(2.0);
                        ub[fb + 9] = (ha / 200.0).min(2.0);
                        ub[fb + 10] = (brk / 400.0).min(2.0);
                        ub[fb + 11] = (def / 500.0).min(2.0);
                    }
                }
            },
        );
}

#[pymodule]
fn me_sim_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MeVecEnv>()?;
    Ok(())
}
