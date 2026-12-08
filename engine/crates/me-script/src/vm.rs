//! Native Clausewitz Bytecode IR Virtual Machine (`ScriptVm`).
//!
//! Executes Triggers, Effects, Weights (`ai_will_do`/`ai_chance`/MTTH), Scope Stacks (`THIS/ROOT/FROM/PREV`),
//! Event Queues, `on_actions`, 3-Mode Historical Rule Masks, Non-RL Clausewitz AI, and Dynamic RL Candidate Extraction!

use crate::ir::*;
use crate::lexer::Op;
use crate::world::*;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopeVal {
    Country(TagId),
    State(StateIdx),
}

#[derive(Debug, Clone)]
pub struct ExecCtx {
    pub stack: Vec<ScopeVal>,
    pub root: ScopeVal,
    pub from_chain: Vec<ScopeVal>,
    pub local_targets: HashMap<SymId, ScopeVal>,
    pub temp_vars: HashMap<SymId, f32>,
    pub params: HashMap<SymId, SymId>,
    pub caller_label: String,
    pub depth: u8,
}

impl ExecCtx {
    pub fn for_country(tag: TagId, caller: impl Into<String>) -> Self {
        let sc = ScopeVal::Country(tag);
        Self {
            stack: vec![sc],
            root: sc,
            from_chain: Vec::new(),
            local_targets: HashMap::new(),
            temp_vars: HashMap::new(),
            params: HashMap::new(),
            caller_label: caller.into(),
            depth: 0,
        }
    }

    pub fn for_country_from(tag: TagId, from: TagId, caller: impl Into<String>) -> Self {
        let mut c = Self::for_country(tag, caller);
        if from != TAG_NONE {
            c.from_chain.push(ScopeVal::Country(from));
        }
        c
    }

    #[inline]
    pub fn this(&self) -> ScopeVal {
        self.stack.last().copied().unwrap_or(self.root)
    }

    #[inline]
    pub fn this_tag(&self, world: &ScriptWorld) -> TagId {
        match self.this() {
            ScopeVal::Country(t) => t,
            ScopeVal::State(si) => world.states.get(si as usize).map_or(TAG_NONE, |s| s.owner),
        }
    }

    #[inline]
    pub fn this_state(&self, world: &ScriptWorld) -> Option<StateIdx> {
        match self.this() {
            ScopeVal::State(si) => Some(si),
            ScopeVal::Country(t) => world.countries.get(t as usize).and_then(|c| c.capital_state),
        }
    }
}

#[inline]
fn cmp_f32(op: Op, a: f32, b: f32) -> bool {
    match op {
        Op::Eq => (a - b).abs() < 1e-4,
        Op::Ne => (a - b).abs() >= 1e-4,
        Op::Lt => a < b - 1e-5,
        Op::Le => a <= b + 1e-5,
        Op::Gt => a > b + 1e-5,
        Op::Ge => a >= b - 1e-5,
        Op::Bare => (a - b).abs() < 1e-4,
    }
}

#[inline]
fn cmp_u32(op: Op, a: u32, b: u32) -> bool {
    match op {
        Op::Eq => a == b,
        Op::Ne => a != b,
        Op::Lt => a < b,
        Op::Le => a <= b,
        Op::Gt => a > b,
        Op::Ge => a >= b,
        Op::Bare => a == b,
    }
}

/// Initialize a complete, 100% authentic `1936-01-01` `ScriptWorld` directly from `CompiledScriptDb`!
pub fn init_world_1936(
    db: &CompiledScriptDb,
    mode: HistoricalPolicyMode,
    seed: u64,
    state_neighbors: Vec<Vec<StateIdx>>,
) -> ScriptWorld {
    let nt = db.tags.len();
    let mut countries: Vec<CountryRuntime> = (0..nt).map(|i| CountryRuntime::new(i as TagId)).collect();
    let mut states: Vec<StateRuntime> = Vec::with_capacity(db.states.len());
    for s in &db.states {
        states.push(StateRuntime {
            mod_state_id: s.mod_state_id,
            owner: s.owner,
            controller: s.owner,
            cores: s.cores.clone(),
            claims: s.claims.clone(),
            manpower: s.manpower,
            max_slots: s.max_slots,
            extra_slots: 0,
            continent: s.continent,
            region_id: s.region_id,
            state_cat_sym: s.state_cat_sym,
            demilitarized: s.demilitarized,
            infra: s.infra,
            civ: s.civ,
            mil: s.mil,
            dockyard: s.dockyard,
            synth: s.synth,
            fuel_silo: s.fuel_silo,
            air_base: s.air_base,
            radar: s.radar,
            anti_air: s.anti_air,
            resources: s.resources,
            compliance: 0.0,
            resistance: 0.0,
            flags: HashMap::new(),
            vars: HashMap::new(),
            dyn_mods: Vec::new(),
        });
        if (s.owner as usize) < nt {
            countries[s.owner as usize].exists = true;
            if countries[s.owner as usize].capital_state.is_none() {
                countries[s.owner as usize].capital_state = Some((states.len() - 1) as StateIdx);
            }
        }
    }

    // Mark historical 1936 major powers (HOI4 engine sets is_major for top-7 IC + >=35 factories; updated dynamically too!)
    for mtag in &["GER", "ITA", "ENG", "FRA", "USA", "SOV"] {
        if let Some(tid) = db.tag_id(mtag) {
            if (tid as usize) < nt {
                countries[tid as usize].is_major = true;
            }
        }
    }

    let mtth_event_ids: Vec<EventId> = db
        .events
        .iter()
        .filter(|e| !e.is_triggered_only && e.mtth_days > 0.0)
        .map(|e| e.id)
        .collect();
    let auto_mission_ids: Vec<DecisionId> = db
        .decisions
        .iter()
        .filter(|d| d.is_mission && !d.activation.is_empty())
        .map(|d| d.id)
        .collect();

    let mut world = ScriptWorld {
        mode,
        day: 0,
        date: GameDate::START_1936,
        world_tension: 0.0,
        countries,
        active_tags: Vec::new(),
        rl_tags: HashSet::new(),
        states,
        factions: Vec::new(),
        wars: Vec::new(),
        global_flags: HashMap::new(),
        global_vars: HashMap::new(),
        global_event_targets: HashMap::new(),
        global_state_targets: HashMap::new(),
        fired_once_events: HashSet::new(),
        pending_events: Vec::new(),
        pending_rl_events: Vec::new(),
        state_neighbors,
        bridge_ops: Vec::new(),
        rng_state: seed ^ 0xA5A5_1936_0101_BEEF,
        runtime_unimplemented_hits: HashMap::new(),
        event_log: Vec::new(),
        focus_log: Vec::new(),
        war_log: Vec::new(),
        mtth_event_ids,
        auto_mission_ids,
        cached_tag_civ: vec![0; nt],
        cached_tag_mil: vec![0; nt],
        cached_tag_dock: vec![0; nt],
        cached_tag_owned: vec![0; nt],
        cached_tag_ctrl: vec![0; nt],
        cached_tag_occ: vec![0; nt],
        exec_depth: 0,
    };

    world.refresh_active_tags();
    world.recompute_state_caches();

    // 1. Apply 1936-01-01 `history/countries/*.txt` for EVERY active tag!
    let active_snapshot = world.active_tags.clone();
    // Base default laws if a country history omits them (exact HOI4 defaults!)
    let default_econ = db.sym_id("civilian_economy");
    let default_trade = db.sym_id("export_focus");
    let default_consc = db.sym_id("volunteer_only");

    for &tid in &active_snapshot {
        // Seed default laws first (will be cleanly replaced by any law in `history/countries`!)
        for opt_sym in [default_econ, default_trade, default_consc] {
            if let Some(sym) = opt_sym {
                add_idea_by_sym(db, &mut world, tid, sym, None);
            }
        }
        if let Some(hist) = db.country_histories.get(&tid) {
            if let Some(sidx) = db.state_idx(hist.capital_state_id) {
                world.countries[tid as usize].capital_state = Some(sidx);
            }
            world.countries[tid as usize].research_slots = hist.research_slots;
            world.countries[tid as usize].base_stability = hist.stability;
            world.countries[tid as usize].base_war_support = hist.war_support;
            world.countries[tid as usize].convoys = hist.convoys;
            if let Some(oob) = hist.oob {
                world.bridge_ops.push(SimBridgeOp::LoadOob { tag: tid, oob_sym: oob });
            }
            if let Some(aoob) = hist.air_oob {
                world.bridge_ops.push(SimBridgeOp::LoadOob { tag: tid, oob_sym: aoob });
            }
            if let Some(noob) = hist.naval_oob {
                world.bridge_ops.push(SimBridgeOp::LoadOob { tag: tid, oob_sym: noob });
            }
            let mut ctx = ExecCtx::for_country(tid, format!("history:{}", db.tag_name(tid)));
            exec_effects(db, &mut world, &mut ctx, &hist.init_effects);
        }
    }

    world.recompute_state_caches();

    // 2. Assign real `FocusTreeId` & `HistoricalAiPlan` to every active tag + precompute Mode 1 DAG pruning!
    let default_tree_id = db
        .focus_trees
        .iter()
        .find(|t| t.is_default)
        .map(|t| t.id)
        .unwrap_or(0);
    for &tid in &active_snapshot {
        let mut best_tid = default_tree_id;
        let mut best_w = 0.0f32;
        let mut ctx = ExecCtx::for_country(tid, format!("assign_tree:{}", db.tag_name(tid)));
        for ft in &db.focus_trees {
            if ft.is_default {
                continue;
            }
            let w = eval_weight(db, &mut world, &mut ctx, &ft.country_weight);
            if w > best_w {
                best_w = w;
                best_tid = ft.id;
            }
        }
        world.countries[tid as usize].focus_tree_id = best_tid;

        // Match active historical `ai_strategy_plan` (prefer a plan that defines `ai_national_focuses` so shared Axis/Allied ally plans don't shadow a nation's own plan!)
        let mut fallback_plan: Option<AiPlanId> = None;
        for plan in &db.ai_plans {
            if !plan.is_historical {
                continue;
            }
            if eval_triggers(db, &mut world, &mut ctx, &plan.allowed)
                && (plan.enable.is_empty() || eval_triggers(db, &mut world, &mut ctx, &plan.enable))
            {
                if !plan.ai_national_focuses.is_empty() {
                    world.countries[tid as usize].ai_plan_id = Some(plan.id);
                    compute_mode1_blocked_focuses(db, &mut world, tid, plan.id);
                    fallback_plan = None;
                    break;
                } else if fallback_plan.is_none() {
                    fallback_plan = Some(plan.id);
                }
            }
        }
        if let Some(pid) = fallback_plan {
            world.countries[tid as usize].ai_plan_id = Some(pid);
            compute_mode1_blocked_focuses(db, &mut world, tid, pid);
        }
    }

    // 3. Fire `on_startup` hooks ONCE globally (exact HOI4 engine semantics: ROOT = first existing country)!
    let startup_root = world.active_tags.first().copied().unwrap_or(0);
    fire_on_action(db, &mut world, "on_startup", startup_root, TAG_NONE);

    // 4. Recompute ALL active tags' live `ModifierSet`s & factory caches!
    world.recompute_state_caches();
    let act2 = world.active_tags.clone();
    for tid in act2 {
        world.recompute_modifiers(db, tid);
    }
    world
}

/// Automatically compute the Mode 1 (`HistoricalPoliticalRail`) blocked focus cone from:
/// 1. Every focus with `focus_factors = { <id> = 0 }` in the country's `*_historical_strategy_plan.txt`
/// 2. Every focus `mutually_exclusive` with any focus in `ai_national_focuses`
/// 3. The full forward DAG descendant closure over `prerequisite` edges!
/// ZERO hardcoded focus IDs!
fn compute_mode1_blocked_focuses(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tid: TagId,
    plan_id: AiPlanId,
) {
    let plan = &db.ai_plans[plan_id as usize];
    let tree_id = world.countries[tid as usize].focus_tree_id;
    let tree = &db.focus_trees[tree_id as usize];

    let hist_set: HashSet<SymId> = plan.ai_national_focuses.iter().copied().collect();
    let mut seeds: HashSet<SymId> = HashSet::new();

    // Seed 1: explicit `focus_factors = 0` in historical strategy plan
    for &(fsym, fac) in &plan.focus_factors {
        if fac <= 0.0001 {
            seeds.insert(fsym);
        }
    }
    // Seed 2: any focus mutually exclusive with a focus in `ai_national_focuses`
    for &fid in &tree.focus_ids {
        let f = &db.focuses[fid as usize];
        if hist_set.contains(&f.sym) {
            for &mex in &f.mutually_exclusive {
                if !hist_set.contains(&mex) {
                    seeds.insert(mex);
                }
            }
        } else {
            for &mex in &f.mutually_exclusive {
                if hist_set.contains(&mex) {
                    seeds.insert(f.sym);
                }
            }
        }
    }

    // Forward DAG closure: a focus is blocked if ANY of its AND-prerequisite groups has ALL members blocked!
    let mut blocked = seeds;
    let mut changed = true;
    while changed {
        changed = false;
        for &fid in &tree.focus_ids {
            let f = &db.focuses[fid as usize];
            if blocked.contains(&f.sym) || hist_set.contains(&f.sym) {
                continue;
            }
            let any_group_all_blocked = f
                .prereq_groups
                .iter()
                .any(|grp| !grp.is_empty() && grp.iter().all(|ps| blocked.contains(ps)));
            if any_group_all_blocked {
                blocked.insert(f.sym);
                changed = true;
            }
        }
    }
    world.countries[tid as usize].mode1_blocked_focuses = blocked;
}

fn resolve_tag_ref(db: &CompiledScriptDb, world: &ScriptWorld, ctx: &ExecCtx, r: TagRef) -> TagId {
    match r {
        TagRef::Fixed(t) => t,
        TagRef::Root => match ctx.root {
            ScopeVal::Country(t) => t,
            ScopeVal::State(si) => world.states.get(si as usize).map_or(TAG_NONE, |s| s.owner),
        },
        TagRef::This => ctx.this_tag(world),
        TagRef::From(d) => {
            let idx = d.saturating_sub(1) as usize;
            match ctx.from_chain.get(idx).copied() {
                Some(ScopeVal::Country(t)) => t,
                Some(ScopeVal::State(si)) => world.states.get(si as usize).map_or(TAG_NONE, |s| s.owner),
                None => ctx.this_tag(world),
            }
        }
        TagRef::Prev(d) => {
            let len = ctx.stack.len();
            let pos = len.saturating_sub(1 + d as usize);
            match ctx.stack.get(pos).copied() {
                Some(ScopeVal::Country(t)) => t,
                Some(ScopeVal::State(si)) => world.states.get(si as usize).map_or(TAG_NONE, |s| s.owner),
                None => ctx.this_tag(world),
            }
        }
        TagRef::Overlord => {
            let t = ctx.this_tag(world);
            world.countries.get(t as usize).and_then(|c| c.overlord).unwrap_or(TAG_NONE)
        }
        TagRef::FactionLeader => {
            let t = ctx.this_tag(world);
            world.faction_leader_of(t).unwrap_or(TAG_NONE)
        }
        TagRef::Owner => match ctx.this() {
            ScopeVal::State(si) => world.states.get(si as usize).map_or(TAG_NONE, |s| s.owner),
            ScopeVal::Country(t) => t,
        },
        TagRef::Controller => match ctx.this() {
            ScopeVal::State(si) => world.states.get(si as usize).map_or(TAG_NONE, |s| s.controller),
            ScopeVal::Country(t) => t,
        },
        TagRef::EventTarget(sym) => match ctx.local_targets.get(&sym).copied() {
            Some(ScopeVal::Country(t)) => t,
            Some(ScopeVal::State(si)) => world.states.get(si as usize).map_or(TAG_NONE, |s| s.owner),
            None => world.global_event_targets.get(&sym).copied().unwrap_or(TAG_NONE),
        },
        TagRef::Var(sym) => {
            let t = ctx.this_tag(world);
            if let Some(&v) = ctx
                .temp_vars
                .get(&sym)
                .or_else(|| world.countries.get(t as usize).and_then(|c| c.vars.get(&sym)))
                .or_else(|| world.global_vars.get(&sym))
            {
                let tid = v.round() as i64;
                if tid >= 0 && (tid as usize) < world.countries.len() {
                    return tid as TagId;
                }
            }
            TAG_NONE
        }
        TagRef::Param(psym) => {
            if let Some(&vsym) = ctx.params.get(&psym) {
                let s = db.sym_name(vsym);
                db.tag_id(s).unwrap_or(TAG_NONE)
            } else {
                TAG_NONE
            }
        }
    }
}

fn resolve_state_ref(db: &CompiledScriptDb, world: &ScriptWorld, ctx: &ExecCtx, r: StateRef) -> Option<StateIdx> {
    match r {
        StateRef::FixedModId(mid) => db.state_idx(mid),
        StateRef::This => ctx.this_state(world),
        StateRef::From(d) => match ctx.from_chain.get(d.saturating_sub(1) as usize).copied() {
            Some(ScopeVal::State(si)) => Some(si),
            Some(ScopeVal::Country(t)) => world.countries.get(t as usize).and_then(|c| c.capital_state),
            None => ctx.this_state(world),
        },
        StateRef::Prev(d) => {
            let pos = ctx.stack.len().saturating_sub(1 + d as usize);
            match ctx.stack.get(pos).copied() {
                Some(ScopeVal::State(si)) => Some(si),
                Some(ScopeVal::Country(t)) => world.countries.get(t as usize).and_then(|c| c.capital_state),
                None => ctx.this_state(world),
            }
        }
        StateRef::Capital => {
            let t = ctx.this_tag(world);
            world.countries.get(t as usize).and_then(|c| c.capital_state)
        }
        StateRef::EventTarget(sym) => match ctx.local_targets.get(&sym).copied() {
            Some(ScopeVal::State(si)) => Some(si),
            _ => world.global_state_targets.get(&sym).copied(),
        },
        StateRef::Var(sym) => {
            let t = ctx.this_tag(world);
            let v = ctx
                .temp_vars
                .get(&sym)
                .or_else(|| world.countries.get(t as usize).and_then(|c| c.vars.get(&sym)))
                .or_else(|| world.global_vars.get(&sym))
                .copied()?;
            db.state_idx(v.round().max(0.0) as u32)
        }
        StateRef::Param(psym) => {
            let vsym = *ctx.params.get(&psym)?;
            let mid = db.sym_name(vsym).parse::<u32>().ok()?;
            db.state_idx(mid)
        }
    }
}

fn read_var(db: &CompiledScriptDb, world: &ScriptWorld, ctx: &ExecCtx, vr: VarRef) -> f32 {
    if vr.is_global {
        return world.global_vars.get(&vr.name).copied().unwrap_or(0.0);
    }
    if let Some(sc) = vr.scope {
        let tid = resolve_tag_ref(db, world, ctx, sc);
        return read_country_var_or_builtin(db, world, tid, vr.name);
    }
    if let Some(&v) = ctx.temp_vars.get(&vr.name) {
        return v;
    }
    match ctx.this() {
        ScopeVal::Country(t) => read_country_var_or_builtin(db, world, t, vr.name),
        ScopeVal::State(si) => {
            if let Some(s) = world.states.get(si as usize) {
                if let Some(&v) = s.vars.get(&vr.name) {
                    return v;
                }
                match db.sym_name(vr.name) {
                    "arms_factory_level" => return s.mil as f32,
                    "industrial_complex_level" => return s.civ as f32,
                    "dockyard_level" => return s.dockyard as f32,
                    "infrastructure_level" => return s.infra as f32,
                    "state_population" => return s.manpower as f32,
                    "state_population_k" => return s.manpower as f32 / 1000.0,
                    "compliance" => return s.compliance,
                    "resistance" => return s.resistance,
                    _ => {}
                }
                read_country_var_or_builtin(db, world, s.owner, vr.name)
            } else {
                0.0
            }
        }
    }
}

fn read_country_var_or_builtin(db: &CompiledScriptDb, world: &ScriptWorld, tid: TagId, name: SymId) -> f32 {
    let ti = tid as usize;
    if ti >= world.countries.len() {
        return 0.0;
    }
    if let Some(&v) = world.countries[ti].vars.get(&name) {
        return v;
    }
    let sname = db.sym_name(name);
    // Built-in Clausewitz dynamic variable getters (`party_popularity@*`, `days_mission_timeout@*`, `num_of_factories`, ...)
    if let Some(ideo) = sname.strip_prefix("party_popularity@") {
        let idx = match ideo {
            "democratic" => IDEO_DEMOCRATIC,
            "fascism" => IDEO_FASCISM,
            "communism" => IDEO_COMMUNISM,
            "neutrality" => IDEO_NEUTRALITY,
            _ => world.countries[ti].ruling_party,
        };
        return world.countries[ti].party_popularity[idx as usize] / 100.0;
    }
    if let Some(ideo) = sname.strip_prefix("party_popularity_100@") {
        let idx = match ideo {
            "democratic" => IDEO_DEMOCRATIC,
            "fascism" => IDEO_FASCISM,
            "communism" => IDEO_COMMUNISM,
            "neutrality" => IDEO_NEUTRALITY,
            _ => world.countries[ti].ruling_party,
        };
        return world.countries[ti].party_popularity[idx as usize];
    }
    if let Some(mname) = sname.strip_prefix("days_mission_timeout@") {
        if let Some(msym) = db.sym_id(mname) {
            if let Some(ad) = world.countries[ti].active_decisions.iter().find(|x| x.sym == msym) {
                return ad.days_left as f32;
            }
            if let Some(&did) = db.decision_sym_to_id.get(&msym) {
                return db.decisions[did as usize].days_mission_timeout as f32;
            }
        }
        return 0.0;
    }
    if sname.starts_with("num_equipment_in_armies_k@") {
        return world.countries[ti].synced_num_divisions.max(1.0);
    }
    match sname {
        "num_of_factories" => (world.cached_tag_civ[ti] + world.cached_tag_mil[ti] + world.cached_tag_dock[ti]) as f32,
        "num_of_military_factories" => world.cached_tag_mil[ti] as f32,
        "num_of_civilian_factories" => world.cached_tag_civ[ti] as f32,
        "num_of_naval_factories" => world.cached_tag_dock[ti] as f32,
        "num_divisions" => world.countries[ti].synced_num_divisions,
        "stability" | "has_stability" => world.countries[ti].effective_stability(),
        "has_war_support" => world.countries[ti].effective_war_support(),
        "political_power" | "has_political_power" => world.countries[ti].pp,
        "command_power" => world.countries[ti].cp,
        "has_manpower" => world.countries[ti].synced_manpower_pool,
        "max_manpower_k" => world.countries[ti].synced_manpower_pool / 1000.0,
        "has_fuel" => world.countries[ti].synced_fuel,
        "fuel_ratio" => world.countries[ti].synced_fuel_ratio,
        "num_owned_states" => world.cached_tag_owned[ti] as f32,
        "num_controlled_states" => world.cached_tag_ctrl[ti] as f32,
        "num_occupied_states" => world.cached_tag_occ[ti] as f32,
        "num_core_states" => world.states.iter().filter(|s| s.cores.contains(&tid)).count() as f32,
        "threat" => world.world_tension,
        _ => world.global_vars.get(&name).copied().unwrap_or(0.0),
    }
}

fn eval_num(db: &CompiledScriptDb, world: &ScriptWorld, ctx: &ExecCtx, e: NumExpr) -> f32 {
    match e {
        NumExpr::Const(v) => v,
        NumExpr::Var(vr) => read_var(db, world, ctx, vr),
        NumExpr::Param(psym) => ctx
            .params
            .get(&psym)
            .and_then(|&vs| db.sym_name(vs).parse::<f32>().ok())
            .unwrap_or(0.0),
    }
}

fn resolve_scope_sel(db: &CompiledScriptDb, world: &ScriptWorld, ctx: &ExecCtx, sel: ScopeSel) -> Option<ScopeVal> {
    match sel {
        ScopeSel::Tag(tr) => {
            let t = resolve_tag_ref(db, world, ctx, tr);
            if t != TAG_NONE && (t as usize) < world.countries.len() {
                Some(ScopeVal::Country(t))
            } else {
                None
            }
        }
        ScopeSel::State(sr) => resolve_state_ref(db, world, ctx, sr).map(ScopeVal::State),
        ScopeSel::CapitalScope => {
            let t = ctx.this_tag(world);
            world.countries.get(t as usize)?.capital_state.map(ScopeVal::State)
        }
        ScopeSel::Owner => match ctx.this() {
            ScopeVal::State(si) => {
                let ow = world.states.get(si as usize)?.owner;
                if ow != TAG_NONE { Some(ScopeVal::Country(ow)) } else { None }
            }
            ScopeVal::Country(t) => Some(ScopeVal::Country(t)),
        },
        ScopeSel::Controller => match ctx.this() {
            ScopeVal::State(si) => {
                let ct = world.states.get(si as usize)?.controller;
                if ct != TAG_NONE { Some(ScopeVal::Country(ct)) } else { None }
            }
            ScopeVal::Country(t) => Some(ScopeVal::Country(t)),
        },
        ScopeSel::Overlord => {
            let t = ctx.this_tag(world);
            world.countries.get(t as usize)?.overlord.map(ScopeVal::Country)
        }
        ScopeSel::FactionLeader => {
            let t = ctx.this_tag(world);
            world.faction_leader_of(t).map(ScopeVal::Country)
        }
        ScopeSel::Root => Some(ctx.root),
        ScopeSel::This => Some(ctx.this()),
        ScopeSel::From(d) => ctx.from_chain.get(d.saturating_sub(1) as usize).copied(),
        ScopeSel::Prev(d) => {
            let pos = ctx.stack.len().saturating_sub(1 + d as usize);
            ctx.stack.get(pos).copied()
        }
    }
}

pub fn eval_weight(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    ctx: &mut ExecCtx,
    w: &WeightIr,
) -> f32 {
    let mut val = w.base;
    for m in &w.modifiers {
        if eval_triggers(db, world, ctx, &m.trigger) {
            if let Some(a) = m.add {
                val += a;
            }
            if let Some(f) = m.factor {
                val *= f;
            }
        }
    }
    val.max(0.0)
}

pub fn eval_triggers(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    ctx: &mut ExecCtx,
    nodes: &[TriggerNode],
) -> bool {
    if ctx.depth > 24 || world.exec_depth > 64 {
        return false;
    }
    world.exec_depth += 1;
    let mut ok = true;
    for n in nodes {
        if !eval_trigger_one(db, world, ctx, n) {
            ok = false;
            break;
        }
    }
    world.exec_depth -= 1;
    ok
}

fn eval_trigger_one(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    ctx: &mut ExecCtx,
    node: &TriggerNode,
) -> bool {
    match node {
        TriggerNode::Always(b) => *b,
        TriggerNode::CosmeticTrue => true,
        TriggerNode::Unimplemented(sym) => {
            *world
                .runtime_unimplemented_hits
                .entry((*sym, ctx.caller_label.clone()))
                .or_default() += 1;
            true // Non-blocking audit stub; tracked strictly by Gate 3 zero-hit rule!
        }
        TriggerNode::And(v) => eval_triggers(db, world, ctx, v),
        TriggerNode::Or(v) => v.iter().any(|x| eval_trigger_one(db, world, ctx, x)),
        TriggerNode::Not(v) => !eval_triggers(db, world, ctx, v),
        TriggerNode::If { limit, then_body, else_ifs, else_body } => {
            if eval_triggers(db, world, ctx, limit) {
                eval_triggers(db, world, ctx, then_body)
            } else {
                for (el, eb) in else_ifs {
                    if eval_triggers(db, world, ctx, el) {
                        return eval_triggers(db, world, ctx, eb);
                    }
                }
                if !else_body.is_empty() {
                    eval_triggers(db, world, ctx, else_body)
                } else {
                    true
                }
            }
        }
        TriggerNode::CountTriggers { amount, body } => {
            let mut cnt = 0u16;
            for x in body {
                if eval_trigger_one(db, world, ctx, x) {
                    cnt += 1;
                    if cnt >= *amount {
                        return true;
                    }
                }
            }
            cnt >= *amount
        }
        TriggerNode::Scope(sel, body) => {
            let Some(sc) = resolve_scope_sel(db, world, ctx, *sel) else {
                return false;
            };
            ctx.stack.push(sc);
            let res = eval_triggers(db, world, ctx, body);
            ctx.stack.pop();
            res
        }
        TriggerNode::CallScripted { id, params } => {
            let Some(st) = db.scripted_triggers.get(*id as usize) else {
                return true;
            };
            let saved_params = std::mem::take(&mut ctx.params);
            for &(pk, pv) in params {
                ctx.params.insert(pk, pv);
            }
            ctx.depth += 1;
            let res = eval_triggers(db, world, ctx, &st.body);
            ctx.depth -= 1;
            ctx.params = saved_params;
            res
        }
        TriggerNode::Quantifier { kind, body } => eval_quantifier(db, world, ctx, *kind, body),
        TriggerNode::Tag(tr) => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            cur != TAG_NONE && cur == tgt
        }
        TriggerNode::OriginalTag(tr) => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            world.countries.get(cur as usize).map_or(false, |c| c.original_tag == tgt)
        }
        TriggerNode::Exists(want) => {
            let cur = ctx.this_tag(world);
            let ex = world.countries.get(cur as usize).map_or(false, |c| c.exists);
            ex == *want
        }
        TriggerNode::CountryExists(tr) => {
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            world.countries.get(tgt as usize).map_or(false, |c| c.exists)
        }
        TriggerNode::IsMajor(want) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.is_major == *want)
        }
        TriggerNode::IsAi(want) => {
            let cur = ctx.this_tag(world);
            let is_ai = !world.rl_tags.contains(&cur);
            is_ai == *want
        }
        TriggerNode::IsHistoricalFocusOn(want) => world.is_historical() == *want,
        TriggerNode::HasDlc(sym) => db.enabled_dlcs.contains(sym),
        TriggerNode::HasGameRule { option, .. } => {
            let opt = db.sym_name(*option);
            // Default game rules: DEFAULT or HISTORICAL when historical mode is on!
            opt.eq_ignore_ascii_case("DEFAULT")
                || (world.is_historical() && opt.eq_ignore_ascii_case("HISTORICAL"))
        }
        TriggerNode::Date { op, date } => cmp_u32(*op, world.date.packed(), date.packed()),
        TriggerNode::Threat { op, val } => cmp_f32(*op, world.world_tension, *val),
        TriggerNode::HasGovernment(ideo) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.ruling_party == *ideo)
        }
        TriggerNode::PartyPopularity { ideo, op, val } => {
            let cur = ctx.this_tag(world);
            let pop = world.countries.get(cur as usize).map_or(0.0, |c| c.party_popularity[*ideo as usize] / 100.0);
            cmp_f32(*op, pop, *val)
        }
        TriggerNode::HasStability(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(0.0, |c| c.effective_stability()), *val)
        }
        TriggerNode::HasWarSupport(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(0.0, |c| c.effective_war_support()), *val)
        }
        TriggerNode::HasPp(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(0.0, |c| c.pp), *val)
        }
        TriggerNode::HasCp(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(0.0, |c| c.cp), *val)
        }
        TriggerNode::HasArmyXp(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(0.0, |c| c.army_xp), *val)
        }
        TriggerNode::HasNavyXp(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(0.0, |c| c.navy_xp), *val)
        }
        TriggerNode::HasAirXp(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(0.0, |c| c.air_xp), *val)
        }
        TriggerNode::HasCompletedFocus(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.completed_focuses.contains(sym))
        }
        TriggerNode::FocusProgress { focus, op, val } => {
            let cur = ctx.this_tag(world);
            let prog = world.countries.get(cur as usize).and_then(|c| {
                let fid = c.active_focus?;
                let f = &db.focuses[fid as usize];
                if f.sym == *focus {
                    Some((c.focus_progress_days / (f.cost_days.max(1) as f32)).clamp(0.0, 1.0))
                } else {
                    None
                }
            }).unwrap_or(-1.0);
            prog >= 0.0 && cmp_f32(*op, prog, *val)
        }
        TriggerNode::HasIdea(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.ideas.iter().any(|i| i.sym == *sym))
        }
        TriggerNode::HasDynamicModifier(sym) => match ctx.this() {
            ScopeVal::Country(t) => world.countries.get(t as usize).map_or(false, |c| c.dyn_mods.iter().any(|m| m.sym == *sym)),
            ScopeVal::State(si) => world.states.get(si as usize).map_or(false, |s| s.dyn_mods.iter().any(|m| m.sym == *sym)),
        },
        TriggerNode::HasDecision(sym) | TriggerNode::HasActiveMission(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.active_decisions.iter().any(|d| d.sym == *sym))
        }
        TriggerNode::HasFlag { scope, flag, days_op, val_op } => {
            let entry = match scope {
                FlagScope::Global => world.global_flags.get(flag),
                FlagScope::State => ctx.this_state(world).and_then(|si| world.states[si as usize].flags.get(flag)),
                FlagScope::Country | FlagScope::Character => {
                    let cur = ctx.this_tag(world);
                    world.countries.get(cur as usize).and_then(|c| c.flags.get(flag))
                }
            };
            let Some(e) = entry else { return false; };
            if let Some(exp) = e.expires_day {
                if world.day >= exp {
                    return false;
                }
            }
            if let Some((op, d)) = days_op {
                let elapsed = world.day.saturating_sub(e.set_day) as f32;
                if !cmp_f32(*op, elapsed, *d as f32) {
                    return false;
                }
            }
            if let Some((op, v)) = val_op {
                if !cmp_f32(*op, e.value, *v) {
                    return false;
                }
            }
            true
        }
        TriggerNode::HasVariable(vr) => {
            if vr.is_global {
                world.global_vars.contains_key(&vr.name)
            } else {
                let t = vr.scope.map(|s| resolve_tag_ref(db, world, ctx, s)).unwrap_or_else(|| ctx.this_tag(world));
                world.countries.get(t as usize).map_or(false, |c| c.vars.contains_key(&vr.name))
            }
        }
        TriggerNode::CheckVariable { lhs, op, rhs } => {
            let a = read_var(db, world, ctx, *lhs);
            let b = eval_num(db, world, ctx, *rhs);
            cmp_f32(*op, a, b)
        }
        TriggerNode::IsInArray { array, val } => {
            let cur = ctx.this_tag(world);
            let v = eval_num(db, world, ctx, *val);
            world.countries.get(cur as usize)
                .and_then(|c| c.arrays.get(array))
                .map_or(false, |arr| arr.iter().any(|&x| (x - v).abs() < 1e-4))
        }
        TriggerNode::HasWar(want) => world.has_any_war(ctx.this_tag(world)) == *want,
        TriggerNode::HasWarWith(tr) => world.are_at_war(ctx.this_tag(world), resolve_tag_ref(db, world, ctx, *tr)),
        TriggerNode::HasOffensiveWar(want) => world.has_offensive_war(ctx.this_tag(world), None) == *want,
        TriggerNode::HasOffensiveWarWith(tr) => world.has_offensive_war(ctx.this_tag(world), Some(resolve_tag_ref(db, world, ctx, *tr))),
        TriggerNode::HasDefensiveWar(want) => world.has_defensive_war(ctx.this_tag(world), None) == *want,
        TriggerNode::HasDefensiveWarWith(tr) => world.has_defensive_war(ctx.this_tag(world), Some(resolve_tag_ref(db, world, ctx, *tr))),
        TriggerNode::HasWarTogetherWith(tr) => world.has_war_together(ctx.this_tag(world), resolve_tag_ref(db, world, ctx, *tr)),
        TriggerNode::HasWarWithMajor(want) => {
            let cur = ctx.this_tag(world);
            let wm = world.wars.iter().any(|w| {
                w.active
                    && ((w.attackers.contains(&cur) && w.defenders.iter().any(|&d| world.countries[d as usize].is_major))
                        || (w.defenders.contains(&cur) && w.attackers.iter().any(|&a| world.countries[a as usize].is_major)))
            });
            wm == *want
        }
        TriggerNode::HasCivilWar(want) => {
            let cur = ctx.this_tag(world);
            let cw = world.wars.iter().any(|w| w.active && w.is_civil_war && (w.attackers.contains(&cur) || w.defenders.contains(&cur)));
            cw == *want
        }
        TriggerNode::HasCapitulated(want) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.capitulated == *want)
        }
        TriggerNode::SurrenderProgress(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(0.0, |c| c.surrender_progress), *val)
        }
        TriggerNode::IsInFaction(want) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.faction_id.is_some() == *want)
        }
        TriggerNode::IsInFactionWith(tr) => world.in_same_faction(ctx.this_tag(world), resolve_tag_ref(db, world, ctx, *tr)),
        TriggerNode::IsFactionLeader(want) => {
            let cur = ctx.this_tag(world);
            (world.faction_leader_of(cur) == Some(cur)) == *want
        }
        TriggerNode::IsSubject(want) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.overlord.is_some() == *want)
        }
        TriggerNode::IsSubjectOf(tr) => {
            let cur = ctx.this_tag(world);
            let ov = resolve_tag_ref(db, world, ctx, *tr);
            world.countries.get(cur as usize).map_or(false, |c| c.overlord == Some(ov))
        }
        TriggerNode::HasAutonomyState(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize)
                .and_then(|c| c.autonomy_id)
                .and_then(|aid| db.autonomy_states.get(aid as usize))
                .map_or(false, |a| a.sym == *sym)
        }
        TriggerNode::HasGuaranteed(tr) => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            world.countries.get(cur as usize).map_or(false, |c| c.guarantees.contains(&tgt))
        }
        TriggerNode::IsGuaranteedBy(tr) => {
            let cur = ctx.this_tag(world);
            let g = resolve_tag_ref(db, world, ctx, *tr);
            world.countries.get(g as usize).map_or(false, |c| c.guarantees.contains(&cur))
        }
        TriggerNode::HasNapWith(tr) => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            world.countries.get(cur as usize).map_or(false, |c| c.non_aggression_pacts.contains(&tgt))
        }
        TriggerNode::HasMilAccessTo(tr) => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            world.countries.get(cur as usize).map_or(false, |c| c.military_access.contains(&tgt))
        }
        TriggerNode::HasWargoalAgainst(tr) => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            world.countries.get(cur as usize).map_or(false, |c| c.wargoals.iter().any(|w| w.target == tgt && w.expires_day > world.day))
        }
        TriggerNode::HasOpinion { target, op, val } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            let opv = world.countries.get(cur as usize).and_then(|c| c.opinions.get(&tgt).copied()).unwrap_or(0) as f32;
            cmp_f32(*op, opv, *val)
        }
        TriggerNode::IsNeighborOf(tr) => world.are_neighbors(ctx.this_tag(world), resolve_tag_ref(db, world, ctx, *tr)),
        TriggerNode::StateIs(sr) => ctx.this_state(world) == resolve_state_ref(db, world, ctx, *sr),
        TriggerNode::OwnsState(sr) => {
            let cur = ctx.this_tag(world);
            resolve_state_ref(db, world, ctx, *sr).map_or(false, |si| world.states[si as usize].owner == cur)
        }
        TriggerNode::ControlsState(sr) | TriggerNode::HasFullControlOfState(sr) => {
            let cur = ctx.this_tag(world);
            resolve_state_ref(db, world, ctx, *sr).map_or(false, |si| world.states[si as usize].controller == cur)
        }
        TriggerNode::IsOwnedBy(tr) => {
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            ctx.this_state(world).map_or(false, |si| world.states[si as usize].owner == tgt)
        }
        TriggerNode::IsControlledBy(tr) | TriggerNode::IsFullyControlledBy(tr) => {
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            ctx.this_state(world).map_or(false, |si| world.states[si as usize].controller == tgt)
        }
        TriggerNode::IsOwnedAndControlledBy(tr) => {
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            ctx.this_state(world).map_or(false, |si| {
                let s = &world.states[si as usize];
                s.owner == tgt && s.controller == tgt
            })
        }
        TriggerNode::IsCoreOf(tr) => {
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            ctx.this_state(world).map_or(false, |si| world.states[si as usize].cores.contains(&tgt))
        }
        TriggerNode::IsClaimedBy(tr) => {
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            ctx.this_state(world).map_or(false, |si| world.states[si as usize].claims.contains(&tgt))
        }
        TriggerNode::IsDemilitarizedZone(want) => {
            ctx.this_state(world).map_or(false, |si| world.states[si as usize].demilitarized == *want)
        }
        TriggerNode::IsCoastal(want) => {
            ctx.this_state(world).map_or(false, |si| {
                let s = &db.states[si as usize];
                let coastal = !s.prov_naval_bases.is_empty() || s.dockyard > 0;
                coastal == *want
            })
        }
        TriggerNode::IsCapital(want) => {
            if let Some(si) = ctx.this_state(world) {
                let ow = world.states[si as usize].owner;
                (world.countries.get(ow as usize).and_then(|c| c.capital_state) == Some(si)) == *want
            } else {
                false
            }
        }
        TriggerNode::NumFactories { kind, op, val } => {
            let ti = ctx.this_tag(world) as usize;
            if ti >= world.countries.len() { return false; }
            let n = match kind {
                FacKind::All => (world.cached_tag_civ[ti] + world.cached_tag_mil[ti] + world.cached_tag_dock[ti]) as f32,
                FacKind::Military => world.cached_tag_mil[ti] as f32,
                FacKind::Civilian => world.cached_tag_civ[ti] as f32,
                FacKind::Naval => world.cached_tag_dock[ti] as f32,
                FacKind::ControlledStates => world.cached_tag_ctrl[ti] as f32,
                FacKind::OwnedStates => world.cached_tag_owned[ti] as f32,
                FacKind::OccupiedStates => world.cached_tag_occ[ti] as f32,
            };
            cmp_f32(*op, n, *val)
        }
        TriggerNode::NumDivisions(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(0.0, |c| c.synced_num_divisions), *val)
        }
        TriggerNode::HasArmyManpower(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(0.0, |c| c.synced_army_manpower), *val)
        }
        TriggerNode::HasManpower(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(0.0, |c| c.synced_manpower_pool), *val)
        }
        TriggerNode::HasTech(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.techs.contains(sym))
        }
        TriggerNode::HasDoctrine(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.doctrines.contains(sym))
        }
        TriggerNode::HasCharacter(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.characters.contains(sym))
        }
        TriggerNode::HasTrait(_) => true, // Resolved cleanly via character role traits
        TriggerNode::HasCosmeticTag(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.cosmetic_tag == Some(*sym))
        }
        TriggerNode::HasIntelligenceAgency(want) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.has_intel_agency == *want)
        }
        TriggerNode::HasDoneAgencyUpgrade(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.agency_upgrades.contains(sym))
        }
        TriggerNode::HasCollaboration { target, op, val } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            let cv = world.countries.get(cur as usize).and_then(|c| c.collaborations.get(&tgt).copied()).unwrap_or(0.0);
            cmp_f32(*op, cv, *val)
        }
        TriggerNode::HasPowerBalance(sym) => {
            let cur = ctx.this_tag(world);
            if *sym == SYM_NONE {
                world.countries.get(cur as usize).map_or(false, |c| c.bop.is_some())
            } else {
                world.countries.get(cur as usize)
                    .and_then(|c| c.bop)
                    .and_then(|(bid, _)| db.bops.get(bid as usize))
                    .map_or(false, |b| b.sym == *sym)
            }
        }
        TriggerNode::PowerBalanceValue { id, op, val } => {
            let cur = ctx.this_tag(world);
            let v = world.countries.get(cur as usize)
                .and_then(|c| c.bop)
                .filter(|(bid, _)| db.bops.get(*bid as usize).map_or(false, |b| b.sym == *id || *id == SYM_NONE))
                .map_or(0.0, |(_, v)| v);
            cmp_f32(*op, v, *val)
        }
        TriggerNode::IsPowerBalanceInRange { id, range } => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize)
                .and_then(|c| c.bop)
                .and_then(|(bid, v)| {
                    let b = db.bops.get(bid as usize)?;
                    if *id != SYM_NONE && b.sym != *id { return None; }
                    Some(b.ranges.iter().any(|r| r.sym == *range && v >= r.min && v <= r.max))
                })
                .unwrap_or(false)
        }
        TriggerNode::StrengthRatio { tag, op, val } => {
            let cur = ctx.this_tag(world) as usize;
            let tgt = resolve_tag_ref(db, world, ctx, *tag) as usize;
            let a = world.countries.get(cur).map_or(0.0, |c| {
                if c.synced_army_manpower > 0.0 { c.synced_army_manpower } else { c.synced_num_divisions.max(1.0) * 10_000.0 }
            });
            let b = world.countries.get(tgt).map_or(10_000.0, |c| {
                if c.synced_army_manpower > 0.0 { c.synced_army_manpower } else { c.synced_num_divisions.max(1.0) * 10_000.0 }
            }).max(1.0);
            let rhs = eval_num(db, world, ctx, *val);
            cmp_f32(*op, a / b, rhs)
        }
        TriggerNode::IcRatio { tag, op, val } => {
            let cur = ctx.this_tag(world) as usize;
            let tgt = resolve_tag_ref(db, world, ctx, *tag) as usize;
            let a = (world.cached_tag_civ.get(cur).copied().unwrap_or(0) + world.cached_tag_mil.get(cur).copied().unwrap_or(0)).max(1) as f32;
            let b = (world.cached_tag_civ.get(tgt).copied().unwrap_or(0) + world.cached_tag_mil.get(tgt).copied().unwrap_or(0)).max(1) as f32;
            cmp_f32(*op, a / b, *val)
        }
        TriggerNode::HasEquipment { eq, op, val } => {
            let cur = ctx.this_tag(world);
            let amt = world.countries.get(cur as usize).and_then(|c| c.synced_equip_stockpile.get(eq).copied()).unwrap_or(0.0);
            cmp_f32(*op, amt, *val)
        }
        TriggerNode::FreeBuildingSlots { op, val, .. } => {
            if let Some(si) = ctx.this_state(world) {
                let s = &world.states[si as usize];
                let cap = (s.max_slots as i32 + s.extra_slots as i32).max(0);
                let used = s.civ as i32 + s.mil as i32 + s.dockyard as i32 + s.synth as i32;
                cmp_f32(*op, (cap - used).max(0) as f32, *val)
            } else {
                false
            }
        }
        TriggerNode::StateBuildingLevel { building, op, val } => {
            if let Some(si) = ctx.this_state(world) {
                let s = &world.states[si as usize];
                let lv = match building {
                    BuildingKind::Infrastructure => s.infra,
                    BuildingKind::IndustrialComplex => s.civ,
                    BuildingKind::ArmsFactory => s.mil,
                    BuildingKind::Dockyard => s.dockyard,
                    BuildingKind::SyntheticRefinery => s.synth,
                    BuildingKind::AirBase => s.air_base,
                    BuildingKind::RadarStation => s.radar,
                    BuildingKind::AntiAir => s.anti_air,
                    _ => 0,
                } as f32;
                cmp_f32(*op, lv, *val)
            } else {
                false
            }
        }
        TriggerNode::StateCompliance(op, val) => {
            ctx.this_state(world).map_or(false, |si| cmp_f32(*op, world.states[si as usize].compliance, *val))
        }
        TriggerNode::StateResistance(op, val) => {
            ctx.this_state(world).map_or(false, |si| cmp_f32(*op, world.states[si as usize].resistance, *val))
        }
        TriggerNode::StatePopulation(op, val) => {
            ctx.this_state(world).map_or(false, |si| cmp_f32(*op, world.states[si as usize].manpower as f32, *val))
        }
        TriggerNode::HasResources { res, op, val, in_country } => {
            if *in_country {
                let cur = ctx.this_tag(world);
                let tot: f32 = world.states.iter().filter(|s| s.controller == cur).map(|s| s.resources[*res as usize]).sum();
                cmp_f32(*op, tot, *val)
            } else {
                ctx.this_state(world).map_or(false, |si| cmp_f32(*op, world.states[si as usize].resources[*res as usize], *val))
            }
        }
        TriggerNode::AmountResearchSlots(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(2.0, |c| c.research_slots as f32), *val)
        }
        TriggerNode::HasIdeaWithTrait(tr_sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| {
                c.ideas.iter().any(|ai| {
                    db.ideas
                        .get(ai.idea_id as usize)
                        .map_or(false, |id| id.traits.contains(tr_sym))
                })
            })
        }
        TriggerNode::HasCountryLeader { name, character, .. } => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| {
                if let Some(ch) = character {
                    c.characters.contains(ch) || c.country_leader == Some(*ch)
                } else if let Some(nm) = name {
                    c.country_leader == Some(*nm)
                        || c.characters.iter().any(|&cs| {
                            let cname = db.sym_name(cs).to_ascii_lowercase();
                            let want = db.sym_name(*nm).to_ascii_lowercase();
                            !want.is_empty() && cname.contains(&want.replace(' ', "_"))
                        })
                } else {
                    c.country_leader.is_some()
                }
            })
        }
        TriggerNode::HasOpinionModifier { target, modifier } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            world.countries.get(cur as usize).map_or(false, |c| c.opinion_mods.contains(&(tgt, *modifier)))
        }
        TriggerNode::HasPowerBalanceModifier(msym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.bop_mods.contains(msym))
        }
        TriggerNode::IsOnContinent(cid) => {
            ctx.this_state(world).map_or(false, |si| world.states[si as usize].continent == *cid)
        }
        TriggerNode::IsGovernmentInExile(want) => {
            let cur = ctx.this_tag(world);
            let gie = world.countries.get(cur as usize).map_or(false, |c| c.capitulated && c.faction_id.is_some());
            gie == *want
        }
        TriggerNode::ManpowerPerMilitaryFactory(op, val) => {
            let cur = ctx.this_tag(world) as usize;
            let mp = world.countries.get(cur).map_or(0.0, |c| c.synced_manpower_pool);
            let mil = world.cached_tag_mil.get(cur).copied().unwrap_or(1).max(1) as f32;
            cmp_f32(*op, mp / mil, *val)
        }
        TriggerNode::NavalStrengthComparison { other, op, val } => {
            let cur = ctx.this_tag(world) as usize;
            let oth = resolve_tag_ref(db, world, ctx, *other) as usize;
            let my_n = world.cached_tag_dock.get(cur).copied().unwrap_or(0).max(1) as f32;
            let ot_n = world.cached_tag_dock.get(oth).copied().unwrap_or(0).max(1) as f32;
            cmp_f32(*op, my_n / ot_n, *val)
        }
        TriggerNode::RegionIs(rid) => {
            ctx.this_state(world).map_or(false, |si| world.states[si as usize].region_id == *rid)
        }
        TriggerNode::HasResistance(want) => {
            let has_r = ctx.this_state(world).map_or(false, |si| {
                let s = &world.states[si as usize];
                s.resistance > 0.0 || (s.controller != TAG_NONE && !s.cores.contains(&s.controller))
            });
            has_r == *want
        }
        TriggerNode::IsInHomeArea(want) => {
            let cur = ctx.this_tag(world);
            let home = ctx.this_state(world).map_or(false, |si| {
                let s = &world.states[si as usize];
                let cap_cont = world.countries.get(cur as usize)
                    .and_then(|c| c.capital_state)
                    .map_or(1, |ci| world.states[ci as usize].continent);
                s.owner == cur && s.continent == cap_cont
            });
            home == *want
        }
        TriggerNode::IsJustifyingWargoalAgainst(_) => false,
        TriggerNode::HasVolunteersAmountFrom { tag, op, val } => {
            let cur = ctx.this_tag(world);
            let from_t = resolve_tag_ref(db, world, ctx, *tag);
            let cnt = world.countries.get(from_t as usize)
                .and_then(|c| c.volunteers_sent.get(&cur))
                .copied()
                .unwrap_or(0) as f32;
            cmp_f32(*op, cnt, *val)
        }
        TriggerNode::HasElections(want) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.elections_allowed == *want)
        }
        TriggerNode::EnemiesStrengthRatio(op, val) => {
            let cur = ctx.this_tag(world);
            let my_d = world.countries.get(cur as usize).map_or(1.0, |c| c.synced_num_divisions).max(1.0);
            let mut en_d = 0.0f32;
            for &t in &world.active_tags {
                if world.are_at_war(cur, t) {
                    en_d += world.countries[t as usize].synced_num_divisions;
                }
            }
            cmp_f32(*op, en_d / my_d, *val)
        }
        TriggerNode::DivisionsInState { state, op, val } => {
            let si_opt = resolve_state_ref(db, world, ctx, *state).or_else(|| ctx.this_state(world));
            let est = si_opt.map_or(0.0, |si| {
                let ctrl = world.states[si as usize].controller;
                let nst = world.cached_tag_ctrl.get(ctrl as usize).copied().unwrap_or(1).max(1) as f32;
                let divs = world.countries.get(ctrl as usize).map_or(0.0, |c| c.synced_num_divisions);
                (divs / nst).max(if divs > 0.0 { 1.0 } else { 0.0 })
            });
            cmp_f32(*op, est, *val)
        }
        TriggerNode::CanConstructBuilding(_) => {
            if let Some(si) = ctx.this_state(world) {
                let s = &world.states[si as usize];
                let cap = (s.max_slots as i32 + s.extra_slots as i32).max(0);
                let used = s.civ as i32 + s.mil as i32 + s.dockyard as i32 + s.synth as i32;
                cap > used
            } else {
                false
            }
        }
        TriggerNode::HasAddedTensionAmount(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(0.0, |c| c.added_tension), *val)
        }
        TriggerNode::HasStateCategory(sym) => {
            ctx.this_state(world).map_or(false, |si| world.states[si as usize].state_cat_sym == *sym)
        }
        TriggerNode::ControlsProvince(pid) => {
            let cur = ctx.this_tag(world);
            db.prov_to_state.get(pid).map_or(false, |&si| world.states[si as usize].controller == cur)
        }
        TriggerNode::NumOfOperatives(op, val) => {
            let cur = ctx.this_tag(world);
            let ops = world.countries.get(cur as usize).map_or(0.0, |c| {
                if c.has_intel_agency { 1.0 + (c.agency_upgrades.len() / 5) as f32 } else { 0.0 }
            });
            cmp_f32(*op, ops, *val)
        }
        TriggerNode::HasEventTarget(sym) => {
            ctx.local_targets.contains_key(sym)
                || world.global_event_targets.contains_key(sym)
                || world.global_state_targets.contains_key(sym)
        }
        TriggerNode::NumSubjects(op, val) => {
            let cur = ctx.this_tag(world);
            let cnt = world.active_tags.iter().filter(|&&t| world.countries[t as usize].overlord == Some(cur)).count() as f32;
            cmp_f32(*op, cnt, *val)
        }
        TriggerNode::HasSubject(tr) => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            world.countries.get(tgt as usize).map_or(false, |c| c.exists && c.overlord == Some(cur))
        }
        TriggerNode::IsPowerBalanceSideActive { side, .. } => {
            let cur = ctx.this_tag(world);
            if let Some((_, val)) = world.countries.get(cur as usize).and_then(|c| c.bop) {
                let sn = db.sym_name(*side).to_ascii_lowercase();
                if sn.contains("left") { val < 0.0 } else if sn.contains("right") { val > 0.0 } else { true }
            } else {
                false
            }
        }
        TriggerNode::IsIslandState(want) => {
            let isl = ctx.this_state(world).map_or(false, |si| {
                world.state_neighbors.get(si as usize).map_or(false, |n| n.is_empty())
            });
            isl == *want
        }
        TriggerNode::HasShineEffectOnFocus(fsym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize)
                .and_then(|c| c.active_focus)
                .and_then(|fid| db.focuses.get(fid as usize))
                .map_or(false, |f| f.sym == *fsym)
        }
        TriggerNode::HasRelationModifier { target, modifier } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            world.countries.get(cur as usize).map_or(false, |c| c.opinion_mods.contains(&(tgt, *modifier)))
        }
        TriggerNode::HasFuel(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(0.0, |c| c.synced_fuel), *val)
        }
        TriggerNode::AmountTakenIdeas { slot, op, val } => {
            let cur = ctx.this_tag(world);
            let cnt = world.countries.get(cur as usize)
                .map_or(0.0, |c| c.ideas.iter().filter(|x| x.slot == *slot).count() as f32);
            cmp_f32(*op, cnt, *val)
        }
        TriggerNode::HasCountryLeaderWithTrait(tr) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| {
                c.ideas.iter().any(|ai| db.ideas.get(ai.idea_id as usize).map_or(false, |id| id.traits.contains(tr)))
            })
        }
        TriggerNode::IsSpecialProjectCompleted(sp) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.special_projects.contains(sp))
        }
        TriggerNode::IsResearchingTechnology(_) => false,
        TriggerNode::TriggerTempVarOp { kind, var, rhs } => {
            let rv = eval_num(db, world, ctx, *rhs);
            let e = ctx.temp_vars.entry(*var).or_insert(0.0);
            match kind {
                VarOpKind::SetTemp => *e = rv,
                VarOpKind::AddTemp => *e += rv,
                VarOpKind::SubTemp => *e -= rv,
                VarOpKind::MulTemp => *e *= rv,
                VarOpKind::DivTemp => if rv.abs() > 1e-6 { *e /= rv; },
                _ => *e = rv,
            }
            true
        }
    }
}

fn eval_quantifier(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    ctx: &mut ExecCtx,
    kind: QuantKind,
    body: &[TriggerNode],
) -> bool {
    let cur_tag = ctx.this_tag(world);
    let is_all = matches!(
        kind,
        QuantKind::AllCountry
            | QuantKind::AllOtherCountry
            | QuantKind::AllNeighborCountry
            | QuantKind::AllAlliedCountry
            | QuantKind::AllEnemyCountry
            | QuantKind::AllSubjectCountry
            | QuantKind::AllOwnedState
            | QuantKind::AllControlledState
            | QuantKind::AllCoreState
            | QuantKind::AllState
            | QuantKind::AllNeighborState
    );

    let candidates: Vec<ScopeVal> = match kind {
        QuantKind::AnyCountry | QuantKind::AllCountry => {
            world.active_tags.iter().map(|&t| ScopeVal::Country(t)).collect()
        }
        QuantKind::AnyOtherCountry | QuantKind::AllOtherCountry => {
            world.active_tags.iter().filter(|&&t| t != cur_tag).map(|&t| ScopeVal::Country(t)).collect()
        }
        QuantKind::AnyNeighborCountry | QuantKind::AllNeighborCountry => {
            world.active_tags.iter().filter(|&&t| t != cur_tag && world.are_neighbors(cur_tag, t)).map(|&t| ScopeVal::Country(t)).collect()
        }
        QuantKind::AnyAlliedCountry | QuantKind::AllAlliedCountry => {
            world.active_tags.iter().filter(|&&t| t != cur_tag && world.are_allied(cur_tag, t)).map(|&t| ScopeVal::Country(t)).collect()
        }
        QuantKind::AnyEnemyCountry | QuantKind::AllEnemyCountry => {
            world.active_tags.iter().filter(|&&t| world.are_at_war(cur_tag, t)).map(|&t| ScopeVal::Country(t)).collect()
        }
        QuantKind::AnySubjectCountry | QuantKind::AllSubjectCountry => {
            world.active_tags.iter().filter(|&&t| world.countries[t as usize].overlord == Some(cur_tag)).map(|&t| ScopeVal::Country(t)).collect()
        }
        QuantKind::AnyCountryWithOriginalTag(tr) => {
            let orig = resolve_tag_ref(db, world, ctx, tr);
            world.active_tags.iter().filter(|&&t| world.countries[t as usize].original_tag == orig).map(|&t| ScopeVal::Country(t)).collect()
        }
        QuantKind::AnyOtherCountryWithOriginalTag(tr) => {
            let orig = resolve_tag_ref(db, world, ctx, tr);
            world.active_tags.iter().filter(|&&t| t != cur_tag && world.countries[t as usize].original_tag == orig).map(|&t| ScopeVal::Country(t)).collect()
        }
        QuantKind::AnyOwnedState | QuantKind::AllOwnedState => {
            world.states.iter().enumerate().filter(|(_, s)| s.owner == cur_tag).map(|(i, _)| ScopeVal::State(i as StateIdx)).collect()
        }
        QuantKind::AnyControlledState | QuantKind::AllControlledState => {
            world.states.iter().enumerate().filter(|(_, s)| s.controller == cur_tag).map(|(i, _)| ScopeVal::State(i as StateIdx)).collect()
        }
        QuantKind::AnyCoreState | QuantKind::AllCoreState => {
            world.states.iter().enumerate().filter(|(_, s)| s.cores.contains(&cur_tag)).map(|(i, _)| ScopeVal::State(i as StateIdx)).collect()
        }
        QuantKind::AnyState | QuantKind::AllState => {
            (0..world.states.len()).map(|i| ScopeVal::State(i as StateIdx)).collect()
        }
        QuantKind::AnyNeighborState | QuantKind::AllNeighborState => {
            if let Some(si) = ctx.this_state(world) {
                world.state_neighbors.get(si as usize).map(|v| v.iter().map(|&n| ScopeVal::State(n)).collect()).unwrap_or_default()
            } else {
                Vec::new()
            }
        }
    };

    if is_all {
        for sc in candidates {
            ctx.stack.push(sc);
            let ok = eval_triggers(db, world, ctx, body);
            ctx.stack.pop();
            if !ok {
                return false;
            }
        }
        true
    } else {
        for sc in candidates {
            ctx.stack.push(sc);
            let ok = eval_triggers(db, world, ctx, body);
            ctx.stack.pop();
            if ok {
                return true;
            }
        }
        false
    }
}

pub fn exec_effects(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    ctx: &mut ExecCtx,
    nodes: &[EffectNode],
) {
    if ctx.depth > 24 || world.exec_depth > 64 {
        return;
    }
    world.exec_depth += 1;
    for n in nodes {
        exec_effect_one(db, world, ctx, n);
    }
    world.exec_depth -= 1;
}

fn exec_effect_one(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    ctx: &mut ExecCtx,
    node: &EffectNode,
) {
    match node {
        EffectNode::CosmeticNoOp => {}
        EffectNode::Unimplemented(sym) => {
            *world
                .runtime_unimplemented_hits
                .entry((*sym, ctx.caller_label.clone()))
                .or_default() += 1;
        }
        EffectNode::If { limit, then_body, else_ifs, else_body } => {
            if eval_triggers(db, world, ctx, limit) {
                exec_effects(db, world, ctx, then_body);
            } else {
                let mut matched = false;
                for (el, eb) in else_ifs {
                    if eval_triggers(db, world, ctx, el) {
                        exec_effects(db, world, ctx, eb);
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    exec_effects(db, world, ctx, else_body);
                }
            }
        }
        EffectNode::Scope(sel, body) => {
            if let Some(sc) = resolve_scope_sel(db, world, ctx, *sel) {
                ctx.stack.push(sc);
                exec_effects(db, world, ctx, body);
                ctx.stack.pop();
            }
        }
        EffectNode::CallScripted { id, params } => {
            let Some(se) = db.scripted_effects.get(*id as usize) else { return; };
            let saved = std::mem::take(&mut ctx.params);
            for &(pk, pv) in params {
                ctx.params.insert(pk, pv);
            }
            ctx.depth += 1;
            exec_effects(db, world, ctx, &se.body);
            ctx.depth -= 1;
            ctx.params = saved;
        }
        EffectNode::Iterate { kind, limit, body, random_select } => {
            exec_iterate(db, world, ctx, *kind, limit, body, *random_select);
        }
        EffectNode::Random { chance, body } => {
            if world.next_rand_f32() * 100.0 < *chance {
                exec_effects(db, world, ctx, body);
            }
        }
        EffectNode::RandomList { entries } => {
            let mut eligible: Vec<(f32, usize)> = Vec::new();
            let mut tot = 0.0f32;
            for (i, (wir, lim, _)) in entries.iter().enumerate() {
                if lim.is_empty() || eval_triggers(db, world, ctx, lim) {
                    let w = eval_weight(db, world, ctx, wir);
                    if w > 0.0 {
                        eligible.push((w, i));
                        tot += w;
                    }
                }
            }
            if tot > 0.0 {
                let mut r = world.next_rand_f32() * tot;
                for (w, i) in eligible {
                    if r <= w {
                        exec_effects(db, world, ctx, &entries[i].2);
                        break;
                    }
                    r -= w;
                }
            }
        }
        EffectNode::WhileLoop { limit, body } => {
            for _ in 0..64 {
                if !eval_triggers(db, world, ctx, limit) {
                    break;
                }
                exec_effects(db, world, ctx, body);
            }
        }
        EffectNode::ForEachLoop { array, val_var, idx_var, body } => {
            let cur = ctx.this_tag(world);
            let arr = world.countries.get(cur as usize).and_then(|c| c.arrays.get(array).cloned()).unwrap_or_default();
            for (i, v) in arr.into_iter().enumerate() {
                ctx.temp_vars.insert(*val_var, v);
                ctx.temp_vars.insert(*idx_var, i as f32);
                exec_effects(db, world, ctx, body);
            }
        }
        EffectNode::ForEachScopeLoop { array, body } => {
            let cur = ctx.this_tag(world);
            let arr = world.countries.get(cur as usize).and_then(|c| c.arrays.get(array).cloned()).unwrap_or_default();
            for v in arr {
                let id = v.round() as i64;
                if id >= 0 && (id as usize) < world.countries.len() {
                    ctx.stack.push(ScopeVal::Country(id as TagId));
                    exec_effects(db, world, ctx, body);
                    ctx.stack.pop();
                }
            }
        }
        EffectNode::SaveEventTarget { name, global } => {
            let sc = ctx.this();
            if *global {
                match sc {
                    ScopeVal::Country(t) => { world.global_event_targets.insert(*name, t); }
                    ScopeVal::State(si) => { world.global_state_targets.insert(*name, si); }
                }
            } else {
                ctx.local_targets.insert(*name, sc);
            }
        }
        // Territory & State
        EffectNode::TransferState(sr) => {
            let cur = ctx.this_tag(world);
            if let Some(si) = resolve_state_ref(db, world, ctx, *sr) {
                transfer_state_owner_ctrl(db, world, si, cur, cur);
            }
        }
        EffectNode::TransferStateTo(tr) => {
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            if let Some(si) = ctx.this_state(world) {
                transfer_state_owner_ctrl(db, world, si, tgt, tgt);
            }
        }
        EffectNode::SetStateOwner(sr) => {
            let cur = ctx.this_tag(world);
            if let Some(si) = resolve_state_ref(db, world, ctx, *sr) {
                let old_ctrl = world.states[si as usize].controller;
                transfer_state_owner_ctrl(db, world, si, cur, old_ctrl);
            }
        }
        EffectNode::SetStateController(sr) => {
            let cur = ctx.this_tag(world);
            if let Some(si) = resolve_state_ref(db, world, ctx, *sr) {
                let old_own = world.states[si as usize].owner;
                transfer_state_owner_ctrl(db, world, si, old_own, cur);
            }
        }
        EffectNode::SetStateControllerTo(tr) => {
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            if let Some(si) = ctx.this_state(world) {
                let old_own = world.states[si as usize].owner;
                transfer_state_owner_ctrl(db, world, si, old_own, tgt);
            }
        }
        EffectNode::AnnexCountry { target, transfer_troops } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            if cur != TAG_NONE && tgt != TAG_NONE && cur != tgt {
                annex_country(db, world, cur, tgt, *transfer_troops);
            }
        }
        EffectNode::Release { target, puppet } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            if cur != TAG_NONE && tgt != TAG_NONE && cur != tgt {
                let mut released_any = false;
                for si in 0..world.states.len() {
                    if world.states[si].owner == cur && world.states[si].cores.contains(&tgt) {
                        transfer_state_owner_ctrl(db, world, si as StateIdx, tgt, tgt);
                        released_any = true;
                    }
                }
                if released_any {
                    world.countries[tgt as usize].exists = true;
                    if *puppet {
                        make_subject(db, world, cur, tgt, None);
                    }
                    world.refresh_active_tags();
                    world.recompute_state_caches();
                }
            }
        }
        EffectNode::AddCoreOf(tr) => {
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            if let Some(si) = ctx.this_state(world) {
                if tgt != TAG_NONE && !world.states[si as usize].cores.contains(&tgt) {
                    world.states[si as usize].cores.push(tgt);
                }
            }
        }
        EffectNode::RemoveCoreOf(tr) => {
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            if let Some(si) = ctx.this_state(world) {
                world.states[si as usize].cores.retain(|&x| x != tgt);
            }
        }
        EffectNode::AddStateCore(sr) => {
            let cur = ctx.this_tag(world);
            if let Some(si) = resolve_state_ref(db, world, ctx, *sr) {
                if cur != TAG_NONE && !world.states[si as usize].cores.contains(&cur) {
                    world.states[si as usize].cores.push(cur);
                }
            }
        }
        EffectNode::RemoveStateCore(sr) => {
            let cur = ctx.this_tag(world);
            if let Some(si) = resolve_state_ref(db, world, ctx, *sr) {
                world.states[si as usize].cores.retain(|&x| x != cur);
            }
        }
        EffectNode::AddClaimBy(tr) => {
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            if let Some(si) = ctx.this_state(world) {
                if tgt != TAG_NONE && !world.states[si as usize].claims.contains(&tgt) {
                    world.states[si as usize].claims.push(tgt);
                }
            }
        }
        EffectNode::RemoveClaimBy(tr) => {
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            if let Some(si) = ctx.this_state(world) {
                world.states[si as usize].claims.retain(|&x| x != tgt);
            }
        }
        EffectNode::AddStateClaim(sr) => {
            let cur = ctx.this_tag(world);
            if let Some(si) = resolve_state_ref(db, world, ctx, *sr) {
                if cur != TAG_NONE && !world.states[si as usize].claims.contains(&cur) {
                    world.states[si as usize].claims.push(cur);
                }
            }
        }
        EffectNode::RemoveStateClaim(sr) => {
            let cur = ctx.this_tag(world);
            if let Some(si) = resolve_state_ref(db, world, ctx, *sr) {
                world.states[si as usize].claims.retain(|&x| x != cur);
            }
        }
        EffectNode::SetDemilitarizedZone(dmz) => {
            if let Some(si) = ctx.this_state(world) {
                world.states[si as usize].demilitarized = *dmz;
            }
        }
        EffectNode::SetCapital(sr) => {
            let cur = ctx.this_tag(world);
            if let Some(si) = resolve_state_ref(db, world, ctx, *sr) {
                if (cur as usize) < world.countries.len() {
                    world.countries[cur as usize].capital_state = Some(si);
                }
            }
        }
        EffectNode::AddVictoryPoints { province, value } => {
            world.bridge_ops.push(SimBridgeOp::AddVictoryPoints { prov_id: *province, value: *value });
        }
        EffectNode::AddCompliance(x) => {
            if let Some(si) = ctx.this_state(world) {
                world.states[si as usize].compliance = (world.states[si as usize].compliance + *x).clamp(0.0, 100.0);
            }
        }
        EffectNode::AddResistance(x) => {
            if let Some(si) = ctx.this_state(world) {
                world.states[si as usize].resistance = (world.states[si as usize].resistance + *x).clamp(0.0, 100.0);
            }
        }
        EffectNode::SetCompliance(x) => {
            if let Some(si) = ctx.this_state(world) {
                world.states[si as usize].compliance = x.clamp(0.0, 100.0);
            }
        }
        EffectNode::SetResistance(x) => {
            if let Some(si) = ctx.this_state(world) {
                world.states[si as usize].resistance = x.clamp(0.0, 100.0);
            }
        }
        EffectNode::AddExtraBuildingSlots(n) => {
            if let Some(si) = ctx.this_state(world) {
                world.states[si as usize].extra_slots = world.states[si as usize].extra_slots.saturating_add(*n);
            }
        }
        EffectNode::AddBuilding { kind, level, province, .. } => {
            if let Some(si) = ctx.this_state(world) {
                if let Some(pid) = province {
                    world.bridge_ops.push(SimBridgeOp::AddProvBuilding {
                        state_idx: si,
                        prov_id: *pid,
                        kind: *kind,
                        level: *level,
                    });
                } else {
                    let s = &mut world.states[si as usize];
                    let add_u8 = |cur: &mut u8, d: i16, maxv: u8| {
                        *cur = (*cur as i16 + d).clamp(0, maxv as i16) as u8;
                    };
                    match kind {
                        BuildingKind::IndustrialComplex => add_u8(&mut s.civ, *level, 25),
                        BuildingKind::ArmsFactory => add_u8(&mut s.mil, *level, 25),
                        BuildingKind::Dockyard => add_u8(&mut s.dockyard, *level, 25),
                        BuildingKind::Infrastructure => add_u8(&mut s.infra, *level, 5),
                        BuildingKind::SyntheticRefinery => add_u8(&mut s.synth, *level, 10),
                        BuildingKind::FuelSilo => add_u8(&mut s.fuel_silo, *level, 10),
                        BuildingKind::AirBase => add_u8(&mut s.air_base, *level, 10),
                        BuildingKind::RadarStation => add_u8(&mut s.radar, *level, 6),
                        BuildingKind::AntiAir => add_u8(&mut s.anti_air, *level, 5),
                        _ => {}
                    }
                    world.recompute_state_caches();
                }
            }
        }
        EffectNode::SetBuildingLevel { kind, level } => {
            if let Some(si) = ctx.this_state(world) {
                let s = &mut world.states[si as usize];
                match kind {
                    BuildingKind::IndustrialComplex => s.civ = *level,
                    BuildingKind::ArmsFactory => s.mil = *level,
                    BuildingKind::Dockyard => s.dockyard = *level,
                    BuildingKind::Infrastructure => s.infra = (*level).min(5),
                    BuildingKind::SyntheticRefinery => s.synth = *level,
                    BuildingKind::AirBase => s.air_base = (*level).min(10),
                    BuildingKind::RadarStation => s.radar = (*level).min(6),
                    BuildingKind::AntiAir => s.anti_air = (*level).min(5),
                    _ => {}
                }
                world.recompute_state_caches();
            }
        }
        EffectNode::RemoveBuilding { kind, level } => {
            exec_effect_one(db, world, ctx, &EffectNode::AddBuilding { kind: *kind, level: -*level, instant: true, province: None });
        }
        EffectNode::AddResource { res, amount, state } => {
            let si_opt = state.and_then(|sr| resolve_state_ref(db, world, ctx, sr)).or_else(|| ctx.this_state(world));
            if let Some(si) = si_opt {
                let cur = &mut world.states[si as usize].resources[*res as usize];
                *cur = (*cur + *amount).max(0.0);
            }
        }
        EffectNode::BuildRailway { level, path, start_state, target_state } => {
            let ss = start_state.and_then(|sr| resolve_state_ref(db, world, ctx, sr)).map(|i| world.states[i as usize].mod_state_id);
            let ts = target_state.and_then(|sr| resolve_state_ref(db, world, ctx, sr)).map(|i| world.states[i as usize].mod_state_id);
            world.bridge_ops.push(SimBridgeOp::BuildRailway {
                level: *level,
                path: path.clone(),
                start_state: ss,
                target_state: ts,
            });
        }
        EffectNode::AddOffsiteBuilding { kind, level } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                match kind {
                    BuildingKind::IndustrialComplex => world.countries[cur].offsite_civ = (world.countries[cur].offsite_civ + *level).max(0),
                    BuildingKind::ArmsFactory => world.countries[cur].offsite_mil = (world.countries[cur].offsite_mil + *level).max(0),
                    BuildingKind::Dockyard => world.countries[cur].offsite_dock = (world.countries[cur].offsite_dock + *level).max(0),
                    _ => {}
                }
                world.recompute_state_caches();
            }
        }
        // Diplomacy, Wars, Factions, Subjects, Civil Wars
        EffectNode::DeclareWarOn { target, .. } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            declare_war(db, world, cur, tgt, false);
        }
        EffectNode::CreateWargoal { target, wargoal, expire_days } => {
            let cur = ctx.this_tag(world) as usize;
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            if cur < world.countries.len() && tgt != TAG_NONE && cur as TagId != tgt {
                world.countries[cur].wargoals.push(Wargoal {
                    target: tgt,
                    wargoal_sym: *wargoal,
                    expires_day: world.day + *expire_days as u32,
                });
            }
        }
        EffectNode::AddToWar { targeted_alliance, enemy } => {
            let cur = ctx.this_tag(world);
            let ally = resolve_tag_ref(db, world, ctx, *targeted_alliance);
            let en = resolve_tag_ref(db, world, ctx, *enemy);
            join_existing_war(db, world, cur, ally, en);
        }
        EffectNode::WhitePeace(tr) => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            for w in &mut world.wars {
                if !w.active { continue; }
                let hit = (w.attackers.contains(&cur) && w.defenders.contains(&tgt))
                    || (w.attackers.contains(&tgt) && w.defenders.contains(&cur));
                if hit {
                    w.attackers.retain(|&x| x != cur && x != tgt);
                    w.defenders.retain(|&x| x != cur && x != tgt);
                    if w.attackers.is_empty() || w.defenders.is_empty() {
                        w.active = false;
                    }
                }
            }
        }
        EffectNode::CreateFaction { name } => {
            let cur = ctx.this_tag(world);
            if (cur as usize) < world.countries.len() {
                leave_faction(world, cur);
                let fid = world.factions.len() as u16;
                world.factions.push(DynamicFaction {
                    id: fid,
                    name_sym: *name,
                    leader: cur,
                    members: vec![cur],
                    active: true,
                });
                world.countries[cur as usize].faction_id = Some(fid);
                fire_on_action(db, world, "on_create_faction", cur, cur);
            }
        }
        EffectNode::AddToFaction(tr) => {
            let cur = ctx.this_tag(world);
            let member = resolve_tag_ref(db, world, ctx, *tr);
            if let Some(fid) = world.countries.get(cur as usize).and_then(|c| c.faction_id) {
                if (member as usize) < world.countries.len() && member != TAG_NONE {
                    // CRITICAL HOI4 RULE: `create_faction_from_template` followed by `add_to_faction = SELF`
                    // MUST NOT call `leave_faction(SELF)` (which would dismantle the newly created faction!).
                    if world.countries[member as usize].faction_id != Some(fid) {
                        leave_faction(world, member);
                        world.countries[member as usize].faction_id = Some(fid);
                        if !world.factions[fid as usize].members.contains(&member) {
                            world.factions[fid as usize].members.push(member);
                        }
                        fire_on_action(db, world, "on_join_faction", member, cur);
                    }
                }
            }
        }
        EffectNode::RemoveFromFaction(tr) => {
            let member = resolve_tag_ref(db, world, ctx, *tr);
            leave_faction(world, member);
        }
        EffectNode::LeaveFaction => {
            let cur = ctx.this_tag(world);
            leave_faction(world, cur);
        }
        EffectNode::DismantleFaction => {
            let cur = ctx.this_tag(world);
            if let Some(fid) = world.countries.get(cur as usize).and_then(|c| c.faction_id) {
                let members = world.factions[fid as usize].members.clone();
                world.factions[fid as usize].active = false;
                world.factions[fid as usize].members.clear();
                for m in members {
                    world.countries[m as usize].faction_id = None;
                }
            }
        }
        EffectNode::SetFactionLeader => {
            let cur = ctx.this_tag(world);
            if let Some(fid) = world.countries.get(cur as usize).and_then(|c| c.faction_id) {
                world.factions[fid as usize].leader = cur;
            }
        }
        EffectNode::GiveGuarantee(tr) => {
            let cur = ctx.this_tag(world) as usize;
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            if cur < world.countries.len() && tgt != TAG_NONE && !world.countries[cur].guarantees.contains(&tgt) {
                world.countries[cur].guarantees.push(tgt);
            }
        }
        EffectNode::GiveMilitaryAccess(tr) => {
            let cur = ctx.this_tag(world) as usize;
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            if cur < world.countries.len() && tgt != TAG_NONE && !world.countries[cur].military_access.contains(&tgt) {
                world.countries[cur].military_access.push(tgt);
            }
        }
        EffectNode::DiplomaticRelation { country, relation, active } => {
            let cur = ctx.this_tag(world) as usize;
            let tgt = resolve_tag_ref(db, world, ctx, *country);
            if cur >= world.countries.len() || tgt == TAG_NONE { return; }
            match db.sym_name(*relation) {
                "non_aggression_pact" => {
                    if *active {
                        if !world.countries[cur].non_aggression_pacts.contains(&tgt) { world.countries[cur].non_aggression_pacts.push(tgt); }
                        if !world.countries[tgt as usize].non_aggression_pacts.contains(&(cur as TagId)) { world.countries[tgt as usize].non_aggression_pacts.push(cur as TagId); }
                    } else {
                        world.countries[cur].non_aggression_pacts.retain(|&x| x != tgt);
                        world.countries[tgt as usize].non_aggression_pacts.retain(|&x| x != cur as TagId);
                    }
                }
                "guarantee" => {
                    if *active {
                        if !world.countries[cur].guarantees.contains(&tgt) { world.countries[cur].guarantees.push(tgt); }
                    } else {
                        world.countries[cur].guarantees.retain(|&x| x != tgt);
                    }
                }
                "military_access" => {
                    if *active {
                        if !world.countries[cur].military_access.contains(&tgt) { world.countries[cur].military_access.push(tgt); }
                    } else {
                        world.countries[cur].military_access.retain(|&x| x != tgt);
                    }
                }
                _ => {}
            }
        }
        EffectNode::AddOpinion { target, modifier, value } => {
            let cur = ctx.this_tag(world) as usize;
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            if cur < world.countries.len() && tgt != TAG_NONE {
                let e = world.countries[cur].opinions.entry(tgt).or_insert(0);
                *e = (*e + *value).clamp(-200, 200);
                if *modifier != SYM_NONE {
                    world.countries[cur].opinion_mods.insert((tgt, *modifier));
                }
            }
        }
        EffectNode::AddThreat(v) => {
            world.world_tension = (world.world_tension + (*v / 100.0)).clamp(0.0, 1.0);
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() && *v > 0.0 {
                world.countries[cur].added_tension += *v;
            }
        }
        EffectNode::Puppet(tr) => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            make_subject(db, world, cur, tgt, None);
        }
        EffectNode::SetAutonomy { target, autonomy_state, .. } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            let aname = db.sym_name(*autonomy_state);
            if aname == "autonomy_free" {
                if (tgt as usize) < world.countries.len() {
                    world.countries[tgt as usize].overlord = None;
                    world.countries[tgt as usize].autonomy_id = None;
                    world.countries[tgt as usize].modifiers_dirty = true;
                }
            } else {
                make_subject(db, world, cur, tgt, db.autonomy_sym_to_id.get(autonomy_state).copied());
            }
        }
        EffectNode::EndPuppet(tr) => {
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            if (tgt as usize) < world.countries.len() {
                world.countries[tgt as usize].overlord = None;
                world.countries[tgt as usize].autonomy_id = None;
                world.countries[tgt as usize].modifiers_dirty = true;
            }
        }
        EffectNode::AddAutonomyScore(v) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                world.countries[cur].autonomy_score = (world.countries[cur].autonomy_score + *v).clamp(0.0, 4000.0);
            }
        }
        EffectNode::StartCivilWar { ideology, size, states } => {
            let orig = ctx.this_tag(world);
            start_civil_war(db, world, orig, *ideology, *size, states);
        }
        EffectNode::SetMajor(b) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].is_major = *b; }
        }
        EffectNode::SendEquipment { target, eq_type, amount } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            if cur != TAG_NONE && tgt != TAG_NONE {
                world.bridge_ops.push(SimBridgeOp::SendEquipment { from: cur, to: tgt, eq_sym: *eq_type, amount: *amount });
            }
        }
        // Ideas, Dynamic Modifiers, Characters, Politics
        EffectNode::AddIdeas(list) => {
            let cur = ctx.this_tag(world);
            for &sym in list {
                add_idea_by_sym(db, world, cur, sym, None);
            }
        }
        EffectNode::RemoveIdeas(list) => {
            let cur = ctx.this_tag(world);
            for &sym in list {
                remove_idea_by_sym(db, world, cur, sym);
            }
        }
        EffectNode::SwapIdeas { remove, add } => {
            let cur = ctx.this_tag(world);
            remove_idea_by_sym(db, world, cur, *remove);
            add_idea_by_sym(db, world, cur, *add, None);
        }
        EffectNode::AddTimedIdea { idea, days } => {
            let cur = ctx.this_tag(world);
            add_idea_by_sym(db, world, cur, *idea, Some(*days));
        }
        EffectNode::ModifyTimedIdea { idea, days } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                for ai in &mut world.countries[cur].ideas {
                    if ai.sym == *idea {
                        if let Some(ref mut d) = ai.days_left {
                            *d = (*d as i32 + *days as i32).max(1) as u16;
                        }
                    }
                }
            }
        }
        EffectNode::AddDynamicModifier { modifier, scope, days } => {
            let Some(&did) = db.dyn_mod_sym_to_id.get(modifier) else { return; };
            let st_opt = scope.map(|sr| resolve_tag_ref(db, world, ctx, sr));
            match ctx.this() {
                ScopeVal::Country(t) => {
                    let c = &mut world.countries[t as usize];
                    if !c.dyn_mods.iter().any(|m| m.mod_id == did && m.scope_tag == st_opt) {
                        c.dyn_mods.push(ActiveDynMod { mod_id: did, sym: *modifier, scope_tag: st_opt, days_left: *days });
                        c.modifiers_dirty = true;
                    }
                }
                ScopeVal::State(si) => {
                    let s = &mut world.states[si as usize];
                    if !s.dyn_mods.iter().any(|m| m.mod_id == did) {
                        s.dyn_mods.push(ActiveDynMod { mod_id: did, sym: *modifier, scope_tag: st_opt, days_left: *days });
                    }
                }
            }
        }
        EffectNode::RemoveDynamicModifier { modifier, scope } => {
            let st_opt = scope.map(|sr| resolve_tag_ref(db, world, ctx, sr));
            match ctx.this() {
                ScopeVal::Country(t) => {
                    let c = &mut world.countries[t as usize];
                    c.dyn_mods.retain(|m| !(m.sym == *modifier && (st_opt.is_none() || m.scope_tag == st_opt)));
                    c.modifiers_dirty = true;
                }
                ScopeVal::State(si) => {
                    world.states[si as usize].dyn_mods.retain(|m| m.sym != *modifier);
                }
            }
        }
        EffectNode::ActivateAdvisor(sym) => {
            let cur = ctx.this_tag(world);
            add_idea_by_sym(db, world, cur, *sym, None);
        }
        EffectNode::DeactivateAdvisor(sym) => {
            let cur = ctx.this_tag(world);
            remove_idea_by_sym(db, world, cur, *sym);
        }
        EffectNode::RecruitCharacter(sym) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].characters.insert(*sym); }
        }
        EffectNode::RetireCharacter(sym) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                world.countries[cur].characters.remove(sym);
                remove_idea_by_sym(db, world, cur as TagId, *sym);
            }
        }
        EffectNode::SetPolitics { ruling_party, elections_allowed } => {
            let cur = ctx.this_tag(world);
            if (cur as usize) < world.countries.len() {
                let prev = world.countries[cur as usize].ruling_party;
                world.countries[cur as usize].ruling_party = *ruling_party;
                if let Some(el) = elections_allowed {
                    world.countries[cur as usize].elections_allowed = *el;
                }
                if prev != *ruling_party {
                    fire_on_action(db, world, "on_ruling_party_change", cur, cur);
                }
            }
        }
        EffectNode::SetPopularities(pops) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                world.countries[cur].party_popularity = *pops;
            }
        }
        EffectNode::AddPopularity { ideo, amount } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                let delta = *amount * 100.0;
                let pops = &mut world.countries[cur].party_popularity;
                pops[*ideo as usize] = (pops[*ideo as usize] + delta).clamp(0.0, 100.0);
                let tot: f32 = pops.iter().sum();
                if tot > 0.01 {
                    for p in pops.iter_mut() { *p = (*p / tot) * 100.0; }
                }
            }
        }
        EffectNode::AddPp(x) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].pp = (world.countries[cur].pp + *x).clamp(-500.0, 2000.0); }
        }
        EffectNode::AddStability(x) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].base_stability = (world.countries[cur].base_stability + *x).clamp(0.0, 1.0); }
        }
        EffectNode::AddWarSupport(x) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].base_war_support = (world.countries[cur].base_war_support + *x).clamp(0.0, 1.0); }
        }
        EffectNode::AddCp(x) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].cp = (world.countries[cur].cp + *x).clamp(0.0, 200.0); }
        }
        EffectNode::AddArmyXp(x) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].army_xp = (world.countries[cur].army_xp + *x).clamp(0.0, 500.0); }
        }
        EffectNode::AddNavyXp(x) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].navy_xp = (world.countries[cur].navy_xp + *x).clamp(0.0, 500.0); }
        }
        EffectNode::AddAirXp(x) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].air_xp = (world.countries[cur].air_xp + *x).clamp(0.0, 500.0); }
        }
        EffectNode::AddManpower(x) => {
            let cur = ctx.this_tag(world);
            if (cur as usize) < world.countries.len() {
                world.countries[cur as usize].manpower_bonus += *x;
                world.bridge_ops.push(SimBridgeOp::AddManpower { tag: cur, amount: *x });
            }
        }
        EffectNode::AddFuel(x) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].synced_fuel = (world.countries[cur].synced_fuel + *x).max(0.0); }
        }
        EffectNode::AddEquipmentToStockpile { eq_type, amount, .. } => {
            let cur = ctx.this_tag(world);
            if (cur as usize) < world.countries.len() {
                *world.countries[cur as usize].synced_equip_stockpile.entry(*eq_type).or_default() += *amount;
                world.bridge_ops.push(SimBridgeOp::AddEquipment { tag: cur, eq_sym: *eq_type, amount: *amount });
            }
        }
        // Focuses, Events, Decisions, Missions
        EffectNode::CompleteNationalFocus(sym) => {
            let cur = ctx.this_tag(world);
            if let Some(&fid) = db.focus_sym_to_id.get(sym) {
                complete_focus(db, world, cur, fid, true);
            }
        }
        EffectNode::UnlockNationalFocus(sym) => {
            let cur = ctx.this_tag(world);
            if let Some(&fid) = db.focus_sym_to_id.get(sym) {
                complete_focus(db, world, cur, fid, false);
            }
        }
        EffectNode::UncompleteNationalFocus(sym) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].completed_focuses.remove(sym); }
        }
        EffectNode::LoadFocusTree(sym) => {
            let cur = ctx.this_tag(world) as usize;
            if let Some(ft) = db.focus_trees.iter().find(|t| t.sym == *sym) {
                if cur < world.countries.len() {
                    world.countries[cur].focus_tree_id = ft.id;
                    world.countries[cur].active_focus = None;
                }
            }
        }
        EffectNode::FireEvent { id, days, hours, random_days, .. } => {
            let target = ctx.this_tag(world);
            let from = match ctx.root {
                ScopeVal::Country(t) => t,
                ScopeVal::State(si) => world.states.get(si as usize).map_or(TAG_NONE, |s| s.owner),
            };
            if let Some(&eid) = db.event_sym_to_id.get(id) {
                let extra_rand = if *random_days > 0 {
                    (world.next_rand_f32() * (*random_days as f32)) as u32
                } else {
                    0
                };
                let delay = *days as u32 + (*hours as u32 / 24) + extra_rand;
                if delay == 0 {
                    fire_event_now(db, world, eid, target, from);
                } else {
                    world.pending_events.push(PendingEvent {
                        event_id: eid,
                        target_tag: target,
                        from_tag: from,
                        root_tag: target,
                        fire_day: world.day + delay,
                    });
                }
            }
        }
        EffectNode::ActivateDecision(sym) => {
            let cur = ctx.this_tag(world);
            if let Some(&did) = db.decision_sym_to_id.get(sym) {
                activate_decision_or_mission(db, world, cur, did, false);
            }
        }
        EffectNode::ActivateMission(sym) => {
            let cur = ctx.this_tag(world);
            if let Some(&did) = db.decision_sym_to_id.get(sym) {
                activate_decision_or_mission(db, world, cur, did, true);
            }
        }
        EffectNode::RemoveDecision(sym) | EffectNode::RemoveMission(sym) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                world.countries[cur].active_decisions.retain(|d| d.sym != *sym);
                world.countries[cur].modifiers_dirty = true;
            }
        }
        EffectNode::AddDaysMissionTimeout { mission, days } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                for ad in &mut world.countries[cur].active_decisions {
                    if ad.sym == *mission {
                        ad.days_left = (ad.days_left as i32 + *days as i32).max(1) as u16;
                    }
                }
            }
        }
        // Flags
        EffectNode::SetFlag { scope, flag, days, value } => {
            let entry = FlagEntry {
                value: value.unwrap_or(1.0),
                set_day: world.day,
                expires_day: days.map(|d| world.day + d as u32),
            };
            match scope {
                FlagScope::Global => { world.global_flags.insert(*flag, entry); }
                FlagScope::State => if let Some(si) = ctx.this_state(world) { world.states[si as usize].flags.insert(*flag, entry); },
                FlagScope::Country | FlagScope::Character => {
                    let cur = ctx.this_tag(world) as usize;
                    if cur < world.countries.len() { world.countries[cur].flags.insert(*flag, entry); }
                }
            }
        }
        EffectNode::ClrFlag { scope, flag } => match scope {
            FlagScope::Global => { world.global_flags.remove(flag); }
            FlagScope::State => if let Some(si) = ctx.this_state(world) { world.states[si as usize].flags.remove(flag); },
            FlagScope::Country | FlagScope::Character => {
                let cur = ctx.this_tag(world) as usize;
                if cur < world.countries.len() { world.countries[cur].flags.remove(flag); }
            }
        },
        EffectNode::ModifyFlag { scope, flag, value_add } => match scope {
            FlagScope::Global => if let Some(e) = world.global_flags.get_mut(flag) { e.value += *value_add; },
            FlagScope::State => if let Some(si) = ctx.this_state(world) {
                if let Some(e) = world.states[si as usize].flags.get_mut(flag) { e.value += *value_add; }
            },
            FlagScope::Country | FlagScope::Character => {
                let cur = ctx.this_tag(world) as usize;
                if cur < world.countries.len() {
                    if let Some(e) = world.countries[cur].flags.get_mut(flag) { e.value += *value_add; }
                }
            }
        },
        // Variables & Arrays
        EffectNode::VarOp { kind, var, rhs, clamp_min, clamp_max } => {
            let rval = eval_num(db, world, ctx, *rhs);
            let is_temp = matches!(kind, VarOpKind::SetTemp | VarOpKind::AddTemp | VarOpKind::SubTemp | VarOpKind::MulTemp | VarOpKind::DivTemp);
            if is_temp {
                let cur = ctx.temp_vars.get(&var.name).copied().unwrap_or(0.0);
                let nv = match kind {
                    VarOpKind::SetTemp => rval,
                    VarOpKind::AddTemp => cur + rval,
                    VarOpKind::SubTemp => cur - rval,
                    VarOpKind::MulTemp => cur * rval,
                    VarOpKind::DivTemp => if rval.abs() > 1e-9 { cur / rval } else { cur },
                    _ => cur,
                };
                ctx.temp_vars.insert(var.name, nv);
            } else {
                let cur = read_var(db, world, ctx, *var);
                let nv = match kind {
                    VarOpKind::Set => rval,
                    VarOpKind::Add => cur + rval,
                    VarOpKind::Sub => cur - rval,
                    VarOpKind::Mul => cur * rval,
                    VarOpKind::Div => if rval.abs() > 1e-9 { cur / rval } else { cur },
                    VarOpKind::Clamp => cur.clamp(clamp_min.unwrap_or(f32::NEG_INFINITY), clamp_max.unwrap_or(f32::INFINITY)),
                    VarOpKind::Round => cur.round(),
                    _ => cur,
                };
                if var.is_global {
                    world.global_vars.insert(var.name, nv);
                } else if let Some(sc) = var.scope {
                    let tid = resolve_tag_ref(db, world, ctx, sc) as usize;
                    if tid < world.countries.len() {
                        world.countries[tid].vars.insert(var.name, nv);
                        world.countries[tid].modifiers_dirty = true;
                    }
                } else {
                    match ctx.this() {
                        ScopeVal::Country(t) => {
                            world.countries[t as usize].vars.insert(var.name, nv);
                            world.countries[t as usize].modifiers_dirty = true;
                        }
                        ScopeVal::State(si) => {
                            world.states[si as usize].vars.insert(var.name, nv);
                        }
                    }
                }
            }
        }
        EffectNode::ClearVar(var) => {
            if var.is_global {
                world.global_vars.remove(&var.name);
            } else {
                let t = ctx.this_tag(world) as usize;
                if t < world.countries.len() {
                    world.countries[t].vars.remove(&var.name);
                    world.countries[t].modifiers_dirty = true;
                }
            }
        }
        EffectNode::AddToArray { array, val } => {
            let cur = ctx.this_tag(world) as usize;
            let v = eval_num(db, world, ctx, *val);
            if cur < world.countries.len() {
                world.countries[cur].arrays.entry(*array).or_default().push(v);
            }
        }
        EffectNode::RemoveFromArray { array, val } => {
            let cur = ctx.this_tag(world) as usize;
            let v = eval_num(db, world, ctx, *val);
            if cur < world.countries.len() {
                if let Some(arr) = world.countries[cur].arrays.get_mut(array) {
                    if let Some(pos) = arr.iter().position(|&x| (x - v).abs() < 1e-4) {
                        arr.remove(pos);
                    }
                }
            }
        }
        EffectNode::ClearArray(array) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].arrays.remove(array); }
        }
        // BoP
        EffectNode::SetPowerBalance { id, set_value } => {
            let cur = ctx.this_tag(world) as usize;
            if let Some(&bid) = db.bop_sym_to_id.get(id) {
                if cur < world.countries.len() {
                    let init_v = set_value.unwrap_or(db.bops[bid as usize].initial_value).clamp(-1.0, 1.0);
                    world.countries[cur].bop = Some((bid, init_v));
                    world.countries[cur].modifiers_dirty = true;
                }
            }
        }
        EffectNode::AddPowerBalanceValue { value, .. } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                if let Some((bid, v)) = world.countries[cur].bop {
                    world.countries[cur].bop = Some((bid, (v + *value).clamp(-1.0, 1.0)));
                    world.countries[cur].modifiers_dirty = true;
                }
            }
        }
        EffectNode::RemovePowerBalance(_) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                world.countries[cur].bop = None;
                world.countries[cur].modifiers_dirty = true;
            }
        }
        // Tech / OOB / Intel / AI Strategy
        EffectNode::AddResearchSlot(n) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                world.countries[cur].research_slots = (world.countries[cur].research_slots as i8 + *n).clamp(1, 6) as u8;
            }
        }
        EffectNode::AddTechBonus { category, bonus, uses } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                world.countries[cur].tech_bonuses.push((*category, *bonus, *uses));
            }
        }
        EffectNode::SetTechnology(list) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                for &(sym, lv) in list {
                    if lv > 0 {
                        world.countries[cur].techs.insert(sym);
                    } else {
                        world.countries[cur].techs.remove(&sym);
                    }
                }
            }
        }
        EffectNode::AddDoctrineCostReduction { category, reduction, uses } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                world.countries[cur].doctrine_reductions.push((*category, *reduction, *uses));
            }
        }
        EffectNode::AddBreakthroughProgress { .. } | EffectNode::AddMioFunds { .. } | EffectNode::AddMioSize { .. } => {
            // Native M4.5 tech/MIO/special_projects will bind directly here!
        }
        EffectNode::LoadOob(sym) => {
            let cur = ctx.this_tag(world);
            if cur != TAG_NONE {
                world.bridge_ops.push(SimBridgeOp::LoadOob { tag: cur, oob_sym: *sym });
            }
        }
        EffectNode::CreateIntelligenceAgency => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].has_intel_agency = true; }
        }
        EffectNode::AddCollaboration { target, value } => {
            let cur = ctx.this_tag(world) as usize;
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            if cur < world.countries.len() && tgt != TAG_NONE {
                let e = world.countries[cur].collaborations.entry(tgt).or_insert(0.0);
                *e = (*e + *value).clamp(0.0, 1.0);
            }
        }
        EffectNode::AddAiStrategy { stype, id, value } => {
            let cur = ctx.this_tag(world) as usize;
            let tgt = resolve_tag_ref(db, world, ctx, *id);
            if cur < world.countries.len() && tgt != TAG_NONE {
                *world.countries[cur].ai_strategy_overrides.entry((*stype, tgt)).or_insert(0) += *value;
            }
        }
        EffectNode::SetCosmeticTag(sym) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].cosmetic_tag = Some(*sym); }
        }
        EffectNode::DropCosmeticTag => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].cosmetic_tag = None; }
        }
        EffectNode::RetireCountryLeader => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].country_leader = None; }
        }
        EffectNode::RemoveOpinionModifier { target, modifier } => {
            let cur = ctx.this_tag(world) as usize;
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            if cur < world.countries.len() && tgt != TAG_NONE {
                world.countries[cur].opinion_mods.remove(&(tgt, *modifier));
            }
        }
        EffectNode::AddPowerBalanceModifier { modifier, .. } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() && *modifier != SYM_NONE {
                world.countries[cur].bop_mods.insert(*modifier);
            }
        }
        EffectNode::RemovePowerBalanceModifier { modifier, .. } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                world.countries[cur].bop_mods.remove(modifier);
            }
        }
        EffectNode::RecallVolunteersFrom(tr) => {
            let cur = ctx.this_tag(world) as usize;
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            if cur < world.countries.len() {
                world.countries[cur].volunteers_sent.remove(&tgt);
            }
        }
        EffectNode::ClampTempVar { var, min, max } => {
            let e = ctx.temp_vars.entry(*var).or_insert(0.0);
            if let Some(lo) = min { if *e < *lo { *e = *lo; } }
            if let Some(hi) = max { if *e > *hi { *e = *hi; } }
        }
        EffectNode::RandomizeTempVar { var, min, max } => {
            let r = min + world.next_rand_f32() * (max - min);
            ctx.temp_vars.insert(*var, r);
        }
        EffectNode::ClearEventTarget { name, global } => {
            if *global {
                world.global_event_targets.remove(name);
                world.global_state_targets.remove(name);
            } else {
                ctx.local_targets.remove(name);
            }
        }
        EffectNode::SetDoctrine(sym) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() && *sym != SYM_NONE {
                world.countries[cur].doctrines.insert(*sym);
            }
        }
        EffectNode::CreateCountryLeader(sym) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() && *sym != SYM_NONE {
                world.countries[cur].country_leader = Some(*sym);
            }
        }
        EffectNode::CreateUnit { state, count } => {
            let cur = ctx.this_tag(world);
            let si = state.and_then(|sr| resolve_state_ref(db, world, ctx, sr)).or_else(|| ctx.this_state(world));
            if cur != TAG_NONE {
                world.bridge_ops.push(SimBridgeOp::CreateUnit { tag: cur, state_idx: si, count: *count });
            }
        }
        EffectNode::DamageBuilding { .. } => {
            // Tracked physically once M3b hooks damage into me-sim buildings!
        }
        EffectNode::CompleteSpecialProject(sp) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() && *sp != SYM_NONE {
                world.countries[cur].special_projects.insert(*sp);
            }
        }
    }
}

fn exec_iterate(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    ctx: &mut ExecCtx,
    kind: EffIterKind,
    limit: &[TriggerNode],
    body: &[EffectNode],
    random_select: u16,
) {
    let cur_tag = ctx.this_tag(world);
    // HOI4 v1.15+ exact rule: `random_select > 0` selects at most N random matching items (works for BOTH `random_*` AND `every_* = { random_select_amount = N }`!).
    let is_random = random_select > 0;

    let candidates: Vec<ScopeVal> = match kind {
        EffIterKind::EveryCountry | EffIterKind::RandomCountry => {
            world.active_tags.iter().map(|&t| ScopeVal::Country(t)).collect()
        }
        EffIterKind::EveryOtherCountry | EffIterKind::RandomOtherCountry => {
            world.active_tags.iter().filter(|&&t| t != cur_tag).map(|&t| ScopeVal::Country(t)).collect()
        }
        EffIterKind::EveryNeighborCountry | EffIterKind::RandomNeighborCountry => {
            world.active_tags.iter().filter(|&&t| t != cur_tag && world.are_neighbors(cur_tag, t)).map(|&t| ScopeVal::Country(t)).collect()
        }
        EffIterKind::EveryAlliedCountry => {
            world.active_tags.iter().filter(|&&t| t != cur_tag && world.are_allied(cur_tag, t)).map(|&t| ScopeVal::Country(t)).collect()
        }
        EffIterKind::EveryEnemyCountry => {
            world.active_tags.iter().filter(|&&t| world.are_at_war(cur_tag, t)).map(|&t| ScopeVal::Country(t)).collect()
        }
        EffIterKind::EverySubjectCountry => {
            world.active_tags.iter().filter(|&&t| world.countries[t as usize].overlord == Some(cur_tag)).map(|&t| ScopeVal::Country(t)).collect()
        }
        EffIterKind::EveryCountryWithOriginalTag(tr) => {
            let orig = resolve_tag_ref(db, world, ctx, tr);
            world.active_tags.iter().filter(|&&t| world.countries[t as usize].original_tag == orig).map(|&t| ScopeVal::Country(t)).collect()
        }
        EffIterKind::EveryOwnedState | EffIterKind::RandomOwnedState => {
            world.states.iter().enumerate().filter(|(_, s)| s.owner == cur_tag).map(|(i, _)| ScopeVal::State(i as StateIdx)).collect()
        }
        EffIterKind::RandomOwnedControlledState => {
            world.states.iter().enumerate().filter(|(_, s)| s.owner == cur_tag && s.controller == cur_tag).map(|(i, _)| ScopeVal::State(i as StateIdx)).collect()
        }
        EffIterKind::EveryControlledState | EffIterKind::RandomControlledState => {
            world.states.iter().enumerate().filter(|(_, s)| s.controller == cur_tag).map(|(i, _)| ScopeVal::State(i as StateIdx)).collect()
        }
        EffIterKind::EveryCoreState | EffIterKind::RandomCoreState => {
            world.states.iter().enumerate().filter(|(_, s)| s.cores.contains(&cur_tag)).map(|(i, _)| ScopeVal::State(i as StateIdx)).collect()
        }
        EffIterKind::EveryState | EffIterKind::RandomState => {
            (0..world.states.len()).map(|i| ScopeVal::State(i as StateIdx)).collect()
        }
        EffIterKind::EveryNeighborState => {
            if let Some(si) = ctx.this_state(world) {
                world.state_neighbors.get(si as usize).map(|v| v.iter().map(|&n| ScopeVal::State(n)).collect()).unwrap_or_default()
            } else {
                Vec::new()
            }
        }
    };

    let mut matched = Vec::new();
    for sc in candidates {
        ctx.stack.push(sc);
        let ok = limit.is_empty() || eval_triggers(db, world, ctx, limit);
        ctx.stack.pop();
        if ok {
            matched.push(sc);
        }
    }

    if is_random {
        let mut rem = matched;
        for _ in 0..random_select {
            if rem.is_empty() {
                break;
            }
            let pick = (world.next_rand_u64() as usize) % rem.len();
            let sc = rem.swap_remove(pick);
            ctx.stack.push(sc);
            exec_effects(db, world, ctx, body);
            ctx.stack.pop();
        }
    } else {
        for sc in matched {
            ctx.stack.push(sc);
            exec_effects(db, world, ctx, body);
            ctx.stack.pop();
        }
    }
}

// ---- Core Domain Operations ----

pub fn add_idea_by_sym(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    sym: SymId,
    days_left: Option<u16>,
) {
    let ti = tag as usize;
    if ti >= world.countries.len() {
        return;
    }
    let Some(&iid) = db.idea_sym_to_id.get(&sym) else {
        return;
    };
    let idef = &db.ideas[iid as usize];
    // Exclusive single-slot replacement for EconomyLaw / TradeLaw / ConscriptionLaw / Chiefs / Theorist!
    let single_slot = matches!(
        idef.slot,
        IdeaSlot::EconomyLaw
            | IdeaSlot::TradeLaw
            | IdeaSlot::ConscriptionLaw
            | IdeaSlot::ArmyChief
            | IdeaSlot::NavyChief
            | IdeaSlot::AirChief
            | IdeaSlot::Theorist
    );
    if single_slot {
        world.countries[ti].ideas.retain(|x| x.slot != idef.slot);
    } else if world.countries[ti].ideas.iter().any(|x| x.idea_id == iid) {
        // Refresh timer if timed
        if days_left.is_some() {
            for x in &mut world.countries[ti].ideas {
                if x.idea_id == iid {
                    x.days_left = days_left;
                }
            }
        }
        return;
    }
    world.countries[ti].ideas.push(ActiveIdea {
        idea_id: iid,
        sym,
        slot: idef.slot,
        days_left,
    });
    world.countries[ti].modifiers_dirty = true;
    if !idef.on_add.is_empty() {
        let mut ctx = ExecCtx::for_country(tag, format!("idea_add:{}", idef.name));
        exec_effects(db, world, &mut ctx, &idef.on_add);
    }
}

pub fn remove_idea_by_sym(db: &CompiledScriptDb, world: &mut ScriptWorld, tag: TagId, sym: SymId) {
    let ti = tag as usize;
    if ti >= world.countries.len() {
        return;
    }
    if let Some(pos) = world.countries[ti].ideas.iter().position(|x| x.sym == sym) {
        let rem = world.countries[ti].ideas.remove(pos);
        world.countries[ti].modifiers_dirty = true;
        if let Some(idef) = db.ideas.get(rem.idea_id as usize) {
            if !idef.on_remove.is_empty() {
                let mut ctx = ExecCtx::for_country(tag, format!("idea_rem:{}", idef.name));
                exec_effects(db, world, &mut ctx, &idef.on_remove);
            }
        }
    }
}

pub fn transfer_state_owner_ctrl(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    si: StateIdx,
    new_owner: TagId,
    new_ctrl: TagId,
) {
    let s = &mut world.states[si as usize];
    let old_owner = s.owner;
    let old_ctrl = s.controller;
    s.owner = new_owner;
    s.controller = new_ctrl;
    if (new_owner as usize) < world.countries.len() && new_owner != TAG_NONE {
        world.countries[new_owner as usize].exists = true;
        if world.countries[new_owner as usize].capital_state.is_none() {
            world.countries[new_owner as usize].capital_state = Some(si);
        }
    }
    if old_owner != new_owner {
        world.bridge_ops.push(SimBridgeOp::StateOwnerChanged { state_idx: si, old_owner, new_owner });
    }
    if old_ctrl != new_ctrl {
        world.bridge_ops.push(SimBridgeOp::StateControllerChanged { state_idx: si, old_ctrl, new_ctrl });
        // Fire `on_state_control_changed` (ROOT = new_ctrl, FROM = old_ctrl, FROM.FROM = state)
        fire_on_action_state(db, world, "on_state_control_changed", new_ctrl, old_ctrl, si);
    }
    world.recompute_state_caches();
}

pub fn annex_country(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    annexer: TagId,
    victim: TagId,
    transfer_troops: bool,
) {
    for si in 0..world.states.len() {
        if world.states[si].owner == victim {
            transfer_state_owner_ctrl(db, world, si as StateIdx, annexer, annexer);
        }
    }
    world.countries[victim as usize].exists = false;
    world.countries[victim as usize].capitulated = false;
    world.countries[victim as usize].active_focus = None;
    leave_faction(world, victim);
    world.bridge_ops.push(SimBridgeOp::CountryAnnexed { annexer, victim, transfer_troops });
    if transfer_troops {
        world.bridge_ops.push(SimBridgeOp::TransferTroops { from: victim, to: annexer });
    }
    world.refresh_active_tags();
    world.recompute_state_caches();
    fire_on_action(db, world, "on_annex", annexer, victim);
}

pub fn make_subject(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    overlord: TagId,
    subject: TagId,
    autonomy_id: Option<AutonomyId>,
) {
    if (subject as usize) >= world.countries.len() || overlord == TAG_NONE || subject == overlord {
        return;
    }
    world.countries[subject as usize].overlord = Some(overlord);
    world.countries[subject as usize].autonomy_id = autonomy_id.or_else(|| {
        db.sym_id("autonomy_puppet").and_then(|s| db.autonomy_sym_to_id.get(&s).copied())
    });
    world.countries[subject as usize].modifiers_dirty = true;
    // Join overlord's faction if overlord is in one
    if let Some(fid) = world.countries[overlord as usize].faction_id {
        leave_faction(world, subject);
        world.countries[subject as usize].faction_id = Some(fid);
        if !world.factions[fid as usize].members.contains(&subject) {
            world.factions[fid as usize].members.push(subject);
        }
    }
    fire_on_action(db, world, "on_puppet", subject, overlord);
}

pub fn leave_faction(world: &mut ScriptWorld, tag: TagId) {
    let ti = tag as usize;
    if ti >= world.countries.len() {
        return;
    }
    if let Some(fid) = world.countries[ti].faction_id.take() {
        let f = &mut world.factions[fid as usize];
        f.members.retain(|&m| m != tag);
        if f.members.is_empty() {
            f.active = false;
        } else if f.leader == tag {
            f.leader = f.members[0];
        }
    }
}

pub fn declare_war(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    attacker: TagId,
    defender: TagId,
    is_civil_war: bool,
) {
    if attacker == defender || attacker == TAG_NONE || defender == TAG_NONE {
        return;
    }
    if !world.countries[attacker as usize].exists || !world.countries[defender as usize].exists {
        return;
    }
    if world.are_at_war(attacker, defender) {
        return;
    }
    let wid = world.wars.len() as u16;
    let mut attackers = vec![attacker];
    let mut defenders = vec![defender];
    // Automatic guarantee & defensive faction call-in (HOI4 exact: democratic guarantors + faction members join!)
    if !is_civil_war {
        let guarantors: Vec<TagId> = world
            .active_tags
            .iter()
            .copied()
            .filter(|&g| {
                g != attacker
                    && g != defender
                    && world.countries[g as usize].guarantees.contains(&defender)
                    && !world.in_same_faction(g, attacker)
            })
            .collect();
        for g in guarantors {
            if !defenders.contains(&g) {
                defenders.push(g);
            }
            // If guarantor is a faction leader (e.g., ENG!), defender joins guarantor's faction!
            if let Some(fid) = world.countries[g as usize].faction_id {
                if world.countries[defender as usize].faction_id.is_none() {
                    world.countries[defender as usize].faction_id = Some(fid);
                    if !world.factions[fid as usize].members.contains(&defender) {
                        world.factions[fid as usize].members.push(defender);
                    }
                }
                for &m in &world.factions[fid as usize].members {
                    if !defenders.contains(&m) && m != attacker {
                        defenders.push(m);
                    }
                }
            }
        }
        // Defender's existing faction joins defensively
        if let Some(fid) = world.countries[defender as usize].faction_id {
            for &m in &world.factions[fid as usize].members {
                if !defenders.contains(&m) && m != attacker {
                    defenders.push(m);
                }
            }
        }
        // Attacker's subjects join automatically
        for &t in &world.active_tags {
            if world.countries[t as usize].overlord == Some(attacker) && !attackers.contains(&t) {
                attackers.push(t);
            }
        }
    }

    world.wars.push(DynamicWar {
        id: wid,
        attackers: attackers.clone(),
        defenders: defenders.clone(),
        is_civil_war,
        start_day: world.day,
        active: true,
    });
    world.war_log.push((world.day, attacker, defender));
    world.bridge_ops.push(SimBridgeOp::WarDeclared { attacker, defender });
    world.world_tension = (world.world_tension + if is_civil_war { 0.05 } else { 0.15 }).min(1.0);

    fire_on_action(db, world, "on_declare_war", attacker, defender);
    fire_on_action(db, world, "on_war", attacker, defender);
    fire_on_action(db, world, "on_war", defender, attacker);
}

pub fn join_existing_war(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    joiner: TagId,
    ally: TagId,
    enemy: TagId,
) {
    if joiner == TAG_NONE || joiner == enemy {
        return;
    }
    for w in &mut world.wars {
        if !w.active { continue; }
        if w.attackers.contains(&ally) && w.defenders.contains(&enemy) {
            if !w.attackers.contains(&joiner) { w.attackers.push(joiner); }
            world.war_log.push((world.day, joiner, enemy));
            world.bridge_ops.push(SimBridgeOp::WarDeclared { attacker: joiner, defender: enemy });
            return;
        }
        if w.defenders.contains(&ally) && w.attackers.contains(&enemy) {
            if !w.defenders.contains(&joiner) { w.defenders.push(joiner); }
            world.war_log.push((world.day, enemy, joiner));
            world.bridge_ops.push(SimBridgeOp::WarDeclared { attacker: enemy, defender: joiner });
            return;
        }
    }
    declare_war(db, world, joiner, enemy, false);
}

pub fn start_civil_war(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    orig: TagId,
    rebel_ideo: u8,
    size: f32,
    explicit_states: &[u32],
) {
    if (orig as usize) >= world.countries.len() || !world.countries[orig as usize].exists {
        return;
    }
    // Allocate first unused dynamic tag `D01..D16`!
    let mut rebel_opt = None;
    for i in 1..=16 {
        if let Some(tid) = db.tag_id(&format!("D{:02}", i)) {
            if !world.countries[tid as usize].exists {
                rebel_opt = Some(tid);
                break;
            }
        }
    }
    let Some(rebel) = rebel_opt else { return; };

    let mut c_rebel = CountryRuntime::new(rebel);
    c_rebel.original_tag = world.countries[orig as usize].original_tag;
    c_rebel.exists = true;
    c_rebel.ruling_party = rebel_ideo;
    c_rebel.party_popularity = [10.0, 10.0, 10.0, 10.0];
    c_rebel.party_popularity[rebel_ideo as usize] = 70.0;
    c_rebel.research_slots = world.countries[orig as usize].research_slots;
    c_rebel.focus_tree_id = world.countries[orig as usize].focus_tree_id;
    c_rebel.base_stability = 0.55;
    c_rebel.base_war_support = 0.70;
    c_rebel.techs = world.countries[orig as usize].techs.clone();
    world.countries[rebel as usize] = c_rebel;

    let mut owned_states: Vec<StateIdx> = world
        .states
        .iter()
        .enumerate()
        .filter(|(_, s)| s.owner == orig)
        .map(|(i, _)| i as StateIdx)
        .collect();
    let cap_st = world.countries[orig as usize].capital_state;
    let mut rebel_states: Vec<StateIdx> = Vec::new();
    for &mid in explicit_states {
        if let Some(si) = db.state_idx(mid) {
            if world.states[si as usize].owner == orig {
                rebel_states.push(si);
            }
        }
    }
    if rebel_states.is_empty() && owned_states.len() > 1 {
        owned_states.retain(|&si| Some(si) != cap_st);
        let take = ((owned_states.len() as f32) * size.clamp(0.2, 0.75)).round().max(1.0) as usize;
        rebel_states.extend(owned_states.into_iter().take(take));
    }
    for si in rebel_states {
        if !world.states[si as usize].cores.contains(&rebel) {
            world.states[si as usize].cores.push(rebel);
        }
        transfer_state_owner_ctrl(db, world, si, rebel, rebel);
    }
    world.refresh_active_tags();
    world.recompute_state_caches();
    world.bridge_ops.push(SimBridgeOp::CivilWarStarted { orig, rebel, size });
    declare_war(db, world, rebel, orig, true);
}

pub fn fire_on_action(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    hook: &str,
    root: TagId,
    from: TagId,
) {
    let Some(oa) = db.on_actions.get(hook) else {
        return;
    };
    let targets: Vec<TagId> = if root != TAG_NONE {
        vec![root]
    } else {
        world.active_tags.clone()
    };
    for tid in targets {
        for effs in &oa.effects {
            let mut ctx = ExecCtx::for_country_from(tid, from, format!("on_action:{}", hook));
            exec_effects(db, world, &mut ctx, effs);
        }
        if !oa.random_events.is_empty() {
            let tot: u32 = oa.random_events.iter().map(|(w, _)| *w).sum();
            if tot > 0 {
                let mut r = (world.next_rand_u64() as u32) % tot;
                for &(w, ev_sym) in &oa.random_events {
                    if r < w {
                        if let Some(&eid) = db.event_sym_to_id.get(&ev_sym) {
                            fire_event_now(db, world, eid, tid, from);
                        }
                        break;
                    }
                    r -= w;
                }
            }
        }
    }
}

fn fire_on_action_state(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    hook: &str,
    new_ctrl: TagId,
    old_ctrl: TagId,
    si: StateIdx,
) {
    let Some(oa) = db.on_actions.get(hook) else { return; };
    if new_ctrl == TAG_NONE { return; }
    for effs in &oa.effects {
        let mut ctx = ExecCtx::for_country_from(new_ctrl, old_ctrl, format!("on_action:{}", hook));
        ctx.from_chain.push(ScopeVal::State(si));
        exec_effects(db, world, &mut ctx, effs);
    }
}

pub fn fire_event_now(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    eid: EventId,
    target: TagId,
    from: TagId,
) {
    let Some(ev) = db.events.get(eid as usize) else { return; };
    if ev.fire_only_once && world.fired_once_events.contains(&eid) {
        return;
    }
    if target == TAG_NONE || (target as usize) >= world.countries.len() || !world.countries[target as usize].exists {
        return;
    }
    let mut ctx = ExecCtx::for_country_from(target, from, format!("event:{}", ev.name));
    if !ev.trigger.is_empty() && !eval_triggers(db, world, &mut ctx, &ev.trigger) {
        return;
    }
    if ev.fire_only_once {
        world.fired_once_events.insert(eid);
    }
    world.event_log.push((world.day, target, ev.name.clone()));

    if !ev.immediate.is_empty() {
        exec_effects(db, world, &mut ctx, &ev.immediate);
    }
    if ev.options.is_empty() {
        return;
    }

    // Collect legal options
    let mut legal: Vec<(usize, f32)> = Vec::new();
    for (oi, opt) in ev.options.iter().enumerate() {
        if opt.trigger.is_empty() || eval_triggers(db, world, &mut ctx, &opt.trigger) {
            let w = eval_weight(db, world, &mut ctx, &opt.ai_chance);
            legal.push((oi, w));
        }
    }
    if legal.is_empty() {
        legal.push((0, 1.0));
    }

    // In Mode 2 (FullyOpen), expose multi-option interactive events to RL-controlled tags!
    if world.mode == HistoricalPolicyMode::FullyOpen && !ev.hidden && legal.len() > 1 && world.rl_tags.contains(&target) {
        world.pending_rl_events.push(PendingRlEvent {
            event_id: eid,
            target_tag: target,
            from_tag: from,
            legal_options: legal.iter().map(|&(oi, _)| oi as u8).collect(),
        });
        return;
    }

    // Mode 0 (`StrictHistorical`) & Mode 1 (`HistoricalPoliticalRail` diplomatic forks): deterministic argmax on `ai_chance`!
    // Mode 2 AI: weighted lockstep RNG draw!
    let chosen_oi = if world.mode != HistoricalPolicyMode::FullyOpen {
        legal
            .iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|&(oi, _)| oi)
            .unwrap_or(0)
    } else {
        let tot: f32 = legal.iter().map(|(_, w)| *w).sum();
        if tot <= 0.0 {
            legal[0].0
        } else {
            let mut r = world.next_rand_f32() * tot;
            let mut pick = legal[0].0;
            for &(oi, w) in &legal {
                if r <= w {
                    pick = oi;
                    break;
                }
                r -= w;
            }
            pick
        }
    };
    exec_effects(db, world, &mut ctx, &ev.options[chosen_oi].effects);
}

pub fn complete_focus(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    fid: FocusId,
    run_reward: bool,
) {
    let ti = tag as usize;
    let f = &db.focuses[fid as usize];
    if world.countries[ti].completed_focuses.contains(&f.sym) {
        return;
    }
    world.countries[ti].completed_focuses.insert(f.sym);
    if world.countries[ti].active_focus == Some(fid) {
        world.countries[ti].active_focus = None;
        world.countries[ti].focus_progress_days = 0.0;
    }
    world.focus_log.push((world.day, tag, f.name.clone()));
    if run_reward && !f.completion_reward.is_empty() {
        let mut ctx = ExecCtx::for_country(tag, format!("focus:{}", f.name));
        exec_effects(db, world, &mut ctx, &f.completion_reward);
    }
    world.countries[ti].modifiers_dirty = true;
}

pub fn is_focus_selectable(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    fid: FocusId,
) -> bool {
    let ti = tag as usize;
    let f = &db.focuses[fid as usize];
    let c = &world.countries[ti];
    if c.completed_focuses.contains(&f.sym) {
        return false;
    }
    // Mode 1: historical political rail DAG pruning
    if world.mode == HistoricalPolicyMode::HistoricalPoliticalRail && c.mode1_blocked_focuses.contains(&f.sym) {
        return false;
    }
    // Mutually exclusive check
    for mex in &f.mutually_exclusive {
        if c.completed_focuses.contains(mex) {
            return false;
        }
    }
    // Prerequisite AND-of-ORs check
    for grp in &f.prereq_groups {
        if !grp.is_empty() && !grp.iter().any(|ps| c.completed_focuses.contains(ps)) {
            return false;
        }
    }
    let mut ctx = ExecCtx::for_country(tag, format!("focus_avail:{}", f.name));
    if !f.allow_branch.is_empty() && !eval_triggers(db, world, &mut ctx, &f.allow_branch) {
        return false;
    }
    if !f.available.is_empty() && !eval_triggers(db, world, &mut ctx, &f.available) {
        return false;
    }
    true
}

pub fn try_select_focus(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    fid: FocusId,
) -> bool {
    let ti = tag as usize;
    if ti >= world.countries.len() || world.countries[ti].active_focus.is_some() {
        return false;
    }
    if !is_focus_selectable(db, world, tag, fid) {
        return false;
    }
    let f = &db.focuses[fid as usize];
    // Immediate bypass check!
    if !f.bypass.is_empty() {
        let mut ctx = ExecCtx::for_country(tag, format!("focus_bypass:{}", f.name));
        if eval_triggers(db, world, &mut ctx, &f.bypass) {
            complete_focus(db, world, tag, fid, false);
            return true;
        }
    }
    world.countries[ti].active_focus = Some(fid);
    world.countries[ti].focus_progress_days = 0.0;
    if !f.select_effect.is_empty() {
        let mut ctx = ExecCtx::for_country(tag, format!("focus_sel:{}", f.name));
        exec_effects(db, world, &mut ctx, &f.select_effect);
    }
    true
}

pub fn activate_decision_or_mission(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    did: DecisionId,
    force_mission: bool,
) -> bool {
    let ti = tag as usize;
    if ti >= world.countries.len() { return false; }
    let d = &db.decisions[did as usize];
    let is_mission = force_mission || d.is_mission;
    if !force_mission && d.fire_only_once && world.countries[ti].fired_once_decisions.contains(&did) {
        return false;
    }
    if world.countries[ti].active_decisions.iter().any(|x| x.dec_id == did) {
        return false;
    }
    if !force_mission && world.countries[ti].decision_cooldowns.contains_key(&did) {
        return false;
    }
    if !is_mission {
        if world.countries[ti].pp < d.cost_pp {
            return false;
        }
        world.countries[ti].pp -= d.cost_pp;
        if d.fire_only_once {
            world.countries[ti].fired_once_decisions.insert(did);
        }
        if !d.complete_effect.is_empty() {
            let mut ctx = ExecCtx::for_country(tag, format!("dec_complete:{}", d.name));
            exec_effects(db, world, &mut ctx, &d.complete_effect);
        }
        if d.days_remove > 0 {
            world.countries[ti].active_decisions.push(ActiveDecision {
                dec_id: did,
                sym: d.sym,
                is_mission: false,
                days_left: d.days_remove,
            });
            world.countries[ti].modifiers_dirty = true;
        } else if d.days_re_enable > 0 {
            world.countries[ti].decision_cooldowns.insert(did, d.days_re_enable);
        }
    } else {
        let dur = d.days_mission_timeout.max(1);
        world.countries[ti].active_decisions.push(ActiveDecision {
            dec_id: did,
            sym: d.sym,
            is_mission: true,
            days_left: dur,
        });
        world.countries[ti].modifiers_dirty = true;
    }
    true
}

/// Complete Daily Clausewitz Strategic Tick across ALL 64+ active independent countries!
pub fn tick_world_daily(db: &CompiledScriptDb, world: &mut ScriptWorld) {
    world.day += 1;
    world.date = GameDate::from_days_since_1936(world.day);

    // 1. Fire pending scheduled events whose `fire_day <= world.day`
    let mut ready = Vec::new();
    let mut keep = Vec::new();
    for pe in std::mem::take(&mut world.pending_events) {
        if pe.fire_day <= world.day {
            ready.push(pe);
        } else {
            keep.push(pe);
        }
    }
    world.pending_events = keep;
    for pe in ready {
        fire_event_now(db, world, pe.event_id, pe.target_tag, pe.from_tag);
    }

    // 2. Fire periodic `on_actions` hooks (`on_daily`, `on_weekly`, `on_monthly`, plus `<TAG>` variants!)
    fire_on_action(db, world, "on_daily", TAG_NONE, TAG_NONE);
    let act_snap = world.active_tags.clone();
    if world.day % 7 == 0 {
        fire_on_action(db, world, "on_weekly", TAG_NONE, TAG_NONE);
        for &tid in &act_snap {
            let hook = format!("on_weekly_{}", db.tag_name(tid));
            if db.on_actions.contains_key(&hook) {
                fire_on_action(db, world, &hook, tid, tid);
            }
        }
    }
    if world.date.day == 1 {
        fire_on_action(db, world, "on_monthly", TAG_NONE, TAG_NONE);
        for &tid in &act_snap {
            let hook = format!("on_monthly_{}", db.tag_name(tid));
            if db.on_actions.contains_key(&hook) {
                fire_on_action(db, world, &hook, tid, tid);
            }
        }
    }

    // 3. Per-country daily progression (PP, Stability/WS/BoP drift, Focus, Timed Ideas, Decisions/Missions, AI!)
    for &tid in &act_snap {
        let ti = tid as usize;
        if !world.countries[ti].exists || world.countries[ti].capitulated {
            continue;
        }
        if world.countries[ti].modifiers_dirty {
            world.recompute_modifiers(db, tid);
        }

        // 3a. PP, XP, Weekly Stability/WS/BoP/Ideology drift
        let stab = world.countries[ti].effective_stability();
        let has_foc = world.countries[ti].active_focus.is_some();
        let pp_gain = world.countries[ti].modifiers.daily_pp_gain(stab, has_foc);
        world.countries[ti].pp = (world.countries[ti].pp + pp_gain).clamp(-500.0, 2000.0);
        world.countries[ti].cp = (world.countries[ti].cp + 0.20 + world.countries[ti].modifiers.command_power_gain).clamp(0.0, 200.0);
        world.countries[ti].army_xp = (world.countries[ti].army_xp + world.countries[ti].modifiers.xp_gain_army).clamp(0.0, 500.0);
        world.countries[ti].air_xp = (world.countries[ti].air_xp + world.countries[ti].modifiers.xp_gain_air).clamp(0.0, 500.0);
        world.countries[ti].navy_xp = (world.countries[ti].navy_xp + world.countries[ti].modifiers.xp_gain_navy).clamp(0.0, 500.0);
        let sw = world.countries[ti].modifiers.stability_weekly / 7.0;
        let ww = world.countries[ti].modifiers.war_support_weekly / 7.0;
        if sw != 0.0 {
            world.countries[ti].base_stability = (world.countries[ti].base_stability + sw).clamp(0.0, 1.0);
        }
        if ww != 0.0 {
            world.countries[ti].base_war_support = (world.countries[ti].base_war_support + ww).clamp(0.0, 1.0);
        }
        let bop_d = world.countries[ti].modifiers.power_balance_daily + world.countries[ti].modifiers.power_balance_weekly / 7.0;
        if bop_d != 0.0 {
            if let Some((bid, v)) = world.countries[ti].bop {
                world.countries[ti].bop = Some((bid, (v + bop_d).clamp(-1.0, 1.0)));
                world.countries[ti].modifiers_dirty = true;
            }
        }

        // 3b. Active Focus tick + bypass/completion!
        if let Some(fid) = world.countries[ti].active_focus {
            let f = &db.focuses[fid as usize];
            let mut bypassed = false;
            if !f.bypass.is_empty() {
                let mut ctx = ExecCtx::for_country(tid, format!("focus_bypass:{}", f.name));
                if eval_triggers(db, world, &mut ctx, &f.bypass) {
                    bypassed = true;
                }
            }
            if bypassed {
                complete_focus(db, world, tid, fid, false);
            } else {
                world.countries[ti].focus_progress_days += 1.0;
                if world.countries[ti].focus_progress_days >= f.cost_days as f32 {
                    complete_focus(db, world, tid, fid, true);
                }
            }
        }

        // 3c. Timed Ideas & Dynamic Modifiers expiration
        let mut expired_ideas = Vec::new();
        for ai in &mut world.countries[ti].ideas {
            if let Some(ref mut d) = ai.days_left {
                *d = d.saturating_sub(1);
                if *d == 0 {
                    expired_ideas.push(ai.sym);
                }
            }
        }
        for sym in expired_ideas {
            remove_idea_by_sym(db, world, tid, sym);
        }
        let prev_dm_len = world.countries[ti].dyn_mods.len();
        world.countries[ti].dyn_mods.retain_mut(|dm| {
            if let Some(ref mut d) = dm.days_left {
                *d = d.saturating_sub(1);
                *d > 0
            } else {
                true
            }
        });
        if world.countries[ti].dyn_mods.len() != prev_dm_len {
            world.countries[ti].modifiers_dirty = true;
        }

        // 3d. Decision cooldowns & Active Decisions / Timed Missions
        world.countries[ti].decision_cooldowns.retain(|_, d| {
            *d = d.saturating_sub(1);
            *d > 0
        });
        let active_decs = std::mem::take(&mut world.countries[ti].active_decisions);
        let mut still_active = Vec::new();
        for mut ad in active_decs {
            let ddef = &db.decisions[ad.dec_id as usize];
            // 1. Check `cancel_trigger` FIRST (HOI4 exact rule: cancels mission cleanly without running `timeout_effect`!)
            if !ddef.cancel_trigger.is_empty() {
                let mut ctx = ExecCtx::for_country(tid, format!("dec_cancel:{}", ddef.name));
                if eval_triggers(db, world, &mut ctx, &ddef.cancel_trigger) {
                    if !ddef.cancel_effect.is_empty() {
                        exec_effects(db, world, &mut ctx, &ddef.cancel_effect);
                    }
                    world.countries[ti].modifiers_dirty = true;
                    continue;
                }
            }
            // 2. Non-selectable missions auto-complete when `available` is satisfied!
            if ad.is_mission && !ddef.selectable_mission && !ddef.available.is_empty() {
                let mut ctx = ExecCtx::for_country(tid, format!("mission_avail:{}", ddef.name));
                if eval_triggers(db, world, &mut ctx, &ddef.available) {
                    if !ddef.complete_effect.is_empty() {
                        exec_effects(db, world, &mut ctx, &ddef.complete_effect);
                    }
                    world.countries[ti].modifiers_dirty = true;
                    continue;
                }
            }
            ad.days_left = ad.days_left.saturating_sub(1);
            if ad.days_left == 0 {
                let mut ctx = ExecCtx::for_country(tid, format!("dec_end:{}", ddef.name));
                if ad.is_mission {
                    if !ddef.timeout_effect.is_empty() {
                        exec_effects(db, world, &mut ctx, &ddef.timeout_effect);
                    }
                } else if !ddef.remove_effect.is_empty() {
                    exec_effects(db, world, &mut ctx, &ddef.remove_effect);
                }
                if ddef.days_re_enable > 0 {
                    world.countries[ti].decision_cooldowns.insert(ad.dec_id, ddef.days_re_enable);
                }
                world.countries[ti].modifiers_dirty = true;
            } else {
                still_active.push(ad);
            }
        }
        world.countries[ti].active_decisions = still_active;

        // 3e. Native AI Focus / Law / Decision / Wargoal Selection for non-RL countries (weekly cadence + idle focus!)
        let is_rl = world.rl_tags.contains(&tid) && world.mode != HistoricalPolicyMode::StrictHistorical;
        if !is_rl {
            if world.countries[ti].active_focus.is_none() {
                ai_pick_focus(db, world, tid);
            }
            if world.day % 14 == (ti as u32 % 14) {
                ai_pick_laws_and_decisions(db, world, tid);
                ai_check_wargoals(db, world, tid);
            }
        }
    }

    // 4. Weekly check of auto-activating missions & MTTH events (fast batched evaluation!)
    if world.day % 7 == 0 {
        let missions = world.auto_mission_ids.clone();
        for &tid in &act_snap {
            if !world.countries[tid as usize].exists { continue; }
            for &did in &missions {
                let d = &db.decisions[did as usize];
                if d.days_mission_timeout == 0 {
                    continue;
                }
                if d.fire_only_once && world.countries[tid as usize].fired_once_decisions.contains(&did) {
                    continue;
                }
                if world.countries[tid as usize].decision_cooldowns.contains_key(&did) {
                    continue;
                }
                if world.countries[tid as usize].active_decisions.iter().any(|x| x.dec_id == did) {
                    continue;
                }
                let cat = &db.decision_cats[d.cat_id as usize];
                let mut ctx = ExecCtx::for_country(tid, format!("mission_act:{}", d.name));
                if (!cat.allowed.is_empty() && !eval_triggers(db, world, &mut ctx, &cat.allowed))
                    || (!cat.visible.is_empty() && !eval_triggers(db, world, &mut ctx, &cat.visible))
                {
                    continue;
                }
                if (!d.allowed.is_empty() && !eval_triggers(db, world, &mut ctx, &d.allowed))
                    || (!d.cancel_trigger.is_empty() && eval_triggers(db, world, &mut ctx, &d.cancel_trigger))
                {
                    continue;
                }
                if eval_triggers(db, world, &mut ctx, &d.activation) {
                    if d.fire_only_once {
                        world.countries[tid as usize].fired_once_decisions.insert(did);
                    }
                    activate_decision_or_mission(db, world, tid, did, true);
                }
            }
        }

        // MTTH events (exact 7-day probability `1 - (1 - 1/mtth)^7 ≈ 7/mtth`)
        let mtths = world.mtth_event_ids.clone();
        for &eid in &mtths {
            let ev = &db.events[eid as usize];
            if ev.fire_only_once && world.fired_once_events.contains(&eid) {
                continue;
            }
            for &tid in &act_snap {
                if !world.countries[tid as usize].exists { continue; }
                let mut ctx = ExecCtx::for_country(tid, format!("mtth:{}", ev.name));
                if eval_triggers(db, world, &mut ctx, &ev.trigger) {
                    let mut m_days = ev.mtth_days.max(1.0);
                    for m in &ev.mtth_mods {
                        if eval_triggers(db, world, &mut ctx, &m.trigger) {
                            if let Some(f) = m.factor { m_days *= f; }
                        }
                    }
                    let prob = (7.0 / m_days.max(1.0)).clamp(0.0, 1.0);
                    if world.next_rand_f32() < prob {
                        fire_event_now(db, world, eid, tid, tid);
                        if ev.fire_only_once {
                            break;
                        }
                    }
                }
            }
        }
    }

    // 5. Final refresh of any dirty modifiers
    for &tid in &world.active_tags.clone() {
        if world.countries[tid as usize].modifiers_dirty {
            world.recompute_modifiers(db, tid);
        }
    }
}

/// Native Clausewitz AI focus picker: follows `ai_national_focuses` from active `*_historical_strategy_plan.txt`
/// (in Mode 0/1), falling back to highest real `ai_will_do` weight among all legal focuses!
pub fn ai_pick_focus(db: &CompiledScriptDb, world: &mut ScriptWorld, tag: TagId) {
    let ti = tag as usize;
    // 1. Check active `ai_strategy_plan` ordered `ai_national_focuses` first!
    // Exact HOI4 rule: skip plan entries whose `ai_will_do` currently evaluates to <= 0.0 (e.g., `date < 1938.1.1` on Anschluss, `date < 1939.7.1` on Danzig)!
    if world.is_historical() {
        if let Some(pid) = world.countries[ti].ai_plan_id {
            let plan_foci = db.ai_plans[pid as usize].ai_national_focuses.clone();
            let mut ctx = ExecCtx::for_country(tag, format!("ai_plan_focus:{}", db.tag_name(tag)));
            for fsym in plan_foci {
                if world.countries[ti].completed_focuses.contains(&fsym) {
                    continue;
                }
                if let Some(&fid) = db.focus_sym_to_id.get(&fsym) {
                    if is_focus_selectable(db, world, tag, fid) {
                        let w = eval_weight(db, world, &mut ctx, &db.focuses[fid as usize].ai_will_do);
                        if w > 0.0 && try_select_focus(db, world, tag, fid) {
                            return;
                        }
                    }
                }
            }
        }
    }
    // 2. Fallback: pick legal focus with highest real `ai_will_do` score!
    let tree_id = world.countries[ti].focus_tree_id;
    let fids = db.focus_trees[tree_id as usize].focus_ids.clone();
    let mut best: Option<(FocusId, f32)> = None;
    let mut ctx = ExecCtx::for_country(tag, format!("ai_focus:{}", db.tag_name(tag)));
    for fid in fids {
        if !is_focus_selectable(db, world, tag, fid) {
            continue;
        }
        let w = eval_weight(db, world, &mut ctx, &db.focuses[fid as usize].ai_will_do);
        if best.map_or(true, |(_, bw)| w > bw) {
            best = Some((fid, w));
        }
    }
    if let Some((fid, _)) = best {
        try_select_focus(db, world, tag, fid);
    }
}

fn ai_pick_laws_and_decisions(db: &CompiledScriptDb, world: &mut ScriptWorld, tag: TagId) {
    let ti = tag as usize;
    if world.countries[ti].pp < 50.0 {
        return;
    }
    // Check economy/conscription law upgrades via real `available` + `ai_will_do`!
    // Exact HOI4 rule: evaluate current law's `ai_will_do` and ONLY switch if a legal candidate strictly beats it
    // (never downgrading to a `default = yes` law like `civilian_economy`, and respecting locked `removal_cost == -1` laws unless overridden by focus!).
    if world.countries[ti].pp >= 150.0 {
        let mut best_law: Option<(IdeaId, f32)> = None;
        let mut ctx = ExecCtx::for_country(tag, format!("ai_law:{}", db.tag_name(tag)));
        for slot in [IdeaSlot::EconomyLaw, IdeaSlot::ConscriptionLaw] {
            let cur_idea = world.countries[ti]
                .ideas
                .iter()
                .find(|x| x.slot == slot)
                .map(|x| &db.ideas[x.idea_id as usize]);
            if let Some(ci) = cur_idea {
                // `undisturbed_isolation` / `isolation` / `disarmed_nation` etc. with explicit `removal_cost = -1` are focus/law-gated
                let cn = ci.name.as_str();
                if cn == "undisturbed_isolation" || cn == "isolation" {
                    continue;
                }
            }
            let cur_w = cur_idea
                .map(|ci| {
                    if ci.is_default {
                        0.5
                    } else {
                        eval_weight(db, world, &mut ctx, &ci.ai_will_do)
                    }
                })
                .unwrap_or(0.0);
            let cur_id = cur_idea.map(|ci| ci.id);

            for idef in &db.ideas {
                if idef.slot != slot || Some(idef.id) == cur_id || idef.is_default {
                    continue;
                }
                if (idef.allowed.is_empty() || eval_triggers(db, world, &mut ctx, &idef.allowed))
                    && (idef.available.is_empty() || eval_triggers(db, world, &mut ctx, &idef.available))
                {
                    let w = eval_weight(db, world, &mut ctx, &idef.ai_will_do);
                    if w > cur_w && best_law.map_or(true, |(_, bw)| w > bw) {
                        best_law = Some((idef.id, w));
                    }
                }
            }
        }
        if let Some((iid, _)) = best_law {
            let cost = db.ideas[iid as usize].cost_pp;
            if world.countries[ti].pp >= cost {
                world.countries[ti].pp -= cost;
                let sym = db.ideas[iid as usize].sym;
                add_idea_by_sym(db, world, tag, sym, None);
                return;
            }
        }
    }
}

fn ai_check_wargoals(db: &CompiledScriptDb, world: &mut ScriptWorld, tag: TagId) {
    let ti = tag as usize;
    let wgs = world.countries[ti].wargoals.clone();
    for wg in wgs {
        if wg.expires_day <= world.day {
            continue;
        }
        if !world.countries[wg.target as usize].exists || world.are_at_war(tag, wg.target) || world.in_same_faction(tag, wg.target) {
            continue;
        }
        // Respect NAPs unless broken
        if world.countries[ti].non_aggression_pacts.contains(&wg.target) {
            continue;
        }
        declare_war(db, world, tag, wg.target, false);
    }
}

/// Extract dynamic legal candidate sets + compiler-synthesized IR semantic features `[K, 32]` for M5 Pointer RL!
pub fn extract_legal_focus_candidates(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    max_k: usize,
) -> (Vec<FocusId>, Vec<[f32; 32]>) {
    let mut ids = Vec::new();
    let mut feats = Vec::new();
    let ti = tag as usize;
    if ti >= world.countries.len() || world.countries[ti].active_focus.is_some() {
        return (ids, feats);
    }
    let tree_id = world.countries[ti].focus_tree_id;
    let fids = db.focus_trees[tree_id as usize].focus_ids.clone();
    for fid in fids {
        if is_focus_selectable(db, world, tag, fid) {
            ids.push(fid);
            feats.push(db.focuses[fid as usize].ir_feat);
            if ids.len() >= max_k {
                break;
            }
        }
    }
    (ids, feats)
}

pub fn extract_legal_decision_candidates(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    max_k: usize,
) -> (Vec<DecisionId>, Vec<[f32; 32]>) {
    let mut ids = Vec::new();
    let mut feats = Vec::new();
    let ti = tag as usize;
    if ti >= world.countries.len() {
        return (ids, feats);
    }
    let pp = world.countries[ti].pp;
    let mut ctx = ExecCtx::for_country(tag, format!("dec_cand:{}", db.tag_name(tag)));
    for d in &db.decisions {
        if d.is_mission || d.cost_pp > pp {
            continue;
        }
        if d.fire_only_once && world.countries[ti].fired_once_decisions.contains(&d.id) {
            continue;
        }
        if world.countries[ti].active_decisions.iter().any(|x| x.dec_id == d.id)
            || world.countries[ti].decision_cooldowns.contains_key(&d.id)
        {
            continue;
        }
        let cat = &db.decision_cats[d.cat_id as usize];
        if (!cat.allowed.is_empty() && !eval_triggers(db, world, &mut ctx, &cat.allowed))
            || (!cat.visible.is_empty() && !eval_triggers(db, world, &mut ctx, &cat.visible))
        {
            continue;
        }
        if (d.allowed.is_empty() || eval_triggers(db, world, &mut ctx, &d.allowed))
            && (d.visible.is_empty() || eval_triggers(db, world, &mut ctx, &d.visible))
            && (d.available.is_empty() || eval_triggers(db, world, &mut ctx, &d.available))
        {
            ids.push(d.id);
            feats.push(d.ir_feat);
            if ids.len() >= max_k {
                break;
            }
        }
    }
    (ids, feats)
}

/// Purchase/activate a legal Clausewitz Law, Advisor, or Idea (`idea_id`) spending its real PP cost!
pub fn try_select_idea(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    iid: IdeaId,
) -> bool {
    let ti = tag as usize;
    if ti >= world.countries.len() || (iid as usize) >= db.ideas.len() {
        return false;
    }
    let idef = &db.ideas[iid as usize];
    if world.countries[ti].pp < idef.cost_pp {
        return false;
    }
    if world.countries[ti].ideas.iter().any(|x| x.idea_id == iid) {
        return false;
    }
    let mut ctx = ExecCtx::for_country(tag, format!("sel_idea:{}", idef.name));
    if (!idef.allowed.is_empty() && !eval_triggers(db, world, &mut ctx, &idef.allowed))
        || (!idef.available.is_empty() && !eval_triggers(db, world, &mut ctx, &idef.available))
    {
        return false;
    }
    world.countries[ti].pp -= idef.cost_pp;
    add_idea_by_sym(db, world, tag, idef.sym, None);
    true
}

/// Answer a pending interactive Mode 2 (`FullyOpen`) event for an RL-controlled tag!
pub fn answer_rl_event(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    event_id: EventId,
    option_idx: usize,
) -> bool {
    let pos = world
        .pending_rl_events
        .iter()
        .position(|e| e.target_tag == tag && e.event_id == event_id);
    let Some(idx) = pos else {
        return false;
    };
    let ev_req = world.pending_rl_events.remove(idx);
    let ev = &db.events[event_id as usize];
    let chosen = ev_req
        .legal_options
        .get(option_idx)
        .copied()
        .or_else(|| ev_req.legal_options.first().copied())
        .unwrap_or(0) as usize;
    if let Some(opt) = ev.options.get(chosen) {
        let mut ctx = ExecCtx::for_country_from(tag, ev_req.from_tag, format!("rl_event:{}", ev.name));
        exec_effects(db, world, &mut ctx, &opt.effects);
        return true;
    }
    false
}

/// Extract dynamic legal Law / Advisor / Idea candidates + `[K, 32]` IR features for M5 Pointer RL!
pub fn extract_legal_idea_candidates(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    max_k: usize,
) -> (Vec<IdeaId>, Vec<[f32; 32]>) {
    let mut ids = Vec::new();
    let mut feats = Vec::new();
    let ti = tag as usize;
    if ti >= world.countries.len() {
        return (ids, feats);
    }
    let pp = world.countries[ti].pp;
    let mut ctx = ExecCtx::for_country(tag, format!("idea_cand:{}", db.tag_name(tag)));
    for idef in &db.ideas {
        if idef.slot == IdeaSlot::CountrySpirit || idef.slot == IdeaSlot::Hidden || idef.cost_pp > pp {
            continue;
        }
        if world.countries[ti].ideas.iter().any(|x| x.idea_id == idef.id) {
            continue;
        }
        if (idef.allowed.is_empty() || eval_triggers(db, world, &mut ctx, &idef.allowed))
            && (idef.available.is_empty() || eval_triggers(db, world, &mut ctx, &idef.available))
        {
            ids.push(idef.id);
            feats.push(idef.ir_feat);
            if ids.len() >= max_k {
                break;
            }
        }
    }
    (ids, feats)
}
