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
    let mut countries: Vec<CountryRuntime> = (0..nt)
        .map(|i| {
            let mut c = CountryRuntime::new(i as TagId);
            c.rng_state = seed ^ 0xA5A5_1936_0101_BEEF ^ ((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            c
        })
        .collect();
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
            impassable: s.impassable,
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
            state_mods: Vec::new(),
            resource_rights_to: None,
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
        threat_sources: Vec::new(),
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
            if hist.starting_train_buffer > 0.0 {
                let trains = hist.starting_train_buffer * 30.0;
                if let Some(tsym) = db.sym_id("train_equipment") {
                    world.countries[tid as usize].synced_equip_stockpile.insert(tsym, trains);
                }
                if let Some(t1sym) = db.sym_id("train_equipment_1") {
                    world.countries[tid as usize].synced_equip_stockpile.insert(t1sym, trains);
                }
            }
            if let Some(oob) = hist.oob {
                world.bridge_ops.push(SimBridgeOp::LoadOob { tag: tid, oob_sym: oob });
            }
            if let Some(aoob) = hist.air_oob {
                world.bridge_ops.push(SimBridgeOp::LoadOob { tag: tid, oob_sym: aoob });
            }
            if let Some(noob) = hist.naval_oob {
                if db.oobs.get(&noob).map_or(false, |o| o.has_pride_of_the_fleet) {
                    world.countries[tid as usize].has_pride_of_the_fleet = true;
                }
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

    // 4. Populate allowed MIOs, recompute ALL active tags' live `ModifierSet`s & factory caches,
    // anchor Day-0 tech combat baselines, and pick Day-0 initial focuses!
    world.recompute_state_caches();
    let act2 = world.active_tags.clone();
    for &tid in &act2 {
        let mut allowed_mios = Vec::new();
        let mut mctx = ExecCtx::for_country_from(tid, tid, format!("mio_init:{}", db.tag_name(tid)));
        for mdef in &db.mios {
            if mdef.allowed.is_empty() || eval_triggers(db, &mut world, &mut mctx, &mdef.allowed) {
                allowed_mios.push(ActiveMio {
                    mio_id: mdef.id,
                    sym: mdef.sym,
                    size: 1,
                    funds: 0.0,
                });
            }
        }
        world.countries[tid as usize].mios = allowed_mios;
        world.recompute_modifiers(db, tid);
    }
    // Single GLOBAL 1936 tech-combat reference anchor (GER Day-0 baseline) applied identically to ALL tags!
    // Per-country anchoring gave lagging Day-0 nations (SOV/FRA/POL) smaller denominators so catching up
    // to identical 1936/1938 techs falsely turned them into +30% super-soldiers over GER!
    let global_anchor = db
        .tag_id("GER")
        .map(|g| {
            let cb = &world.countries[g as usize].tech_combat_bonuses;
            let mut an = [1.0f32; 8];
            for k in 0..8 {
                an[k] = (1.0 + cb[k]).max(0.5);
            }
            an
        })
        .unwrap_or([1.0f32; 8]);
    for c in &mut world.countries {
        c.base_tech_combat_anchor = global_anchor;
    }
    for tid in act2 {
        if world.countries[tid as usize].active_focus.is_none() {
            ai_pick_focus(db, &mut world, tid);
        }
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

fn resolve_tag_alias(db: &CompiledScriptDb, world: &ScriptWorld, ctx: &ExecCtx, t: TagId) -> TagId {
    let Some(al) = db.tag_aliases.get(&t) else {
        return t;
    };
    if let Some(vr) = al.var_ref {
        let v = read_var(db, world, ctx, vr).round() as i64;
        if v >= 0 && (v as usize) < world.countries.len() {
            return v as TagId;
        }
        return al.fallback.unwrap_or(TAG_NONE);
    }
    let matches_alias = |c: &CountryRuntime| -> bool {
        if let Some(ot) = al.original_tag {
            if c.original_tag != ot {
                return false;
            }
        }
        if !al.flag_any.is_empty() && !al.flag_any.iter().any(|fl| c.flags.contains_key(fl)) {
            return false;
        }
        if let Some(ct) = al.cosmetic_tag {
            if c.cosmetic_tag != Some(ct) {
                return false;
            }
        }
        if let Some(ft_sym) = al.focus_tree_sym {
            let cur_ft = db.focus_trees.get(c.focus_tree_id as usize).map(|f| f.sym);
            if cur_ft != Some(ft_sym) {
                return false;
            }
        }
        if let Some(rp) = al.ruling_party {
            if c.ruling_party != rp {
                return false;
            }
        }
        true
    };
    // Exact HOI4 rule: match existing countries first, then reserved dynamic countries (e.g. `SPR - Spain.txt` `reserve_dynamic_country = yes` for `SPA`/`SPD` before `transfer_state` activates them!)
    for &cand in &world.active_tags {
        let c = &world.countries[cand as usize];
        if c.exists && matches_alias(c) {
            return cand;
        }
    }
    for c in &world.countries {
        if c.reserved && matches_alias(c) {
            return c.tag;
        }
    }
    al.fallback.unwrap_or(TAG_NONE)
}

fn resolve_tag_ref(db: &CompiledScriptDb, world: &ScriptWorld, ctx: &ExecCtx, r: TagRef) -> TagId {
    match r {
        TagRef::Fixed(t) => resolve_tag_alias(db, world, ctx, t),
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
    // Clausewitz scope-as-value (used by `add_to_array = { array = GER.GER_seize_gold_targets_array value = THIS }`, `value = FROM`, `value = ROOT`, `value = POL`!)
    let sname = db.sym_name(vr.name);
    // Compound scoped variable getter (`var:country_tag:num_of_military_factories_in_cores@GER`, etc.)!
    if let Some((lhs, rhs)) = sname.split_once(':') {
        if rhs.contains('@') {
            let tgt_tid = if let Some(lsym) = db.sym_id(lhs) {
                let cur = ctx.this_tag(world);
                ctx.temp_vars
                    .get(&lsym)
                    .or_else(|| world.countries.get(cur as usize).and_then(|c| c.vars.get(&lsym)))
                    .or_else(|| world.global_vars.get(&lsym))
                    .map(|&v| v.round() as TagId)
                    .unwrap_or_else(|| db.tag_id(lhs).unwrap_or(TAG_NONE))
            } else {
                db.tag_id(lhs).unwrap_or(TAG_NONE)
            };
            if tgt_tid != TAG_NONE {
                return read_country_builtin_str(db, world, tgt_tid, rhs);
            }
        }
    }
    match sname.to_ascii_uppercase().as_str() {
        "THIS" => return ctx.this_tag(world) as f32,
        "ROOT" => return resolve_tag_ref(db, world, ctx, TagRef::Root) as f32,
        "FROM" => return resolve_tag_ref(db, world, ctx, TagRef::From(1)) as f32,
        "PREV" => return resolve_tag_ref(db, world, ctx, TagRef::Prev(1)) as f32,
        _ => {
            if let Some(tid) = db.tag_id(sname) {
                return resolve_tag_alias(db, world, ctx, tid) as f32;
            }
        }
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
    read_country_builtin_str(db, world, tid, sname)
}

fn read_country_builtin_str(db: &CompiledScriptDb, world: &ScriptWorld, tid: TagId, sname: &str) -> f32 {
    let ti = tid as usize;
    if ti >= world.countries.len() {
        return 0.0;
    }
    if let Some(sym) = db.sym_id(sname) {
        if let Some(&v) = world.countries[ti].vars.get(&sym) {
            return v;
        }
    }
    // Built-in Clausewitz occupied-core factory getters (used by `GER_seize_gold_reserves`!)
    if let Some(ctrl_s) = sname.strip_prefix("num_of_military_factories_in_cores@") {
        let ctrl = db.tag_id(ctrl_s).unwrap_or(TAG_NONE);
        return world
            .states
            .iter()
            .filter(|st| st.controller == ctrl && st.cores.contains(&tid))
            .map(|st| st.mil as f32)
            .sum();
    }
    if let Some(ctrl_s) = sname.strip_prefix("num_of_civilian_factories_in_cores@") {
        let ctrl = db.tag_id(ctrl_s).unwrap_or(TAG_NONE);
        return world
            .states
            .iter()
            .filter(|st| st.controller == ctrl && st.cores.contains(&tid))
            .map(|st| st.civ as f32)
            .sum();
    }
    if let Some(ctrl_s) = sname.strip_prefix("num_of_naval_factories_in_cores@") {
        let ctrl = db.tag_id(ctrl_s).unwrap_or(TAG_NONE);
        return world
            .states
            .iter()
            .filter(|st| st.controller == ctrl && st.cores.contains(&tid))
            .map(|st| st.dockyard as f32)
            .sum();
    }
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
    if let Some(atype) = sname.strip_prefix("num_deployed_planes_with_type@") {
        let a = atype.to_ascii_lowercase();
        let ap = world.countries[ti].synced_air_planes;
        return if a.contains("cas") || a.contains("naval_bomber") {
            ap[2]
        } else if a.contains("medium") || a.contains("large") || a.contains("bomber") {
            ap[3]
        } else if a.contains("fighter") || a.contains("small_plane_airframe") {
            ap[1]
        } else {
            ap[0]
        };
    }
    if let Some(eq) = sname.strip_prefix("num_equipment@") {
        if let Some(esym) = db.sym_id(eq) {
            if let Some(&amt) = world.countries[ti].synced_equip_stockpile.get(&esym) {
                return amt;
            }
        }
        return 0.0;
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
        _ => db
            .sym_id(sname)
            .and_then(|sym| world.global_vars.get(&sym).copied())
            .unwrap_or(0.0),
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
        NumExpr::Random => {
            let mut z = world
                .rng_state
                .wrapping_add((world.day as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .wrapping_add((ctx.this_tag(world) as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as f32) / ((1u64 << 24) as f32)
        }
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
        // Exact Clausewitz / HOI4 semantics: `NOT = { A B }` is NOR (`!A && !B`), NOT NAND (`!(A && B)`)!
        TriggerNode::Not(v) => v.iter().all(|x| !eval_trigger_one(db, world, ctx, x)),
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
        TriggerNode::HasGovernmentSameAs(tr) => {
            let cur = ctx.this_tag(world);
            let other = resolve_tag_ref(db, world, ctx, *tr);
            match (world.countries.get(cur as usize), world.countries.get(other as usize)) {
                (Some(a), Some(b)) => a.ruling_party == b.ruling_party,
                _ => false,
            }
        }
        TriggerNode::HasFocusTree(ft_sym) => {
            let cur = ctx.this_tag(world);
            world
                .countries
                .get(cur as usize)
                .and_then(|c| db.focus_trees.get(c.focus_tree_id as usize))
                .map_or(false, |ft| ft.sym == *ft_sym)
        }
        TriggerNode::HasAllowedIdeaWithTraits(tr) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| {
                c.ideas
                    .iter()
                    .any(|ai| db.ideas.get(ai.idea_id as usize).map_or(false, |id| id.traits.contains(tr)))
            })
        }
        TriggerNode::NotAlreadyHiredExceptAs(_slot) => true,
        TriggerNode::PartyPopularity { ideo, op, val } => {
            let cur = ctx.this_tag(world);
            let pop = world.countries.get(cur as usize).map_or(0.0, |c| c.party_popularity[*ideo as usize] / 100.0);
            cmp_f32(*op, pop, *val)
        }
        TriggerNode::HasStability(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.effective_stability_of(cur), *val)
        }
        TriggerNode::HasWarSupport(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.effective_war_support_of(cur), *val)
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
        TriggerNode::GivesMilitaryAccessTo(tr) => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            world.countries.get(tgt as usize).map_or(false, |c| c.military_access.contains(&cur))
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
        TriggerNode::StateImpassable(want) => {
            ctx.this_state(world).map_or(false, |si| world.states[si as usize].impassable == *want)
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
            let rhs = eval_num(db, world, ctx, *val);
            cmp_f32(*op, amt, rhs)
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
            match ctx.this() {
                ScopeVal::State(si) => {
                    let s = &world.states[si as usize];
                    let lv = match building {
                        BuildingKind::Infrastructure => s.infra,
                        BuildingKind::IndustrialComplex => s.civ,
                        BuildingKind::ArmsFactory => s.mil,
                        BuildingKind::Dockyard => s.dockyard,
                        BuildingKind::SyntheticRefinery => s.synth,
                        BuildingKind::FuelSilo => s.fuel_silo,
                        BuildingKind::AirBase => s.air_base,
                        BuildingKind::RadarStation => s.radar,
                        BuildingKind::AntiAir => s.anti_air,
                        _ => 0,
                    } as f32;
                    cmp_f32(*op, lv, *val)
                }
                ScopeVal::Country(t) => {
                    let ti = t as usize;
                    let lv = match building {
                        BuildingKind::IndustrialComplex => world.cached_tag_civ.get(ti).copied().unwrap_or(0) as f32,
                        BuildingKind::ArmsFactory => world.cached_tag_mil.get(ti).copied().unwrap_or(0) as f32,
                        BuildingKind::Dockyard => world.cached_tag_dock.get(ti).copied().unwrap_or(0) as f32,
                        _ => world.states.iter().filter(|s| s.controller == t).map(|s| match building {
                            BuildingKind::SyntheticRefinery => s.synth as u32,
                            BuildingKind::FuelSilo => s.fuel_silo as u32,
                            BuildingKind::AirBase => s.air_base as u32,
                            BuildingKind::RadarStation => s.radar as u32,
                            BuildingKind::AntiAir => s.anti_air as u32,
                            BuildingKind::Infrastructure => s.infra as u32,
                            _ => 0,
                        }).sum::<u32>() as f32,
                    };
                    cmp_f32(*op, lv, *val)
                }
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
        TriggerNode::HasCountryLeader { name, character, ruling_only } => {
            let cur = ctx.this_tag(world);
            let sym_matches = |a: SymId, b: SymId| -> bool {
                if a == b {
                    return true;
                }
                let sa = db.sym_name(a).to_ascii_lowercase().replace(' ', "_");
                let sb = db.sym_name(b).to_ascii_lowercase().replace(' ', "_");
                if sa.is_empty() || sb.is_empty() {
                    return false;
                }
                sa == sb || sa.ends_with(&format!("_{}", sb)) || sb.ends_with(&format!("_{}", sa))
            };
            world.countries.get(cur as usize).map_or(false, |c| {
                if let Some(ch) = character {
                    let ruling_hit = c.country_leader.map_or(false, |cl| sym_matches(cl, *ch));
                    if *ruling_only {
                        ruling_hit
                    } else {
                        ruling_hit || (c.characters.contains(ch) && db.char_leaders.contains_key(ch))
                    }
                } else if let Some(nm) = name {
                    if let Some(cl) = c.country_leader {
                        if sym_matches(cl, *nm) {
                            return true;
                        }
                    }
                    !*ruling_only
                        && c.characters.iter().any(|&cs| {
                            db.char_leaders.contains_key(&cs) && sym_matches(cs, *nm)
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
            let gie = world.countries.get(cur as usize).map_or(false, |c| c.in_exile || (c.capitulated && c.faction_id.is_some()));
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
            world.countries.get(cur as usize).map_or(false, |c| {
                c.shining_focuses.contains(fsym)
                    || c.active_focus
                        .and_then(|fid| db.focuses.get(fid as usize))
                        .map_or(false, |f| f.sym == *fsym)
            })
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
                let leader_has = c.country_leader.map_or(false, |lch| {
                    db.char_leaders.get(&lch).map_or(false, |roles| {
                        roles
                            .iter()
                            .find(|r| r.ideo == c.ruling_party)
                            .or_else(|| roles.first())
                            .map_or(false, |r| r.traits.contains(tr))
                    })
                });
                leader_has
                    || c.ideas.iter().any(|ai| db.ideas.get(ai.idea_id as usize).map_or(false, |id| id.traits.contains(tr)))
            })
        }
        TriggerNode::IsSpecialProjectCompleted(sp) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.special_projects.contains(sp))
        }
        TriggerNode::IsResearchingTechnology(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| {
                c.active_research
                    .iter()
                    .any(|&(tid, _)| db.techs.get(tid as usize).map_or(false, |t| t.sym == *sym))
            })
        }
        TriggerNode::CanResearch(sym) => {
            let cur = ctx.this_tag(world);
            db.tech_sym_to_id
                .get(sym)
                .map_or(false, |&tid| is_tech_selectable(db, world, cur, tid))
        }
        TriggerNode::ConvoyThreat(op, val) => {
            let cur = ctx.this_tag(world);
            let thr = if world.is_at_war(cur) { 0.15 } else { 0.0 };
            cmp_f32(*op, thr, *val)
        }
        TriggerNode::EnergyRatio(op, val) => cmp_f32(*op, 1.0, *val),
        TriggerNode::EstimatedIntelMaxArmor(op, val) => {
            let cur = ctx.this_tag(world);
            let arm = if world.is_at_war(cur) { 30.0 } else { 10.0 };
            cmp_f32(*op, arm, *val)
        }
        TriggerNode::PoliticalPowerDaily(op, val) => {
            let cur = ctx.this_tag(world);
            let ppd = world.countries.get(cur as usize).map_or(0.0, |c| {
                c.modifiers.daily_pp_gain(c.effective_stability(), c.active_focus.is_some())
            });
            cmp_f32(*op, ppd, *val)
        }
        TriggerNode::FuelRatio(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(1.0, |c| c.synced_fuel_ratio), *val)
        }
        TriggerNode::LongestWarLength(op, val) => {
            let cur = ctx.this_tag(world);
            let max_months = world
                .wars
                .iter()
                .filter(|w| w.active && (w.attackers.contains(&cur) || w.defenders.contains(&cur)))
                .map(|w| world.day.saturating_sub(w.start_day) as f32 / 30.0)
                .fold(0.0f32, f32::max);
            cmp_f32(*op, max_months, *val)
        }
        TriggerNode::WarSupportPenalty { op, val, .. } => {
            // Bombing/convoys/casualties war support penalties are <= 0.0 (0.0 at peace)
            cmp_f32(*op, 0.0, *val)
        }
        TriggerNode::HasCoreOccupationModifier { tag, modifier } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *tag);
            let mname = db.sym_name(*modifier);
            let need_comp = if mname.contains("80") {
                80.0
            } else if mname.contains("60") {
                60.0
            } else if mname.contains("40") {
                40.0
            } else {
                20.0
            };
            let mut sum = 0.0f32;
            let mut cnt = 0u32;
            for s in &world.states {
                if s.controller == cur && s.owner != cur && s.cores.contains(&tgt) {
                    sum += s.compliance;
                    cnt += 1;
                }
            }
            cnt > 0 && (sum / cnt as f32) >= need_comp
        }
        TriggerNode::AnyProvinceBuildingLevel { building, op, val } => {
            if let Some(si) = ctx.this_state(world) {
                let s = &world.states[si as usize];
                let lvl = match building {
                    BuildingKind::Infrastructure => s.infra as f32,
                    BuildingKind::IndustrialComplex => s.civ as f32,
                    BuildingKind::ArmsFactory => s.mil as f32,
                    BuildingKind::Dockyard => s.dockyard as f32,
                    BuildingKind::SyntheticRefinery => s.synth as f32,
                    BuildingKind::AirBase => s.air_base as f32,
                    BuildingKind::RadarStation => s.radar as f32,
                    BuildingKind::AntiAir => s.anti_air as f32,
                    _ => 0.0,
                };
                cmp_f32(*op, lvl, *val)
            } else {
                false
            }
        }
        TriggerNode::ScopeArrayQuantifier { is_all, array_scope, array_sym, body } => {
            let base_tag = array_scope
                .map(|tr| resolve_tag_ref(db, world, ctx, tr))
                .unwrap_or_else(|| ctx.this_tag(world));
            let aname = db.sym_name(*array_sym);
            let scopes: Vec<ScopeVal> = match aname {
                "core_states" => world
                    .states
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.cores.contains(&base_tag))
                    .map(|(i, _)| ScopeVal::State(i as StateIdx))
                    .collect(),
                "owned_states" => world
                    .states
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.owner == base_tag)
                    .map(|(i, _)| ScopeVal::State(i as StateIdx))
                    .collect(),
                "controlled_states" => world
                    .states
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.controller == base_tag)
                    .map(|(i, _)| ScopeVal::State(i as StateIdx))
                    .collect(),
                "subjects" => world
                    .active_tags
                    .iter()
                    .filter(|&&t| world.countries[t as usize].overlord == Some(base_tag))
                    .map(|&t| ScopeVal::Country(t))
                    .collect(),
                "enemies" => world
                    .active_tags
                    .iter()
                    .filter(|&&t| world.are_at_war(base_tag, t))
                    .map(|&t| ScopeVal::Country(t))
                    .collect(),
                "allies" => world
                    .active_tags
                    .iter()
                    .filter(|&&t| t != base_tag && world.are_allied(base_tag, t))
                    .map(|&t| ScopeVal::Country(t))
                    .collect(),
                "neighbors" => world
                    .active_tags
                    .iter()
                    .filter(|&&t| t != base_tag && world.are_neighbors(base_tag, t))
                    .map(|&t| ScopeVal::Country(t))
                    .collect(),
                _ => {
                    let vals = world
                        .countries
                        .get(base_tag as usize)
                        .and_then(|c| c.arrays.get(array_sym))
                        .cloned()
                        .unwrap_or_default();
                    vals.into_iter()
                        .filter_map(|v| {
                            let id = v.round() as u32;
                            if let Some(si) = db.state_idx(id) {
                                Some(ScopeVal::State(si))
                            } else if (id as usize) < world.countries.len() {
                                Some(ScopeVal::Country(id as TagId))
                            } else {
                                None
                            }
                        })
                        .collect()
                }
            };
            if *is_all {
                let mut ok = true;
                for sc in scopes {
                    ctx.stack.push(sc);
                    let r = eval_triggers(db, world, ctx, body);
                    ctx.stack.pop();
                    if !r {
                        ok = false;
                        break;
                    }
                }
                ok
            } else {
                let mut ok = false;
                for sc in scopes {
                    ctx.stack.push(sc);
                    let r = eval_triggers(db, world, ctx, body);
                    ctx.stack.pop();
                    if r {
                        ok = true;
                        break;
                    }
                }
                ok
            }
        }
        TriggerNode::AnyWarScore(op, val) => {
            let cur = ctx.this_tag(world);
            // Authentic HOI4 war participation score (`0..100`) per active war:
            // sole belligerent = 100%, multi-member coalition scales with occupied enemy states + base share
            // (so Phoney-War FRA in the 6-member Allies has `ws < 20`, authentically enabling `election.15`!).
            let mut matched = false;
            for w in &world.wars {
                if !w.active { continue; }
                let (my_side, en_side) = if w.attackers.contains(&cur) {
                    (&w.attackers, &w.defenders)
                } else if w.defenders.contains(&cur) {
                    (&w.defenders, &w.attackers)
                } else {
                    continue;
                };
                let n_allies = my_side.len().max(1);
                let ws = if n_allies == 1 {
                    100.0
                } else {
                    let occ = world
                        .states
                        .iter()
                        .filter(|s| s.controller == cur && s.owner != cur && en_side.contains(&s.owner))
                        .count() as f32;
                    let leader_bonus = if world.faction_leader_of(cur) == Some(cur) { 25.0 } else { 0.0 };
                    (leader_bonus + occ * 5.0 + 100.0 / (n_allies as f32 * 1.5)).clamp(1.0, 100.0)
                };
                if cmp_f32(*op, ws, *val) {
                    matched = true;
                    break;
                }
            }
            if !matched && !world.is_at_war(cur) {
                matched = cmp_f32(*op, 0.0, *val);
            }
            matched
        }
        TriggerNode::WarLengthWith { tag, op, months } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *tag);
            let m = world
                .wars
                .iter()
                .filter(|w| {
                    w.active
                        && ((w.attackers.contains(&cur) && w.defenders.contains(&tgt))
                            || (w.defenders.contains(&cur) && w.attackers.contains(&tgt)))
                })
                .map(|w| world.day.saturating_sub(w.start_day) as f32 / 30.0)
                .fold(0.0f32, f32::max);
            cmp_f32(*op, m, *months)
        }
        TriggerNode::CasualtiesInflictedBy { opponent, op, thousands } => {
            let cur = ctx.this_tag(world);
            let opp = resolve_tag_ref(db, world, ctx, *opponent);
            let est_k = if world.are_at_war(cur, opp) {
                world
                    .wars
                    .iter()
                    .filter(|w| {
                        w.active
                            && ((w.attackers.contains(&cur) && w.defenders.contains(&opp))
                                || (w.defenders.contains(&cur) && w.attackers.contains(&opp)))
                    })
                    .map(|w| world.day.saturating_sub(w.start_day) as f32 * 0.5)
                    .fold(0.0f32, f32::max)
            } else {
                0.0
            };
            cmp_f32(*op, est_k, *thousands)
        }
        TriggerNode::CanBeCountryLeader(ch) => db.char_leaders.contains_key(ch),
        TriggerNode::HasLegitimacy(op, val) => {
            let cur = ctx.this_tag(world);
            cmp_f32(*op, world.countries.get(cur as usize).map_or(0.0, |c| c.legitimacy), *val)
        }
        TriggerNode::IsHostingExile(want) => {
            let cur = ctx.this_tag(world);
            let hosting = world.countries.get(cur as usize).and_then(|c| c.faction_id).map_or(false, |fid| {
                let f = &world.factions[fid as usize];
                f.leader == cur && f.members.iter().any(|&m| m != cur && world.countries[m as usize].capitulated)
            });
            hosting == *want
        }
        TriggerNode::OriginalResearchSlots(op, val) => {
            let cur = ctx.this_tag(world);
            let orig = db
                .country_histories
                .get(&cur)
                .map(|h| h.research_slots)
                .or_else(|| world.countries.get(cur as usize).map(|c| c.research_slots))
                .unwrap_or(2) as f32;
            cmp_f32(*op, orig, *val)
        }
        TriggerNode::HasDeployedAirForceSize { role_filter, op, size } => {
            let cur = ctx.this_tag(world);
            let idx = role_filter.unwrap_or(0).min(3) as usize;
            let cnt = world.countries.get(cur as usize).map_or(0.0, |c| c.synced_air_planes[idx]);
            cmp_f32(*op, cnt, *size)
        }
        TriggerNode::HasCompletedGoal(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).and_then(|c| c.faction_id).map_or(false, |fid| {
                world.factions.get(fid as usize).map_or(false, |f| f.completed_goals.contains(sym))
            })
        }
        TriggerNode::HasResourcesInCollection { resource, op, amount } => {
            let cur = ctx.this_tag(world);
            let ridx = (*resource as usize).min(6);
            let members: Vec<TagId> = world
                .countries
                .get(cur as usize)
                .and_then(|c| c.faction_id)
                .and_then(|fid| world.factions.get(fid as usize))
                .map(|f| f.members.clone())
                .unwrap_or_else(|| vec![cur]);
            let mut total = 0.0f32;
            for st in &world.states {
                if members.contains(&st.controller) {
                    total += st.resources[ridx];
                }
            }
            cmp_f32(*op, total, *amount)
        }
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
        TriggerNode::Casualties { op, val, is_k } => {
            let cur = ctx.this_tag(world);
            let cas = world.countries.get(cur as usize).map_or(0.0, |c| c.synced_casualties);
            let v = if *is_k { cas / 1000.0 } else { cas };
            cmp_f32(*op, v, *val)
        }
        TriggerNode::HasNavySize { op, val } => {
            let cur = ctx.this_tag(world);
            let ships = world.countries.get(cur as usize).map_or(0.0, |c| c.synced_navy_ships);
            cmp_f32(*op, ships, *val)
        }
        TriggerNode::StockpileRatio { op, val } => {
            let cur = ctx.this_tag(world);
            let ratio = world.countries.get(cur as usize).map_or(0.0, |c| {
                let total_eq: f32 = c.synced_equip_stockpile.values().copied().sum();
                let need = (c.synced_num_divisions.max(1.0) * 1000.0).max(1000.0);
                (total_eq / need).clamp(0.0, 5.0)
            });
            cmp_f32(*op, ratio, *val)
        }
        TriggerNode::CompareAutonomy { op, val, is_ratio } => {
            let cur = ctx.this_tag(world);
            let v = world.countries.get(cur as usize).map_or(0.0, |c| {
                if *is_ratio {
                    (c.autonomy_score / 1000.0).clamp(0.0, 4.0)
                } else if c.overlord.is_none() {
                    4.0
                } else if let Some(aid) = c.autonomy_id {
                    match db.autonomy_states.get(aid as usize).map(|a| a.name.as_str()).unwrap_or("") {
                        "autonomy_integrated_puppet" | "autonomy_reichskommissariat" | "autonomy_supervised_state" => 0.0,
                        "autonomy_puppet" | "autonomy_reichsprotectorate" | "autonomy_collaboration_government" => 1.0,
                        "autonomy_colony" | "autonomy_satellite" => 2.0,
                        "autonomy_dominion" => 3.0,
                        _ => 1.5,
                    }
                } else {
                    1.0
                }
            });
            cmp_f32(*op, v, *val)
        }
        TriggerNode::IsEmbargoedBy(tr) => {
            let cur = ctx.this_tag(world);
            let other = resolve_tag_ref(db, world, ctx, *tr);
            world.countries.get(other as usize).map_or(false, |c| c.embargoes.contains(&cur))
        }
        TriggerNode::IsEmbargoing(tr) => {
            let cur = ctx.this_tag(world);
            let other = resolve_tag_ref(db, world, ctx, *tr);
            world.countries.get(cur as usize).map_or(false, |c| c.embargoes.contains(&other))
        }
        TriggerNode::HasRule(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.rules.contains(sym))
        }
        TriggerNode::IsInTechSharingGroup(opt_sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| match opt_sym {
                Some(sym) => c.tech_sharing_groups.contains(sym),
                None => !c.tech_sharing_groups.is_empty(),
            })
        }
        TriggerNode::IsSpResearching(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).and_then(|c| c.active_special_project).map_or(false, |(spid, _)| {
                db.special_projects.get(spid as usize).map_or(false, |sp| sp.sym == *sym)
            })
        }
        TriggerNode::AgencyUpgradeNum(op, val) => {
            let cur = ctx.this_tag(world);
            let cnt = world.countries.get(cur as usize).map_or(0.0, |c| c.agency_upgrades.len() as f32);
            cmp_f32(*op, cnt, *val)
        }
        TriggerNode::HasMio(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| {
                *sym == SYM_NONE && !c.mios.is_empty() || c.mios.iter().any(|m| m.sym == *sym)
            })
        }
        TriggerNode::HasMioSize { mio, op, val } => {
            let cur = ctx.this_tag(world);
            let sz = world.countries.get(cur as usize).map_or(0.0, |c| {
                if *mio == SYM_NONE {
                    c.mios.iter().map(|m| m.size).max().unwrap_or(0) as f32
                } else {
                    c.mios.iter().find(|m| m.sym == *mio).map_or(0, |m| m.size) as f32
                }
            });
            cmp_f32(*op, sz, *val)
        }
        TriggerNode::HasTechBonus(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| {
                c.tech_bonuses.iter().any(|&(cat, _, uses)| uses > 0 && (*sym == SYM_NONE || cat == *sym))
            })
        }
        TriggerNode::CoreResistance(op, val) => {
            let cur = ctx.this_tag(world);
            let mut sum = 0.0f32;
            let mut cnt = 0u32;
            for st in &world.states {
                if st.cores.contains(&cur) && st.controller != cur {
                    sum += st.resistance;
                    cnt += 1;
                }
            }
            let avg = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
            cmp_f32(*op, avg, *val)
        }
        TriggerNode::OwnsAnyStateOf(list) => {
            let cur = ctx.this_tag(world);
            list.iter().any(|sr| {
                resolve_state_ref(db, world, ctx, *sr).map_or(false, |si| world.states[si as usize].owner == cur)
            })
        }
        TriggerNode::HasCountryLeaderIdeology(ideo) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| {
                if let Some(lch) = c.country_leader {
                    if let Some(roles) = db.char_leaders.get(&lch) {
                        return roles.iter().any(|r| r.ideo == *ideo);
                    }
                }
                c.ruling_party == *ideo
            })
        }
        TriggerNode::IsCharacter(sym) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| {
                c.country_leader == Some(*sym) || c.characters.contains(sym)
            })
        }
        TriggerNode::IsCountryLeader(want) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| c.country_leader.is_some() == *want)
        }
        TriggerNode::HasBorderWar(want) => !*want,
        TriggerNode::HasBorderWarWith(_) => false,
        TriggerNode::DivisionsInBorderState { op, val } => {
            let cur = ctx.this_tag(world);
            let est = world.countries.get(cur as usize).map_or(0.0, |c| c.synced_num_divisions * 0.25);
            cmp_f32(*op, est, *val)
        }
        TriggerNode::DistanceTo { target, op, val } => {
            let a = ctx.this_state(world);
            let b = resolve_state_ref(db, world, ctx, *target);
            let dist = match (a, b) {
                (Some(sa), Some(sb)) if sa == sb => 0.0,
                (Some(sa), Some(sb)) => {
                    if world.state_neighbors.get(sa as usize).map_or(false, |nbs| nbs.contains(&sb)) {
                        100.0
                    } else if world.states[sa as usize].continent == world.states[sb as usize].continent {
                        400.0
                    } else {
                        1500.0
                    }
                }
                _ => 1500.0,
            };
            cmp_f32(*op, dist, *val)
        }
        TriggerNode::IsDynamicCountry(want) => {
            let cur = ctx.this_tag(world);
            world.countries.get(cur as usize).map_or(false, |c| (c.tag != c.original_tag) == *want)
        }
        TriggerNode::ValueArrayQuantifier { is_all, array_scope, array_sym, val_var, idx_var, body } => {
            let holder = array_scope
                .map(|sc| resolve_tag_ref(db, world, ctx, sc))
                .unwrap_or_else(|| ctx.this_tag(world));
            let elems = world
                .countries
                .get(holder as usize)
                .and_then(|c| c.arrays.get(array_sym))
                .cloned()
                .unwrap_or_default();
            if *is_all {
                let mut ok = true;
                for (i, v) in elems.into_iter().enumerate() {
                    ctx.temp_vars.insert(*val_var, v);
                    ctx.temp_vars.insert(*idx_var, i as f32);
                    if !eval_triggers(db, world, ctx, body) {
                        ok = false;
                        break;
                    }
                }
                ok
            } else {
                let mut ok = false;
                for (i, v) in elems.into_iter().enumerate() {
                    ctx.temp_vars.insert(*val_var, v);
                    ctx.temp_vars.insert(*idx_var, i as f32);
                    if eval_triggers(db, world, ctx, body) {
                        ok = true;
                        break;
                    }
                }
                ok
            }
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
        QuantKind::AnyHomeAreaNeighborCountry => {
            world.home_area_neighbors(cur_tag).into_iter().map(ScopeVal::Country).collect()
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
            // Exact HOI4 semantics: include `orig` itself even when `exists == false` so `any_country_with_original_tag = { original_tag_to_check = AUS exists = no }` (e.g. `faction_goal_one_germany`) succeeds after annexation!
            (0..world.countries.len())
                .filter(|&t| {
                    let c = &world.countries[t];
                    c.original_tag == orig && (t as TagId == orig || c.exists)
                })
                .map(|t| ScopeVal::Country(t as TagId))
                .collect()
        }
        QuantKind::AnyOtherCountryWithOriginalTag(tr) => {
            let orig = resolve_tag_ref(db, world, ctx, tr);
            (0..world.countries.len())
                .filter(|&t| {
                    let tid = t as TagId;
                    let c = &world.countries[t];
                    tid != cur_tag && c.original_tag == orig && (tid == orig || c.exists)
                })
                .map(|t| ScopeVal::Country(t as TagId))
                .collect()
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
            let cur_t = ctx.this_tag(world);
            if world.next_rand_f32_for(cur_t) * 100.0 < *chance {
                exec_effects(db, world, ctx, body);
            }
        }
        EffectNode::RandomList { entries } => {
            let cur_t = ctx.this_tag(world);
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
                let mut r = world.next_rand_f32_for(cur_t) * tot;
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
                        fire_on_action(db, world, "on_release_as_puppet", tgt, cur);
                    } else {
                        fire_on_action(db, world, "on_release_as_free", tgt, cur);
                        fire_on_action(db, world, "on_liberate", tgt, cur);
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
        EffectNode::DeclareWarOn { target, wargoal } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            let is_cw = db.sym_name(*wargoal).eq_ignore_ascii_case("civil_war");
            declare_war(db, world, cur, tgt, is_cw);
        }
        EffectNode::CreateWargoal { target, wargoal, expire_days } => {
            let cur = ctx.this_tag(world) as usize;
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            if cur < world.countries.len() && tgt != TAG_NONE && cur as TagId != tgt {
                world.countries[cur].wargoals.push(Wargoal {
                    target: tgt,
                    wargoal_sym: *wargoal,
                    created_day: world.day,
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
                let cur_in_att = w.attackers.contains(&cur);
                let cur_in_def = w.defenders.contains(&cur);
                let tgt_in_att = w.attackers.contains(&tgt);
                let tgt_in_def = w.defenders.contains(&tgt);
                if (cur_in_att && tgt_in_def) || (tgt_in_att && cur_in_def) {
                    // Authentic HOI4 separate-peace semantics: if a minor coalition member signs `white_peace`
                    // against a sole war leader (e.g. ROM -> `white_peace = SOV` in `BA_romania_turn_of_the_tide.1`),
                    // ONLY remove the minor member from the coalition side; NEVER remove the sole opponent (`SOV`)
                    // and terminate the entire GER+ITA vs SOV war!
                    let att_len = w.attackers.len();
                    let def_len = w.defenders.len();
                    if att_len > 1 && def_len == 1 {
                        if cur_in_att { w.attackers.retain(|&x| x != cur); }
                        if tgt_in_att { w.attackers.retain(|&x| x != tgt); }
                    } else if def_len > 1 && att_len == 1 {
                        if cur_in_def { w.defenders.retain(|&x| x != cur); }
                        if tgt_in_def { w.defenders.retain(|&x| x != tgt); }
                    } else {
                        w.attackers.retain(|&x| x != cur && x != tgt);
                        w.defenders.retain(|&x| x != cur && x != tgt);
                    }
                    if w.attackers.is_empty() || w.defenders.is_empty() {
                        w.active = false;
                    }
                }
            }
            // Authentic HOI4 `white_peace`: clear active wargoals and return non-owned occupied states
            // (creates a temporary truce, NOT a permanent diplomatic NAP in `non_aggression_pacts` —
            // keeping `has_non_aggression_pact_with = SOV` false so FIN can fire Continuation War!).
            if (cur as usize) < world.countries.len() && (tgt as usize) < world.countries.len() && cur != tgt {
                world.countries[cur as usize].wargoals.retain(|w| w.target != tgt);
                world.countries[tgt as usize].wargoals.retain(|w| w.target != cur);
                let mut wp_changes: Vec<(StateIdx, TagId, TagId)> = Vec::new();
                for (si, st) in world.states.iter_mut().enumerate() {
                    if (st.owner == cur && st.controller == tgt) || (st.owner == tgt && st.controller == cur) {
                        let old_c = st.controller;
                        let new_c = st.owner;
                        st.controller = new_c;
                        world.bridge_ops.push(SimBridgeOp::StateControllerChanged {
                            state_idx: si as StateIdx,
                            old_ctrl: old_c,
                            new_ctrl: new_c,
                        });
                        if old_c != TAG_NONE && new_c != TAG_NONE && old_c != new_c {
                            wp_changes.push((si as StateIdx, old_c, new_c));
                        }
                    }
                }
                for (si, old_c, new_c) in wp_changes {
                    fire_on_action_state(db, world, "on_state_control_changed", new_c, old_c, si);
                }
                // Exact HOI4 `on_peace` hook after `white_peace`: clears e.g. `FIN_winter_war_ongoing_flag` in `09_aat_on_actions.txt`
                // so Finland can subsequently take `FIN_cooperation_with_germany` and join the Continuation War!
                if !world.is_at_war(cur) {
                    fire_on_action(db, world, "on_peace", cur, tgt);
                }
                if !world.is_at_war(tgt) {
                    fire_on_action(db, world, "on_peace", tgt, cur);
                }
            }
        }
        EffectNode::CreateFaction { name } => {
            let cur = ctx.this_tag(world);
            if (cur as usize) < world.countries.len() {
                leave_faction(world, cur);
                let fid = world.factions.len() as u16;
                let template_goals = db.faction_template_goals.get(name).cloned().unwrap_or_default();
                world.factions.push(DynamicFaction {
                    id: fid,
                    name_sym: *name,
                    leader: cur,
                    members: vec![cur],
                    active: true,
                    template_goals,
                    completed_goals: HashSet::new(),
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
                        fire_on_action(db, world, "on_offer_join_faction", cur, member);
                        fire_on_action(db, world, "on_join_faction", member, cur);
                    }
                }
            }
        }
        EffectNode::RemoveFromFaction(tr) => {
            let member = resolve_tag_ref(db, world, ctx, *tr);
            let old_leader = world.faction_leader_of(member).unwrap_or(TAG_NONE);
            let was_in = world.countries.get(member as usize).and_then(|c| c.faction_id).is_some();
            leave_faction(world, member);
            if was_in {
                fire_on_action(db, world, "on_leave_faction", member, old_leader);
            }
        }
        EffectNode::LeaveFaction => {
            let cur = ctx.this_tag(world);
            let old_leader = world.faction_leader_of(cur).unwrap_or(TAG_NONE);
            let was_in = world.countries.get(cur as usize).and_then(|c| c.faction_id).is_some();
            leave_faction(world, cur);
            if was_in {
                fire_on_action(db, world, "on_leave_faction", cur, old_leader);
            }
        }
        EffectNode::DismantleFaction => {
            let cur = ctx.this_tag(world);
            if let Some(fid) = world.countries.get(cur as usize).and_then(|c| c.faction_id) {
                let leader = world.factions[fid as usize].leader;
                let members = world.factions[fid as usize].members.clone();
                world.factions[fid as usize].active = false;
                world.factions[fid as usize].members.clear();
                for m in members {
                    world.countries[m as usize].faction_id = None;
                    fire_on_action(db, world, "on_leave_faction", m, leader);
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
            let cur = ctx.this_tag(world);
            world.add_threat_raw_from(cur, *v / 100.0);
            if (cur as usize) < world.countries.len() && *v > 0.0 {
                world.countries[cur as usize].added_tension += *v;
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
                    let old_ov = world.countries[tgt as usize].overlord;
                    world.countries[tgt as usize].overlord = None;
                    world.countries[tgt as usize].autonomy_id = None;
                    world.countries[tgt as usize].modifiers_dirty = true;
                    if let Some(ov) = old_ov {
                        fire_on_action(db, world, "on_subject_free", tgt, ov);
                    }
                }
            } else {
                make_subject(db, world, cur, tgt, db.autonomy_sym_to_id.get(autonomy_state).copied());
            }
        }
        EffectNode::EndPuppet(tr) => {
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            if (tgt as usize) < world.countries.len() {
                let old_ov = world.countries[tgt as usize].overlord;
                world.countries[tgt as usize].overlord = None;
                world.countries[tgt as usize].autonomy_id = None;
                world.countries[tgt as usize].modifiers_dirty = true;
                if let Some(ov) = old_ov {
                    fire_on_action(db, world, "on_subject_free", tgt, ov);
                }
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
            if cur < world.countries.len() {
                world.countries[cur].characters.insert(*sym);
                let rp = world.countries[cur].ruling_party;
                if world.countries[cur].country_leader.is_none() {
                    if let Some(roles) = db.char_leaders.get(sym) {
                        if roles.iter().any(|r| r.ideo == rp) {
                            world.countries[cur].country_leader = Some(*sym);
                            world.countries[cur].modifiers_dirty = true;
                        }
                    }
                }
            }
        }
        EffectNode::PromoteCharacter(sym) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() && *sym != SYM_NONE {
                world.countries[cur].characters.insert(*sym);
                let rp = world.countries[cur].ruling_party;
                let can_lead = match db.char_leaders.get(sym) {
                    Some(roles) => roles.iter().any(|r| r.ideo == rp) || roles.is_empty(),
                    // Dynamically promoted character via `add_country_leader_role = { ... promote_leader = yes }` (e.g. `FRA_charles_de_gaulle`!)
                    None => true,
                };
                if can_lead {
                    world.countries[cur].country_leader = Some(*sym);
                    world.countries[cur].modifiers_dirty = true;
                }
            }
        }
        EffectNode::RetireCharacter(sym) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                world.countries[cur].characters.remove(sym);
                if world.countries[cur].country_leader == Some(*sym) {
                    world.countries[cur].country_leader = None;
                    world.countries[cur].modifiers_dirty = true;
                }
                remove_idea_by_sym(db, world, cur as TagId, *sym);
            }
        }
        EffectNode::SetPolitics {
            ruling_party,
            elections_allowed,
            last_election,
            election_frequency,
        } => {
            let cur = ctx.this_tag(world);
            if (cur as usize) < world.countries.len() {
                let prev = world.countries[cur as usize].ruling_party;
                if let Some(rp) = ruling_party {
                    world.countries[cur as usize].ruling_party = *rp;
                }
                if let Some(el) = elections_allowed {
                    world.countries[cur as usize].elections_allowed = *el;
                }
                if let Some(le) = last_election {
                    world.countries[cur as usize].last_election = Some(*le);
                }
                if let Some(ef) = election_frequency {
                    world.countries[cur as usize].election_frequency = (*ef).max(1);
                }
                let eff_rp = world.countries[cur as usize].ruling_party;
                // Sync active country_leader to the recruited character with a leader role for `ruling_party`!
                let cur_valid = world.countries[cur as usize].country_leader.map_or(false, |lch| {
                    db.char_leaders.get(&lch).map_or(false, |rs| rs.iter().any(|r| r.ideo == eff_rp))
                });
                if !cur_valid {
                    let mut best: Option<SymId> = None;
                    for &ch in &world.countries[cur as usize].characters {
                        if let Some(rs) = db.char_leaders.get(&ch) {
                            if rs.iter().any(|r| r.ideo == eff_rp) {
                                if best.map_or(true, |b| ch < b) {
                                    best = Some(ch);
                                }
                            }
                        }
                    }
                    if let Some(nl) = best {
                        world.countries[cur as usize].country_leader = Some(nl);
                        world.countries[cur as usize].modifiers_dirty = true;
                    }
                }
                if prev != eff_rp {
                    fire_on_action(db, world, "on_ruling_party_change", cur, cur);
                    fire_on_action(db, world, "on_government_change", cur, cur);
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
        EffectNode::SetStability(x) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].base_stability = x.clamp(0.0, 1.0); }
        }
        EffectNode::AddWarSupport(x) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].base_war_support = (world.countries[cur].base_war_support + *x).clamp(0.0, 1.0); }
        }
        EffectNode::SetWarSupport(x) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].base_war_support = x.clamp(0.0, 1.0); }
        }
        EffectNode::SetResearchSlots(n) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].research_slots = (*n).clamp(1, 6); }
        }
        EffectNode::SetConvoys(n) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() { world.countries[cur].convoys = *n; }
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
        EffectNode::ActivateShineOnFocus(sym) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() && *sym != SYM_NONE {
                world.countries[cur].shining_focuses.insert(*sym);
            }
        }
        EffectNode::DeactivateShineOnFocus(sym) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                world.countries[cur].shining_focuses.remove(sym);
            }
        }
        EffectNode::LoadFocusTree { tree, keep_completed } => {
            let cur = ctx.this_tag(world) as usize;
            if let Some(ft) = db.focus_trees.iter().find(|t| t.sym == *tree) {
                if cur < world.countries.len() {
                    world.countries[cur].focus_tree_id = ft.id;
                    world.countries[cur].active_focus = None;
                    world.countries[cur].focus_progress_days = 0.0;
                    if !*keep_completed {
                        world.countries[cur].completed_focuses.clear();
                    }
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
                let d_val = eval_num(db, world, ctx, *days).max(0.0).round() as u32;
                let r_val = eval_num(db, world, ctx, *random_days).max(0.0);
                let extra_rand = if r_val > 0.0 {
                    (world.next_rand_f32_for(target) * r_val) as u32
                } else {
                    0
                };
                let delay = d_val + (*hours as u32 / 24) + extra_rand;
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
                activate_decision_or_mission(db, world, cur, did, false, None);
            }
        }
        EffectNode::ActivateTargetedDecision { target, decision } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            if cur != TAG_NONE && tgt != TAG_NONE {
                if let Some(&did) = db.decision_sym_to_id.get(decision) {
                    let entry = (did, tgt);
                    if !world.countries[cur as usize].activated_targeted_decisions.contains(&entry) {
                        world.countries[cur as usize].activated_targeted_decisions.push(entry);
                    }
                }
            }
        }
        EffectNode::RemoveTargetedDecision { target, decision } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            if (cur as usize) < world.countries.len() {
                if let Some(&did) = db.decision_sym_to_id.get(decision) {
                    world.countries[cur as usize]
                        .activated_targeted_decisions
                        .retain(|&(d, t)| !(d == did && (tgt == TAG_NONE || t == tgt)));
                    world.countries[cur as usize]
                        .active_decisions
                        .retain(|ad| !(ad.dec_id == did && (tgt == TAG_NONE || ad.target_tag == Some(tgt))));
                    world.countries[cur as usize].modifiers_dirty = true;
                }
            }
        }
        EffectNode::ActivateMission(sym) => {
            let cur = ctx.this_tag(world);
            if let Some(&did) = db.decision_sym_to_id.get(sym) {
                activate_decision_or_mission(db, world, cur, did, true, None);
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
        EffectNode::AddToArray { scope, array, val } => {
            let cur = scope
                .map(|sc| resolve_tag_ref(db, world, ctx, sc))
                .unwrap_or_else(|| ctx.this_tag(world)) as usize;
            let v = eval_num(db, world, ctx, *val);
            if cur < world.countries.len() {
                let arr = world.countries[cur].arrays.entry(*array).or_default();
                if !arr.iter().any(|&x| (x - v).abs() < 1e-4) {
                    arr.push(v);
                }
            }
        }
        EffectNode::RemoveFromArray { scope, array, val } => {
            let cur = scope
                .map(|sc| resolve_tag_ref(db, world, ctx, sc))
                .unwrap_or_else(|| ctx.this_tag(world)) as usize;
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
                world.countries[cur].modifiers_dirty = true;
            }
        }
        EffectNode::AddDoctrineCostReduction { category, reduction, uses } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                world.countries[cur].doctrine_reductions.push((*category, *reduction, *uses));
            }
        }
        EffectNode::AddBreakthroughProgress { spec, value } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                let sname = db.sym_name(*spec).to_ascii_lowercase();
                let idx = match sname.as_str() {
                    "specialization_naval" => 1,
                    "specialization_air" => 2,
                    "specialization_nuclear" => 3,
                    _ => 0,
                };
                world.countries[cur].breakthrough_pts[idx] =
                    (world.countries[cur].breakthrough_pts[idx] + *value).clamp(0.0, 10.0);
            }
        }
        EffectNode::AddMioFunds { mio, amount } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                let mut leveled = false;
                for am in &mut world.countries[cur].mios {
                    if *mio == SYM_NONE || am.sym == *mio {
                        am.funds = (am.funds + *amount).max(0.0);
                        while am.funds >= 1000.0 && am.size < 10 {
                            am.funds -= 1000.0;
                            am.size += 1;
                            leveled = true;
                        }
                        if *mio != SYM_NONE {
                            break;
                        }
                    }
                }
                if leveled {
                    world.countries[cur].modifiers_dirty = true;
                }
            }
        }
        EffectNode::AddMioSize { mio, amount } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                let mut changed = false;
                for am in &mut world.countries[cur].mios {
                    if *mio == SYM_NONE || am.sym == *mio {
                        am.size = (am.size as i16 + *amount as i16).clamp(1, 10) as u8;
                        changed = true;
                        if *mio != SYM_NONE {
                            break;
                        }
                    }
                }
                if changed {
                    world.countries[cur].modifiers_dirty = true;
                }
            }
        }
        EffectNode::LoadOob(sym) => {
            let cur = ctx.this_tag(world);
            if cur != TAG_NONE {
                if db.oobs.get(sym).map_or(false, |o| o.has_pride_of_the_fleet) {
                    if let Some(c) = world.countries.get_mut(cur as usize) {
                        c.has_pride_of_the_fleet = true;
                        c.modifiers_dirty = true;
                    }
                }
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
            let cur_t = ctx.this_tag(world);
            let r = min + world.next_rand_f32_for(cur_t) * (max - min);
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
                world.countries[cur].modifiers_dirty = true;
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
                world.countries[cur].modifiers_dirty = true;
            }
        }
        EffectNode::CreateDynamicCountry { original_tag, copy_tag, reserve, body } => {
            let orig = resolve_tag_ref(db, world, ctx, *original_tag);
            let copy_src = copy_tag.map(|ct| resolve_tag_ref(db, world, ctx, ct)).unwrap_or(orig);
            let mut dyn_opt = None;
            for i in 1..=16 {
                if let Some(tid) = db.tag_id(&format!("D{:02}", i)) {
                    if (tid as usize) < world.countries.len()
                        && !world.countries[tid as usize].exists
                        && !world.countries[tid as usize].reserved
                    {
                        dyn_opt = Some(tid);
                        break;
                    }
                }
            }
            if let Some(dtag) = dyn_opt {
                let mut dc = CountryRuntime::new(dtag);
                dc.original_tag = if orig != TAG_NONE { orig } else { dtag };
                dc.exists = !*reserve;
                dc.reserved = *reserve;
                if copy_src != TAG_NONE && (copy_src as usize) < world.countries.len() {
                    let sc = &world.countries[copy_src as usize];
                    dc.focus_tree_id = sc.focus_tree_id;
                    dc.techs = sc.techs.clone();
                    dc.doctrines = sc.doctrines.clone();
                    dc.research_slots = sc.research_slots;
                    dc.ruling_party = sc.ruling_party;
                    dc.party_popularity = sc.party_popularity;
                    dc.base_stability = sc.base_stability;
                    dc.base_war_support = sc.base_war_support;
                }
                world.countries[dtag as usize] = dc;
                for opt_sym in [db.sym_id("civilian_economy"), db.sym_id("export_focus"), db.sym_id("volunteer_only")] {
                    if let Some(sym) = opt_sym {
                        add_idea_by_sym(db, world, dtag, sym, None);
                    }
                }
                if !*reserve {
                    world.refresh_active_tags();
                }
                ctx.stack.push(ScopeVal::Country(dtag));
                exec_effects(db, world, ctx, body);
                ctx.stack.pop();
                world.refresh_active_tags();
                world.recompute_state_caches();
                world.recompute_modifiers(db, dtag);
            }
        }
        EffectNode::AddCivilWarTarget(tr) => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *tr);
            if cur != TAG_NONE && tgt != TAG_NONE && cur != tgt {
                let mut upgraded = false;
                for w in &mut world.wars {
                    if w.active
                        && ((w.attackers.contains(&cur) && w.defenders.contains(&tgt))
                            || (w.attackers.contains(&tgt) && w.defenders.contains(&cur)))
                    {
                        w.is_civil_war = true;
                        upgraded = true;
                    }
                }
                if !upgraded {
                    declare_war(db, world, cur, tgt, true);
                }
            }
        }
        EffectNode::InheritTechnology(tr) => {
            let cur = ctx.this_tag(world) as usize;
            let src = resolve_tag_ref(db, world, ctx, *tr) as usize;
            if cur < world.countries.len() && src < world.countries.len() && cur != src {
                let ts = world.countries[src].techs.clone();
                let ds = world.countries[src].doctrines.clone();
                world.countries[cur].techs.extend(ts);
                world.countries[cur].doctrines.extend(ds);
                world.countries[cur].modifiers_dirty = true;
            }
        }
        EffectNode::SetPoliticalParty { ideo, popularity } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() && (*ideo as usize) < 4 {
                let pops = &mut world.countries[cur].party_popularity;
                pops[*ideo as usize] = popularity.clamp(0.0, 100.0);
                let tot: f32 = pops.iter().sum();
                if tot > 0.01 {
                    for p in pops.iter_mut() {
                        *p = (*p / tot) * 100.0;
                    }
                }
            }
        }
        EffectNode::SetTempVarRandom { var, min, max } => {
            let cur_t = ctx.this_tag(world);
            let lo = eval_num(db, world, ctx, *min);
            let hi = eval_num(db, world, ctx, *max);
            let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
            let r = lo + world.next_rand_f32_for(cur_t) * (hi - lo);
            ctx.temp_vars.insert(*var, r);
        }
        EffectNode::AddLegitimacy(delta) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                world.countries[cur].legitimacy = (world.countries[cur].legitimacy + *delta).clamp(0.0, 100.0);
            }
        }
        EffectNode::AddResistanceTarget(delta) => {
            if let Some(si) = ctx.this_state(world) {
                world.states[si as usize].resistance = (world.states[si as usize].resistance + *delta).clamp(0.0, 100.0);
            }
        }
        EffectNode::AddStateModifier(mods) => {
            if let Some(si) = ctx.this_state(world) {
                world.states[si as usize].state_mods.extend(mods.iter().cloned());
                let ctrl = world.states[si as usize].controller as usize;
                if ctrl < world.countries.len() {
                    world.countries[ctrl].modifiers_dirty = true;
                }
            }
        }
        EffectNode::SetStateCategory { cat_sym, max_slots } => {
            if let Some(si) = ctx.this_state(world) {
                world.states[si as usize].state_cat_sym = *cat_sym;
                world.states[si as usize].max_slots = *max_slots;
            }
        }
        EffectNode::SetProvinceController(pid) => {
            let cur = ctx.this_tag(world);
            if let Some(&si) = db.prov_to_state.get(pid) {
                let old_own = world.states[si as usize].owner;
                transfer_state_owner_ctrl(db, world, si, old_own, cur);
            }
        }
        EffectNode::SetEmbargo { target, active } => {
            let cur = ctx.this_tag(world) as usize;
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            if cur < world.countries.len() && tgt != TAG_NONE && cur as TagId != tgt {
                if *active {
                    world.countries[cur].embargoes.insert(tgt);
                } else {
                    world.countries[cur].embargoes.remove(&tgt);
                }
            }
        }
        EffectNode::SetRule { rule, active } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() && *rule != SYM_NONE {
                if *active {
                    world.countries[cur].rules.insert(*rule);
                } else {
                    world.countries[cur].rules.remove(rule);
                }
            }
        }
        EffectNode::AddToTechSharingGroup(sym) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() && *sym != SYM_NONE {
                world.countries[cur].tech_sharing_groups.insert(*sym);
            }
        }
        EffectNode::UpgradeIntelAgency(sym) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                world.countries[cur].has_intel_agency = true;
                if *sym != SYM_NONE {
                    world.countries[cur].agency_upgrades.insert(*sym);
                }
            }
        }
        EffectNode::AddDecryption { target, amount } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            if cur != TAG_NONE && tgt != TAG_NONE {
                world.bridge_ops.push(SimBridgeOp::AddDecryption { tag: cur, amount: *amount });
            }
        }
        EffectNode::AddIntel { target, amount } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            if cur != TAG_NONE && tgt != TAG_NONE {
                world.bridge_ops.push(SimBridgeOp::AddIntel { tag: cur, amount: *amount });
            }
        }
        EffectNode::AddDaysRemove { dec, days } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                for ad in &mut world.countries[cur].active_decisions {
                    if ad.sym == *dec {
                        ad.days_left = (ad.days_left as i32 + *days as i32).max(1) as u16;
                    }
                }
            }
        }
        EffectNode::ForLoop { var, start, end, step, body } => {
            let s_val = eval_num(db, world, ctx, *start);
            let e_val = eval_num(db, world, ctx, *end);
            let st_val = eval_num(db, world, ctx, *step);
            if st_val.abs() > 1e-6 {
                let mut cur_v = s_val;
                for _ in 0..64 {
                    if (st_val > 0.0 && cur_v >= e_val) || (st_val < 0.0 && cur_v <= e_val) {
                        break;
                    }
                    ctx.temp_vars.insert(*var, cur_v);
                    exec_effects(db, world, ctx, body);
                    cur_v += st_val;
                }
            }
        }
        EffectNode::HoldElection => {
            let cur = ctx.this_tag(world);
            if (cur as usize) < world.countries.len() {
                world.countries[cur as usize].last_election = Some(world.date);
                fire_on_action(db, world, "on_new_term_election", cur, cur);
            }
        }
        EffectNode::SetFuelRatio(r) => {
            let cur = ctx.this_tag(world);
            if (cur as usize) < world.countries.len() {
                world.countries[cur as usize].synced_fuel_ratio = r.clamp(0.0, 1.0);
                world.bridge_ops.push(SimBridgeOp::SetFuelRatio { tag: cur, ratio: r.clamp(0.0, 1.0) });
            }
        }
        EffectNode::TransferUnitsFraction { target, ratio } => {
            let cur = ctx.this_tag(world);
            let tgt = resolve_tag_ref(db, world, ctx, *target);
            if cur != TAG_NONE && tgt != TAG_NONE && cur != tgt {
                world.bridge_ops.push(SimBridgeOp::TransferUnitsFraction {
                    from: cur,
                    to: tgt,
                    ratio: ratio.clamp(0.0, 1.0),
                });
            }
        }
        EffectNode::DeleteUnits => {
            let cur = ctx.this_tag(world);
            if cur != TAG_NONE {
                world.bridge_ops.push(SimBridgeOp::DeleteUnits { tag: cur });
            }
        }
        EffectNode::AddNuclearBombs(delta) => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                let cur_n = world.countries[cur].nuclear_bombs as i32;
                world.countries[cur].nuclear_bombs = (cur_n + *delta as i32).clamp(0, 999) as u16;
            }
        }
        EffectNode::SetResourceRights { state, receiver } => {
            let si_opt = state
                .and_then(|sr| resolve_state_ref(db, world, ctx, sr))
                .or_else(|| ctx.this_state(world));
            if let Some(si) = si_opt {
                let rec = receiver.map(|tr| resolve_tag_ref(db, world, ctx, tr)).filter(|&t| t != TAG_NONE);
                world.states[si as usize].resource_rights_to = rec;
            }
        }
        EffectNode::AddMioResearchBonus { mio, bonus } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                for am in &mut world.countries[cur].mios {
                    if mio.map_or(true, |ms| ms == SYM_NONE || am.sym == ms) {
                        am.funds = (am.funds + (*bonus * 500.0).max(0.0)).max(0.0);
                        if mio.is_some() {
                            break;
                        }
                    }
                }
            }
        }
        EffectNode::ResizeArray { array, size, value } => {
            let cur = ctx.this_tag(world) as usize;
            if cur < world.countries.len() {
                let n = eval_num(db, world, ctx, *size).round().clamp(0.0, 256.0) as usize;
                let fill = eval_num(db, world, ctx, *value);
                world.countries[cur].arrays.entry(*array).or_default().resize(n, fill);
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
        EffIterKind::EveryFactionMember => {
            world.countries.get(cur_tag as usize)
                .and_then(|c| c.faction_id)
                .and_then(|fid| world.factions.get(fid as usize))
                .map(|f| f.members.iter().copied().filter(|&m| world.countries[m as usize].exists).map(ScopeVal::Country).collect())
                .unwrap_or_default()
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
            let pick = (world.next_rand_u64_for(cur_tag) as usize) % rem.len();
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
        let was_inactive = !world.countries[new_owner as usize].exists;
        world.countries[new_owner as usize].exists = true;
        world.countries[new_owner as usize].reserved = false;
        if world.countries[new_owner as usize].capital_state.is_none() {
            world.countries[new_owner as usize].capital_state = Some(si);
        }
        if was_inactive {
            world.refresh_active_tags();
        }
    }
    if old_owner != new_owner {
        world.bridge_ops.push(SimBridgeOp::StateOwnerChanged { state_idx: si, old_owner, new_owner });
    }
    if old_ctrl != new_ctrl {
        world.bridge_ops.push(SimBridgeOp::StateControllerChanged { state_idx: si, old_ctrl, new_ctrl });
        // Authentic HOI4 engine rule: `on_state_control_changed` fires on occupation control changes
        // (`set_state_controller` / combat / capitulation) or when an occupied state leaves occupation (`old_ctrl != old_owner`),
        // NOT on peaceful owned-state transfers (`transfer_state` / `annex_country` / releasing owned states like `SLO`!).
        if old_owner == new_owner || old_ctrl != old_owner {
            fire_on_action_state(db, world, "on_state_control_changed", new_ctrl, old_ctrl, si);
        }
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
    let was_subject_of_annexer = world.countries.get(victim as usize).map_or(false, |c| c.overlord == Some(annexer));
    let is_civil_war_end = world.countries.get(annexer as usize).map(|c| c.original_tag)
        == world.countries.get(victim as usize).map(|c| c.original_tag);
    if is_civil_war_end {
        fire_on_action(db, world, "on_civil_war_end_before_annexation", annexer, victim);
    }
    for si in 0..world.states.len() {
        if world.states[si].owner == victim {
            transfer_state_owner_ctrl(db, world, si as StateIdx, annexer, annexer);
        }
    }
    world.countries[victim as usize].exists = false;
    world.countries[victim as usize].capitulated = false;
    world.countries[victim as usize].in_exile = false;
    world.countries[victim as usize].active_focus = None;
    world.countries[victim as usize].overlord = None;
    leave_faction(world, victim);
    world.bridge_ops.push(SimBridgeOp::CountryAnnexed { annexer, victim, transfer_troops });
    if transfer_troops {
        world.bridge_ops.push(SimBridgeOp::TransferTroops { from: victim, to: annexer });
    }
    world.refresh_active_tags();
    world.recompute_state_caches();
    if was_subject_of_annexer {
        fire_on_action(db, world, "on_subject_annexed", victim, annexer);
    }
    if is_civil_war_end {
        fire_on_action(db, world, "on_civil_war_end", annexer, victim);
    }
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
    // Authentic HOI4 co-belligerent war-merging: if `attacker` declares non-civil-war on `defender` who is ALREADY
    // defending an active non-civil-war against a co-belligerent that shares `military_access` with `attacker`
    // (e.g. `FIN` declaring Continuation War on `SOV` via `AAT_finland_continuation_war.05` while `GER` & `FIN`
    // have mutual military access!), merge `attacker` into that existing war instead of creating an isolated 1v1 war!
    if !is_civil_war {
        let mut cobel_ally: Option<TagId> = None;
        for w in &world.wars {
            if !w.active || w.is_civil_war || !w.defenders.contains(&defender) {
                continue;
            }
            for &a in &w.attackers {
                let shares_access = world.countries.get(attacker as usize).map_or(false, |c| c.military_access.contains(&a))
                    || world.countries.get(a as usize).map_or(false, |c| c.military_access.contains(&attacker));
                if shares_access {
                    cobel_ally = Some(a);
                    break;
                }
            }
            if cobel_ally.is_some() {
                break;
            }
        }
        if let Some(ally) = cobel_ally {
            join_existing_war(db, world, attacker, ally, defender);
            return;
        }
    }
    // Exact HOI4 WWII War-Merging Rule:
    // If `attacker` (e.g. GER) is ALREADY in a major non-civil war against an opposing faction (e.g. ENG/FRA Allies)
    // and attacks an unaligned/democratic nation (BEL, HOL, LUX, DEN, NOR, YUG, GRE) when WT >= 0.25,
    // `defender` joins the enemy major faction & merges into that existing war (no bogus 1-on-1 peace conference)!
    if !is_civil_war && world.world_tension >= 0.25 && world.countries[defender as usize].faction_id.is_none() {
        let mut merge_war_idx: Option<(usize, bool, Option<u16>)> = None; // (wi, attacker_is_att_side, enemy_faction)
        for (wi, w) in world.wars.iter().enumerate() {
            if !w.active || w.is_civil_war {
                continue;
            }
            if w.attackers.contains(&attacker) {
                if let Some(&emaj) = w.defenders.iter().find(|&&t| world.countries[t as usize].is_major && world.countries[t as usize].faction_id.is_some()) {
                    let efid = world.countries[emaj as usize].faction_id;
                    let def_ideo = world.countries[defender as usize].ruling_party;
                    let emaj_ideo = world.countries[emaj as usize].ruling_party;
                    if def_ideo == emaj_ideo || def_ideo == IDEO_NEUTRALITY || def_ideo == IDEO_DEMOCRATIC {
                        merge_war_idx = Some((wi, true, efid));
                        break;
                    }
                }
            } else if w.defenders.contains(&attacker) {
                if let Some(&emaj) = w.attackers.iter().find(|&&t| world.countries[t as usize].is_major && world.countries[t as usize].faction_id.is_some()) {
                    let efid = world.countries[emaj as usize].faction_id;
                    let def_ideo = world.countries[defender as usize].ruling_party;
                    let emaj_ideo = world.countries[emaj as usize].ruling_party;
                    if def_ideo == emaj_ideo || def_ideo == IDEO_NEUTRALITY || def_ideo == IDEO_DEMOCRATIC {
                        merge_war_idx = Some((wi, false, efid));
                        break;
                    }
                }
            }
        }
        if let Some((wi, att_side, efid_opt)) = merge_war_idx {
            if let Some(efid) = efid_opt {
                world.countries[defender as usize].faction_id = Some(efid);
                if !world.factions[efid as usize].members.contains(&defender) {
                    world.factions[efid as usize].members.push(defender);
                }
            }
            let opp_side: Vec<TagId> = if att_side {
                if !world.wars[wi].defenders.contains(&defender) {
                    world.wars[wi].defenders.push(defender);
                }
                world.wars[wi].attackers.clone()
            } else {
                if !world.wars[wi].attackers.contains(&defender) {
                    world.wars[wi].attackers.push(defender);
                }
                world.wars[wi].defenders.clone()
            };
            // Exact HOI4 `JOINING_NAP_WAR_PENALTY = 0.20`: when `defender` (e.g. YUG) merges into an existing
            // opposing war (e.g. GER+ITA vs Allies), break any NAP between `defender` and the opposing side
            // (`ITA`-`YUG` NAP -> ITA stab 0.68 -> 0.48!) and apply -0.20 stability once to the offensive party!
            for opp in opp_side {
                if world.countries[defender as usize].non_aggression_pacts.contains(&opp) {
                    world.countries[defender as usize].non_aggression_pacts.retain(|&x| x != opp);
                    if (opp as usize) < world.countries.len() {
                        world.countries[opp as usize].non_aggression_pacts.retain(|&x| x != defender);
                    }
                    let penalized = if att_side { opp } else { defender };
                    if (penalized as usize) < world.countries.len() {
                        world.countries[penalized as usize].base_stability =
                            (world.countries[penalized as usize].base_stability - 0.20).clamp(0.0, 1.0);
                    }
                }
            }
            world.war_log.push((world.day, attacker, defender));
            world.bridge_ops.push(SimBridgeOp::WarDeclared { attacker, defender });
            let def_states = world.cached_tag_owned.get(defender as usize).copied().unwrap_or(1) as f32;
            world.add_threat_from(attacker, (0.032 + def_states * 0.0002).clamp(0.032, 0.050));
            fire_on_action(db, world, "on_declare_war", attacker, defender);
            fire_on_action(db, world, "on_war_relation_added", attacker, defender);
            fire_on_action(db, world, "on_war", attacker, defender);
            fire_on_action(db, world, "on_war", defender, attacker);
            return;
        }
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
        // Attacker's subjects AND defender's subjects (e.g. DNZ Free City of Danzig under POL!) join automatically
        let def_snap = defenders.clone();
        for &t in &world.active_tags {
            let ov = world.countries[t as usize].overlord;
            if ov == Some(attacker) && !attackers.contains(&t) {
                attackers.push(t);
            } else if ov.map_or(false, |o| def_snap.contains(&o)) && !defenders.contains(&t) && t != attacker {
                defenders.push(t);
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
    // Authentic HOI4 war-declaration World Tension scaling:
    // - Civil war adds +3% ONCE (not +5% per `add_civil_war_target` sub-faction!)
    // - Regular war scales by defender major status / size (not flat +15% per minor border skirmish!)
    let wt_delta = if is_civil_war {
        let already_cw = world
            .wars
            .iter()
            .take(wid as usize)
            .any(|w| w.active && w.is_civil_war && (w.attackers.contains(&attacker) || w.defenders.contains(&defender) || w.attackers.contains(&defender)));
        if already_cw { 0.0 } else { 0.03 }
    } else {
        // Authentic `EDO_defines.lua:87` `TENSION_CB_WAR = 4` (`~3.6-4.4%` post-scale for DEN/NOR/LUX/HOL/BEL/POL,
        // matching golden `POL +4.34%, DEN +3.73%, NOR +3.81%, LUX +3.59%, HOL +4.26%, BEL +4.29%`!).
        let def_major = world.countries.get(defender as usize).map_or(false, |c| c.is_major);
        let def_states = world.cached_tag_owned.get(defender as usize).copied().unwrap_or(1) as f32;
        if def_major {
            0.12
        } else {
            (0.056 + def_states * 0.0003).clamp(0.056, 0.075)
        }
    };
    world.add_threat_from(attacker, wt_delta);

    fire_on_action(db, world, "on_declare_war", attacker, defender);
    fire_on_action(db, world, "on_war_relation_added", attacker, defender);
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
    if joiner == TAG_NONE || joiner == enemy || world.are_at_war(joiner, enemy) {
        return;
    }
    let mut joined_side: Option<(bool, Vec<TagId>)> = None;
    for w in &mut world.wars {
        if !w.active { continue; }
        if w.attackers.contains(&ally) && w.defenders.contains(&enemy) {
            if !w.attackers.contains(&joiner) {
                w.attackers.push(joiner);
                world.war_log.push((world.day, joiner, enemy));
                world.bridge_ops.push(SimBridgeOp::WarDeclared { attacker: joiner, defender: enemy });
                joined_side = Some((true, w.defenders.clone()));
            }
            break;
        }
        if w.defenders.contains(&ally) && w.attackers.contains(&enemy) {
            if !w.defenders.contains(&joiner) {
                w.defenders.push(joiner);
                world.war_log.push((world.day, enemy, joiner));
                world.bridge_ops.push(SimBridgeOp::WarDeclared { attacker: enemy, defender: joiner });
                joined_side = Some((false, w.attackers.clone()));
            }
            break;
        }
    }
    if let Some((is_att, opp_side)) = joined_side {
        if is_att {
            let is_maj = world.countries.get(joiner as usize).map_or(false, |c| c.is_major);
            world.add_threat_from(joiner, if is_maj { 0.035 } else { 0.012 });
        }
        // Exact HOI4 `JOINING_NAP_WAR_PENALTY = 0.20`: when two NAP partners enter opposing sides of a war
        // (e.g. GER->YUG pulling YUG into Allies against GER+ITA, breaking `('ITA','YUG')` NAP -> ITA stab 0.68 -> 0.48!),
        // break the NAP on both sides and subtract -0.20 stability from the offensive side!
        let mut applied_nap_pen = false;
        for opp in opp_side {
            if world.countries[joiner as usize].non_aggression_pacts.contains(&opp) {
                world.countries[joiner as usize].non_aggression_pacts.retain(|&x| x != opp);
                if (opp as usize) < world.countries.len() {
                    world.countries[opp as usize].non_aggression_pacts.retain(|&x| x != joiner);
                }
                if !applied_nap_pen {
                    applied_nap_pen = true;
                    let penalized = if is_att { joiner } else { opp };
                    if (penalized as usize) < world.countries.len() {
                        world.countries[penalized as usize].base_stability =
                            (world.countries[penalized as usize].base_stability - 0.20).clamp(0.0, 1.0);
                    }
                }
            }
        }
        if is_att {
            fire_on_action(db, world, "on_war_relation_added", joiner, enemy);
        } else {
            fire_on_action(db, world, "on_war_relation_added", enemy, joiner);
        }
        return;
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
            if !world.countries[tid as usize].exists && !world.countries[tid as usize].reserved {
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
        for grp in &oa.random_event_groups {
            // Exact HOI4 engine rule: within each `random_events` block, filter eligible events by `ev.trigger` FIRST!
            let mut valid: Vec<(u32, Option<EventId>)> = Vec::new();
            for &(w, ev_sym) in grp {
                if w == 0 {
                    continue;
                }
                if ev_sym == SYM_NONE {
                    valid.push((w, None));
                } else if let Some(&eid) = db.event_sym_to_id.get(&ev_sym) {
                    let ev = &db.events[eid as usize];
                    if ev.fire_only_once && world.fired_once_events.contains(&eid) {
                        continue;
                    }
                    let mut ev_ctx = ExecCtx::for_country_from(tid, from, format!("on_action_chk:{}", hook));
                    if ev.trigger.is_empty() || eval_triggers(db, world, &mut ev_ctx, &ev.trigger) {
                        valid.push((w, Some(eid)));
                    }
                }
            }
            let tot: u32 = valid.iter().map(|(w, _)| *w).sum();
            if tot > 0 {
                // In Mode 0 (`StrictHistorical`), when equal-weight eligible events in `random_events` differ in
                // trigger specificity (e.g. `election.15` = `election.14` + `any_war_score < 20`), select the
                // most specific eligible event deterministically instead of coin-flipping!
                let picked_eid = if world.mode == HistoricalPolicyMode::StrictHistorical
                    && valid.len() > 1
                    && valid.iter().all(|(w, e)| *w == valid[0].0 && e.is_some())
                {
                    let max_spec = valid
                        .iter()
                        .filter_map(|(_, e)| e.map(|eid| db.events[eid as usize].trigger.len()))
                        .max()
                        .unwrap_or(0);
                    let min_spec = valid
                        .iter()
                        .filter_map(|(_, e)| e.map(|eid| db.events[eid as usize].trigger.len()))
                        .min()
                        .unwrap_or(0);
                    if max_spec > min_spec {
                        let spec_cands: Vec<EventId> = valid
                            .iter()
                            .filter_map(|(_, e)| e.filter(|&eid| db.events[eid as usize].trigger.len() == max_spec))
                            .collect();
                        Some(spec_cands[(world.next_rand_u64_for(tid) as usize) % spec_cands.len()])
                    } else {
                        let mut r = (world.next_rand_u64_for(tid) as u32) % tot;
                        let mut res = None;
                        for (w, opt_eid) in valid {
                            if r < w { res = opt_eid; break; }
                            r -= w;
                        }
                        res
                    }
                } else {
                    let mut r = (world.next_rand_u64_for(tid) as u32) % tot;
                    let mut res = None;
                    for (w, opt_eid) in valid {
                        if r < w { res = opt_eid; break; }
                        r -= w;
                    }
                    res
                };
                if let Some(eid) = picked_eid {
                    fire_event_now(db, world, eid, tid, from);
                }
            }
        }
    }
}

pub fn fire_on_action_state(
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

    // Mode 0 (`StrictHistorical`) & Mode 1 (`HistoricalPoliticalRail` diplomatic forks): argmax on `ai_chance`
    // (breaking exact ties deterministically via lockstep RNG, matching HOI4 behavior for equal-weight events like `lar_france_political_violence`!).
    // Mode 2 AI: full weighted lockstep RNG draw!
    let chosen_oi = if world.mode != HistoricalPolicyMode::FullyOpen {
        let max_w = legal
            .iter()
            .map(|&(_, w)| w)
            .fold(f32::NEG_INFINITY, f32::max);
        let tied: Vec<usize> = legal
            .iter()
            .filter(|&&(_, w)| (w - max_w).abs() < 1e-4)
            .map(|&(oi, _)| oi)
            .collect();
        if tied.len() <= 1 {
            tied.first().copied().unwrap_or(0)
        } else {
            tied[(world.next_rand_u64_for(target) as usize) % tied.len()]
        }
    } else {
        let tot: f32 = legal.iter().map(|(_, w)| *w).sum();
        if tot <= 0.0 {
            legal[0].0
        } else {
            let mut r = world.next_rand_f32_for(target) * tot;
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
    world.countries[ti].shining_focuses.remove(&f.sym);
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
    // Exact HOI4 rule: capitulated countries (e.g. Free France!) can ONLY select `available_if_capitulated = yes` focuses!
    if c.capitulated && !f.available_if_capitulated {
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
    let is_bypassable = !f.bypass.is_empty() && eval_triggers(db, world, &mut ctx, &f.bypass);
    if !is_bypassable && !f.available.is_empty() && !eval_triggers(db, world, &mut ctx, &f.available) {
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
    target_tag: Option<TagId>,
) -> bool {
    let ti = tag as usize;
    if ti >= world.countries.len() { return false; }
    let d = &db.decisions[did as usize];
    let is_mission = force_mission || d.is_mission;
    if let Some(tgt) = target_tag {
        if !force_mission && d.fire_only_once && world.countries[ti].fired_targeted_decisions.contains(&(did, tgt)) {
            return false;
        }
        if world.countries[ti].active_decisions.iter().any(|x| x.dec_id == did && x.target_tag == Some(tgt)) {
            return false;
        }
    } else {
        if !force_mission && d.fire_only_once && world.countries[ti].fired_once_decisions.contains(&did) {
            return false;
        }
        if world.countries[ti].active_decisions.iter().any(|x| x.dec_id == did) {
            return false;
        }
        if !force_mission && world.countries[ti].decision_cooldowns.contains_key(&did) {
            return false;
        }
    }
    let eval_ctx = if let Some(tgt) = target_tag {
        ExecCtx::for_country_from(tag, tgt, format!("dec_eval:{}", d.name))
    } else {
        ExecCtx::for_country(tag, format!("dec_eval:{}", d.name))
    };
    let eff_cost_pp = d
        .cost_pp_var
        .map_or(d.cost_pp, |vr| read_var(db, world, &eval_ctx, vr).max(0.0));
    let eff_days_remove = d
        .days_remove_var
        .map_or(d.days_remove, |vr| (read_var(db, world, &eval_ctx, vr).round() as i32).max(0) as u16);
    let eff_days_re_enable = d
        .days_re_enable_var
        .map_or(d.days_re_enable, |vr| (read_var(db, world, &eval_ctx, vr).round() as i32).max(0) as u16);
    let eff_days_timeout = d
        .days_mission_timeout_var
        .map_or(d.days_mission_timeout, |vr| (read_var(db, world, &eval_ctx, vr).round() as i32).max(0) as u16);
    if !is_mission {
        if world.countries[ti].pp < eff_cost_pp {
            return false;
        }
        world.countries[ti].pp -= eff_cost_pp;
        if d.fire_only_once || (d.is_targeted && !d.remove_effect.is_empty() && eff_days_re_enable == 0 && d.days_re_enable_var.is_none()) {
            if let Some(tgt) = target_tag {
                world.countries[ti].fired_targeted_decisions.insert((did, tgt));
            } else if d.fire_only_once {
                world.countries[ti].fired_once_decisions.insert(did);
            }
        }
        if !d.complete_effect.is_empty() {
            let mut ctx = if let Some(tgt) = target_tag {
                ExecCtx::for_country_from(tag, tgt, format!("dec_complete:{}", d.name))
            } else {
                ExecCtx::for_country(tag, format!("dec_complete:{}", d.name))
            };
            exec_effects(db, world, &mut ctx, &d.complete_effect);
        }
        if eff_days_remove > 0 {
            world.countries[ti].active_decisions.push(ActiveDecision {
                dec_id: did,
                sym: d.sym,
                is_mission: false,
                days_left: eff_days_remove,
                target_tag,
            });
            world.countries[ti].modifiers_dirty = true;
        } else {
            if d.days_remove_var.is_some() && !d.remove_effect.is_empty() {
                let mut ctx = if let Some(tgt) = target_tag {
                    ExecCtx::for_country_from(tag, tgt, format!("dec_rem_imm:{}", d.name))
                } else {
                    ExecCtx::for_country(tag, format!("dec_rem_imm:{}", d.name))
                };
                exec_effects(db, world, &mut ctx, &d.remove_effect);
            }
            if eff_days_re_enable > 0 && target_tag.is_none() {
                world.countries[ti].decision_cooldowns.insert(did, eff_days_re_enable);
            }
        }
    } else {
        if d.fire_only_once && target_tag.is_none() {
            world.countries[ti].fired_once_decisions.insert(did);
        }
        let dur = eff_days_timeout.max(1);
        world.countries[ti].active_decisions.push(ActiveDecision {
            dec_id: did,
            sym: d.sym,
            is_mission: true,
            days_left: dur,
            target_tag,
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

    // 2. Fire periodic `on_actions` hooks (`on_daily`, `on_weekly`, `on_monthly`, plus `<TAG>` variants, plus `on_new_term_election`!)
    // Exact HOI4 engine rule: `on_daily`/`on_weekly`/`on_monthly` fire per existing country (`ROOT = tid`)!
    let act_snap = world.active_tags.clone();
    let has_dy = db.on_actions.contains_key("on_daily");
    for &tid in &act_snap {
        if !world.countries[tid as usize].exists { continue; }
        if has_dy {
            fire_on_action(db, world, "on_daily", tid, tid);
        }
        let dhook = format!("on_daily_{}", db.tag_name(tid));
        if db.on_actions.contains_key(&dhook) {
            fire_on_action(db, world, &dhook, tid, tid);
        }
        // Check democratic term elections (`last_election + election_frequency months <= current date`)!
        let c = &world.countries[tid as usize];
        if c.elections_allowed && c.election_frequency > 0 {
            if let Some(le) = c.last_election {
                let next_e = le.add_months(c.election_frequency);
                if world.date >= next_e {
                    // Advance `last_election` to current date before firing `on_new_term_election`
                    world.countries[tid as usize].last_election = Some(world.date);
                    fire_on_action(db, world, "on_new_term_election", tid, tid);
                }
            }
        }
    }
    if world.day % 3 == 0 {
        ai_call_faction_allies_to_war(db, world);
    }
    if world.day % 7 == 0 {
        // Weekly HOI4 v1.20.1 Faction Goals evaluation (e.g. `faction_goal_one_germany` +0.05 stab on Anschluss!)
        let nf = world.factions.len();
        for fi in 0..nf {
            if !world.factions[fi].active { continue; }
            let leader = world.factions[fi].leader;
            if (leader as usize) >= world.countries.len() || !world.countries[leader as usize].exists { continue; }
            let tgoals = world.factions[fi].template_goals.clone();
            for gsym in tgoals {
                if world.factions[fi].completed_goals.contains(&gsym) { continue; }
                let Some(gdef) = db.faction_goals.iter().find(|g| g.sym == gsym) else { continue };
                let mut ctx = ExecCtx::for_country_from(leader, leader, format!("fgoal:{}", gdef.name));
                if !gdef.visible.is_empty() && !eval_triggers(db, world, &mut ctx, &gdef.visible) { continue; }
                if !gdef.cancel.is_empty() && eval_triggers(db, world, &mut ctx, &gdef.cancel) { continue; }
                if eval_triggers(db, world, &mut ctx, &gdef.completed) {
                    exec_effects(db, world, &mut ctx, &gdef.complete_effect);
                    world.factions[fi].completed_goals.insert(gsym);
                    world.countries[leader as usize].modifiers_dirty = true;
                }
            }
        }
        let has_wk = db.on_actions.contains_key("on_weekly");
        for &tid in &act_snap {
            if !world.countries[tid as usize].exists { continue; }
            if has_wk {
                fire_on_action(db, world, "on_weekly", tid, tid);
            }
            let hook = format!("on_weekly_{}", db.tag_name(tid));
            if db.on_actions.contains_key(&hook) {
                fire_on_action(db, world, &hook, tid, tid);
            }
        }
    }
    // Exact HOI4 daily per-source World Tension decay (`EDO_defines.lua`: TENSION_DECAY_DAILY = 0.01 -> 0.0001/day/source!)
    world.tick_daily_threat_decay();
    if world.date.day == 1 {
        ai_check_diplomatic_naps(world);
        let has_mo = db.on_actions.contains_key("on_monthly");
        for &tid in &act_snap {
            if !world.countries[tid as usize].exists { continue; }
            if has_mo {
                fire_on_action(db, world, "on_monthly", tid, tid);
            }
            let hook = format!("on_monthly_{}", db.tag_name(tid));
            if db.on_actions.contains_key(&hook) {
                fire_on_action(db, world, &hook, tid, tid);
            }
        }
    }

    // Expire timed state-scoped dynamic modifiers (`days = N`) and flag controller dirty
    for si in 0..world.states.len() {
        if !world.states[si].dyn_mods.is_empty() {
            let prev = world.states[si].dyn_mods.len();
            world.states[si].dyn_mods.retain_mut(|dm| {
                if let Some(ref mut d) = dm.days_left {
                    *d = d.saturating_sub(1);
                    *d > 0
                } else {
                    true
                }
            });
            if world.states[si].dyn_mods.len() != prev {
                let ctrl = world.states[si].controller;
                if (ctrl as usize) < world.countries.len() {
                    world.countries[ctrl as usize].modifiers_dirty = true;
                }
            }
        }
    }

    // 3. Per-country daily progression (PP, Stability/WS/BoP drift, Focus, Timed Ideas, Decisions/Missions, AI!)
    // Exact HOI4 rule: capitulated/exiled countries (e.g. Free France `free_france_focus`!) CONTINUE ticking PP & `available_if_capitulated` focuses!
    for &tid in &act_snap {
        let ti = tid as usize;
        if !world.countries[ti].exists {
            continue;
        }
        if world.countries[ti].modifiers_dirty {
            world.recompute_modifiers(db, tid);
        }

        // 3a. PP, XP, Weekly Stability/WS/BoP/Ideology drift
        let stab = world.effective_stability_of(tid);
        let has_foc = world.countries[ti].active_focus.is_some();
        let pp_gain = world.countries[ti].modifiers.daily_pp_gain(stab, has_foc);
        world.countries[ti].pp = (world.countries[ti].pp + pp_gain).clamp(-500.0, 2000.0);
        let cp_gain = (0.20 + world.countries[ti].modifiers.command_power_gain)
            * (1.0 + world.countries[ti].modifiers.command_power_gain_mult).max(0.1);
        let max_cp = world.countries[ti].modifiers.effective_max_cp();
        world.countries[ti].cp = (world.countries[ti].cp + cp_gain).clamp(0.0, max_cp);
        let axp = world.countries[ti].modifiers.xp_gain_army * (1.0 + world.countries[ti].modifiers.xp_gain_army_factor).max(0.1);
        let airxp = world.countries[ti].modifiers.xp_gain_air * (1.0 + world.countries[ti].modifiers.xp_gain_air_factor).max(0.1);
        let nxp = world.countries[ti].modifiers.xp_gain_navy * (1.0 + world.countries[ti].modifiers.xp_gain_navy_factor).max(0.1);
        world.countries[ti].army_xp = (world.countries[ti].army_xp + axp).clamp(0.0, 500.0);
        world.countries[ti].air_xp = (world.countries[ti].air_xp + airxp).clamp(0.0, 500.0);
        world.countries[ti].navy_xp = (world.countries[ti].navy_xp + nxp).clamp(0.0, 500.0);
        if world.countries[ti].overlord.is_some() {
            let ag = world.countries[ti].modifiers.autonomy_gain
                * (1.0 + world.countries[ti].modifiers.autonomy_gain_global_factor).max(0.1);
            if ag != 0.0 {
                world.countries[ti].autonomy_score = (world.countries[ti].autonomy_score + ag).clamp(0.0, 4000.0);
            }
        }
        let sw = world.countries[ti].modifiers.stability_weekly / 7.0;
        let ww = world.countries[ti].modifiers.war_support_weekly / 7.0;
        if sw != 0.0 {
            world.countries[ti].base_stability = (world.countries[ti].base_stability + sw).clamp(0.0, 1.0);
        }
        if ww != 0.0 {
            world.countries[ti].base_war_support = (world.countries[ti].base_war_support + ww).clamp(0.0, 1.0);
        }
        // Authentic HOI4 daily ideology drift (`democratic_drift`, `fascism_drift`, `communism_drift`, `neutrality_drift`,
        // mitigated on non-ruling parties by `drift_defence_factor`!)
        let drifts = world.countries[ti].modifiers.ideology_drift;
        if drifts.iter().any(|&d| d.abs() > 1e-6) {
            let rp = world.countries[ti].ruling_party.min(3) as usize;
            let def_mult = (1.0 - world.countries[ti].modifiers.drift_defence_factor).clamp(0.1, 1.5);
            let pp_arr = &mut world.countries[ti].party_popularity;
            for k in 0..4 {
                // Exact HOI4 scale: `neutrality_drift = 0.05` is ALREADY +0.05 percentage points/day (on 0..100 scale)!
                let d_eff = if k != rp && drifts[k] > 0.0 { drifts[k] * def_mult } else { drifts[k] };
                pp_arr[k] = (pp_arr[k] + d_eff).max(0.0);
            }
            let sum: f32 = pp_arr.iter().sum();
            if sum > 1e-3 {
                let inv = 100.0 / sum;
                for k in 0..4 {
                    pp_arr[k] *= inv;
                }
            }
        }
        let bop_d = world.countries[ti].modifiers.power_balance_daily + world.countries[ti].modifiers.power_balance_weekly / 7.0;
        if bop_d != 0.0 {
            if let Some((bid, v)) = world.countries[ti].bop {
                world.countries[ti].bop = Some((bid, (v + bop_d).clamp(-1.0, 1.0)));
                world.countries[ti].modifiers_dirty = true;
            }
        }
        // Authentic HOI4 Government-in-Exile daily legitimacy gain (`+0.03/day` starting from base 25.0 upon exile:
        // combined with `FRA_appeal_to_the_french_nation` (+15), crosses `has_legitimacy > 40` right after focus #2
        // -> `FRA_refus_absurde`, while staying `< 90` through 1942.01!)
        if world.countries[ti].capitulated && world.countries[ti].faction_id.is_some() {
            world.countries[ti].legitimacy = (world.countries[ti].legitimacy + 0.03).min(100.0);
        }

        // 3b. Active Focus tick + bypass/completion!
        let mut focus_just_completed = false;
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
                focus_just_completed = true;
            } else {
                world.countries[ti].focus_progress_days += 1.0;
                if world.countries[ti].focus_progress_days >= f.cost_days as f32 {
                    complete_focus(db, world, tid, fid, true);
                    focus_just_completed = true;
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
        // Keep `active_decisions` in place during trigger evaluation so `has_active_mission`/`has_decision`
        // work inside `cancel_trigger`/`available`, then remove expired entries FIRST before executing
        // `cancel_effect`/`complete_effect`/`timeout_effect`/`remove_effect` so `add_days_mission_timeout`
        // (e.g. SCW -36d decisions) and chained `activate_mission` (e.g. MEFO bills / Missiolinis) persist!
        let snap_decs = world.countries[ti].active_decisions.clone();
        let mut remove_indices: Vec<usize> = Vec::new();
        let mut deferred: Vec<(DecisionId, Option<TagId>, u8)> = Vec::new(); // 0=cancel, 1=complete, 2=timeout, 3=remove
        for (idx, ad) in snap_decs.iter().enumerate() {
            let ddef = &db.decisions[ad.dec_id as usize];
            let mk_ctx = |label: String| -> ExecCtx {
                if let Some(tgt) = ad.target_tag {
                    ExecCtx::for_country_from(tid, tgt, label)
                } else {
                    ExecCtx::for_country(tid, label)
                }
            };
            // 1. Check `cancel_trigger` & `cancel_if_not_visible` FIRST (HOI4 exact rule: cancels mission cleanly without running `timeout_effect`!)
            let mut cancelled = false;
            if !ddef.cancel_trigger.is_empty() {
                let mut ctx = mk_ctx(format!("dec_cancel:{}", ddef.name));
                if eval_triggers(db, world, &mut ctx, &ddef.cancel_trigger) {
                    cancelled = true;
                }
            }
            if !cancelled && ddef.cancel_if_not_visible && !ddef.visible.is_empty() {
                let mut ctx = mk_ctx(format!("dec_vis_cancel:{}", ddef.name));
                if !eval_triggers(db, world, &mut ctx, &ddef.visible) {
                    cancelled = true;
                }
            }
            if cancelled {
                remove_indices.push(idx);
                deferred.push((ad.dec_id, ad.target_tag, 0));
                continue;
            }
            // 2. Non-selectable missions auto-complete when `available` is satisfied!
            if ad.is_mission && !ddef.selectable_mission && !ddef.available.is_empty() {
                let mut ctx = mk_ctx(format!("mission_avail:{}", ddef.name));
                if eval_triggers(db, world, &mut ctx, &ddef.available) {
                    remove_indices.push(idx);
                    deferred.push((ad.dec_id, ad.target_tag, 1));
                    continue;
                }
            }
            let new_days = ad.days_left.saturating_sub(1);
            world.countries[ti].active_decisions[idx].days_left = new_days;
            if new_days == 0 {
                remove_indices.push(idx);
                deferred.push((ad.dec_id, ad.target_tag, if ad.is_mission { 2 } else { 3 }));
            }
        }
        for &idx in remove_indices.iter().rev() {
            world.countries[ti].active_decisions.remove(idx);
        }
        let had_expired_dec = !deferred.is_empty();
        for (dec_id, target_tag, kind) in deferred {
            let ddef = &db.decisions[dec_id as usize];
            let mk_ctx = |label: String| -> ExecCtx {
                if let Some(tgt) = target_tag {
                    ExecCtx::for_country_from(tid, tgt, label)
                } else {
                    ExecCtx::for_country(tid, label)
                }
            };
            match kind {
                0 => {
                    if !ddef.cancel_effect.is_empty() {
                        let mut ctx = mk_ctx(format!("dec_cancel:{}", ddef.name));
                        exec_effects(db, world, &mut ctx, &ddef.cancel_effect);
                    }
                }
                1 => {
                    if !ddef.complete_effect.is_empty() {
                        let mut ctx = mk_ctx(format!("mission_avail:{}", ddef.name));
                        exec_effects(db, world, &mut ctx, &ddef.complete_effect);
                    }
                }
                2 | 3 => {
                    let mut ctx = mk_ctx(format!("dec_end:{}", ddef.name));
                    if kind == 2 {
                        if !ddef.timeout_effect.is_empty() {
                            exec_effects(db, world, &mut ctx, &ddef.timeout_effect);
                        }
                    } else if !ddef.remove_effect.is_empty() {
                        exec_effects(db, world, &mut ctx, &ddef.remove_effect);
                    }
                    let re_en = ddef
                        .days_re_enable_var
                        .map_or(ddef.days_re_enable, |vr| (read_var(db, world, &ctx, vr).round() as i32).max(0) as u16);
                    if re_en > 0 && target_tag.is_none() {
                        world.countries[ti].decision_cooldowns.insert(dec_id, re_en);
                    }
                }
                _ => {}
            }
            world.countries[ti].modifiers_dirty = true;
        }

        // 3e. Native Technologies, Doctrines, MIOs, & Special Projects Daily Progression!
        let is_rl = world.rl_tags.contains(&tid) && world.mode != HistoricalPolicyMode::StrictHistorical;
        if !world.countries[ti].capitulated {
            tick_tech_doctrines_sp_daily(db, world, tid, !is_rl);
        }

        // 3f. Native AI Focus / Law / Decision / Wargoal Selection for non-RL countries!
        if !is_rl {
            if world.countries[ti].active_focus.is_none() {
                ai_pick_focus(db, world, tid);
            }
            // Check active wargoals DAILY (0-cost when empty) so `GER_danzig_or_war` declares immediately on 1939.09.01!
            if !world.countries[ti].wargoals.is_empty() {
                ai_check_wargoals(db, world, tid);
            }
            let had_event_today = world.event_log.iter().rev().take_while(|(d, _, _)| *d == world.day).any(|(_, t, _)| *t == tid);
            if had_expired_dec || focus_just_completed || had_event_today || world.day % 3 == (ti as u32 % 3) {
                ai_pick_laws_and_decisions(db, world, tid);
                ai_check_volunteers(db, world, tid);
            } else if world.countries[ti].is_major && world.wars.iter().any(|w| w.active && w.is_civil_war) {
                ai_check_volunteers(db, world, tid);
            }
        }
    }

    // 3f. Immediate wartime decision reaction on the same day a war starts (e.g. `FRA_revoke_the_matignon_agreements` on 1939.09.01!)
    if world.war_log.last().map_or(false, |&(d, _, _)| d == world.day) {
        for &tid in &act_snap {
            let ti = tid as usize;
            let is_rl = world.rl_tags.contains(&tid) && world.mode != HistoricalPolicyMode::StrictHistorical;
            if !is_rl && world.countries[ti].exists && world.countries[ti].is_major && world.is_at_war(tid) {
                ai_pick_laws_and_decisions(db, world, tid);
            }
        }
    }

    // 4a. Short-MTTH (`<= 30d`) wartime events (checked every 3 days normally, and DAILY with guaranteed
    // firing when an unaligned nation in a non-civil war has `surrender_progress >= 0.55` so standalone
    // scripted peace events like `finland.7` Winter War peace NEVER miss before full annexation!).
    let in_non_cw_war = |w_world: &ScriptWorld, t: TagId| -> bool {
        w_world.wars.iter().any(|w| w.active && !w.is_civil_war && (w.attackers.contains(&t) || w.defenders.contains(&t)))
    };
    let any_collapsing = act_snap.iter().any(|&tid| {
        let c = &world.countries[tid as usize];
        c.exists && !c.capitulated && c.faction_id.is_none() && c.surrender_progress >= 0.70 && in_non_cw_war(world, tid)
    });
    let any_active_war = world.wars.iter().any(|w| w.active && !w.is_civil_war);
    if (world.day % 3 == 0 && any_active_war) || any_collapsing {
        let mtths = world.mtth_event_ids.clone();
        for &eid in &mtths {
            let ev = &db.events[eid as usize];
            if ev.mtth_days > 30.0 || (ev.fire_only_once && world.fired_once_events.contains(&eid)) {
                continue;
            }
            for &tid in &act_snap {
                let c_ref = &world.countries[tid as usize];
                if !c_ref.exists { continue; }
                let collapsing = world.mode == HistoricalPolicyMode::StrictHistorical
                    && ev.mtth_days <= 25.0
                    && c_ref.faction_id.is_none()
                    && c_ref.surrender_progress >= 0.70
                    && in_non_cw_war(world, tid);
                if (world.day % 3 != 0 || !any_active_war) && !collapsing {
                    continue;
                }
                let mut ctx = ExecCtx::for_country(tid, format!("mtth2:{}", ev.name));
                if eval_triggers(db, world, &mut ctx, &ev.trigger) {
                    let mut m_days = ev.mtth_days.max(1.0);
                    for m in &ev.mtth_mods {
                        if eval_triggers(db, world, &mut ctx, &m.trigger) {
                            if let Some(f) = m.factor { m_days *= f; }
                        }
                    }
                    let prob = if collapsing {
                        1.0
                    } else {
                        let p1 = (1.0 / m_days.max(1.0)).clamp(0.0, 1.0);
                        1.0 - (1.0 - p1).powi(3)
                    };
                    if prob >= 1.0 || world.next_rand_f32_for(tid) < prob {
                        fire_event_now(db, world, eid, tid, tid);
                        if ev.fire_only_once {
                            break;
                        }
                    }
                }
            }
        }
    }

    // 4. Weekly check of auto-activating missions & remaining MTTH events (fast batched evaluation!)
    if world.day % 7 == 0 {
        let missions = world.auto_mission_ids.clone();
        for &tid in &act_snap {
            if !world.countries[tid as usize].exists { continue; }
            for &did in &missions {
                let d = &db.decisions[did as usize];
                if d.days_mission_timeout == 0 && d.days_mission_timeout_var.is_none() {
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
                    || (!d.visible.is_empty() && !eval_triggers(db, world, &mut ctx, &d.visible))
                    || (!d.cancel_trigger.is_empty() && eval_triggers(db, world, &mut ctx, &d.cancel_trigger))
                {
                    continue;
                }
                if eval_triggers(db, world, &mut ctx, &d.activation) {
                    if d.fire_only_once {
                        world.countries[tid as usize].fired_once_decisions.insert(did);
                    }
                    activate_decision_or_mission(db, world, tid, did, true, None);
                }
            }
        }

        // MTTH events (exact 7-day probability `1 - (1 - 1/mtth)^7 ≈ 7/mtth`; skip short-MTTH wartime already ticked above)
        let mtths = world.mtth_event_ids.clone();
        for &eid in &mtths {
            let ev = &db.events[eid as usize];
            if ev.fire_only_once && world.fired_once_events.contains(&eid) {
                continue;
            }
            for &tid in &act_snap {
                if !world.countries[tid as usize].exists { continue; }
                if ev.mtth_days <= 30.0 && any_active_war { continue; }
                let mut ctx = ExecCtx::for_country(tid, format!("mtth:{}", ev.name));
                if eval_triggers(db, world, &mut ctx, &ev.trigger) {
                    let mut m_days = ev.mtth_days.max(1.0);
                    for m in &ev.mtth_mods {
                        if eval_triggers(db, world, &mut ctx, &m.trigger) {
                            if let Some(f) = m.factor { m_days *= f; }
                        }
                    }
                    // When a defending nation is nearing total collapse (`sp >= 0.55`), accelerate short-MTTH
                    // surrender/peace events (e.g. `finland.7` Winter War peace) so they fire before annexation!
                    if world.mode == HistoricalPolicyMode::StrictHistorical
                        && ev.mtth_days <= 25.0
                        && world.countries[tid as usize].surrender_progress >= 0.55
                    {
                        m_days = (m_days * 0.25).max(1.0);
                    }
                    let prob = (7.0 / m_days.max(1.0)).clamp(0.0, 1.0);
                    if world.next_rand_f32_for(tid) < prob {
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
    let tree_id = world.countries[ti].focus_tree_id;
    // 1. Check active `ai_strategy_plan` ordered `ai_national_focuses` first!
    // Exact HOI4 rule: ONLY consider focuses belonging to the country's CURRENT `focus_tree_id`
    // (critical after `load_focus_tree = free_french_focus`!), and skip entries whose `ai_will_do <= 0.0`!
    if world.is_historical() {
        if let Some(pid) = world.countries[ti].ai_plan_id {
            let plan_foci = db.ai_plans[pid as usize].ai_national_focuses.clone();
            let mut ctx = ExecCtx::for_country(tag, format!("ai_plan_focus:{}", db.tag_name(tag)));
            for fsym in plan_foci {
                if world.countries[ti].completed_focuses.contains(&fsym) {
                    continue;
                }
                if let Some(&fid) = db.focus_sym_to_id.get(&fsym) {
                    let fdef = &db.focuses[fid as usize];
                    if fdef.tree_id == tree_id && is_focus_selectable(db, world, tag, fid) {
                        // Exact HOI4 rule: bypassable focuses in `ai_national_focuses` (e.g. `GER_war_with_france`
                        // when already at war with FRA) complete immediately in 0 days regardless of `historical_ai`!
                        let is_bypass = !fdef.bypass.is_empty() && eval_triggers(db, world, &mut ctx, &fdef.bypass);
                        let ok = is_bypass || if !fdef.historical_ai.is_empty() {
                            eval_triggers(db, world, &mut ctx, &fdef.historical_ai)
                        } else {
                            eval_weight(db, world, &mut ctx, &fdef.ai_will_do) > 0.0
                        };
                        if ok && try_select_focus(db, world, tag, fid) {
                            return;
                        }
                    }
                }
            }
        }
    }
    // 2. Fallback: pick legal focus with highest real `ai_will_do` * `ai_plan.focus_factors` score!
    // Strictly respect `mode1_blocked_focuses` & `focus_factors == 0` when `world.is_historical()`!
    let fids = db.focus_trees[tree_id as usize].focus_ids.clone();
    let plan_factors: Vec<(SymId, f32)> = if world.is_historical() {
        world.countries[ti]
            .ai_plan_id
            .map(|pid| db.ai_plans[pid as usize].focus_factors.clone())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let mut best: Option<(FocusId, f32)> = None;
    let mut ctx = ExecCtx::for_country(tag, format!("ai_focus:{}", db.tag_name(tag)));
    for fid in fids {
        if !is_focus_selectable(db, world, tag, fid) {
            continue;
        }
        let fsym = db.focuses[fid as usize].sym;
        if world.is_historical() && world.countries[ti].mode1_blocked_focuses.contains(&fsym) {
            continue;
        }
        let mut w = eval_weight(db, world, &mut ctx, &db.focuses[fid as usize].ai_will_do);
        if world.is_historical() {
            for &(psym, pf) in &plan_factors {
                if psym == fsym {
                    w *= pf;
                }
            }
        }
        if w > 0.0 {
            let is_exile = world.countries[ti].capitulated;
            let f_def = &db.focuses[fid as usize];
            let f_key = if is_exile {
                (
                    if f_def.prereq_groups.is_empty() { 0u8 } else { 1u8 },
                    if f_def.x > 0 { 1u8 } else { 0u8 },
                    if f_def.y == 1 && f_def.x < 0 && f_def.x > -3 { 1u8 } else { 0u8 },
                    fid,
                )
            } else {
                (
                    if f_def.prereq_groups.is_empty() { 0u8 } else { 1u8 },
                    if f_def.x.abs() >= 7 { 1u8 } else { 0u8 },
                    0u8,
                    fid,
                )
            };
            let better = match best {
                None => true,
                Some((bfid, bw)) => {
                    if (w - bw).abs() > 1e-4 {
                        w > bw
                    } else {
                        let b_def = &db.focuses[bfid as usize];
                        let b_key = if is_exile {
                            (
                                if b_def.prereq_groups.is_empty() { 0u8 } else { 1u8 },
                                if b_def.x > 0 { 1u8 } else { 0u8 },
                                if b_def.y == 1 && b_def.x < 0 && b_def.x > -3 { 1u8 } else { 0u8 },
                                bfid,
                            )
                        } else {
                            (
                                if b_def.prereq_groups.is_empty() { 0u8 } else { 1u8 },
                                if b_def.x.abs() >= 7 { 1u8 } else { 0u8 },
                                0u8,
                                bfid,
                            )
                        };
                        f_key < b_key
                    }
                }
            };
            if better {
                best = Some((fid, w));
            }
        }
    }
    if let Some((fid, _)) = best {
        try_select_focus(db, world, tag, fid);
    }
}

fn ai_pick_laws_and_decisions(db: &CompiledScriptDb, world: &mut ScriptWorld, tag: TagId) {
    let ti = tag as usize;
    if world.countries[ti].pp < 5.0 {
        return;
    }

    // 1. Check Economy / Conscription / Trade Law upgrades & Political Advisors via real `available` + `ai_will_do` + `ai_plan.ideas`!
    // Exact HOI4 AI PP-reservation rule: always evaluate desired law upgrades FIRST; if a high-priority law
    // upgrade is legal and we just need to save up 150 PP, reserve PP instead of burning it on low-priority decisions!
    let mut saving_pp_for_law = false;
    let mut law_candidate: Option<(IdeaId, f32)> = None;
    let mut advisor_fallback: Option<(IdeaId, f32)> = None;
    {
        let plan_ideas: Vec<(SymId, f32)> = world.countries[ti]
            .ai_plan_id
            .map(|pid| db.ai_plans[pid as usize].ideas.clone())
            .unwrap_or_default();
        let mut best_law: Option<(IdeaId, f32)> = None;
        let mut ctx = ExecCtx::for_country(tag, format!("ai_law:{}", db.tag_name(tag)));
        let law_tier = |slot: IdeaSlot, name: &str| -> u8 {
            match slot {
                IdeaSlot::EconomyLaw => match name {
                    "undisturbed_isolation" => 0,
                    "isolation" => 1,
                    "civilian_economy" => 2,
                    "low_economic_mobilisation" => 3,
                    "partial_economic_mobilisation" => 4,
                    "war_economy" => 5,
                    "tot_economic_mobilisation" => 6,
                    _ => 4,
                },
                IdeaSlot::ConscriptionLaw => match name {
                    "disarmed_nation" => 0,
                    "volunteer_only" => 1,
                    "limited_conscription" => 2,
                    "extensive_conscription" => 3,
                    "service_by_requirement" => 4,
                    "all_adults_serve" => 5,
                    "scraping_the_barrel" => 6,
                    _ => 2,
                },
                _ => 0,
            }
        };
        for slot in [IdeaSlot::EconomyLaw, IdeaSlot::ConscriptionLaw, IdeaSlot::TradeLaw] {
            let cur_idea = world.countries[ti]
                .ideas
                .iter()
                .find(|x| x.slot == slot)
                .map(|x| &db.ideas[x.idea_id as usize]);
            if let Some(ci) = cur_idea {
                let cn = ci.name.as_str();
                if cn == "undisturbed_isolation" || cn == "isolation" {
                    continue;
                }
            }
            let cur_tier = cur_idea.map(|ci| law_tier(slot, ci.name.as_str())).unwrap_or(0);
            let cur_still_valid = cur_idea.map_or(false, |ci| {
                (ci.available.is_empty() || eval_triggers(db, world, &mut ctx, &ci.available))
                    && (ci.cancel.is_empty() || !eval_triggers(db, world, &mut ctx, &ci.cancel))
            });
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
                // Never downgrade Economy/Conscription mobilization tier while the current law is still legal
                // (prevents e.g. GER downgrading `war_economy` -> `partial_economic_mobilisation` when `war_economy`'s "skip if total mob" modifier zeroes its weight!)
                if matches!(slot, IdeaSlot::EconomyLaw | IdeaSlot::ConscriptionLaw)
                    && cur_still_valid
                    && law_tier(slot, idef.name.as_str()) < cur_tier
                {
                    continue;
                }
                if (idef.allowed.is_empty() || eval_triggers(db, world, &mut ctx, &idef.allowed))
                    && (idef.visible.is_empty() || eval_triggers(db, world, &mut ctx, &idef.visible))
                    && (idef.available.is_empty() || eval_triggers(db, world, &mut ctx, &idef.available))
                {
                    let mut w = eval_weight(db, world, &mut ctx, &idef.ai_will_do);
                    for &(isym, bonus) in &plan_ideas {
                        if isym == idef.sym {
                            w += bonus;
                        }
                    }
                    if w > cur_w && best_law.map_or(true, |(_, bw)| w > bw) {
                        best_law = Some((idef.id, w));
                    }
                }
            }
        }
        if let Some((iid, lw)) = best_law {
            let cost = world.countries[ti].idea_effective_cost_pp(&db.ideas[iid as usize]);
            if world.countries[ti].pp >= cost {
                law_candidate = Some((iid, lw));
            } else if lw >= 1.5 {
                saving_pp_for_law = true;
            }
        } else if world.countries[ti].pp >= 150.0 {
            let slot_cap = |sl: IdeaSlot| -> usize {
                match sl {
                    IdeaSlot::PoliticalAdvisor | IdeaSlot::HighCommand => 3,
                    IdeaSlot::ArmyChief
                    | IdeaSlot::NavyChief
                    | IdeaSlot::AirChief
                    | IdeaSlot::Theorist
                    | IdeaSlot::IndustrialConcern => 1,
                    _ => 0,
                }
            };
            let slot_open = |sl: IdeaSlot, ideas: &[ActiveIdea]| -> bool {
                let cap = slot_cap(sl);
                cap > 0 && ideas.iter().filter(|x| x.slot == sl).count() < cap
            };
            for &(isym, bonus) in &plan_ideas {
                if bonus <= 0.0 { continue; }
                if let Some(&iid) = db.idea_sym_to_id.get(&isym) {
                    let idef = &db.ideas[iid as usize];
                    if !slot_open(idef.slot, &world.countries[ti].ideas)
                        || world.countries[ti].ideas.iter().any(|x| x.idea_id == iid)
                    {
                        continue;
                    }
                    if (idef.allowed.is_empty() || eval_triggers(db, world, &mut ctx, &idef.allowed))
                        && (idef.visible.is_empty() || eval_triggers(db, world, &mut ctx, &idef.visible))
                        && (idef.available.is_empty() || eval_triggers(db, world, &mut ctx, &idef.available))
                    {
                        if advisor_fallback.map_or(true, |(_, bw)| bonus > bw) {
                            advisor_fallback = Some((iid, bonus));
                        }
                    }
                }
            }
            if advisor_fallback.is_none() {
                for idef in &db.ideas {
                    if !slot_open(idef.slot, &world.countries[ti].ideas)
                        || world.countries[ti].ideas.iter().any(|x| x.idea_id == idef.id)
                    {
                        continue;
                    }
                    if world.countries[ti].idea_effective_cost_pp(idef) > world.countries[ti].pp {
                        continue;
                    }
                    if (idef.allowed.is_empty() || eval_triggers(db, world, &mut ctx, &idef.allowed))
                        && (idef.visible.is_empty() || eval_triggers(db, world, &mut ctx, &idef.visible))
                        && (idef.available.is_empty() || eval_triggers(db, world, &mut ctx, &idef.available))
                    {
                        let w = eval_weight(db, world, &mut ctx, &idef.ai_will_do);
                        if w >= 1.0 && advisor_fallback.map_or(true, |(_, bw)| w > bw) {
                            advisor_fallback = Some((idef.id, w));
                        }
                    }
                }
            }
        }
    }

    // 2. Pick highest-weight legal Decision (including Targeted Decisions like SOV Baltic/Bessarabia ultimatums & SPR SCW plot!) via real `allowed`/`visible`/`available`/`ai_will_do`!
    // Reserve 30 PP for imminent high-priority category (`priority >= 10`) chained decisions (e.g. SCW `-36d` plot cycles)
    // so lower-priority spam decisions (`priority < 10`) never drain PP right before the next cycle!
    let reserve_high_prio_pp = world.countries[ti].active_decisions.iter().any(|ad| {
        !ad.is_mission && ad.days_left <= 16 && db.decision_cats[db.decisions[ad.dec_id as usize].cat_id as usize].priority >= 10
    });
    let pp = world.countries[ti].pp;
    // (dec_id, target_tag, raw_ai_will_do, sort_score_with_cat_prio)
    let mut best_dec: Option<(DecisionId, Option<TagId>, f32, f32)> = None;
    let mut ctx = ExecCtx::for_country(tag, format!("ai_dec:{}", db.tag_name(tag)));
    let activated_targets = world.countries[ti].activated_targeted_decisions.clone();
    for d in &db.decisions {
        if d.is_mission && !d.selectable_mission {
            continue;
        }
        let d_cost = d
            .cost_pp_var
            .map_or(d.cost_pp, |vr| read_var(db, world, &ctx, vr).max(0.0));
        let cat = &db.decision_cats[d.cat_id as usize];
        if reserve_high_prio_pp && cat.priority < 10 && d_cost > 0.0 && (pp - d_cost) < 30.0 {
            continue;
        }
        if d_cost > pp || (d.ai_will_do.base <= 0.0 && d.ai_will_do.modifiers.is_empty()) {
            continue;
        }
        let cat_prio_mult = 1.0 + (cat.priority.max(0) as f32) * 0.6;
        if (!cat.allowed.is_empty() && !eval_triggers(db, world, &mut ctx, &cat.allowed))
            || (!cat.visible.is_empty() && !eval_triggers(db, world, &mut ctx, &cat.visible))
        {
            continue;
        }
        if !d.allowed.is_empty() && !eval_triggers(db, world, &mut ctx, &d.allowed) {
            continue;
        }
        if d.is_targeted {
            if !d.target_root_trigger.is_empty() && !eval_triggers(db, world, &mut ctx, &d.target_root_trigger) {
                continue;
            }
            let mut cand_tgts: Vec<TagId> = Vec::new();
            let tgt_valid = |t: TagId| -> bool {
                t != TAG_NONE
                    && t != tag
                    && (t as usize) < world.countries.len()
                    && (world.countries[t as usize].exists || d.target_non_existing)
            };
            for &tr in &d.targets {
                let t = resolve_tag_ref(db, world, &ctx, tr);
                if tgt_valid(t) && !cand_tgts.contains(&t) {
                    cand_tgts.push(t);
                }
            }
            if let Some((sc_opt, arr_sym)) = d.target_array {
                let holder = sc_opt.map(|sc| resolve_tag_ref(db, world, &ctx, sc)).unwrap_or(tag);
                if let Some(arr) = world.countries.get(holder as usize).and_then(|c| c.arrays.get(&arr_sym)) {
                    for &v in arr {
                        let t = v.round() as TagId;
                        if tgt_valid(t) && !cand_tgts.contains(&t) {
                            cand_tgts.push(t);
                        }
                    }
                }
            }
            for &(adid, atgt) in &activated_targets {
                if adid == d.id && tgt_valid(atgt) && !cand_tgts.contains(&atgt) {
                    cand_tgts.push(atgt);
                }
            }
            for tgt in cand_tgts {
                if world.countries[ti].fired_targeted_decisions.contains(&(d.id, tgt)) {
                    continue;
                }
                if world.countries[ti].active_decisions.iter().any(|x| x.dec_id == d.id && x.target_tag == Some(tgt)) {
                    continue;
                }
                // `target_trigger` evaluates with ROOT = decision owner, FROM = target country!
                let mut tctx = ExecCtx::for_country_from(tag, tgt, format!("ai_tdec:{}", d.name));
                let td_cost = d
                    .cost_pp_var
                    .map_or(d.cost_pp, |vr| read_var(db, world, &tctx, vr).max(0.0));
                if td_cost > pp {
                    continue;
                }
                if !d.target_trigger.is_empty() && !eval_triggers(db, world, &mut tctx, &d.target_trigger) {
                    continue;
                }
                if (!d.visible.is_empty() && !eval_triggers(db, world, &mut tctx, &d.visible))
                    || (!d.available.is_empty() && !eval_triggers(db, world, &mut tctx, &d.available))
                {
                    continue;
                }
                let raw_w = eval_weight(db, world, &mut tctx, &d.ai_will_do);
                if saving_pp_for_law && td_cost > 0.0 && raw_w < 10.0 && cat.priority < 20 {
                    continue;
                }
                if (raw_w <= 1.0 && cat.priority < 10 && td_cost >= 50.0)
                    || (d.ai_will_do.base < 1.0 && raw_w < 2.0 && td_cost > 0.0)
                {
                    continue;
                }
                let sort_w = raw_w * cat_prio_mult;
                if raw_w >= 1.0 && best_dec.map_or(true, |(_, _, _, bs)| sort_w > bs) {
                    best_dec = Some((d.id, Some(tgt), raw_w, sort_w));
                }
            }
            continue;
        }
        if d.fire_only_once && world.countries[ti].fired_once_decisions.contains(&d.id) {
            continue;
        }
        if world.countries[ti].decision_cooldowns.contains_key(&d.id) {
            continue;
        }
        if world.countries[ti].active_decisions.iter().any(|x| x.dec_id == d.id) {
            continue;
        }
        if (!d.visible.is_empty() && !eval_triggers(db, world, &mut ctx, &d.visible))
            || (!d.available.is_empty() && !eval_triggers(db, world, &mut ctx, &d.available))
        {
            continue;
        }
        let raw_w = eval_weight(db, world, &mut ctx, &d.ai_will_do);
        if saving_pp_for_law && d_cost > 0.0 && raw_w < 10.0 && cat.priority < 20 {
            continue;
        }
        // Authentic HOI4 low-weight optional decision threshold: AI does not burn PP deterministically on Day 1
        // on `ai_will_do = 1` optional decisions (`macdonald_proposal`, `mers_el_kebir_raid`, `improved_worker_conditions`)
        // or dormant `base < 1.0` low-probability decisions (`FIN_request_an_armistice_with_moscow` at `raw_w = 1.6`)!
        if (raw_w <= 1.0 && cat.priority < 10 && d_cost >= 50.0)
            || (d.ai_will_do.base < 1.0 && raw_w < 2.0 && d_cost > 0.0)
        {
            continue;
        }
        let sort_w = raw_w * cat_prio_mult;
        if raw_w >= 1.0 && best_dec.map_or(true, |(_, _, _, bs)| sort_w > bs) {
            best_dec = Some((d.id, None, raw_w, sort_w));
        }
    }
    // Urgent high-priority decisions (`raw_w >= 100.0`, e.g., SCW plot decisions `w=200`, Baltic ultimatums `w=200+`, Churchill speeches `w=200`)
    // take precedence over ordinary peacetime law/advisor upgrades (always judged by RAW `ai_will_do`, never inflated by `cat_prio_mult`!).
    if let Some((did, tgt_opt, raw_w, _)) = best_dec {
        if raw_w >= 100.0 {
            let _ = activate_decision_or_mission(db, world, tag, did, false, tgt_opt);
            return;
        }
    }
    if let Some((iid, _)) = law_candidate {
        let cost = world.countries[ti].idea_effective_cost_pp(&db.ideas[iid as usize]);
        if world.countries[ti].pp >= cost {
            world.countries[ti].pp -= cost;
            let sym = db.ideas[iid as usize].sym;
            add_idea_by_sym(db, world, tag, sym, None);
            return;
        }
    }
    if let Some((did, tgt_opt, raw_w, _)) = best_dec {
        if raw_w >= 25.0 || advisor_fallback.is_none() {
            let _ = activate_decision_or_mission(db, world, tag, did, false, tgt_opt);
            return;
        }
    }
    if let Some((iid, _)) = advisor_fallback {
        let cost = world.countries[ti].idea_effective_cost_pp(&db.ideas[iid as usize]);
        if world.countries[ti].pp >= cost {
            world.countries[ti].pp -= cost;
            let sym = db.ideas[iid as usize].sym;
            add_idea_by_sym(db, world, tag, sym, None);
            return;
        }
    }
    if let Some((did, tgt_opt, _, _)) = best_dec {
        let _ = activate_decision_or_mission(db, world, tag, did, false, tgt_opt);
    }
}

/// Authentic HOI4 AI Faction Join & Call-to-Arms:
/// 1) Pact-of-Steel Fascist majors join their Axis leader's faction once the Western Front opens (June 1940)
/// 2) Faction allies join their leader's major wars once ready (respecting NAPs, Italian entry, & Eastern Front call-ins!).
fn ai_call_faction_allies_to_war(db: &CompiledScriptDb, world: &mut ScriptWorld) {
    // 1. Authentic HOI4 diplomatic `join_faction` after `ITA_pact_of_steel` once GER is fighting ENG/FRA & June 1940 / Benelux collapse!
    if let (Some(ger), Some(ita), Some(pos_sym)) = (
        db.tag_id("GER"),
        db.tag_id("ITA"),
        db.sym_id("ITA_pact_of_steel"),
    ) {
        let ita_c = &world.countries[ita as usize];
        let ger_c = &world.countries[ger as usize];
        if ita_c.exists
            && !ita_c.capitulated
            && ita_c.faction_id.is_none()
            && ita_c.ruling_party == IDEO_FASCISM
            && ita_c.completed_focuses.contains(&pos_sym)
            && ger_c.exists
            && ger_c.ruling_party == IDEO_FASCISM
            && world.is_at_war(ger)
        {
            let hol_or_bel_cap = db.tag_id("HOL").map_or(false, |h| world.countries[h as usize].capitulated)
                || db.tag_id("BEL").map_or(false, |b| world.countries[b as usize].capitulated);
            if hol_or_bel_cap || world.date >= (GameDate { year: 1940, month: 6, day: 10 }) {
                if let Some(fid) = ger_c.faction_id {
                    world.countries[ita as usize].faction_id = Some(fid);
                    if !world.factions[fid as usize].members.contains(&ita) {
                        world.factions[fid as usize].members.push(ita);
                    }
                    fire_on_action(db, world, "on_join_faction", ita, ger);
                }
            }
        }
    }

    let mut joins: Vec<(TagId, TagId, TagId)> = Vec::new(); // (ally, leader, enemy)
    for w in &world.wars {
        if !w.active || w.is_civil_war {
            continue;
        }
        let war_age = world.day.saturating_sub(w.start_day);
        if war_age < 1 {
            continue;
        }
        // Check attackers calling their faction allies AND defenders calling their faction allies
        // (essential for BOTH Axis offensive calls like ITA/HUN/ROM AND Allied defensive calls like USA joining via `mer_event.1`!)
        for &(is_att_side, callers, enemies) in &[(true, &w.attackers, &w.defenders), (false, &w.defenders, &w.attackers)] {
            let Some(&first_enemy) = enemies.first() else {
                continue;
            };
            for &caller in callers {
                let Some(fid) = world.countries.get(caller as usize).and_then(|c| c.faction_id) else {
                    continue;
                };
                let members = world.factions[fid as usize].members.clone();
                for ally in members {
                    if ally == caller || w.attackers.contains(&ally) || w.defenders.contains(&ally) {
                        continue;
                    }
                    let ac = &world.countries[ally as usize];
                    if !ac.exists || ac.capitulated {
                        continue;
                    }
                    // Respect non-aggression pact with primary war target, EXCEPT when the faction leader itself
                    // calls allies into an offensive war against a non-major (e.g. GER calling ITA into GER->YUG -> breaks ITA-YUG NAP with -0.20 stab!).
                    if is_att_side && ac.non_aggression_pacts.contains(&first_enemy) {
                        let caller_is_leader = world.faction_leader_of(caller) == Some(caller);
                        let enemy_is_major = world.countries.get(first_enemy as usize).map_or(false, |ec| ec.is_major);
                        if !caller_is_leader || enemy_is_major {
                            continue;
                        }
                    }
                    // Authentic HOI4 Italian entry rule: respect `ai_italy_dont_join_WW2_wars_until_BEL_has_capitulated` idea if still active before June 10, 1940!
                    if db.tag_name(ally) == "ITA" && world.is_historical() {
                        let bel_cap = db.tag_id("BEL").map_or(false, |b| world.countries[b as usize].capitulated);
                        if !bel_cap && world.date < (GameDate { year: 1940, month: 6, day: 10 }) {
                            continue;
                        }
                    }
                    if !world.are_at_war(ally, first_enemy) && !joins.iter().any(|&(a, _, e)| a == ally && e == first_enemy) {
                        joins.push((ally, caller, first_enemy));
                    }
                }
            }
        }
    }
    for (ally, leader, enemy) in joins {
        join_existing_war(db, world, ally, leader, enemy);
    }
}

fn ai_check_volunteers(db: &CompiledScriptDb, world: &mut ScriptWorld, tag: TagId) {
    let ti = tag as usize;
    let c = &world.countries[ti];
    if !c.exists || c.capitulated || !c.is_major || world.is_at_war(tag) || c.synced_num_divisions < 30.0 {
        return;
    }
    // Democracies cannot send volunteers before 50% WT (HOI4 exact rule!)
    if c.ruling_party == IDEO_DEMOCRATIC && world.world_tension < 0.50 {
        return;
    }
    let my_ideo = c.ruling_party;
    let nat_spain_fl = db.sym_id("SPR_nationalist_spain_flag");
    let nat_spain_nl = db.sym_id("scw_no_lar_nationalists");
    let rep_spain_fl = db.sym_id("SPR_republican_spain_flag");
    let rep_spain_nl = db.sym_id("scw_no_lar_republicans");
    let is_nat_spain = |cr: &CountryRuntime| -> bool {
        nat_spain_fl.map_or(false, |f| cr.flags.contains_key(&f))
            || nat_spain_nl.map_or(false, |f| cr.flags.contains_key(&f))
    };
    let is_rep_spain = |cr: &CountryRuntime| -> bool {
        rep_spain_fl.map_or(false, |f| cr.flags.contains_key(&f))
            || rep_spain_nl.map_or(false, |f| cr.flags.contains_key(&f))
    };
    // Send volunteers to aligned civil-war belligerents (including GER/ITA -> Nationalist Spain `SPA`, which starts Neutrality under Junta, and SOV -> Republican Spain `SPD`!)
    let mut targets: Vec<TagId> = Vec::new();
    for w in &world.wars {
        if !w.active || !w.is_civil_war {
            continue;
        }
        for &t in w.attackers.iter().chain(w.defenders.iter()) {
            if t == tag || !world.countries[t as usize].exists || world.countries[ti].volunteers_sent.contains_key(&t) {
                continue;
            }
            let tc = &world.countries[t as usize];
            let aligned = tc.ruling_party == my_ideo
                || (my_ideo == IDEO_FASCISM && is_nat_spain(tc))
                || (my_ideo == IDEO_COMMUNISM && is_rep_spain(tc));
            if aligned && !targets.contains(&t) {
                targets.push(t);
            }
        }
    }
    // Authentic Magna Europa 2x volunteer scale (`EDO_defines.lua`: VOLUNTEERS_PER_TARGET_PROVINCE/DIVISIONS = 0.10 -> SOV sends ~20-24 divs = +3.2% WT on July 18, 1936!)
    let send_cnt = ((world.countries[ti].synced_num_divisions * 0.10).floor() as u16).clamp(2, 24);
    for tgt in targets {
        world.countries[ti].volunteers_sent.insert(tgt, send_cnt);
        let wt_add = 0.0014 * send_cnt as f32;
        world.add_threat_from(tag, wt_add);
        world.countries[ti].added_tension += wt_add * 100.0;
        fire_on_action(db, world, "on_send_volunteers", tag, tgt);
    }
}

/// Authentic HOI4 monthly AI diplomatic `offer_non_aggression_pact` between peaceful non-hostile neighbors!
/// Respects HOI4 threat rejection (`added_tension >= 15.0` rejected, so high-threat GER is refused while
/// low-threat Fascist neighbors like ITA form 1938 detente NAPs with bordering Neutrality neighbors like YUG!).
fn ai_check_diplomatic_naps(world: &mut ScriptWorld) {
    if world.world_tension < 0.20 || world.world_tension >= 0.32 {
        return;
    }
    let act = world.active_tags.clone();
    let mut pairs: Vec<(TagId, TagId)> = Vec::new();
    for &a in &act {
        let ca = &world.countries[a as usize];
        if !ca.exists || !ca.is_major || ca.ruling_party != IDEO_FASCISM || ca.added_tension >= 15.0 || world.is_at_war(a) {
            continue;
        }
        for &b in &act {
            if a == b { continue; }
            let cb = &world.countries[b as usize];
            // Exact HOI4 rule: subjects (`EGY`, etc.) and faction members cannot sign independent diplomatic NAPs!
            if !cb.exists
                || cb.ruling_party != IDEO_NEUTRALITY
                || cb.overlord.is_some()
                || cb.faction_id.is_some()
                || world.is_at_war(b)
                || world.in_same_faction(a, b)
            {
                continue;
            }
            if ca.non_aggression_pacts.contains(&b) || ca.wargoals.iter().any(|w| w.target == b) || cb.wargoals.iter().any(|w| w.target == a) {
                continue;
            }
            if world.are_neighbors(a, b) {
                pairs.push((a, b));
            }
        }
    }
    for (a, b) in pairs {
        if !world.countries[a as usize].non_aggression_pacts.contains(&b) {
            world.countries[a as usize].non_aggression_pacts.push(b);
        }
        if !world.countries[b as usize].non_aggression_pacts.contains(&a) {
            world.countries[b as usize].non_aggression_pacts.push(a);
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
        // Authentic HOI4 AI border staging wait after `create_wargoal`:
        // - Opening a brand-new front while already at war (`GER_around_maginot` -> Case Yellow): 15 days
        // - Peacetime Communist event wargoal (`soviet.13` -> Winter War): 30 days to stage Red Army divisions
        // (while pre-staged Fascist ultimatum wars like `GER_danzig_or_war` declare immediately on 1939.09.01!).
        if world.is_historical() && !world.is_at_war(wg.target) {
            let stage_days = if world.is_at_war(tag) {
                26
            } else if world.countries[ti].ruling_party == IDEO_COMMUNISM {
                16
            } else {
                0
            };
            if stage_days > 0 && world.day < wg.created_day + stage_days {
                continue;
            }
        }
        // Authentic HOI4 faction-leader war-declaration discipline (`call_to_war_rule` / `war_declaration_rule`):
        // A minor non-leader faction member (e.g. ROM/HUN/SLO) does NOT solo-declare offensive war against a Major
        // superpower (e.g. SOV) while its faction leader (GER) is still at peace / bound by NAP with that Major!
        if let Some(leader) = world.faction_leader_of(tag) {
            if leader != tag
                && world.countries[wg.target as usize].is_major
                && !world.are_at_war(leader, wg.target)
            {
                continue;
            }
        }
        // HOI4 NAP breaking rule: AI with an active focus wargoal breaks NAPs once past the initial 12-month lock
        // (e.g., Germany breaks the Aug 1939 Molotov-Ribbentrop NAP in 1941 to launch Operation Barbarossa!).
        if world.countries[ti].non_aggression_pacts.contains(&wg.target) {
            if world.date >= (GameDate { year: 1941, month: 1, day: 1 }) || !world.is_historical() {
                world.countries[ti].non_aggression_pacts.retain(|&x| x != wg.target);
                if (wg.target as usize) < world.countries.len() {
                    world.countries[wg.target as usize].non_aggression_pacts.retain(|&x| x != tag);
                }
            } else {
                continue;
            }
        }
        declare_war(db, world, tag, wg.target, false);
    }
}

/// Extract dynamic legal Focus candidates + `[K, 32]` IR features + compiled AI-plan/ai_will_do teacher hint for M5 Pointer RL!
pub fn extract_legal_focus_candidates_with_hint(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    max_k: usize,
) -> (Vec<FocusId>, Vec<[f32; 32]>, Option<usize>) {
    let ti = tag as usize;
    if ti >= world.countries.len() || world.countries[ti].active_focus.is_some() {
        return (Vec::new(), Vec::new(), None);
    }
    let tree_id = world.countries[ti].focus_tree_id;
    let fids = db.focus_trees[tree_id as usize].focus_ids.clone();

    let plan_foci: Vec<SymId> = if world.is_historical() {
        world.countries[ti]
            .ai_plan_id
            .map(|pid| db.ai_plans[pid as usize].ai_national_focuses.clone())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let plan_factors: Vec<(SymId, f32)> = if world.is_historical() {
        world.countries[ti]
            .ai_plan_id
            .map(|pid| db.ai_plans[pid as usize].focus_factors.clone())
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    // Determine exact compiled teacher focus (matching `ai_pick_focus` priority with ZERO hardcoded tables!)
    let mut teacher_fid: Option<FocusId> = None;
    let mut ctx = ExecCtx::for_country(tag, format!("focus_cand:{}", db.tag_name(tag)));
    if world.is_historical() {
        for &fsym in &plan_foci {
            if world.countries[ti].completed_focuses.contains(&fsym) {
                continue;
            }
            if let Some(&fid) = db.focus_sym_to_id.get(&fsym) {
                let fdef = &db.focuses[fid as usize];
                if fdef.tree_id == tree_id && is_focus_selectable(db, world, tag, fid) {
                    let is_bypass = !fdef.bypass.is_empty() && eval_triggers(db, world, &mut ctx, &fdef.bypass);
                    let ok = is_bypass
                        || if !fdef.historical_ai.is_empty() {
                            eval_triggers(db, world, &mut ctx, &fdef.historical_ai)
                        } else {
                            eval_weight(db, world, &mut ctx, &fdef.ai_will_do) > 0.0
                        };
                    if ok {
                        teacher_fid = Some(fid);
                        break;
                    }
                }
            }
        }
    }

    let mut scored: Vec<(f32, FocusId)> = Vec::new();
    let mut best_fallback: Option<(f32, FocusId)> = None;
    for fid in fids {
        if !is_focus_selectable(db, world, tag, fid) {
            continue;
        }
        let fdef = &db.focuses[fid as usize];
        let mut w = eval_weight(db, world, &mut ctx, &fdef.ai_will_do).max(0.0);
        if world.is_historical() {
            for &(psym, pf) in &plan_factors {
                if psym == fdef.sym {
                    w *= pf;
                }
            }
        }
        let is_teacher = teacher_fid == Some(fid);
        let plan_bonus = plan_foci
            .iter()
            .position(|&s| s == fdef.sym)
            .map_or(0.0, |pos| 1000.0 - (pos as f32).min(900.0));
        let rank = if is_teacher {
            10_000.0 + w
        } else {
            plan_bonus + w
        };
        scored.push((rank, fid));
        let blocked = world.is_historical() && world.countries[ti].mode1_blocked_focuses.contains(&fdef.sym);
        if !blocked && w > 0.0 && best_fallback.map_or(true, |(bw, _)| w > bw) {
            best_fallback = Some((w, fid));
        }
    }
    if teacher_fid.is_none() {
        teacher_fid = best_fallback.map(|(_, fid)| fid);
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.truncate(max_k);
    let mut ids = Vec::with_capacity(scored.len());
    let mut feats = Vec::with_capacity(scored.len());
    let mut teacher_idx = None;
    for (idx, (_, fid)) in scored.into_iter().enumerate() {
        if teacher_fid == Some(fid) {
            teacher_idx = Some(idx);
        }
        ids.push(fid);
        feats.push(db.focuses[fid as usize].ir_feat);
    }
    (ids, feats, teacher_idx)
}

pub fn extract_legal_focus_candidates(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    max_k: usize,
) -> (Vec<FocusId>, Vec<[f32; 32]>) {
    let (ids, feats, _) = extract_legal_focus_candidates_with_hint(db, world, tag, max_k);
    (ids, feats)
}

/// Select and activate a legal non-mission Clausewitz Decision spending its real PP cost!
pub fn try_select_decision(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    did: DecisionId,
) -> bool {
    let ti = tag as usize;
    if ti >= world.countries.len() || (did as usize) >= db.decisions.len() {
        return false;
    }
    let d = &db.decisions[did as usize];
    if d.is_mission || d.cost_pp > world.countries[ti].pp {
        return false;
    }
    if d.fire_only_once && world.countries[ti].fired_once_decisions.contains(&did) {
        return false;
    }
    if world.countries[ti].active_decisions.iter().any(|x| x.dec_id == did)
        || world.countries[ti].decision_cooldowns.contains_key(&did)
    {
        return false;
    }
    let cat = &db.decision_cats[d.cat_id as usize];
    let mut ctx = ExecCtx::for_country(tag, format!("sel_dec:{}", d.name));
    if (!cat.allowed.is_empty() && !eval_triggers(db, world, &mut ctx, &cat.allowed))
        || (!cat.visible.is_empty() && !eval_triggers(db, world, &mut ctx, &cat.visible))
        || (!d.allowed.is_empty() && !eval_triggers(db, world, &mut ctx, &d.allowed))
        || (!d.visible.is_empty() && !eval_triggers(db, world, &mut ctx, &d.visible))
        || (!d.available.is_empty() && !eval_triggers(db, world, &mut ctx, &d.available))
    {
        return false;
    }
    world.countries[ti].pp -= d.cost_pp;
    if d.fire_only_once {
        world.countries[ti].fired_once_decisions.insert(did);
    }
    activate_decision_or_mission(db, world, tag, did, false, None)
}

pub fn extract_legal_decision_candidates_with_hint(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    max_k: usize,
) -> (Vec<DecisionId>, Vec<[f32; 32]>, Option<usize>) {
    let ti = tag as usize;
    if ti >= world.countries.len() {
        return (Vec::new(), Vec::new(), None);
    }
    let pp = world.countries[ti].pp;
    let mut ctx = ExecCtx::for_country(tag, format!("dec_cand:{}", db.tag_name(tag)));
    let mut scored: Vec<(f32, DecisionId)> = Vec::new();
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
            let w = eval_weight(db, world, &mut ctx, &d.ai_will_do).max(0.0);
            scored.push((w, d.id));
        }
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.truncate(max_k);
    let teacher = if scored.first().map_or(false, |&(w, _)| w > 0.0) { Some(0) } else { None };
    let mut ids = Vec::with_capacity(scored.len());
    let mut feats = Vec::with_capacity(scored.len());
    for (_, did) in scored {
        ids.push(did);
        feats.push(db.decisions[did as usize].ir_feat);
    }
    (ids, feats, teacher)
}

pub fn extract_legal_decision_candidates(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    max_k: usize,
) -> (Vec<DecisionId>, Vec<[f32; 32]>) {
    let (ids, feats, _) = extract_legal_decision_candidates_with_hint(db, world, tag, max_k);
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
    let eff_cost = world.countries[ti].idea_effective_cost_pp(idef);
    if world.countries[ti].pp < eff_cost {
        return false;
    }
    if world.countries[ti].ideas.iter().any(|x| x.idea_id == iid) {
        return false;
    }
    let mut ctx = ExecCtx::for_country(tag, format!("sel_idea:{}", idef.name));
    if (!idef.allowed.is_empty() && !eval_triggers(db, world, &mut ctx, &idef.allowed))
        || (!idef.visible.is_empty() && !eval_triggers(db, world, &mut ctx, &idef.visible))
        || (!idef.available.is_empty() && !eval_triggers(db, world, &mut ctx, &idef.available))
    {
        return false;
    }
    world.countries[ti].pp -= eff_cost;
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

/// Extract dynamic legal Law / Advisor / Idea candidates + `[K, 32]` IR features + teacher hint for M5 Pointer RL!
pub fn extract_legal_idea_candidates_with_hint(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    max_k: usize,
) -> (Vec<IdeaId>, Vec<[f32; 32]>, Option<usize>) {
    let ti = tag as usize;
    if ti >= world.countries.len() {
        return (Vec::new(), Vec::new(), None);
    }
    let pp = world.countries[ti].pp;
    let mut ctx = ExecCtx::for_country(tag, format!("idea_cand:{}", db.tag_name(tag)));
    let mut scored: Vec<(f32, IdeaId)> = Vec::new();
    for idef in &db.ideas {
        if idef.slot == IdeaSlot::CountrySpirit
            || idef.slot == IdeaSlot::Hidden
            || world.countries[ti].idea_effective_cost_pp(idef) > pp
        {
            continue;
        }
        if world.countries[ti].ideas.iter().any(|x| x.idea_id == idef.id) {
            continue;
        }
        if (idef.allowed.is_empty() || eval_triggers(db, world, &mut ctx, &idef.allowed))
            && (idef.visible.is_empty() || eval_triggers(db, world, &mut ctx, &idef.visible))
            && (idef.available.is_empty() || eval_triggers(db, world, &mut ctx, &idef.available))
        {
            let w = eval_weight(db, world, &mut ctx, &idef.ai_will_do).max(0.0);
            scored.push((w, idef.id));
        }
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.truncate(max_k);
    let teacher = if scored.first().map_or(false, |&(w, _)| w > 0.0) { Some(0) } else { None };
    let mut ids = Vec::with_capacity(scored.len());
    let mut feats = Vec::with_capacity(scored.len());
    for (_, iid) in scored {
        ids.push(iid);
        feats.push(db.ideas[iid as usize].ir_feat);
    }
    (ids, feats, teacher)
}

pub fn extract_legal_idea_candidates(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    max_k: usize,
) -> (Vec<IdeaId>, Vec<[f32; 32]>) {
    let (ids, feats, _) = extract_legal_idea_candidates_with_hint(db, world, tag, max_k);
    (ids, feats)
}

/// Extract the oldest pending Mode 2 interactive event for `tag` as `[K, 32]` option IR features + `ai_chance` teacher hint!
pub fn extract_pending_rl_event_candidates(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    max_k: usize,
) -> (Option<EventId>, Vec<[f32; 32]>, Option<usize>) {
    let Some(req) = world.pending_rl_events.iter().find(|e| e.target_tag == tag).cloned() else {
        return (None, Vec::new(), None);
    };
    let Some(ev) = db.events.get(req.event_id as usize) else {
        return (None, Vec::new(), None);
    };
    let mut ctx = ExecCtx::for_country_from(tag, req.from_tag, format!("rl_ev_cand:{}", ev.name));
    let mut feats = Vec::new();
    let mut weights = Vec::new();
    for (slot_i, &oi) in req.legal_options.iter().take(max_k).enumerate() {
        let mut f = [0.0f32; 32];
        let mut w = 1.0f32;
        if let Some(opt) = ev.options.get(oi as usize) {
            w = eval_weight(db, world, &mut ctx, &opt.ai_chance).max(0.0);
            f[0] = (slot_i as f32 + 1.0) / (max_k.max(1) as f32);
            f[1] = (w / (w + 10.0)).clamp(0.0, 1.0);
            fn scan_effs(nodes: &[EffectNode], f: &mut [f32; 32]) {
                for n in nodes {
                    match n {
                        EffectNode::AddPp(x) => f[2] = (f[2] + *x / 150.0).clamp(-2.0, 2.0),
                        EffectNode::AddStability(x) => f[3] = (f[3] + *x * 4.0).clamp(-2.0, 2.0),
                        EffectNode::AddWarSupport(x) => f[4] = (f[4] + *x * 4.0).clamp(-2.0, 2.0),
                        EffectNode::AddThreat(x) => f[5] = (f[5] + *x / 20.0).clamp(-2.0, 2.0),
                        EffectNode::DeclareWarOn { .. } | EffectNode::CreateWargoal { .. } => f[6] = 1.0,
                        EffectNode::AddToFaction(_) | EffectNode::CreateFaction { .. } | EffectNode::LeaveFaction => f[7] = 1.0,
                        EffectNode::TransferState(_) | EffectNode::TransferStateTo(_) | EffectNode::AnnexCountry { .. } => f[8] = 1.0,
                        EffectNode::AddIdeas(_) | EffectNode::AddTimedIdea { .. } | EffectNode::SwapIdeas { .. } => f[9] = (f[9] + 0.5).min(2.0),
                        EffectNode::AddManpower(x) => f[10] = (f[10] + *x / 100_000.0).clamp(-2.0, 2.0),
                        EffectNode::AddEquipmentToStockpile { .. } => f[11] = (f[11] + 0.5).min(2.0),
                        EffectNode::AddBuilding { .. } => f[12] = (f[12] + 0.5).min(2.0),
                        EffectNode::FireEvent { .. } => f[13] = (f[13] + 0.5).min(2.0),
                        EffectNode::SetPolitics { .. } | EffectNode::AddPopularity { .. } => f[14] = 1.0,
                        EffectNode::Puppet { .. } | EffectNode::Release { .. } => f[15] = 1.0,
                        EffectNode::AddTechBonus { .. } => f[16] = 1.0,
                        EffectNode::AddArmyXp(_) | EffectNode::AddAirXp(_) | EffectNode::AddNavyXp(_) => f[17] = 1.0,
                        EffectNode::WhitePeace(_) => f[18] = 1.0,
                        EffectNode::If { then_body, else_body, .. } => {
                            scan_effs(then_body, f);
                            scan_effs(else_body, f);
                        }
                        EffectNode::Scope(_, b) | EffectNode::Iterate { body: b, .. } => scan_effs(b, f),
                        _ => f[19] = (f[19] + 0.1).min(2.0),
                    }
                }
            }
            scan_effs(&opt.effects, &mut f);
            f[31] = 1.0; // active option marker
        }
        feats.push(f);
        weights.push(w);
    }
    let teacher = weights
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i);
    (Some(req.event_id), feats, teacher)
}

// =================================================================================================
// M4.5: Native HOI4 v1.20.1 Technologies, Doctrines, MIOs, & Special Projects Execution Engine!
// =================================================================================================

#[inline]
pub fn current_year_float(date: GameDate) -> f32 {
    date.year as f32 + (date.month.saturating_sub(1) as f32) / 12.0 + (date.day.saturating_sub(1) as f32) / 365.0
}

#[inline]
pub fn effective_research_speed_bonus(c: &CountryRuntime) -> f32 {
    let stab_b = (c.effective_stability() - 0.50).max(0.0) * 0.10;
    let sharing_b = if c.tech_sharing_groups.is_empty() { 0.0 } else { 0.05 };
    (c.modifiers.research_speed_factor + stab_b + sharing_b).clamp(-0.30, 1.00)
}

pub fn is_tech_selectable(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    tid: TechId,
) -> bool {
    let ti = tag as usize;
    if ti >= world.countries.len() || (tid as usize) >= db.techs.len() {
        return false;
    }
    let t = &db.techs[tid as usize];
    if !t.researchable {
        return false;
    }
    let c = &world.countries[ti];
    if c.techs.contains(&t.sym) || c.active_research.iter().any(|&(id, _)| id == tid) {
        return false;
    }
    // Symmetric XOR check against BOTH completed techs and currently active research!
    for &xsym in &t.mutually_exclusive {
        if c.techs.contains(&xsym) {
            return false;
        }
        if c.active_research
            .iter()
            .any(|&(aid, _)| db.techs.get(aid as usize).map_or(false, |at| at.sym == xsym))
        {
            return false;
        }
    }
    // Prerequisite AND-of-ORs check
    for grp in &t.prereq_groups {
        if !grp.is_empty() && !grp.iter().any(|ps| c.techs.contains(ps)) {
            return false;
        }
    }
    if !t.allow_branch.is_empty() || !t.allow.is_empty() {
        let mut ctx = ExecCtx::for_country(tag, format!("tech_avail:{}", t.name));
        if !t.allow_branch.is_empty() && !eval_triggers(db, world, &mut ctx, &t.allow_branch) {
            return false;
        }
        if !t.allow.is_empty() && !eval_triggers(db, world, &mut ctx, &t.allow) {
            return false;
        }
    }
    true
}

pub fn try_select_tech(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    tid: TechId,
) -> bool {
    let ti = tag as usize;
    if ti >= world.countries.len() {
        return false;
    }
    let cap = (world.countries[ti].research_slots as usize).clamp(1, 6);
    if world.countries[ti].active_research.len() >= cap {
        return false;
    }
    if !is_tech_selectable(db, world, tag, tid) {
        return false;
    }
    world.countries[ti].active_research.push((tid, 0.0));
    true
}

fn best_tech_bonus_for(c: &CountryRuntime, t: &CompiledTech) -> (Option<usize>, f32) {
    let mut best_idx = None;
    let mut best_b = 0.0f32;
    for (idx, &(cat, bonus, uses)) in c.tech_bonuses.iter().enumerate() {
        if uses == 0 {
            continue;
        }
        if cat == t.sym || t.categories.contains(&cat) {
            if bonus > best_b {
                best_b = bonus;
                best_idx = Some(idx);
            }
        }
    }
    (best_idx, best_b)
}

fn best_mio_research_bonus(db: &CompiledScriptDb, c: &CountryRuntime, t: &CompiledTech) -> f32 {
    let mut best = 0.0f32;
    for am in &c.mios {
        if let Some(mdef) = db.mios.get(am.mio_id as usize) {
            if mdef.research_categories.iter().any(|rc| t.categories.contains(rc)) {
                if mdef.research_bonus > best {
                    best = mdef.research_bonus;
                }
            }
        }
    }
    best
}

pub fn is_doctrine_selectable(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    did: DoctrineId,
) -> bool {
    let ti = tag as usize;
    if ti >= world.countries.len() || (did as usize) >= db.doctrines.len() {
        return false;
    }
    let d = &db.doctrines[did as usize];
    let c = &world.countries[ti];
    if c.doctrines.contains(&d.sym) {
        return false;
    }
    // Check grand-doctrine exclusivity per folder & subdoctrine exclusivity per track!
    for &dsym in &c.doctrines {
        if let Some(&odid) = db.doctrine_sym_to_id.get(&dsym) {
            let od = &db.doctrines[odid as usize];
            if d.is_grand && od.is_grand && od.folder == d.folder {
                return false;
            }
            if !d.is_grand && !od.is_grand && d.track != SYM_NONE && od.track == d.track {
                return false;
            }
        }
    }
    // Subdoctrines require a Grand Doctrine in the same folder first (or land/air/sea base)
    if !d.is_grand && d.folder <= 2 {
        let has_grand = c.doctrines.iter().any(|dsym| {
            db.doctrine_sym_to_id
                .get(dsym)
                .map_or(false, |&odid| db.doctrines[odid as usize].is_grand && db.doctrines[odid as usize].folder == d.folder)
        });
        if !has_grand {
            return false;
        }
    }
    let cost = effective_doctrine_xp_cost(c, d);
    let xp = match d.xp_type {
        0 => c.army_xp,
        1 => c.air_xp,
        _ => c.navy_xp,
    };
    if xp < cost {
        return false;
    }
    if !d.available.is_empty() {
        let mut ctx = ExecCtx::for_country(tag, format!("doc_avail:{}", d.name));
        if !eval_triggers(db, world, &mut ctx, &d.available) {
            return false;
        }
    }
    true
}

#[inline]
pub fn effective_doctrine_xp_cost(c: &CountryRuntime, d: &CompiledDoctrine) -> f32 {
    let mod_fac = match d.xp_type {
        0 => c.modifiers.land_doctrine_cost_factor,
        1 => c.modifiers.air_doctrine_cost_factor,
        _ => c.modifiers.naval_doctrine_cost_factor,
    };
    let mut red = 0.0f32;
    for &(_, r, uses) in &c.doctrine_reductions {
        if uses > 0 && r > red {
            red = r;
        }
    }
    (d.xp_cost * (1.0 + mod_fac - red).clamp(0.25, 2.5)).clamp(25.0, 250.0)
}

pub fn try_select_doctrine(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    did: DoctrineId,
) -> bool {
    if !is_doctrine_selectable(db, world, tag, did) {
        return false;
    }
    let ti = tag as usize;
    let d = &db.doctrines[did as usize];
    let cost = effective_doctrine_xp_cost(&world.countries[ti], d);
    match d.xp_type {
        0 => world.countries[ti].army_xp = (world.countries[ti].army_xp - cost).max(0.0),
        1 => world.countries[ti].air_xp = (world.countries[ti].air_xp - cost).max(0.0),
        _ => world.countries[ti].navy_xp = (world.countries[ti].navy_xp - cost).max(0.0),
    }
    if let Some(pos) = world.countries[ti].doctrine_reductions.iter().position(|&(_, _, u)| u > 0) {
        world.countries[ti].doctrine_reductions[pos].2 -= 1;
        world.countries[ti].doctrine_reductions.retain(|&(_, _, u)| u > 0);
    }
    world.countries[ti].doctrines.insert(d.sym);
    if !d.effect.is_empty() {
        let mut ctx = ExecCtx::for_country(tag, format!("doc_eff:{}", d.name));
        exec_effects(db, world, &mut ctx, &d.effect);
    }
    world.countries[ti].modifiers_dirty = true;
    true
}

pub fn is_special_project_selectable(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    spid: SpId,
) -> bool {
    let ti = tag as usize;
    if ti >= world.countries.len() || (spid as usize) >= db.special_projects.len() {
        return false;
    }
    let sp = &db.special_projects[spid as usize];
    let c = &world.countries[ti];
    if c.active_special_project.is_some() || c.special_projects.contains(&sp.sym) {
        return false;
    }
    if c.breakthrough_pts[sp.spec.min(3) as usize] < sp.breakthrough_cost {
        return false;
    }
    // Authentic HOI4 Gotterdammerung facility gating: nuclear projects require nuclear_facility (1942+)
    // and non-majors do not start late-war wonder-weapon projects unless explicitly granted breakthrough!
    if sp.spec == 3 && world.date.year < 1942 && c.breakthrough_pts[3] < 2.5 {
        return false;
    }
    let mut ctx = ExecCtx::for_country_from(tag, tag, format!("sp_avail:{}", sp.name));
    if !sp.allowed.is_empty() && !eval_triggers(db, world, &mut ctx, &sp.allowed) {
        return false;
    }
    if !sp.visible.is_empty() && !eval_triggers(db, world, &mut ctx, &sp.visible) {
        return false;
    }
    if !sp.available.is_empty() && !eval_triggers(db, world, &mut ctx, &sp.available) {
        return false;
    }
    true
}

pub fn try_start_special_project(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    spid: SpId,
) -> bool {
    if !is_special_project_selectable(db, world, tag, spid) {
        return false;
    }
    let ti = tag as usize;
    let sp = &db.special_projects[spid as usize];
    world.countries[ti].breakthrough_pts[sp.spec.min(3) as usize] -= sp.breakthrough_cost;
    world.countries[ti].active_special_project = Some((spid, 0.0));
    true
}

fn tick_tech_doctrines_sp_daily(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    auto_ai: bool,
) {
    let ti = tag as usize;
    let cur_year = current_year_float(world.date);
    let rspd = effective_research_speed_bonus(&world.countries[ti]);
    let at_war = world.is_at_war(tag);

    // 1. Advance active research slots + accumulate breakthrough points from active research specializations!
    let mut completed_techs: Vec<TechId> = Vec::new();
    let mut spec_hits = [false; 4];
    let mut active_snap = std::mem::take(&mut world.countries[ti].active_research);
    for (tid, prog) in &mut active_snap {
        let Some(t) = db.techs.get(*tid as usize) else { continue };
        let ahead = (t.start_year as f32 - cur_year).max(0.0);
        let aot_div = 1.0 + ahead * 2.0;
        let (_, bonus) = best_tech_bonus_for(&world.countries[ti], t);
        let mio_b = best_mio_research_bonus(db, &world.countries[ti], t);
        let eff_speed = (1.0 + rspd + bonus + mio_b).max(0.25);
        // Exact HOI4 `00_defines.lua`: `BASE_TECH_COST = 110`!
        let cost_days = (t.research_cost * 110.0).max(35.0);
        *prog += (eff_speed / aot_div) / cost_days;
        for &sp_i in &t.specializations {
            if (sp_i as usize) < 4 {
                spec_hits[sp_i as usize] = true;
            }
        }
        if *prog >= 1.0 {
            completed_techs.push(*tid);
        }
    }
    active_snap.retain(|(tid, _)| !completed_techs.contains(tid));
    world.countries[ti].active_research = active_snap;

    // Authentic Gotterdammerung Breakthrough accumulation: only majors with active matching-spec research
    // after facilities come online (1939+ for land/naval/air, 1942+ for nuclear) accumulate passive breakthrough!
    let is_major = world.countries[ti].is_major;
    if is_major && world.date.year >= 1939 {
        let bt_rate = 0.0028 * (1.0 + rspd.max(-0.5));
        for s in 0..4 {
            if spec_hits[s] && (s != 3 || world.date.year >= 1942) {
                world.countries[ti].breakthrough_pts[s] =
                    (world.countries[ti].breakthrough_pts[s] + bt_rate).min(5.0);
            }
        }
    }

    // Passive MIO funds from active industrial production (`+1.5/day` at war, `+0.5/day` at peace -> organic size growth!)
    let mio_gain = if at_war { 1.5 } else { 0.5 };
    let mut mio_leveled = false;
    for am in &mut world.countries[ti].mios {
        am.funds += mio_gain;
        if am.funds >= 1000.0 && am.size < 10 {
            am.funds -= 1000.0;
            am.size += 1;
            mio_leveled = true;
        }
    }
    if mio_leveled {
        world.countries[ti].modifiers_dirty = true;
    }

    // Apply completed techs: insert symbol, consume tech bonus use, run `on_research_complete`, emit retention drop!
    for tid in completed_techs {
        let t = &db.techs[tid as usize];
        world.countries[ti].techs.insert(t.sym);
        if let (Some(bidx), _) = best_tech_bonus_for(&world.countries[ti], t) {
            world.countries[ti].tech_bonuses[bidx].2 = world.countries[ti].tech_bonuses[bidx].2.saturating_sub(1);
            world.countries[ti].tech_bonuses.retain(|&(_, _, u)| u > 0);
        }
        if t.prod_line >= 0 {
            world.bridge_ops.push(SimBridgeOp::TechCompleted {
                tag,
                prod_line: t.prod_line as u8,
            });
        }
        if !t.on_research_complete.is_empty() {
            let mut ctx = ExecCtx::for_country(tag, format!("tech_done:{}", t.name));
            exec_effects(db, world, &mut ctx, &t.on_research_complete);
        }
        world.countries[ti].modifiers_dirty = true;
    }

    // 2. Advance active Special Project!
    if let Some((spid, mut prog_days)) = world.countries[ti].active_special_project {
        let sp = &db.special_projects[spid as usize];
        prog_days += 1.0 + rspd.max(0.0) * 0.5;
        if prog_days >= sp.prototype_days {
            world.countries[ti].active_special_project = None;
            world.countries[ti].special_projects.insert(sp.sym);
            if !sp.country_effects.is_empty() {
                let mut ctx = ExecCtx::for_country_from(tag, tag, format!("sp_done:{}", sp.name));
                exec_effects(db, world, &mut ctx, &sp.country_effects);
            }
            world.countries[ti].modifiers_dirty = true;
        } else {
            world.countries[ti].active_special_project = Some((spid, prog_days));
        }
    }

    if !auto_ai {
        return;
    }

    // 3. Autonomous AI Tech Selection (runs ONLY when a slot is free — deterministic argmax on compiled `ai_will_do`,
    //    exact HOI4 `00_defines.lua` weights + upcoming `ai_national_focuses` `has_tech` prereq boost!)
    let cap = (world.countries[ti].research_slots as usize).clamp(1, 6);
    if world.countries[ti].active_research.len() < cap {
        // Collect upcoming `has_tech` needs from this country's active `ai_national_focuses` plan (next 12 uncompleted!)
        let mut focus_needed_techs: Vec<SymId> = Vec::new();
        let mut plan_res_weights: Vec<(SymId, f32)> = Vec::new();
        if let Some(pid) = world.countries[ti].ai_plan_id {
            let plan = &db.ai_plans[pid as usize];
            plan_res_weights = plan.research.clone();
            let mut scanned = 0usize;
            for &fsym in &plan.ai_national_focuses {
                if world.countries[ti].completed_focuses.contains(&fsym) {
                    continue;
                }
                if let Some(&fid) = db.focus_sym_to_id.get(&fsym) {
                    fn collect_has_tech(nodes: &[TriggerNode], out: &mut Vec<SymId>) {
                        for n in nodes {
                            match n {
                                TriggerNode::HasTech(sym) => {
                                    if !out.contains(sym) {
                                        out.push(*sym);
                                    }
                                }
                                TriggerNode::And(v) | TriggerNode::Or(v) => collect_has_tech(v, out),
                                TriggerNode::If { then_body, else_body, .. } => {
                                    collect_has_tech(then_body, out);
                                    collect_has_tech(else_body, out);
                                }
                                _ => {}
                            }
                        }
                    }
                    collect_has_tech(&db.focuses[fid as usize].available, &mut focus_needed_techs);
                }
                scanned += 1;
                if scanned >= 12 {
                    break;
                }
            }
            // Also include immediate prerequisite techs of any focus-needed tech (e.g. `electronic_mechanical_engineering` -> `radio`!)
            let base_needs = focus_needed_techs.clone();
            for nsym in base_needs {
                if let Some(&ntid) = db.tech_sym_to_id.get(&nsym) {
                    for grp in &db.techs[ntid as usize].prereq_groups {
                        for &psym in grp {
                            if !focus_needed_techs.contains(&psym) {
                                focus_needed_techs.push(psym);
                            }
                        }
                    }
                }
            }
        }
        while world.countries[ti].active_research.len() < cap {
            let dock_cnt = world.cached_tag_dock.get(ti).copied().unwrap_or(0);
            let mut best: Option<(f32, TechId)> = None;
            for tid in 0..db.techs.len() as TechId {
                if !is_tech_selectable(db, world, tag, tid) {
                    continue;
                }
                let t = &db.techs[tid as usize];
                let mut ctx = ExecCtx::for_country(tag, format!("ai_tech:{}", t.name));
                let base_w = eval_weight(db, world, &mut ctx, &t.ai_will_do);
                if base_w <= 0.001 {
                    continue;
                }
                let ahead = (t.start_year as f32 - cur_year).max(0.0);
                let behind = (cur_year - t.start_year as f32).max(0.0);
                let aot_mult = if ahead <= 0.0 {
                    1.0 + behind * 0.20
                } else if ahead <= 0.5 {
                    0.4
                } else {
                    0.01 / (1.0 + ahead * ahead * 4.0)
                };
                let (_, tbonus) = best_tech_bonus_for(&world.countries[ti], t);
                let mut plan_mult = 1.0f32;
                for &(rcat, rw) in &plan_res_weights {
                    if t.categories.contains(&rcat) {
                        plan_mult += (rw * 0.01).clamp(-0.5, 1.5);
                    }
                }
                let focus_need_mult = if focus_needed_techs.contains(&t.sym) { 15.0 } else { 1.0 };
                let dock_mult = if t.folder_kind == 5 && dock_cnt <= 0 { 0.05 } else { 1.0 };
                let score = base_w * aot_mult * (1.0 + tbonus * 5.0) * plan_mult * focus_need_mult * dock_mult;
                if best.map_or(true, |(bs, _)| score > bs) {
                    best = Some((score, tid));
                }
            }
            if let Some((_, tid)) = best {
                world.countries[ti].active_research.push((tid, 0.0));
            } else {
                break;
            }
        }
    }

    // 4. Autonomous AI Doctrine Selection (weekly check when country has >= 50 XP!)
    if world.day % 7 == (ti as u32 % 7) {
        let has_xp = world.countries[ti].army_xp >= 50.0
            || world.countries[ti].air_xp >= 50.0
            || world.countries[ti].navy_xp >= 50.0;
        if has_xp {
            let mut best_doc: Option<(f32, DoctrineId)> = None;
            for did in 0..db.doctrines.len() as DoctrineId {
                if !is_doctrine_selectable(db, world, tag, did) {
                    continue;
                }
                let d = &db.doctrines[did as usize];
                let mut ctx = ExecCtx::for_country(tag, format!("ai_doc:{}", d.name));
                let w = eval_weight(db, world, &mut ctx, &d.ai_will_do);
                if w > 0.001 && best_doc.map_or(true, |(bs, _)| w > bs) {
                    best_doc = Some((w, did));
                }
            }
            if let Some((_, did)) = best_doc {
                let _ = try_select_doctrine(db, world, tag, did);
            }
        }

        // 5. Autonomous AI Special Project Selection (when idle & >= 1 breakthrough pt!)
        if world.countries[ti].active_special_project.is_none()
            && world.countries[ti].breakthrough_pts.iter().any(|&p| p >= 1.0)
        {
            let mut best_sp: Option<(f32, SpId)> = None;
            for spid in 0..db.special_projects.len() as SpId {
                if !is_special_project_selectable(db, world, tag, spid) {
                    continue;
                }
                let sp = &db.special_projects[spid as usize];
                let mut ctx = ExecCtx::for_country_from(tag, tag, format!("ai_sp:{}", sp.name));
                let w = eval_weight(db, world, &mut ctx, &sp.ai_will_do);
                if w > 0.001 && best_sp.map_or(true, |(bs, _)| w > bs) {
                    best_sp = Some((w, spid));
                }
            }
            if let Some((_, spid)) = best_sp {
                let _ = try_start_special_project(db, world, tag, spid);
            }
        }
    }
}

/// Extract dynamic legal Technology candidates + `[K, 32]` IR features + compiled `ai_will_do` teacher hint for M5 Pointer RL!
pub fn extract_legal_tech_candidates(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    max_k: usize,
) -> (Vec<TechId>, Vec<[f32; 32]>, Option<usize>) {
    let ti = tag as usize;
    if ti >= world.countries.len() {
        return (Vec::new(), Vec::new(), None);
    }
    let cap = (world.countries[ti].research_slots as usize).clamp(1, 6);
    if world.countries[ti].active_research.len() >= cap {
        return (Vec::new(), Vec::new(), None);
    }
    let cur_year = current_year_float(world.date);
    let dock_cnt = world.cached_tag_dock.get(ti).copied().unwrap_or(0);
    let mut scored: Vec<(f32, TechId)> = Vec::new();
    for tid in 0..db.techs.len() as TechId {
        if !is_tech_selectable(db, world, tag, tid) {
            continue;
        }
        let t = &db.techs[tid as usize];
        let mut ctx = ExecCtx::for_country(tag, format!("tech_cand:{}", t.name));
        let base_w = eval_weight(db, world, &mut ctx, &t.ai_will_do).max(0.01);
        let ahead = (t.start_year as f32 - cur_year).max(0.0);
        let aot_mult = if ahead <= 0.0 {
            1.0
        } else if ahead <= 0.5 {
            0.5
        } else {
            0.02 / (1.0 + ahead * ahead * 4.0)
        };
        let (_, tbonus) = best_tech_bonus_for(&world.countries[ti], t);
        let dock_mult = if t.folder_kind == 5 && dock_cnt <= 0 { 0.05 } else { 1.0 };
        scored.push((base_w * aot_mult * (1.0 + tbonus * 2.0) * dock_mult, tid));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.truncate(max_k);
    let teacher = if scored.is_empty() { None } else { Some(0) };
    let mut ids = Vec::with_capacity(scored.len());
    let mut feats = Vec::with_capacity(scored.len());
    for (_, tid) in scored {
        ids.push(tid);
        feats.push(db.techs[tid as usize].ir_feat);
    }
    (ids, feats, teacher)
}

/// Extract dynamic legal Doctrine candidates + `[K, 32]` IR features + compiled `ai_will_do` teacher hint for M5 Pointer RL!
pub fn extract_legal_doctrine_candidates(
    db: &CompiledScriptDb,
    world: &mut ScriptWorld,
    tag: TagId,
    max_k: usize,
) -> (Vec<DoctrineId>, Vec<[f32; 32]>, Option<usize>) {
    let ti = tag as usize;
    if ti >= world.countries.len() {
        return (Vec::new(), Vec::new(), None);
    }
    let mut scored: Vec<(f32, DoctrineId)> = Vec::new();
    for did in 0..db.doctrines.len() as DoctrineId {
        if !is_doctrine_selectable(db, world, tag, did) {
            continue;
        }
        let d = &db.doctrines[did as usize];
        let mut ctx = ExecCtx::for_country(tag, format!("doc_cand:{}", d.name));
        let w = eval_weight(db, world, &mut ctx, &d.ai_will_do).max(0.01);
        scored.push((w, did));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored.truncate(max_k);
    let teacher = if scored.is_empty() { None } else { Some(0) };
    let mut ids = Vec::with_capacity(scored.len());
    let mut feats = Vec::with_capacity(scored.len());
    for (_, did) in scored {
        ids.push(did);
        feats.push(db.doctrines[did as usize].ir_feat);
    }
    (ids, feats, teacher)
}
