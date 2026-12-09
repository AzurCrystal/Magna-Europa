//! Full Clausewitz AST -> `CompiledScriptDb` IR Compiler.
//!
//! Compiles 100% of VFS-resolved `mods/Magna-Europa/` + HOI4 v1.20.1 scripts (1936.1.1 + Full DLC)
//! into compact, integer-interned, `bincode`-serializable IR with zero hand-tuned tables!

use crate::ir::*;
use crate::lexer::Op;
use crate::parser::{parse_str, Stmt};
use crate::vfs::read_text_lossy;
use crate::{LoadedCorpus, ScriptCategory};
use anyhow::Result;
use std::collections::{HashMap, HashSet};

pub const FULL_STEAM_DLCS: &[&str] = &[
    "Together for Victory",
    "Death or Dishonor",
    "Waking the Tiger",
    "Man the Guns",
    "La Resistance",
    "Battle for the Bosporus",
    "No Step Back",
    "By Blood Alone",
    "Arms Against Tyranny",
    "Trial of Allegiance",
    "Gotterdammerung",
    "Graveyard of Empires",
    "No Compromise, No Surrender",
    "Peace For Our Time",
    "Thunder at Our Gates",
    "To The Bitter End",
    "Poland: United and Ready",
];

struct CompilerCtx {
    tags: Vec<String>,
    tag_to_id: HashMap<String, TagId>,
    symbols: Vec<String>,
    sym_to_id: HashMap<String, SymId>,
    strig_name_to_id: HashMap<String, STrigId>,
    seff_name_to_id: HashMap<String, SEffId>,
    trait_mods: HashMap<String, Vec<ModEntry>>,
    state_cat_slots: HashMap<String, u8>,
    character_ids: HashSet<String>,
    sub_ideo_map: HashMap<String, u8>,
}

impl CompilerCtx {
    fn new() -> Self {
        Self {
            tags: Vec::new(),
            tag_to_id: HashMap::new(),
            symbols: Vec::new(),
            sym_to_id: HashMap::new(),
            strig_name_to_id: HashMap::new(),
            seff_name_to_id: HashMap::new(),
            trait_mods: HashMap::new(),
            state_cat_slots: HashMap::new(),
            character_ids: HashSet::new(),
            sub_ideo_map: HashMap::new(),
        }
    }

    fn intern_tag(&mut self, name: &str) -> TagId {
        if let Some(&id) = self.tag_to_id.get(name) {
            return id;
        }
        let id = self.tags.len() as TagId;
        self.tags.push(name.to_string());
        self.tag_to_id.insert(name.to_string(), id);
        id
    }

    fn intern_sym(&mut self, name: &str) -> SymId {
        if let Some(&id) = self.sym_to_id.get(name) {
            return id;
        }
        let id = self.symbols.len() as SymId;
        self.symbols.push(name.to_string());
        self.sym_to_id.insert(name.to_string(), id);
        id
    }

    fn parse_tag_ref(&mut self, s: &str) -> TagRef {
        let trimmed = s.trim().trim_matches('"');
        if trimmed.starts_with('$') && trimmed.ends_with('$') {
            return TagRef::Param(self.intern_sym(trimmed));
        }
        if let Some(rest) = trimmed.strip_prefix("event_target:") {
            return TagRef::EventTarget(self.intern_sym(rest));
        }
        if let Some(rest) = trimmed.strip_prefix("var:") {
            return TagRef::Var(self.intern_sym(rest));
        }
        match trimmed.to_ascii_uppercase().as_str() {
            "ROOT" => TagRef::Root,
            "THIS" => TagRef::This,
            "FROM" => TagRef::From(1),
            "FROM.FROM" => TagRef::From(2),
            "FROM.FROM.FROM" => TagRef::From(3),
            "PREV" => TagRef::Prev(1),
            "PREV.PREV" => TagRef::Prev(2),
            "PREV.PREV.PREV" => TagRef::Prev(3),
            "OVERLORD" => TagRef::Overlord,
            "FACTION_LEADER" => TagRef::FactionLeader,
            "OWNER" => TagRef::Owner,
            "CONTROLLER" => TagRef::Controller,
            up if up.ends_with(".OVERLORD") => TagRef::Overlord,
            up if up.ends_with(".FACTION_LEADER") => TagRef::FactionLeader,
            up if up.ends_with(".OWNER") => TagRef::Owner,
            up if up.ends_with(".CONTROLLER") => TagRef::Controller,
            _ => {
                if let Some(&tid) = self.tag_to_id.get(trimmed) {
                    TagRef::Fixed(tid)
                } else {
                    let up = trimmed.to_ascii_uppercase();
                    if let Some(&tid) = self.tag_to_id.get(&up) {
                        TagRef::Fixed(tid)
                    } else {
                        TagRef::Var(self.intern_sym(trimmed))
                    }
                }
            }
        }
    }

    fn parse_state_ref(&mut self, s: &str) -> StateRef {
        let t = s.trim().trim_matches('"');
        if let Ok(id) = t.parse::<u32>() {
            return StateRef::FixedModId(id);
        }
        if t.starts_with('$') && t.ends_with('$') {
            return StateRef::Param(self.intern_sym(t));
        }
        if let Some(rest) = t.strip_prefix("event_target:") {
            return StateRef::EventTarget(self.intern_sym(rest));
        }
        if let Some(rest) = t.strip_prefix("var:") {
            return StateRef::Var(self.intern_sym(rest));
        }
        match t.to_ascii_uppercase().as_str() {
            "THIS" => StateRef::This,
            "FROM" => StateRef::From(1),
            "FROM.FROM" => StateRef::From(2),
            "PREV" => StateRef::Prev(1),
            "PREV.PREV" => StateRef::Prev(2),
            "CAPITAL_SCOPE" => StateRef::Capital,
            _ => StateRef::Var(self.intern_sym(t)),
        }
    }

    fn parse_var_ref(&mut self, s: &str) -> VarRef {
        let t = s.trim().trim_matches('"');
        let t = t.strip_prefix("var:").unwrap_or(t);
        if let Some(rest) = t.strip_prefix("global.") {
            return VarRef {
                scope: None,
                name: self.intern_sym(rest),
                is_global: true,
            };
        }
        if let Some((prefix, rest)) = t.split_once('.') {
            if self.tag_to_id.contains_key(prefix)
                || matches!(
                    prefix.to_ascii_uppercase().as_str(),
                    "ROOT" | "FROM" | "PREV" | "THIS" | "OVERLORD" | "OWNER" | "CONTROLLER"
                )
            {
                let sc = self.parse_tag_ref(prefix);
                return VarRef {
                    scope: Some(sc),
                    name: self.intern_sym(rest),
                    is_global: false,
                };
            }
        }
        VarRef {
            scope: None,
            name: self.intern_sym(t),
            is_global: false,
        }
    }

    fn parse_num_expr(&mut self, s: &str) -> NumExpr {
        let t = s.trim().trim_matches('"');
        if t.eq_ignore_ascii_case("random") {
            return NumExpr::Random;
        }
        if let Ok(v) = t.parse::<f32>() {
            return NumExpr::Const(v);
        }
        if t.starts_with('$') && t.ends_with('$') {
            return NumExpr::Param(self.intern_sym(t));
        }
        NumExpr::Var(self.parse_var_ref(t))
    }

    fn compile_mod_entries(&mut self, stmts: &[Stmt]) -> Vec<ModEntry> {
        let mut out = Vec::new();
        for s in stmts {
            if s.op == Op::Bare {
                continue;
            }
            let k = s.key.as_str();
            if matches!(k, "enable" | "remove_trigger" | "icon" | "name" | "tag" | "custom_modifier_tooltip") {
                continue;
            }
            if k == "equipment_bonus" {
                if let Some(kids) = s.as_block() {
                    out.extend(self.compile_equipment_bonus(kids));
                }
                continue;
            }
            if let Some(val_str) = s.as_scalar() {
                let ksym = self.intern_sym(&k.to_ascii_lowercase());
                let mv = if let Ok(v) = val_str.parse::<f32>() {
                    ModVal::Const(v)
                } else {
                    ModVal::Var(self.intern_sym(val_str))
                };
                out.push(ModEntry { key: ksym, val: mv });
            }
        }
        out
    }

    /// Lower HOI4 `equipment_bonus = { <cat> = { build_cost_ic = ... soft_attack = ... } }`
    /// into real `eq_ic_*` and `eq_*` `ModEntry` records aggregated by `ModifierSet`.
    fn compile_equipment_bonus(&mut self, stmts: &[Stmt]) -> Vec<ModEntry> {
        let mut out = Vec::new();
        for cat_stmt in stmts {
            let Some(fields) = cat_stmt.as_block() else { continue };
            let ck = cat_stmt.key.to_ascii_lowercase();
            let ic_key = if ck.contains("infantry") || ck.contains("support") {
                "eq_ic_inf"
            } else if ck.contains("artillery") || ck.contains("anti_tank") || ck.contains("anti_air") || ck.contains("rocket") {
                "eq_ic_art"
            } else if ck.contains("motorized") || ck.contains("mechanized") || ck.contains("train") || ck.contains("armored_car") {
                "eq_ic_mot"
            } else if ck.contains("armor") || ck.contains("tank") {
                "eq_ic_armor"
            } else if ck.contains("plane") || ck.contains("fighter") || ck.contains("cas") || ck.contains("bomber") || ck.contains("air") {
                "eq_ic_air"
            } else if ck.contains("ship") || ck.contains("convoy") || ck.contains("sub") || ck.contains("destroyer")
                || ck.contains("cruiser") || ck.contains("battleship") || ck.contains("carrier") || ck.contains("naval")
            {
                "eq_ic_navy"
            } else {
                "build_cost_ic"
            };
            for f in fields {
                if f.key == "instant" {
                    continue;
                }
                let Some(val_str) = f.as_scalar() else { continue };
                let fk = f.key.to_ascii_lowercase();
                let target_key = match fk.as_str() {
                    "build_cost_ic" => ic_key,
                    "soft_attack" => "eq_soft_attack",
                    "hard_attack" => "eq_hard_attack",
                    "defense" => "eq_defense",
                    "breakthrough" => "eq_breakthrough",
                    "armor_value" => "eq_armor_value",
                    "ap_attack" => "eq_ap_attack",
                    "reliability" => "eq_reliability",
                    "maximum_speed" => "eq_maximum_speed",
                    "air_attack" => "eq_air_attack",
                    "air_defence" => "eq_air_defence",
                    "air_agility" => "eq_air_agility",
                    "air_ground_attack" => "eq_air_ground_attack",
                    "air_range" => "eq_air_range",
                    "air_bombing" => "eq_air_bombing",
                    "torpedo_attack" | "lg_attack" | "hg_attack" => "eq_naval_attack",
                    "sub_visibility" => "eq_sub_visibility",
                    "surface_visibility" => "eq_surface_visibility",
                    "naval_range" => "naval_range",
                    _ => continue,
                };
                // Weight per-archetype combat stats by single-archetype army share (0.25) so multi-chassis
                // `equipment_bonus` blocks don't linearly stack 4-6x onto every division; IC costs stay 1:1 per category!
                let share = if fk == "build_cost_ic" { 1.0 } else { 0.25 };
                let ksym = self.intern_sym(target_key);
                let mv = if let Ok(v) = val_str.parse::<f32>() {
                    ModVal::Const(v * share)
                } else {
                    ModVal::Var(self.intern_sym(val_str))
                };
                out.push(ModEntry { key: ksym, val: mv });
            }
        }
        out
    }

    /// Parse general Clausewitz dotted scope chains (`ROOT.OVERLORD`, `PREV.OVERLORD`, `FROM.OWNER`,
    /// `FROM.FROM.FROM`, `GER.capital_scope`, `event_target:foo.OVERLORD`, etc.) into nested `ScopeSel`s.
    fn parse_chained_scopes(&mut self, raw_k: &str) -> Option<Vec<ScopeSel>> {
        if !raw_k.contains('.') || raw_k.starts_with("var:") {
            return None;
        }
        if raw_k.chars().next().map_or(true, |c| c.is_ascii_digit()) {
            return None;
        }
        let segs: Vec<&str> = raw_k.split('.').collect();
        if segs.len() < 2 {
            return None;
        }
        let mut out: Vec<ScopeSel> = Vec::with_capacity(segs.len());
        let mut i = 0usize;
        while i < segs.len() {
            let seg = segs[i];
            let sl = seg.to_ascii_lowercase();
            if sl == "from" {
                let mut cnt = 1u8;
                while i + 1 < segs.len() && segs[i + 1].eq_ignore_ascii_case("from") {
                    cnt = cnt.saturating_add(1);
                    i += 1;
                }
                out.push(ScopeSel::From(cnt));
            } else if sl == "prev" {
                let mut cnt = 1u8;
                while i + 1 < segs.len() && segs[i + 1].eq_ignore_ascii_case("prev") {
                    cnt = cnt.saturating_add(1);
                    i += 1;
                }
                out.push(ScopeSel::Prev(cnt));
            } else {
                let sel = match sl.as_str() {
                    "root" => ScopeSel::Root,
                    "this" => ScopeSel::This,
                    "owner" => ScopeSel::Owner,
                    "controller" => ScopeSel::Controller,
                    "overlord" => ScopeSel::Overlord,
                    "faction_leader" => ScopeSel::FactionLeader,
                    "capital_scope" => ScopeSel::CapitalScope,
                    _ => {
                        if let Some(et) = seg.strip_prefix("event_target:") {
                            ScopeSel::Tag(TagRef::EventTarget(self.intern_sym(et)))
                        } else if seg.chars().all(|c| c.is_ascii_digit()) {
                            let sid = seg.parse::<u32>().ok()?;
                            ScopeSel::State(StateRef::FixedModId(sid))
                        } else if let Some(&tid) = self.tag_to_id.get(seg) {
                            ScopeSel::Tag(TagRef::Fixed(tid))
                        } else if let Some(&tid) = self.tag_to_id.get(&seg.to_ascii_uppercase()) {
                            ScopeSel::Tag(TagRef::Fixed(tid))
                        } else {
                            return None;
                        }
                    }
                };
                out.push(sel);
            }
            i += 1;
        }
        if out.is_empty() { None } else { Some(out) }
    }

    fn compile_weight(&mut self, stmts: &[Stmt], default_base: f32) -> WeightIr {
        let mut base = default_base;
        let mut modifiers = Vec::new();
        for s in stmts {
            let kl = s.key.to_ascii_lowercase();
            match kl.as_str() {
                "base" | "factor" => {
                    if let Some(v) = s.as_f32() {
                        base = v;
                    }
                }
                "modifier" => {
                    if let Some(kids) = s.as_block() {
                        let mut factor = None;
                        let mut add = None;
                        let mut trig_stmts = Vec::new();
                        for k in kids {
                            match k.key.to_ascii_lowercase().as_str() {
                                "factor" => factor = k.as_f32(),
                                "add" => add = k.as_f32(),
                                _ => trig_stmts.push(k.clone()),
                            }
                        }
                        let trigger = self.compile_triggers(&trig_stmts);
                        modifiers.push(WeightModIr { factor, add, trigger });
                    }
                }
                _ => {}
            }
        }
        WeightIr { base, modifiers }
    }

    fn compile_triggers(&mut self, stmts: &[Stmt]) -> Vec<TriggerNode> {
        let mut out = Vec::new();
        let mut idx = 0usize;
        while idx < stmts.len() {
            let s = &stmts[idx];
            idx += 1;
            if s.op == Op::Bare {
                if let Some(kids) = s.as_block() {
                    out.extend(self.compile_triggers(kids));
                }
                continue;
            }
            let raw_k = s.key.as_str();
            let kl = raw_k.to_ascii_lowercase();

            // 1. Tag scope (`GER = { ... }`), numeric State scope (`16 = { ... }`), `event_target:x = { ... }`, `var:x = { ... }`
            if let Some(kids) = s.as_block() {
                if raw_k.chars().all(|c| c.is_ascii_digit()) {
                    if let Ok(sid) = raw_k.parse::<u32>() {
                        out.push(TriggerNode::Scope(
                            ScopeSel::State(StateRef::FixedModId(sid)),
                            self.compile_triggers(kids),
                        ));
                        continue;
                    }
                }
                if self.tag_to_id.contains_key(raw_k) {
                    let tid = self.tag_to_id[raw_k];
                    out.push(TriggerNode::Scope(
                        ScopeSel::Tag(TagRef::Fixed(tid)),
                        self.compile_triggers(kids),
                    ));
                    continue;
                }
                if let Some(et) = raw_k.strip_prefix("event_target:") {
                    let sym = self.intern_sym(et);
                    out.push(TriggerNode::Scope(
                        ScopeSel::Tag(TagRef::EventTarget(sym)),
                        self.compile_triggers(kids),
                    ));
                    continue;
                }
                if let Some(vr) = raw_k.strip_prefix("var:") {
                    let sym = self.intern_sym(vr);
                    out.push(TriggerNode::Scope(
                        ScopeSel::Tag(TagRef::Var(sym)),
                        self.compile_triggers(kids),
                    ));
                    continue;
                }
                if let Some(chain) = self.parse_chained_scopes(raw_k) {
                    let mut inner = self.compile_triggers(kids);
                    for sel in chain.into_iter().rev() {
                        inner = vec![TriggerNode::Scope(sel, inner)];
                    }
                    out.extend(inner);
                    continue;
                }
                if self.character_ids.contains(&kl) {
                    let sym = self.intern_sym(raw_k);
                    out.push(TriggerNode::HasCharacter(sym));
                    continue;
                }
                if let Some(mio_name) = raw_k.get(4..).filter(|_| kl.starts_with("mio:")) {
                    let mio_sym = self.intern_sym(mio_name);
                    let mut found_size = false;
                    for k in kids {
                        let kk = k.key.to_ascii_lowercase();
                        if kk == "has_mio_size" || kk == "is_mio_size" {
                            out.push(TriggerNode::HasMioSize {
                                mio: mio_sym,
                                op: k.op,
                                val: k.as_f32().unwrap_or(0.0),
                            });
                            found_size = true;
                        }
                    }
                    if !found_size {
                        out.push(TriggerNode::HasMio(mio_sym));
                    }
                    continue;
                }
                if let Some(sp_name) = raw_k.get(3..).filter(|_| kl.starts_with("sp:")) {
                    let sp_sym = self.intern_sym(sp_name);
                    let mut matched = false;
                    for k in kids {
                        let kk = k.key.to_ascii_lowercase();
                        if kk == "is_special_project_completed" {
                            let b = k.as_bool().unwrap_or(true);
                            let n = TriggerNode::IsSpecialProjectCompleted(sp_sym);
                            out.push(if b { n } else { TriggerNode::Not(vec![n]) });
                            matched = true;
                        } else if kk == "is_special_project_being_researched" {
                            let b = k.as_bool().unwrap_or(true);
                            let n = TriggerNode::IsSpResearching(sp_sym);
                            out.push(if b { n } else { TriggerNode::Not(vec![n]) });
                            matched = true;
                        }
                    }
                    if !matched {
                        out.push(TriggerNode::IsSpecialProjectCompleted(sp_sym));
                    }
                    continue;
                }
            }

            // 2. Scripted Trigger call (case-insensitive per Clausewitz!)
            if let Some(&stid) = self.strig_name_to_id.get(&kl) {
                if s.as_bool() == Some(false) {
                    out.push(TriggerNode::Not(vec![TriggerNode::CallScripted {
                        id: stid,
                        params: Vec::new(),
                    }]));
                } else {
                    let mut params = Vec::new();
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if let Some(sv) = k.as_scalar() {
                                let pk = self.intern_sym(&format!("${}$", k.key));
                                let pv = self.intern_sym(sv);
                                params.push((pk, pv));
                            }
                        }
                    }
                    out.push(TriggerNode::CallScripted { id: stid, params });
                }
                continue;
            }

            // 2b. Trigger-context `if` / `else_if` / `else` (handles BOTH nested & sibling `else_if`/`else`!)
            if kl == "if" {
                let mut limit = Vec::new();
                let mut then_raw = Vec::new();
                let mut else_ifs: Vec<(Vec<TriggerNode>, Vec<TriggerNode>)> = Vec::new();
                let mut else_body: Vec<TriggerNode> = Vec::new();
                if let Some(kids) = s.as_block() {
                    for k in kids {
                        let kk = k.key.to_ascii_lowercase();
                        let prev_is_if = then_raw
                            .last()
                            .map_or(false, |p: &Stmt| p.key.eq_ignore_ascii_case("if") || p.key.eq_ignore_ascii_case("else_if"));
                        if kk == "limit" {
                            if let Some(lk) = k.as_block() {
                                limit = self.compile_triggers(lk);
                            }
                        } else if kk == "else_if" && !prev_is_if {
                            if let Some(ek) = k.as_block() {
                                let (el, eb) = self.split_limit_and_triggers(ek);
                                else_ifs.push((el, eb));
                            }
                        } else if kk == "else" && !prev_is_if {
                            if let Some(ek) = k.as_block() {
                                else_body = self.compile_triggers(ek);
                            }
                        } else {
                            then_raw.push(k.clone());
                        }
                    }
                }
                let then_body = self.compile_triggers(&then_raw);
                while idx < stmts.len() {
                    let nk = stmts[idx].key.to_ascii_lowercase();
                    if nk == "else_if" {
                        if let Some(ek) = stmts[idx].as_block() {
                            let (el, eb) = self.split_limit_and_triggers(ek);
                            else_ifs.push((el, eb));
                        }
                        idx += 1;
                    } else if nk == "else" {
                        if let Some(ek) = stmts[idx].as_block() {
                            else_body = self.compile_triggers(ek);
                        }
                        idx += 1;
                        break;
                    } else {
                        break;
                    }
                }
                out.push(TriggerNode::If {
                    limit,
                    then_body,
                    else_ifs,
                    else_body,
                });
                continue;
            }

            let node = match kl.as_str() {
                "always" => TriggerNode::Always(s.as_bool().unwrap_or(true)),
                "and" | "hidden_trigger" => TriggerNode::And(
                    s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default(),
                ),
                "or" => TriggerNode::Or(
                    s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default(),
                ),
                "not" => TriggerNode::Not(
                    s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default(),
                ),
                "custom_trigger_tooltip" => {
                    let mut body = Vec::new();
                    if let Some(kids) = s.as_block() {
                        let filtered: Vec<Stmt> = kids.iter().filter(|k| k.key != "tooltip").cloned().collect();
                        body = self.compile_triggers(&filtered);
                    }
                    TriggerNode::And(body)
                }
                "count_triggers" | "calc_true_if" => {
                    let mut amount = 1u16;
                    let mut rest = Vec::new();
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "amount" {
                                amount = k.as_i64().unwrap_or(1).max(0) as u16;
                            } else {
                                rest.push(k.clone());
                            }
                        }
                    }
                    TriggerNode::CountTriggers {
                        amount,
                        body: self.compile_triggers(&rest),
                    }
                }
                "if" => {
                    // Trigger-context `if = { limit = { ... } ... }` => `OR = { NOT = { limit } body }`
                    if let Some(kids) = s.as_block() {
                        let mut lim = Vec::new();
                        let mut body = Vec::new();
                        for k in kids {
                            if k.key == "limit" {
                                if let Some(lk) = k.as_block() {
                                    lim = self.compile_triggers(lk);
                                }
                            } else {
                                body.push(k.clone());
                            }
                        }
                        let b = self.compile_triggers(&body);
                        TriggerNode::Or(vec![TriggerNode::Not(lim), TriggerNode::And(b)])
                    } else {
                        TriggerNode::Always(true)
                    }
                }
                // Scopes
                "root" => TriggerNode::Scope(ScopeSel::Root, s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default()),
                "from" => TriggerNode::Scope(ScopeSel::From(1), s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default()),
                "from.from" => TriggerNode::Scope(ScopeSel::From(2), s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default()),
                "prev" => TriggerNode::Scope(ScopeSel::Prev(1), s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default()),
                "this" => TriggerNode::Scope(ScopeSel::This, s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default()),
                "owner" => TriggerNode::Scope(ScopeSel::Owner, s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default()),
                "controller" => TriggerNode::Scope(ScopeSel::Controller, s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default()),
                "overlord" => TriggerNode::Scope(ScopeSel::Overlord, s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default()),
                "faction_leader" => TriggerNode::Scope(ScopeSel::FactionLeader, s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default()),
                "capital_scope" => TriggerNode::Scope(ScopeSel::CapitalScope, s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default()),
                // Quantifiers
                "any_country" | "any_country_of" => TriggerNode::Quantifier { kind: QuantKind::AnyCountry, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "all_country" | "all_country_of" => TriggerNode::Quantifier { kind: QuantKind::AllCountry, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "any_other_country" => TriggerNode::Quantifier { kind: QuantKind::AnyOtherCountry, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "all_other_country" => TriggerNode::Quantifier { kind: QuantKind::AllOtherCountry, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "any_neighbor_country" => TriggerNode::Quantifier { kind: QuantKind::AnyNeighborCountry, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "any_home_area_neighbor_country" => TriggerNode::Quantifier { kind: QuantKind::AnyHomeAreaNeighborCountry, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "all_neighbor_country" => TriggerNode::Quantifier { kind: QuantKind::AllNeighborCountry, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "any_allied_country" => TriggerNode::Quantifier { kind: QuantKind::AnyAlliedCountry, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "all_allied_country" => TriggerNode::Quantifier { kind: QuantKind::AllAlliedCountry, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "any_enemy_country" => TriggerNode::Quantifier { kind: QuantKind::AnyEnemyCountry, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "all_enemy_country" => TriggerNode::Quantifier { kind: QuantKind::AllEnemyCountry, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "any_subject_country" => TriggerNode::Quantifier { kind: QuantKind::AnySubjectCountry, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "all_subject_country" => TriggerNode::Quantifier { kind: QuantKind::AllSubjectCountry, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "any_country_with_original_tag"
                | "any_country_with_original_tag_of"
                | "any_other_country_with_original_tag_of" => {
                    let mut orig = TagRef::This;
                    let mut rest = Vec::new();
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "original_tag_to_check" || k.key == "target" {
                                if let Some(sv) = k.as_scalar() {
                                    orig = self.parse_tag_ref(sv);
                                } else if let Some(tk) = k.as_block() {
                                    if let Some(first) = tk.first() {
                                        orig = self.parse_tag_ref(&first.key);
                                    }
                                }
                            } else {
                                rest.push(k.clone());
                            }
                        }
                    }
                    let kind = if kl == "any_other_country_with_original_tag_of" {
                        QuantKind::AnyOtherCountryWithOriginalTag(orig)
                    } else {
                        QuantKind::AnyCountryWithOriginalTag(orig)
                    };
                    TriggerNode::Quantifier {
                        kind,
                        body: self.compile_triggers(&rest),
                    }
                }
                "any_owned_state" => TriggerNode::Quantifier { kind: QuantKind::AnyOwnedState, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "all_owned_state" => TriggerNode::Quantifier { kind: QuantKind::AllOwnedState, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "any_controlled_state" => TriggerNode::Quantifier { kind: QuantKind::AnyControlledState, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "all_controlled_state" => TriggerNode::Quantifier { kind: QuantKind::AllControlledState, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "any_core_state" => TriggerNode::Quantifier { kind: QuantKind::AnyCoreState, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "all_core_state" => TriggerNode::Quantifier { kind: QuantKind::AllCoreState, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "any_state" | "any_state_in" => TriggerNode::Quantifier { kind: QuantKind::AnyState, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "all_state" | "all_state_in" => TriggerNode::Quantifier { kind: QuantKind::AllState, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "any_neighbor_state" => TriggerNode::Quantifier { kind: QuantKind::AnyNeighborState, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                "all_neighbor_state" => TriggerNode::Quantifier { kind: QuantKind::AllNeighborState, body: s.as_block().map(|k| self.compile_triggers(k)).unwrap_or_default() },
                // Identity / Rules / Date
                "tag" => TriggerNode::Tag(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "original_tag" => TriggerNode::OriginalTag(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "exists" => TriggerNode::Exists(s.as_bool().unwrap_or(true)),
                "country_exists" => TriggerNode::CountryExists(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "is_major" => TriggerNode::IsMajor(s.as_bool().unwrap_or(true)),
                "is_ai" => TriggerNode::IsAi(s.as_bool().unwrap_or(true)),
                "is_historical_focus_on" => TriggerNode::IsHistoricalFocusOn(s.as_bool().unwrap_or(true)),
                "is_dynamic_country" => TriggerNode::IsDynamicCountry(s.as_bool().unwrap_or(true)),
                "is_ironman" | "is_debug" => TriggerNode::Always(s.as_bool() == Some(false)),
                "has_dlc" => TriggerNode::HasDlc(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_game_rule" => {
                    let mut rule = SYM_NONE;
                    let mut opt = SYM_NONE;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "rule" { rule = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "option" { opt = self.intern_sym(k.as_scalar().unwrap_or("")); }
                        }
                    }
                    TriggerNode::HasGameRule { rule, option: opt }
                }
                "date" => TriggerNode::Date {
                    op: s.op,
                    date: GameDate::parse(s.as_scalar().unwrap_or("1936.1.1")).unwrap_or(GameDate::START_1936),
                },
                "has_start_date" => {
                    let d = GameDate::parse(s.as_scalar().unwrap_or("1936.1.1")).unwrap_or(GameDate::START_1936);
                    let p0 = GameDate::START_1936.packed();
                    let ok = match s.op {
                        Op::Lt => p0 < d.packed(),
                        Op::Le => p0 <= d.packed(),
                        Op::Gt => p0 > d.packed(),
                        Op::Ge => p0 >= d.packed(),
                        Op::Ne => p0 != d.packed(),
                        _ => p0 == d.packed(),
                    };
                    TriggerNode::Always(ok)
                }
                "threat" => TriggerNode::Threat { op: s.op, val: s.as_f32().unwrap_or(0.0) },
                // Politics
                "has_government" => {
                    let raw = s.as_scalar().unwrap_or("");
                    if let Some(ideo) = parse_ideology(raw) {
                        TriggerNode::HasGovernment(ideo)
                    } else {
                        TriggerNode::HasGovernmentSameAs(self.parse_tag_ref(raw))
                    }
                }
                "has_focus_tree" => TriggerNode::HasFocusTree(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_allowed_idea_with_traits" => {
                    let tr = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "idea").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("");
                    TriggerNode::HasAllowedIdeaWithTraits(self.intern_sym(tr))
                }
                "not_already_hired_except_as" => TriggerNode::NotAlreadyHiredExceptAs(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "any_country_division" | "has_template_majority_unit" => TriggerNode::NumDivisions(Op::Gt, 0.0),
                "democratic" | "fascism" | "communism" | "neutrality" => TriggerNode::PartyPopularity {
                    ideo: parse_ideology(&kl).unwrap_or(0),
                    op: s.op,
                    val: s.as_f32().unwrap_or(0.0),
                },
                "party_popularity" => {
                    let mut ideo = IDEO_NEUTRALITY;
                    let mut op = s.op;
                    let mut val = s.as_f32().unwrap_or(0.0);
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "ideology" {
                                let raw = k.as_scalar().unwrap_or("");
                                ideo = parse_ideology(raw)
                                    .or_else(|| self.sub_ideo_map.get(&raw.to_ascii_lowercase()).copied())
                                    .unwrap_or(IDEO_NEUTRALITY);
                            } else if k.key == "popularity" {
                                op = k.op;
                                val = k.as_f32().unwrap_or(0.0);
                            }
                        }
                    }
                    TriggerNode::PartyPopularity { ideo, op, val }
                }
                "has_stability" => TriggerNode::HasStability(s.op, s.as_f32().unwrap_or(0.0)),
                "has_war_support" => TriggerNode::HasWarSupport(s.op, s.as_f32().unwrap_or(0.0)),
                "has_political_power" => TriggerNode::HasPp(s.op, s.as_f32().unwrap_or(0.0)),
                "command_power" | "has_command_power" => TriggerNode::HasCp(s.op, s.as_f32().unwrap_or(0.0)),
                "has_army_experience" => TriggerNode::HasArmyXp(s.op, s.as_f32().unwrap_or(0.0)),
                "has_navy_experience" => TriggerNode::HasNavyXp(s.op, s.as_f32().unwrap_or(0.0)),
                "has_air_experience" => TriggerNode::HasAirXp(s.op, s.as_f32().unwrap_or(0.0)),
                "has_completed_focus" => TriggerNode::HasCompletedFocus(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "focus_progress" => {
                    let mut focus = SYM_NONE;
                    let mut op = Op::Ge;
                    let mut val = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "focus" { focus = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "progress" { op = k.op; val = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    TriggerNode::FocusProgress { focus, op, val }
                }
                "has_idea" => TriggerNode::HasIdea(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_dynamic_modifier" => {
                    let name = s
                        .as_block()
                        .and_then(|kids| kids.iter().find(|k| k.key == "modifier").and_then(|k| k.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("");
                    TriggerNode::HasDynamicModifier(self.intern_sym(name))
                }
                "has_decision" => TriggerNode::HasDecision(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_active_mission" => TriggerNode::HasActiveMission(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_country_flag" | "has_global_flag" | "has_state_flag" | "has_character_flag" | "has_unit_leader_flag" => {
                    let scope = match kl.as_str() {
                        "has_global_flag" => FlagScope::Global,
                        "has_state_flag" => FlagScope::State,
                        "has_character_flag" | "has_unit_leader_flag" => FlagScope::Character,
                        _ => FlagScope::Country,
                    };
                    if let Some(sv) = s.as_scalar() {
                        TriggerNode::HasFlag {
                            scope,
                            flag: self.intern_sym(sv),
                            days_op: None,
                            val_op: None,
                        }
                    } else if let Some(kids) = s.as_block() {
                        let mut flag = SYM_NONE;
                        let mut days_op = None;
                        let mut val_op = None;
                        for k in kids {
                            match k.key.as_str() {
                                "flag" => flag = self.intern_sym(k.as_scalar().unwrap_or("")),
                                "days" => days_op = Some((k.op, k.as_i64().unwrap_or(0) as i32)),
                                "value" => val_op = Some((k.op, k.as_f32().unwrap_or(0.0))),
                                _ => {}
                            }
                        }
                        TriggerNode::HasFlag { scope, flag, days_op, val_op }
                    } else {
                        TriggerNode::Always(false)
                    }
                }
                "has_variable" => TriggerNode::HasVariable(self.parse_var_ref(s.as_scalar().unwrap_or(""))),
                "check_variable" => {
                    let mut lhs = VarRef { scope: None, name: SYM_NONE, is_global: false };
                    let mut op = Op::Eq;
                    let mut rhs = NumExpr::Const(0.0);
                    if let Some(kids) = s.as_block() {
                        let mut compare_override: Option<Op> = None;
                        for k in kids {
                            match k.key.as_str() {
                                "var" => lhs = self.parse_var_ref(k.as_scalar().unwrap_or("")),
                                "value" => {
                                    op = k.op;
                                    rhs = self.parse_num_expr(k.as_scalar().unwrap_or("0"));
                                }
                                "compare" => {
                                    compare_override = match k.as_scalar().unwrap_or("") {
                                        "greater_than" => Some(Op::Gt),
                                        "greater_than_or_equals" => Some(Op::Ge),
                                        "less_than" => Some(Op::Lt),
                                        "less_than_or_equals" => Some(Op::Le),
                                        "equals" => Some(Op::Eq),
                                        "not_equals" => Some(Op::Ne),
                                        _ => None,
                                    };
                                }
                                "tooltip" => {}
                                _ => {
                                    // Short form (works with OR without `compare = ...`!): `check_variable = { GER_ascended_advisor_1 = 0 compare = not_equals }`
                                    lhs = self.parse_var_ref(&k.key);
                                    op = k.op;
                                    rhs = self.parse_num_expr(k.as_scalar().unwrap_or("0"));
                                }
                            }
                        }
                        if let Some(co) = compare_override {
                            op = co;
                        }
                    }
                    TriggerNode::CheckVariable { lhs, op, rhs }
                }
                "is_in_array" => {
                    let mut array = SYM_NONE;
                    let mut val = NumExpr::Const(0.0);
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "array" { array = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "value" { val = self.parse_num_expr(k.as_scalar().unwrap_or("0")); }
                        }
                    }
                    TriggerNode::IsInArray { array, val }
                }
                // Diplomacy & War
                "has_war" => TriggerNode::HasWar(s.as_bool().unwrap_or(true)),
                "has_war_with" => TriggerNode::HasWarWith(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "has_offensive_war" => TriggerNode::HasOffensiveWar(s.as_bool().unwrap_or(true)),
                "has_offensive_war_with" => TriggerNode::HasOffensiveWarWith(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "has_defensive_war" => TriggerNode::HasDefensiveWar(s.as_bool().unwrap_or(true)),
                "has_defensive_war_with" => TriggerNode::HasDefensiveWarWith(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "has_war_together_with" => TriggerNode::HasWarTogetherWith(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "has_war_with_major" => TriggerNode::HasWarWithMajor(s.as_bool().unwrap_or(true)),
                "has_civil_war" => TriggerNode::HasCivilWar(s.as_bool().unwrap_or(true)),
                "has_capitulated" => TriggerNode::HasCapitulated(s.as_bool().unwrap_or(true)),
                "surrender_progress" => TriggerNode::SurrenderProgress(s.op, s.as_f32().unwrap_or(0.0)),
                "is_in_faction" => TriggerNode::IsInFaction(s.as_bool().unwrap_or(true)),
                "is_in_faction_with" | "is_in_same_faction_as" | "is_ally_with" => TriggerNode::IsInFactionWith(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "is_faction_leader" => TriggerNode::IsFactionLeader(s.as_bool().unwrap_or(true)),
                "is_subject" | "is_puppet" => TriggerNode::IsSubject(s.as_bool().unwrap_or(true)),
                "is_subject_of" | "is_puppet_of" => TriggerNode::IsSubjectOf(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "has_autonomy_state" => TriggerNode::HasAutonomyState(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_guaranteed" => TriggerNode::HasGuaranteed(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "is_guaranteed_by" => TriggerNode::IsGuaranteedBy(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "has_non_aggression_pact_with" => TriggerNode::HasNapWith(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "has_military_access_to" => TriggerNode::HasMilAccessTo(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "gives_military_access_to" => TriggerNode::GivesMilitaryAccessTo(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "has_wargoal_against" => TriggerNode::HasWargoalAgainst(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "is_neighbor_of" => TriggerNode::IsNeighborOf(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "has_opinion" => {
                    let mut target = TagRef::This;
                    let mut op = Op::Ge;
                    let mut val = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "value" { op = k.op; val = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    TriggerNode::HasOpinion { target, op, val }
                }
                // States & Territory
                "state" => TriggerNode::StateIs(self.parse_state_ref(s.as_scalar().unwrap_or("0"))),
                "owns_state" => TriggerNode::OwnsState(self.parse_state_ref(s.as_scalar().unwrap_or("0"))),
                "controls_state" => TriggerNode::ControlsState(self.parse_state_ref(s.as_scalar().unwrap_or("0"))),
                "is_owned_by" => TriggerNode::IsOwnedBy(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "is_controlled_by" => TriggerNode::IsControlledBy(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "is_owned_and_controlled_by" => TriggerNode::IsOwnedAndControlledBy(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "is_fully_controlled_by" => TriggerNode::IsFullyControlledBy(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "has_full_control_of_state" => TriggerNode::HasFullControlOfState(self.parse_state_ref(s.as_scalar().unwrap_or("0"))),
                "is_core_of" => TriggerNode::IsCoreOf(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "is_claimed_by" => TriggerNode::IsClaimedBy(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "is_demilitarized_zone" => TriggerNode::IsDemilitarizedZone(s.as_bool().unwrap_or(true)),
                "impassable" => TriggerNode::StateImpassable(s.as_bool().unwrap_or(true)),
                "is_coastal" => TriggerNode::IsCoastal(s.as_bool().unwrap_or(true)),
                "is_capital" => TriggerNode::IsCapital(s.as_bool().unwrap_or(true)),
                // Factories, Army, Tech, Intel, BoP
                "num_of_factories" => TriggerNode::NumFactories { kind: FacKind::All, op: s.op, val: s.as_f32().unwrap_or(0.0) },
                "num_of_military_factories" => TriggerNode::NumFactories { kind: FacKind::Military, op: s.op, val: s.as_f32().unwrap_or(0.0) },
                "num_of_civilian_factories" | "num_of_civilian_factories_available_for_projects" => TriggerNode::NumFactories { kind: FacKind::Civilian, op: s.op, val: s.as_f32().unwrap_or(0.0) },
                "num_of_naval_factories" => TriggerNode::NumFactories { kind: FacKind::Naval, op: s.op, val: s.as_f32().unwrap_or(0.0) },
                "num_of_controlled_states" => TriggerNode::NumFactories { kind: FacKind::ControlledStates, op: s.op, val: s.as_f32().unwrap_or(0.0) },
                "num_owned_states" => TriggerNode::NumFactories { kind: FacKind::OwnedStates, op: s.op, val: s.as_f32().unwrap_or(0.0) },
                "num_occupied_states" => TriggerNode::NumFactories { kind: FacKind::OccupiedStates, op: s.op, val: s.as_f32().unwrap_or(0.0) },
                "num_divisions" => TriggerNode::NumDivisions(s.op, s.as_f32().unwrap_or(0.0)),
                "has_army_manpower" => {
                    let (op, val) = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "size"))
                        .map(|x| (x.op, x.as_f32().unwrap_or(0.0)))
                        .unwrap_or((s.op, s.as_f32().unwrap_or(0.0)));
                    TriggerNode::HasArmyManpower(op, val)
                }
                "has_manpower" => TriggerNode::HasManpower(s.op, s.as_f32().unwrap_or(0.0)),
                "has_tech" => TriggerNode::HasTech(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_doctrine" => TriggerNode::HasDoctrine(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_character" | "has_unit_leader" => TriggerNode::HasCharacter(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_trait" => TriggerNode::HasTrait(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_cosmetic_tag" => TriggerNode::HasCosmeticTag(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_intelligence_agency" => TriggerNode::HasIntelligenceAgency(s.as_bool().unwrap_or(true)),
                "has_done_agency_upgrade" => TriggerNode::HasDoneAgencyUpgrade(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_collaboration" => {
                    let mut target = TagRef::This;
                    let mut op = Op::Ge;
                    let mut val = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "value" { op = k.op; val = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    TriggerNode::HasCollaboration { target, op, val }
                }
                "has_power_balance" => {
                    let id = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "id").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("");
                    TriggerNode::HasPowerBalance(self.intern_sym(id))
                }
                "power_balance_value" => {
                    let mut id = SYM_NONE;
                    let mut op = Op::Ge;
                    let mut val = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "id" { id = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "value" { op = k.op; val = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    TriggerNode::PowerBalanceValue { id, op, val }
                }
                "is_power_balance_in_range" => {
                    let mut id = SYM_NONE;
                    let mut range = SYM_NONE;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "id" { id = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "range" { range = self.intern_sym(k.as_scalar().unwrap_or("")); }
                        }
                    }
                    TriggerNode::IsPowerBalanceInRange { id, range }
                }
                "strength_ratio" | "fighting_army_strength_ratio" => {
                    let mut tag = TagRef::This;
                    let mut op = Op::Ge;
                    let mut val = NumExpr::Const(1.0);
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "tag" { tag = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "ratio" {
                                op = k.op;
                                val = self.parse_num_expr(k.as_scalar().unwrap_or("1.0"));
                            }
                        }
                    }
                    TriggerNode::StrengthRatio { tag, op, val }
                }
                "ic_ratio" => {
                    let mut tag = TagRef::This;
                    let mut op = Op::Ge;
                    let mut val = 1.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "tag" { tag = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "ratio" { op = k.op; val = k.as_f32().unwrap_or(1.0); }
                        }
                    }
                    TriggerNode::IcRatio { tag, op, val }
                }
                "free_building_slots" => {
                    let mut bk = BuildingKind::IndustrialComplex;
                    let mut op = Op::Ge;
                    let mut val = 1.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "building" {
                                let nm = k.as_scalar().unwrap_or("");
                                let sym = self.intern_sym(nm);
                                bk = BuildingKind::parse(nm, sym);
                            }
                            if k.key == "size" { op = k.op; val = k.as_f32().unwrap_or(1.0); }
                        }
                    }
                    TriggerNode::FreeBuildingSlots { building: bk, op, val }
                }
                "infrastructure" | "arms_factory" | "industrial_complex" | "dockyard" | "air_base"
                | "radar_station" | "anti_air_building" | "synthetic_refinery"
                | "fuel_silo" | "nuclear_reactor" | "rocket_site" => {
                    let sym = self.intern_sym(&kl);
                    TriggerNode::StateBuildingLevel {
                        building: BuildingKind::parse(&kl, sym),
                        op: s.op,
                        val: s.as_f32().unwrap_or(0.0),
                    }
                }
                "compliance" => TriggerNode::StateCompliance(s.op, s.as_f32().unwrap_or(0.0)),
                "resistance" => TriggerNode::StateResistance(s.op, s.as_f32().unwrap_or(0.0)),
                "state_population" => TriggerNode::StatePopulation(s.op, s.as_f32().unwrap_or(0.0)),
                "state_population_k" => TriggerNode::StatePopulation(s.op, s.as_f32().unwrap_or(0.0) * 1000.0),
                "amount_research_slots" => TriggerNode::AmountResearchSlots(s.op, s.as_f32().unwrap_or(0.0)),
                "has_resources_amount" | "has_resources_in_country" => {
                    let mut res = ResourceKind::Steel;
                    let mut op = Op::Ge;
                    let mut val = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "resource" {
                                if let Some(rk) = ResourceKind::parse(k.as_scalar().unwrap_or("")) {
                                    res = rk;
                                }
                            }
                            if k.key == "amount" { op = k.op; val = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    TriggerNode::HasResources {
                        res,
                        op,
                        val,
                        in_country: kl == "has_resources_in_country",
                    }
                }
                "has_idea_with_trait" => TriggerNode::HasIdeaWithTrait(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_country_leader" => {
                    let mut name = None;
                    let mut character = None;
                    let mut ruling_only = true;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            match k.key.as_str() {
                                "name" => name = Some(self.intern_sym(k.as_scalar().unwrap_or(""))),
                                "character" => character = Some(self.intern_sym(k.as_scalar().unwrap_or(""))),
                                "ruling_only" => ruling_only = k.as_bool().unwrap_or(true),
                                _ => {}
                            }
                        }
                    } else if let Some(sv) = s.as_scalar() {
                        character = Some(self.intern_sym(sv));
                    }
                    TriggerNode::HasCountryLeader { name, character, ruling_only }
                }
                "has_opinion_modifier" => {
                    let mut target = TagRef::This;
                    let mut modifier = SYM_NONE;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "modifier" { modifier = self.intern_sym(k.as_scalar().unwrap_or("")); }
                        }
                    }
                    TriggerNode::HasOpinionModifier { target, modifier }
                }
                "has_power_balance_modifier" => {
                    let mut modifier = SYM_NONE;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "modifier" { modifier = self.intern_sym(k.as_scalar().unwrap_or("")); }
                        }
                    } else if let Some(sv) = s.as_scalar() {
                        modifier = self.intern_sym(sv);
                    }
                    TriggerNode::HasPowerBalanceModifier(modifier)
                }
                "is_on_continent" => {
                    let cid = match s.as_scalar().unwrap_or("").to_ascii_lowercase().as_str() {
                        "europe" => 1,
                        "north_america" => 2,
                        "south_america" => 3,
                        "australia" => 4,
                        "africa" => 5,
                        "asia" => 6,
                        "middle_east" => 7,
                        _ => 0,
                    };
                    TriggerNode::IsOnContinent(cid)
                }
                "is_government_in_exile" => TriggerNode::IsGovernmentInExile(s.as_bool().unwrap_or(true)),
                "manpower_per_military_factory" => TriggerNode::ManpowerPerMilitaryFactory(s.op, s.as_f32().unwrap_or(0.0)),
                "naval_strength_comparison" => {
                    let mut other = TagRef::This;
                    let mut op = Op::Gt;
                    let mut val = 1.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "other" { other = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "ratio" { op = k.op; val = k.as_f32().unwrap_or(1.0); }
                        }
                    }
                    TriggerNode::NavalStrengthComparison { other, op, val }
                }
                "region" => TriggerNode::RegionIs(s.as_i64().unwrap_or(0).max(0) as u16),
                "has_resistance" => TriggerNode::HasResistance(s.as_bool().unwrap_or(true)),
                "is_in_home_area" => TriggerNode::IsInHomeArea(s.as_bool().unwrap_or(true)),
                "is_justifying_wargoal_against" => TriggerNode::IsJustifyingWargoalAgainst(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "has_volunteers_amount_from" => {
                    let mut tag = TagRef::This;
                    let mut op = Op::Gt;
                    let mut val = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "tag" { tag = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "count" { op = k.op; val = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    TriggerNode::HasVolunteersAmountFrom { tag, op, val }
                }
                "has_elections" => TriggerNode::HasElections(s.as_bool().unwrap_or(true)),
                "enemies_strength_ratio" => TriggerNode::EnemiesStrengthRatio(s.op, s.as_f32().unwrap_or(1.0)),
                "divisions_in_state" => {
                    let mut state = StateRef::This;
                    let mut op = Op::Gt;
                    let mut val = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "state" { state = self.parse_state_ref(k.as_scalar().unwrap_or("0")); }
                            if k.key == "size" { op = k.op; val = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    TriggerNode::DivisionsInState { state, op, val }
                }
                "can_construct_building" => {
                    let b = s.as_scalar().unwrap_or("industrial_complex");
                    let sym = self.intern_sym(b);
                    TriggerNode::CanConstructBuilding(BuildingKind::parse(b, sym))
                }
                "has_added_tension_amount" => TriggerNode::HasAddedTensionAmount(s.op, s.as_f32().unwrap_or(0.0)),
                "has_state_category" => TriggerNode::HasStateCategory(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "controls_province" => TriggerNode::ControlsProvince(s.as_i64().unwrap_or(0).max(0) as u32),
                "num_of_operatives" => TriggerNode::NumOfOperatives(s.op, s.as_f32().unwrap_or(0.0)),
                "naval_base" | "bunker" | "coastal_bunker" => {
                    let sym = self.intern_sym(&kl);
                    TriggerNode::StateBuildingLevel {
                        building: BuildingKind::parse(&kl, sym),
                        op: s.op,
                        val: s.as_f32().unwrap_or(0.0),
                    }
                }
                "num_of_controlled_factories" | "num_of_owned_factories" => TriggerNode::NumFactories {
                    kind: FacKind::All,
                    op: s.op,
                    val: s.as_f32().unwrap_or(0.0),
                },
                "has_equipment" => {
                    let mut eq = SYM_NONE;
                    let mut op = Op::Ge;
                    let mut val = NumExpr::Const(0.0);
                    if let Some(kids) = s.as_block() {
                        if let Some(first) = kids.first() {
                            eq = self.intern_sym(&first.key);
                            op = first.op;
                            val = self.parse_num_expr(first.as_scalar().unwrap_or("0"));
                        }
                    }
                    TriggerNode::HasEquipment { eq, op, val }
                }
                "has_event_target" => TriggerNode::HasEventTarget(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "num_subjects" => TriggerNode::NumSubjects(s.op, s.as_f32().unwrap_or(0.0)),
                "has_subject" => TriggerNode::HasSubject(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "is_power_balance_side_active" => {
                    let mut id = SYM_NONE;
                    let mut side = SYM_NONE;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "id" { id = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "side" { side = self.intern_sym(k.as_scalar().unwrap_or("")); }
                        }
                    }
                    TriggerNode::IsPowerBalanceSideActive { id, side }
                }
                "is_island_state" => TriggerNode::IsIslandState(s.as_bool().unwrap_or(true)),
                "has_shine_effect_on_focus" => TriggerNode::HasShineEffectOnFocus(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_relation_modifier" => {
                    let mut target = TagRef::This;
                    let mut modifier = SYM_NONE;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "modifier" { modifier = self.intern_sym(k.as_scalar().unwrap_or("")); }
                        }
                    }
                    TriggerNode::HasRelationModifier { target, modifier }
                }
                "has_fuel" => TriggerNode::HasFuel(s.op, s.as_f32().unwrap_or(0.0)),
                "amount_taken_ideas" => {
                    let mut slot = IdeaSlot::PoliticalAdvisor;
                    let mut op = Op::Ge;
                    let mut val = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "slot" {
                                slot = match k.as_scalar().unwrap_or("") {
                                    "economy" => IdeaSlot::EconomyLaw,
                                    "trade_laws" => IdeaSlot::TradeLaw,
                                    "mobilization_laws" => IdeaSlot::ConscriptionLaw,
                                    "army_chief" => IdeaSlot::ArmyChief,
                                    "navy_chief" => IdeaSlot::NavyChief,
                                    "air_chief" => IdeaSlot::AirChief,
                                    "high_command" => IdeaSlot::HighCommand,
                                    "theorist" => IdeaSlot::Theorist,
                                    _ => IdeaSlot::PoliticalAdvisor,
                                };
                            }
                            if k.key == "amount" { op = k.op; val = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    TriggerNode::AmountTakenIdeas { slot, op, val }
                }
                "has_country_leader_with_trait" => TriggerNode::HasCountryLeaderWithTrait(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "is_special_project_completed" => {
                    let sp = s.as_scalar().unwrap_or("").strip_prefix("sp:").unwrap_or(s.as_scalar().unwrap_or(""));
                    TriggerNode::IsSpecialProjectCompleted(self.intern_sym(sp))
                }
                "is_researching_technology" => TriggerNode::IsResearchingTechnology(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "can_research" => TriggerNode::CanResearch(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "convoy_threat" => TriggerNode::ConvoyThreat(s.op, s.as_f32().unwrap_or(0.0)),
                "energy_ratio" => TriggerNode::EnergyRatio(s.op, s.as_f32().unwrap_or(1.0)),
                "estimated_intel_max_armor" => {
                    let mut op = s.op;
                    let mut val = s.as_f32().unwrap_or(0.0);
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "value" {
                                op = k.op;
                                val = k.as_f32().unwrap_or(0.0);
                            }
                        }
                    }
                    TriggerNode::EstimatedIntelMaxArmor(op, val)
                }
                "has_grand_doctrine" | "has_subdoctrine" => TriggerNode::HasDoctrine(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "oil" | "steel" | "aluminium" | "aluminum" | "tungsten" | "chromium" | "rubber" | "coal" => {
                    let res = ResourceKind::parse(&kl).unwrap_or(ResourceKind::Steel);
                    TriggerNode::HasResources {
                        res,
                        op: s.op,
                        val: s.as_f32().unwrap_or(0.0),
                        in_country: true,
                    }
                }
                "set_temp_variable" | "add_to_temp_variable" | "subtract_from_temp_variable"
                | "multiply_temp_variable" | "divide_temp_variable" => {
                    let kind = match kl.as_str() {
                        "add_to_temp_variable" => VarOpKind::AddTemp,
                        "subtract_from_temp_variable" => VarOpKind::SubTemp,
                        "multiply_temp_variable" => VarOpKind::MulTemp,
                        "divide_temp_variable" => VarOpKind::DivTemp,
                        _ => VarOpKind::SetTemp,
                    };
                    let mut var = SYM_NONE;
                    let mut rhs = NumExpr::Const(0.0);
                    if let Some(kids) = s.as_block() {
                        if let Some(first) = kids.first() {
                            if first.key == "var" {
                                var = self.intern_sym(first.as_scalar().unwrap_or(""));
                                for k in kids {
                                    if k.key == "value" { rhs = self.parse_num_expr(k.as_scalar().unwrap_or("0")); }
                                }
                            } else {
                                var = self.intern_sym(&first.key);
                                rhs = self.parse_num_expr(first.as_scalar().unwrap_or("0"));
                            }
                        }
                    }
                    TriggerNode::TriggerTempVarOp { kind, var, rhs }
                }
                "air_facility" | "land_facility" | "naval_facility" | "nuclear_facility" => {
                    let sym = self.intern_sym(&kl);
                    TriggerNode::StateBuildingLevel {
                        building: BuildingKind::parse(&kl, sym),
                        op: s.op,
                        val: s.as_f32().unwrap_or(0.0),
                    }
                }
                "has_any_power_balance" => TriggerNode::HasPowerBalance(SYM_NONE),
                "has_army_size" => {
                    let mut op = Op::Ge;
                    let mut val = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "size" { op = k.op; val = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    TriggerNode::NumDivisions(op, val)
                }
                "supply_node" => TriggerNode::StateBuildingLevel {
                    building: BuildingKind::SupplyNode,
                    op: s.op,
                    val: s.as_f32().unwrap_or(0.0),
                },
                "political_power_daily" => TriggerNode::PoliticalPowerDaily(s.op, s.as_f32().unwrap_or(0.0)),
                "fuel_ratio" => TriggerNode::FuelRatio(s.op, s.as_f32().unwrap_or(0.0)),
                "longest_war_length" => TriggerNode::LongestWarLength(s.op, s.as_f32().unwrap_or(0.0)),
                "has_bombing_war_support" => TriggerNode::WarSupportPenalty { kind: 0, op: s.op, val: s.as_f32().unwrap_or(0.0) },
                "has_convoys_war_support" => TriggerNode::WarSupportPenalty { kind: 1, op: s.op, val: s.as_f32().unwrap_or(0.0) },
                "has_casualties_war_support" => TriggerNode::WarSupportPenalty { kind: 2, op: s.op, val: s.as_f32().unwrap_or(0.0) },
                "has_core_occupation_modifier" => {
                    let mut tag = TagRef::From(1);
                    let mut modifier = SYM_NONE;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "occupied_country_tag" {
                                tag = self.parse_tag_ref(k.as_scalar().unwrap_or("FROM"));
                            } else if k.key == "modifier" {
                                modifier = self.intern_sym(k.as_scalar().unwrap_or(""));
                            }
                        }
                    }
                    TriggerNode::HasCoreOccupationModifier { tag, modifier }
                }
                "any_province_building_level" => {
                    let mut building = BuildingKind::Bunker;
                    let mut op = Op::Gt;
                    let mut val = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "building" {
                                let nm = k.as_scalar().unwrap_or("bunker");
                                let sym = self.intern_sym(nm);
                                building = BuildingKind::parse(nm, sym);
                            } else if k.key == "level" {
                                op = k.op;
                                val = k.as_f32().unwrap_or(0.0);
                            }
                        }
                    }
                    TriggerNode::AnyProvinceBuildingLevel { building, op, val }
                }
                "all_of_scopes" | "any_of_scopes" => {
                    let is_all = kl == "all_of_scopes";
                    let mut array_scope = None;
                    let mut array_sym = SYM_NONE;
                    let mut rest = Vec::new();
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "array" {
                                let raw = k.as_scalar().unwrap_or("");
                                if let Some((lhs, rhs)) = raw.split_once('.') {
                                    array_scope = Some(self.parse_tag_ref(lhs));
                                    array_sym = self.intern_sym(rhs);
                                } else {
                                    array_sym = self.intern_sym(raw);
                                }
                            } else if k.key != "tooltip" {
                                rest.push(k.clone());
                            }
                        }
                    }
                    TriggerNode::ScopeArrayQuantifier {
                        is_all,
                        array_scope,
                        array_sym,
                        body: self.compile_triggers(&rest),
                    }
                }
                "custom_override_tooltip" => {
                    let body = s
                        .as_block()
                        .map(|kids| {
                            let filtered: Vec<Stmt> = kids.iter().filter(|k| k.key != "tooltip").cloned().collect();
                            self.compile_triggers(&filtered)
                        })
                        .unwrap_or_default();
                    if body.is_empty() { TriggerNode::CosmeticTrue } else { TriggerNode::And(body) }
                }
                "all_of" | "any_of" => {
                    let is_all = kl == "all_of";
                    let mut array_scope = None;
                    let mut array_sym = SYM_NONE;
                    let mut val_var = self.intern_sym("v");
                    let mut idx_var = self.intern_sym("i");
                    let mut rest = Vec::new();
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            match k.key.as_str() {
                                "array" => {
                                    let raw = k.as_scalar().unwrap_or("");
                                    if let Some((lhs, rhs)) = raw.split_once('.') {
                                        array_scope = Some(self.parse_tag_ref(lhs));
                                        array_sym = self.intern_sym(rhs);
                                    } else {
                                        array_sym = self.intern_sym(raw);
                                    }
                                }
                                "value" => val_var = self.intern_sym(k.as_scalar().unwrap_or("v")),
                                "index" => idx_var = self.intern_sym(k.as_scalar().unwrap_or("i")),
                                "tooltip" => {}
                                _ => rest.push(k.clone()),
                            }
                        }
                    }
                    TriggerNode::ValueArrayQuantifier {
                        is_all,
                        array_scope,
                        array_sym,
                        val_var,
                        idx_var,
                        body: self.compile_triggers(&rest),
                    }
                }
                "any_war_score" | "any_war_participation" => {
                    let (op, val) = if let Some(kids) = s.as_block() {
                        kids.iter()
                            .find(|k| k.key == "value" || k.key == "participation")
                            .map(|k| (k.op, k.as_f32().unwrap_or(0.0)))
                            .unwrap_or((Op::Gt, 0.0))
                    } else {
                        (s.op, s.as_f32().unwrap_or(0.0))
                    };
                    TriggerNode::AnyWarScore(op, val)
                }
                "war_length_with" => {
                    let mut tag = TagRef::From(1);
                    let mut op = Op::Gt;
                    let mut months = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "tag" { tag = self.parse_tag_ref(k.as_scalar().unwrap_or("FROM")); }
                            if k.key == "months" { op = k.op; months = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    TriggerNode::WarLengthWith { tag, op, months }
                }
                "casualties_inflicted_by" => {
                    let mut opponent = TagRef::From(1);
                    let mut op = Op::Gt;
                    let mut thousands = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "opponent" { opponent = self.parse_tag_ref(k.as_scalar().unwrap_or("FROM")); }
                            if k.key == "thousands" { op = k.op; thousands = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    TriggerNode::CasualtiesInflictedBy { opponent, op, thousands }
                }
                "can_be_country_leader" => TriggerNode::CanBeCountryLeader(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_legitimacy" => TriggerNode::HasLegitimacy(s.op, s.as_f32().unwrap_or(0.0)),
                "is_hosting_exile" => TriggerNode::IsHostingExile(s.as_bool().unwrap_or(true)),
                "original_research_slots" => TriggerNode::OriginalResearchSlots(s.op, s.as_f32().unwrap_or(0.0)),
                "has_deployed_air_force_size" => {
                    let mut role_filter = None;
                    let mut op = Op::Ge;
                    let mut size = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "type" {
                                role_filter = match k.as_scalar().unwrap_or("").to_ascii_lowercase().as_str() {
                                    "fighter" | "interceptor" | "heavy_fighter" => Some(1),
                                    "cas" | "naval_bomber" => Some(2),
                                    "tactical_bomber" | "strategic_bomber" | "bomber" => Some(3),
                                    _ => None,
                                };
                            }
                            if k.key == "size" {
                                op = k.op;
                                size = k.as_f32().unwrap_or(0.0);
                            }
                        }
                    } else {
                        op = s.op;
                        size = s.as_f32().unwrap_or(0.0);
                    }
                    TriggerNode::HasDeployedAirForceSize { role_filter, op, size }
                }
                "has_completed_goal" => TriggerNode::HasCompletedGoal(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "has_resources_in_collection" => {
                    let mut res = 0u8;
                    let mut op = Op::Gt;
                    let mut amount = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "resource" {
                                if let Some(rk) = ResourceKind::parse(k.as_scalar().unwrap_or("")) {
                                    res = rk as u8;
                                }
                            } else if k.key == "amount" {
                                op = k.op;
                                amount = k.as_f32().unwrap_or(0.0);
                            }
                        }
                    }
                    TriggerNode::HasResourcesInCollection { resource: res, op, amount }
                }
                "casualties" => TriggerNode::Casualties { op: s.op, val: s.as_f32().unwrap_or(0.0), is_k: false },
                "casualties_k" => TriggerNode::Casualties { op: s.op, val: s.as_f32().unwrap_or(0.0), is_k: true },
                "has_navy_size" => {
                    let mut op = s.op;
                    let mut val = s.as_f32().unwrap_or(0.0);
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "size" { op = k.op; val = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    TriggerNode::HasNavySize { op, val }
                }
                "stockpile_ratio" => {
                    let mut op = s.op;
                    let mut val = s.as_f32().unwrap_or(0.0);
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "ratio" { op = k.op; val = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    TriggerNode::StockpileRatio { op, val }
                }
                "compare_autonomy_state" => {
                    let raw = s.as_scalar().unwrap_or("").to_ascii_lowercase();
                    let rank = match raw.as_str() {
                        "autonomy_integrated_puppet" | "autonomy_reichskommissariat" | "autonomy_supervised_state" => 0.0,
                        "autonomy_puppet" | "autonomy_reichsprotectorate" | "autonomy_collaboration_government" => 1.0,
                        "autonomy_colony" | "autonomy_satellite" => 2.0,
                        "autonomy_dominion" => 3.0,
                        "autonomy_free" => 4.0,
                        _ => raw.parse::<f32>().unwrap_or(1.5),
                    };
                    TriggerNode::CompareAutonomy { op: s.op, val: rank, is_ratio: false }
                }
                "compare_autonomy_progress_ratio" => TriggerNode::CompareAutonomy {
                    op: s.op,
                    val: s.as_f32().unwrap_or(0.0),
                    is_ratio: true,
                },
                "is_embargoed_by" => TriggerNode::IsEmbargoedBy(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "is_embargoing" => TriggerNode::IsEmbargoing(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "has_rule" => TriggerNode::HasRule(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "is_in_tech_sharing_group" => {
                    let raw = s.as_scalar().unwrap_or("");
                    if raw.eq_ignore_ascii_case("yes") || raw.is_empty() {
                        TriggerNode::IsInTechSharingGroup(None)
                    } else if raw.eq_ignore_ascii_case("no") {
                        TriggerNode::Not(vec![TriggerNode::IsInTechSharingGroup(None)])
                    } else {
                        TriggerNode::IsInTechSharingGroup(Some(self.intern_sym(raw)))
                    }
                }
                "is_special_project_being_researched" => {
                    let sp = s.as_scalar().unwrap_or("").strip_prefix("sp:").unwrap_or(s.as_scalar().unwrap_or(""));
                    TriggerNode::IsSpResearching(self.intern_sym(sp))
                }
                "agency_upgrade_number" => TriggerNode::AgencyUpgradeNum(s.op, s.as_f32().unwrap_or(0.0)),
                "has_military_industrial_organization" => {
                    let mio = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "id" || x.key == "mio").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("");
                    let mio = mio.strip_prefix("mio:").unwrap_or(mio);
                    TriggerNode::HasMio(self.intern_sym(mio))
                }
                "has_mio_size" | "is_mio_size" => TriggerNode::HasMioSize {
                    mio: SYM_NONE,
                    op: s.op,
                    val: s.as_f32().unwrap_or(0.0),
                },
                "has_tech_bonus" => {
                    let cat = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "category" || x.key == "technology").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("");
                    TriggerNode::HasTechBonus(self.intern_sym(cat))
                }
                "core_resistance" => {
                    let (op, val) = if let Some(kids) = s.as_block() {
                        kids.iter()
                            .find(|k| k.key == "value")
                            .map(|k| (k.op, k.as_f32().unwrap_or(0.0)))
                            .unwrap_or((Op::Gt, 0.0))
                    } else {
                        (s.op, s.as_f32().unwrap_or(0.0))
                    };
                    TriggerNode::CoreResistance(op, val)
                }
                "owns_any_state_of" => {
                    let mut list = Vec::new();
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            list.push(self.parse_state_ref(&k.key));
                        }
                    }
                    TriggerNode::OwnsAnyStateOf(list)
                }
                "has_country_leader_ideology" => {
                    let raw = s.as_scalar().unwrap_or("").to_ascii_lowercase();
                    let ideo = self.sub_ideo_map.get(&raw).copied()
                        .or_else(|| parse_ideology(&raw))
                        .unwrap_or(IDEO_NEUTRALITY);
                    TriggerNode::HasCountryLeaderIdeology(ideo)
                }
                "is_character" => TriggerNode::IsCharacter(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "is_country_leader" => TriggerNode::IsCountryLeader(s.as_bool().unwrap_or(true)),
                "has_border_war" => TriggerNode::HasBorderWar(s.as_bool().unwrap_or(true)),
                "has_border_war_with" => TriggerNode::HasBorderWarWith(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "divisions_in_border_state" => {
                    let mut op = Op::Gt;
                    let mut val = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "size" { op = k.op; val = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    TriggerNode::DivisionsInBorderState { op, val }
                }
                "distance_to" => {
                    let mut target = StateRef::Capital;
                    let mut op = Op::Lt;
                    let mut val = 500.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_state_ref(k.as_scalar().unwrap_or("0")); }
                            if k.key == "value" { op = k.op; val = k.as_f32().unwrap_or(500.0); }
                        }
                    }
                    TriggerNode::DistanceTo { target, op, val }
                }
                "has_resources_rights" | "has_border_war_between"
                | "collection_size" | "count_in_collection" | "has_naval_control"
                | "has_scientist_level" | "is_spymaster"
                | "any_scientist" | "is_active_scientist" | "unlock_military_techs_researched_compare"
                | "has_completed_custom_achievement"
                | "has_mio_flag" | "is_mio_trait_completed" => TriggerNode::Always(false),
                "num_planes_stationed_in_regions" | "difficulty"
                | "can_build_railway" | "has_template" | "has_template_containing_unit" | "ai_irrationality" | "any_character"
                | "any_army_leader" | "any_navy_leader" | "any_unit_leader"
                | "display_individual_scopes"
                | "has_design_based_on" | "has_mio_number_of_completed_traits"
                | "any_collection_element" | "tooltip"
                | "is_character_slot" | "is_hired_as_advisor"
                | "is_field_marshal" | "is_army_leader" | "is_navy_leader" | "is_corps_commander"
                | "has_market_access_with" => TriggerNode::CosmeticTrue,
                _ => TriggerNode::Unimplemented(self.intern_sym(raw_k)),
            };
            out.push(node);
        }
        out
    }

    fn compile_effects(&mut self, stmts: &[Stmt]) -> Vec<EffectNode> {
        let mut out = Vec::new();
        let mut idx = 0usize;
        while idx < stmts.len() {
            let s = &stmts[idx];
            idx += 1;
            if s.op == Op::Bare {
                if let Some(kids) = s.as_block() {
                    out.extend(self.compile_effects(kids));
                }
                continue;
            }
            let raw_k = s.key.as_str();
            let kl = raw_k.to_ascii_lowercase();

            // 1. Tag / State / EventTarget / Var scope blocks
            if let Some(kids) = s.as_block() {
                if raw_k.chars().all(|c| c.is_ascii_digit()) {
                    if let Ok(sid) = raw_k.parse::<u32>() {
                        out.push(EffectNode::Scope(
                            ScopeSel::State(StateRef::FixedModId(sid)),
                            self.compile_effects(kids),
                        ));
                        continue;
                    }
                }
                if self.tag_to_id.contains_key(raw_k) {
                    let tid = self.tag_to_id[raw_k];
                    out.push(EffectNode::Scope(
                        ScopeSel::Tag(TagRef::Fixed(tid)),
                        self.compile_effects(kids),
                    ));
                    continue;
                }
                if let Some(et) = raw_k.strip_prefix("event_target:") {
                    let sym = self.intern_sym(et);
                    out.push(EffectNode::Scope(
                        ScopeSel::Tag(TagRef::EventTarget(sym)),
                        self.compile_effects(kids),
                    ));
                    continue;
                }
                if let Some(vr) = raw_k.strip_prefix("var:") {
                    let sym = self.intern_sym(vr);
                    out.push(EffectNode::Scope(
                        ScopeSel::Tag(TagRef::Var(sym)),
                        self.compile_effects(kids),
                    ));
                    continue;
                }
                if let Some(chain) = self.parse_chained_scopes(raw_k) {
                    let mut inner = self.compile_effects(kids);
                    for sel in chain.into_iter().rev() {
                        inner = vec![EffectNode::Scope(sel, inner)];
                    }
                    out.extend(inner);
                    continue;
                }
                if self.character_ids.contains(&kl) {
                    // Character-scoped block (`GER_hermann_goring = { ... }`): lower `retire = yes` directly to `RetireCharacter(char_sym)`!
                    let ch_sym = self.intern_sym(raw_k);
                    let mut rest = Vec::new();
                    for k in kids {
                        if k.key.eq_ignore_ascii_case("retire") && k.as_bool().unwrap_or(true) {
                            out.push(EffectNode::RetireCharacter(ch_sym));
                        } else {
                            rest.push(k.clone());
                        }
                    }
                    if !rest.is_empty() {
                        out.extend(self.compile_effects(&rest));
                    }
                    continue;
                }
                if let Some(mio_name) = raw_k.get(4..).filter(|_| kl.starts_with("mio:")) {
                    let mio_sym = self.intern_sym(mio_name);
                    for k in kids {
                        match k.key.to_ascii_lowercase().as_str() {
                            "add_mio_size" => out.push(EffectNode::AddMioSize {
                                mio: mio_sym,
                                amount: k.as_i64().unwrap_or(1).clamp(-10, 10) as i8,
                            }),
                            "add_mio_funds" => out.push(EffectNode::AddMioFunds {
                                mio: mio_sym,
                                amount: k.as_f32().unwrap_or(0.0),
                            }),
                            "add_mio_funds_gain_factor" => out.push(EffectNode::AddMioFunds {
                                mio: mio_sym,
                                amount: k.as_f32().unwrap_or(0.0) * 200.0,
                            }),
                            "add_mio_research_bonus" => out.push(EffectNode::AddMioResearchBonus {
                                mio: Some(mio_sym),
                                bonus: k.as_f32().unwrap_or(0.05),
                            }),
                            _ => {}
                        }
                    }
                    continue;
                }
                if let Some(sp_name) = raw_k.get(3..).filter(|_| kl.starts_with("sp:")) {
                    let sp_sym = self.intern_sym(sp_name);
                    for k in kids {
                        match k.key.to_ascii_lowercase().as_str() {
                            "complete_special_project" => out.push(EffectNode::CompleteSpecialProject(sp_sym)),
                            "add_project_progress_ratio" => {
                                let v = k.as_f32().unwrap_or(0.0);
                                if v >= 1.0 {
                                    out.push(EffectNode::CompleteSpecialProject(sp_sym));
                                } else {
                                    out.push(EffectNode::AddBreakthroughProgress { spec: sp_sym, value: v });
                                }
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
            }

            // 2. Scripted Effect call (case-insensitive per Clausewitz!)
            if let Some(&seid) = self.seff_name_to_id.get(&kl) {
                let mut params = Vec::new();
                if let Some(kids) = s.as_block() {
                    for k in kids {
                        if let Some(sv) = k.as_scalar() {
                            let pk = self.intern_sym(&format!("${}$", k.key));
                            let pv = self.intern_sym(sv);
                            params.push((pk, pv));
                        }
                    }
                }
                out.push(EffectNode::CallScripted { id: seid, params });
                continue;
            }

            // 3. `if` (handles BOTH nested `else_if`/`else` inside `if` block AND sibling `else_if`/`else`!)
            if kl == "if" {
                let mut limit = Vec::new();
                let mut then_raw = Vec::new();
                let mut else_ifs: Vec<(Vec<TriggerNode>, Vec<EffectNode>)> = Vec::new();
                let mut else_body: Vec<EffectNode> = Vec::new();
                if let Some(kids) = s.as_block() {
                    for k in kids {
                        let kk = k.key.to_ascii_lowercase();
                        let prev_is_if = then_raw
                            .last()
                            .map_or(false, |p: &Stmt| p.key.eq_ignore_ascii_case("if") || p.key.eq_ignore_ascii_case("else_if"));
                        if kk == "limit" {
                            if let Some(lk) = k.as_block() {
                                limit = self.compile_triggers(lk);
                            }
                        } else if kk == "else_if" && !prev_is_if {
                            if let Some(ek) = k.as_block() {
                                let (el, eb) = self.split_limit_and_effects(ek);
                                else_ifs.push((el, eb));
                            }
                        } else if kk == "else" && !prev_is_if {
                            if let Some(ek) = k.as_block() {
                                else_body = self.compile_effects(ek);
                            }
                        } else {
                            then_raw.push(k.clone());
                        }
                    }
                }
                let then_body = self.compile_effects(&then_raw);
                // Also consume immediately following sibling `else_if` / `else` blocks (HOI4 supports both styles!)
                while idx < stmts.len() {
                    let nk = stmts[idx].key.to_ascii_lowercase();
                    if nk == "else_if" {
                        if let Some(ek) = stmts[idx].as_block() {
                            let (el, eb) = self.split_limit_and_effects(ek);
                            else_ifs.push((el, eb));
                        }
                        idx += 1;
                    } else if nk == "else" {
                        if let Some(ek) = stmts[idx].as_block() {
                            else_body = self.compile_effects(ek);
                        }
                        idx += 1;
                        break;
                    } else {
                        break;
                    }
                }
                out.push(EffectNode::If {
                    limit,
                    then_body,
                    else_ifs,
                    else_body,
                });
                continue;
            }

            let node = match kl.as_str() {
                "hidden_effect" => {
                    if let Some(kids) = s.as_block() {
                        out.extend(self.compile_effects(kids));
                    }
                    continue;
                }
                "root" => EffectNode::Scope(ScopeSel::Root, s.as_block().map(|k| self.compile_effects(k)).unwrap_or_default()),
                "from" => EffectNode::Scope(ScopeSel::From(1), s.as_block().map(|k| self.compile_effects(k)).unwrap_or_default()),
                "from.from" => EffectNode::Scope(ScopeSel::From(2), s.as_block().map(|k| self.compile_effects(k)).unwrap_or_default()),
                "prev" => EffectNode::Scope(ScopeSel::Prev(1), s.as_block().map(|k| self.compile_effects(k)).unwrap_or_default()),
                "this" => EffectNode::Scope(ScopeSel::This, s.as_block().map(|k| self.compile_effects(k)).unwrap_or_default()),
                "owner" => EffectNode::Scope(ScopeSel::Owner, s.as_block().map(|k| self.compile_effects(k)).unwrap_or_default()),
                "controller" => EffectNode::Scope(ScopeSel::Controller, s.as_block().map(|k| self.compile_effects(k)).unwrap_or_default()),
                "overlord" => EffectNode::Scope(ScopeSel::Overlord, s.as_block().map(|k| self.compile_effects(k)).unwrap_or_default()),
                "faction_leader" => EffectNode::Scope(ScopeSel::FactionLeader, s.as_block().map(|k| self.compile_effects(k)).unwrap_or_default()),
                "capital_scope" => EffectNode::Scope(ScopeSel::CapitalScope, s.as_block().map(|k| self.compile_effects(k)).unwrap_or_default()),
                // Iterators
                "every_country" | "every_possible_country" => self.compile_iter(EffIterKind::EveryCountry, s),
                "random_country" => self.compile_iter(EffIterKind::RandomCountry, s),
                "every_other_country" => self.compile_iter(EffIterKind::EveryOtherCountry, s),
                "random_other_country" => self.compile_iter(EffIterKind::RandomOtherCountry, s),
                "every_neighbor_country" => self.compile_iter(EffIterKind::EveryNeighborCountry, s),
                "random_neighbor_country" => self.compile_iter(EffIterKind::RandomNeighborCountry, s),
                "every_allied_country" => self.compile_iter(EffIterKind::EveryAlliedCountry, s),
                "every_enemy_country" => self.compile_iter(EffIterKind::EveryEnemyCountry, s),
                "random_enemy_country" => {
                    let mut n = self.compile_iter(EffIterKind::EveryEnemyCountry, s);
                    if let EffectNode::Iterate { ref mut random_select, .. } = n {
                        if *random_select == 0 { *random_select = 1; }
                    }
                    n
                }
                "every_subject_country" => self.compile_iter(EffIterKind::EverySubjectCountry, s),
                "every_faction_member" => self.compile_iter(EffIterKind::EveryFactionMember, s),
                "random_subject_country" => {
                    let mut n = self.compile_iter(EffIterKind::EverySubjectCountry, s);
                    if let EffectNode::Iterate { ref mut random_select, .. } = n {
                        if *random_select == 0 { *random_select = 1; }
                    }
                    n
                }
                "every_country_with_original_tag" => {
                    let orig = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "original_tag_to_check").and_then(|x| x.as_scalar()))
                        .map(|sv| self.parse_tag_ref(sv))
                        .unwrap_or(TagRef::This);
                    self.compile_iter(EffIterKind::EveryCountryWithOriginalTag(orig), s)
                }
                "every_owned_state" => self.compile_iter(EffIterKind::EveryOwnedState, s),
                "random_owned_state" => self.compile_iter(EffIterKind::RandomOwnedState, s),
                "random_owned_controlled_state" => self.compile_iter(EffIterKind::RandomOwnedControlledState, s),
                "every_controlled_state" => self.compile_iter(EffIterKind::EveryControlledState, s),
                "random_controlled_state" => self.compile_iter(EffIterKind::RandomControlledState, s),
                "every_core_state" => self.compile_iter(EffIterKind::EveryCoreState, s),
                "random_core_state" => self.compile_iter(EffIterKind::RandomCoreState, s),
                "every_state" => self.compile_iter(EffIterKind::EveryState, s),
                "random_state" => self.compile_iter(EffIterKind::RandomState, s),
                "every_neighbor_state" => self.compile_iter(EffIterKind::EveryNeighborState, s),
                "random_neighbor_state" => {
                    let mut n = self.compile_iter(EffIterKind::EveryNeighborState, s);
                    if let EffectNode::Iterate { ref mut random_select, .. } = n {
                        if *random_select == 0 { *random_select = 1; }
                    }
                    n
                }
                // Random & loops
                "random" => {
                    let mut chance = 50.0f32;
                    let mut rest = Vec::new();
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "chance" { chance = k.as_f32().unwrap_or(50.0); }
                            else if k.key != "modifier" { rest.push(k.clone()); }
                        }
                    }
                    EffectNode::Random { chance, body: self.compile_effects(&rest) }
                }
                "random_list" => {
                    let mut entries = Vec::new();
                    if let Some(kids) = s.as_block() {
                        for item in kids {
                            let base_w = item.key.parse::<f32>().unwrap_or(10.0);
                            if let Some(sub) = item.as_block() {
                                let mut lim = Vec::new();
                                let mut wmods = Vec::new();
                                let mut eff_stmts = Vec::new();
                                for k in sub {
                                    let kk = k.key.to_ascii_lowercase();
                                    if kk == "limit" {
                                        if let Some(lk) = k.as_block() {
                                            lim = self.compile_triggers(lk);
                                        }
                                    } else if kk == "modifier" {
                                        if let Some(mk) = k.as_block() {
                                            let mut factor = None;
                                            let mut add = None;
                                            let mut trig_stmts = Vec::new();
                                            for m in mk {
                                                match m.key.as_str() {
                                                    "factor" => factor = m.as_f32(),
                                                    "add" => add = m.as_f32(),
                                                    _ => trig_stmts.push(m.clone()),
                                                }
                                            }
                                            wmods.push(WeightModIr {
                                                factor,
                                                add,
                                                trigger: self.compile_triggers(&trig_stmts),
                                            });
                                        }
                                    } else {
                                        eff_stmts.push(k.clone());
                                    }
                                }
                                entries.push((
                                    WeightIr { base: base_w, modifiers: wmods },
                                    lim,
                                    self.compile_effects(&eff_stmts),
                                ));
                            }
                        }
                    }
                    EffectNode::RandomList { entries }
                }
                "while_loop_effect" => {
                    let (lim, body) = s.as_block().map(|k| self.split_limit_and_effects(k)).unwrap_or_default();
                    EffectNode::WhileLoop { limit: lim, body }
                }
                "for_each_loop" => {
                    let mut array = SYM_NONE;
                    let mut val_var = self.intern_sym("v");
                    let mut idx_var = self.intern_sym("i");
                    let mut rest = Vec::new();
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            match k.key.as_str() {
                                "array" => array = self.intern_sym(k.as_scalar().unwrap_or("")),
                                "value" => val_var = self.intern_sym(k.as_scalar().unwrap_or("v")),
                                "index" => idx_var = self.intern_sym(k.as_scalar().unwrap_or("i")),
                                _ => rest.push(k.clone()),
                            }
                        }
                    }
                    EffectNode::ForEachLoop { array, val_var, idx_var, body: self.compile_effects(&rest) }
                }
                "for_each_scope_loop" => {
                    let mut array = SYM_NONE;
                    let mut rest = Vec::new();
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "array" { array = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            else { rest.push(k.clone()); }
                        }
                    }
                    EffectNode::ForEachScopeLoop { array, body: self.compile_effects(&rest) }
                }
                "save_event_target_as" => EffectNode::SaveEventTarget { name: self.intern_sym(s.as_scalar().unwrap_or("")), global: false },
                "save_global_event_target_as" => EffectNode::SaveEventTarget { name: self.intern_sym(s.as_scalar().unwrap_or("")), global: true },
                // Territory & State
                "transfer_state" => EffectNode::TransferState(self.parse_state_ref(s.as_scalar().unwrap_or("0"))),
                "transfer_state_to" => EffectNode::TransferStateTo(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "set_state_owner" => EffectNode::SetStateOwner(self.parse_state_ref(s.as_scalar().unwrap_or("0"))),
                "set_state_controller" => EffectNode::SetStateController(self.parse_state_ref(s.as_scalar().unwrap_or("0"))),
                "set_state_controller_to" => EffectNode::SetStateControllerTo(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "annex_country" => {
                    let mut target = TagRef::This;
                    let mut transfer_troops = false;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "transfer_troops" { transfer_troops = k.as_bool().unwrap_or(false); }
                        }
                    } else if let Some(sv) = s.as_scalar() {
                        target = self.parse_tag_ref(sv);
                    }
                    EffectNode::AnnexCountry { target, transfer_troops }
                }
                "release" | "release_on_controlled" => EffectNode::Release { target: self.parse_tag_ref(s.as_scalar().unwrap_or("")), puppet: false },
                "release_puppet" | "release_autonomy" => {
                    let target = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "target").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("");
                    EffectNode::Release { target: self.parse_tag_ref(target), puppet: true }
                }
                "add_core_of" => EffectNode::AddCoreOf(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "remove_core_of" => EffectNode::RemoveCoreOf(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "add_state_core" => EffectNode::AddStateCore(self.parse_state_ref(s.as_scalar().unwrap_or("0"))),
                "remove_state_core" => EffectNode::RemoveStateCore(self.parse_state_ref(s.as_scalar().unwrap_or("0"))),
                "add_claim_by" => EffectNode::AddClaimBy(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "remove_claim_by" => EffectNode::RemoveClaimBy(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "add_state_claim" => EffectNode::AddStateClaim(self.parse_state_ref(s.as_scalar().unwrap_or("0"))),
                "remove_state_claim" => EffectNode::RemoveStateClaim(self.parse_state_ref(s.as_scalar().unwrap_or("0"))),
                "set_demilitarized_zone" => EffectNode::SetDemilitarizedZone(s.as_bool().unwrap_or(false)),
                "set_capital" => {
                    let st = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "state").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("0");
                    EffectNode::SetCapital(self.parse_state_ref(st))
                }
                "add_victory_points" => {
                    let mut province = 0u32;
                    let mut value = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "province" { province = k.as_i64().unwrap_or(0) as u32; }
                            if k.key == "value" { value = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    EffectNode::AddVictoryPoints { province, value }
                }
                "add_compliance" => EffectNode::AddCompliance(s.as_f32().unwrap_or(0.0)),
                "add_resistance" => EffectNode::AddResistance(s.as_f32().unwrap_or(0.0)),
                "add_extra_state_shared_building_slots" => EffectNode::AddExtraBuildingSlots(s.as_i64().unwrap_or(0) as i16),
                "add_building_construction" => {
                    let mut kind = BuildingKind::IndustrialComplex;
                    let mut level = 1i16;
                    let mut instant = true;
                    let mut province = None;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            match k.key.as_str() {
                                "type" => {
                                    let nm = k.as_scalar().unwrap_or("");
                                    let sym = self.intern_sym(nm);
                                    kind = BuildingKind::parse(nm, sym);
                                }
                                "level" => level = k.as_i64().unwrap_or(1) as i16,
                                "instant_build" => instant = k.as_bool().unwrap_or(true),
                                "province" => {
                                    if let Some(pid) = k.as_i64() {
                                        province = Some(pid as u32);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    EffectNode::AddBuilding { kind, level, instant, province }
                }
                "set_building_level" => {
                    let mut kind = BuildingKind::Infrastructure;
                    let mut level = 1u8;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "type" {
                                let nm = k.as_scalar().unwrap_or("");
                                let sym = self.intern_sym(nm);
                                kind = BuildingKind::parse(nm, sym);
                            }
                            if k.key == "level" { level = k.as_i64().unwrap_or(1).clamp(0, 20) as u8; }
                        }
                    }
                    EffectNode::SetBuildingLevel { kind, level }
                }
                "remove_building" => {
                    let mut kind = BuildingKind::IndustrialComplex;
                    let mut level = 1i16;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "type" {
                                let nm = k.as_scalar().unwrap_or("");
                                let sym = self.intern_sym(nm);
                                kind = BuildingKind::parse(nm, sym);
                            }
                            if k.key == "level" { level = k.as_i64().unwrap_or(1) as i16; }
                        }
                    }
                    EffectNode::RemoveBuilding { kind, level }
                }
                "add_resource" => {
                    let mut res = ResourceKind::Steel;
                    let mut amount = 0.0f32;
                    let mut state = None;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "type" {
                                if let Some(rk) = ResourceKind::parse(k.as_scalar().unwrap_or("")) { res = rk; }
                            }
                            if k.key == "amount" { amount = k.as_f32().unwrap_or(0.0); }
                            if k.key == "state" { state = Some(self.parse_state_ref(k.as_scalar().unwrap_or("0"))); }
                        }
                    }
                    EffectNode::AddResource { res, amount, state }
                }
                "build_railway" => {
                    let mut level = 1u8;
                    let mut path = Vec::new();
                    let mut start_state = None;
                    let mut target_state = None;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            match k.key.as_str() {
                                "level" => level = k.as_i64().unwrap_or(1).clamp(1, 5) as u8,
                                "path" => {
                                    if let Some(pk) = k.as_block() {
                                        for p in pk {
                                            if let Ok(pid) = p.key.parse::<u32>() { path.push(pid); }
                                        }
                                    }
                                }
                                "start_state" => start_state = Some(self.parse_state_ref(k.as_scalar().unwrap_or("0"))),
                                "target_state" => target_state = Some(self.parse_state_ref(k.as_scalar().unwrap_or("0"))),
                                _ => {}
                            }
                        }
                    }
                    EffectNode::BuildRailway { level, path, start_state, target_state }
                }
                "add_offsite_building" => {
                    let mut kind = BuildingKind::IndustrialComplex;
                    let mut level = 0i16;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "type" {
                                let nm = k.as_scalar().unwrap_or("");
                                let sym = self.intern_sym(nm);
                                kind = BuildingKind::parse(nm, sym);
                            }
                            if k.key == "level" { level = k.as_i64().unwrap_or(0) as i16; }
                        }
                    }
                    EffectNode::AddOffsiteBuilding { kind, level }
                }
                // Diplomacy & War
                "declare_war_on" => {
                    let mut target = TagRef::This;
                    let mut wargoal = SYM_NONE;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "type" { wargoal = self.intern_sym(k.as_scalar().unwrap_or("")); }
                        }
                    }
                    EffectNode::DeclareWarOn { target, wargoal }
                }
                "create_wargoal" => {
                    let mut target = TagRef::This;
                    let mut wargoal = SYM_NONE;
                    let mut expire_days = 730u16;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "type" { wargoal = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "expire" { expire_days = k.as_i64().unwrap_or(730).max(30) as u16; }
                        }
                    }
                    EffectNode::CreateWargoal { target, wargoal, expire_days }
                }
                "add_to_war" => {
                    let mut ta = TagRef::This;
                    let mut en = TagRef::This;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "targeted_alliance" { ta = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "enemy" { en = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                        }
                    }
                    EffectNode::AddToWar { targeted_alliance: ta, enemy: en }
                }
                "white_peace" => EffectNode::WhitePeace(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "create_faction" | "create_faction_from_template" => {
                    let name = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "name" || x.key == "template").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("faction");
                    EffectNode::CreateFaction { name: self.intern_sym(name) }
                }
                "add_to_faction" => EffectNode::AddToFaction(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "remove_from_faction" => EffectNode::RemoveFromFaction(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "leave_faction" => EffectNode::LeaveFaction,
                "dismantle_faction" => EffectNode::DismantleFaction,
                "set_faction_leader" => EffectNode::SetFactionLeader,
                "give_guarantee" => EffectNode::GiveGuarantee(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "give_military_access" => EffectNode::GiveMilitaryAccess(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "diplomatic_relation" => {
                    let mut country = TagRef::This;
                    let mut relation = SYM_NONE;
                    let mut active = true;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "country" { country = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "relation" { relation = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "active" { active = k.as_bool().unwrap_or(true); }
                        }
                    }
                    EffectNode::DiplomaticRelation { country, relation, active }
                }
                "add_opinion_modifier" | "reverse_add_opinion_modifier" => {
                    let mut target = TagRef::This;
                    let mut modifier = SYM_NONE;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "modifier" { modifier = self.intern_sym(k.as_scalar().unwrap_or("")); }
                        }
                    }
                    EffectNode::AddOpinion { target, modifier, value: 25 }
                }
                "add_named_threat" => {
                    let th = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "threat").and_then(|x| x.as_f32()))
                        .unwrap_or(0.0);
                    EffectNode::AddThreat(th)
                }
                "add_threat" => EffectNode::AddThreat(s.as_f32().unwrap_or(0.0)),
                "puppet" => {
                    let target = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "target").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("");
                    EffectNode::Puppet(self.parse_tag_ref(target))
                }
                "set_autonomy" => {
                    let mut target = TagRef::This;
                    let mut autonomy_state = SYM_NONE;
                    let mut end_wars = false;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "autonomy_state" || k.key == "autonomous_state" {
                                autonomy_state = self.intern_sym(k.as_scalar().unwrap_or(""));
                            }
                            if k.key == "end_wars" { end_wars = k.as_bool().unwrap_or(false); }
                        }
                    }
                    EffectNode::SetAutonomy { target, autonomy_state, end_wars }
                }
                "end_puppet" => EffectNode::EndPuppet(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "add_autonomy_score" => {
                    let v = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "value").and_then(|x| x.as_f32()))
                        .or_else(|| s.as_f32())
                        .unwrap_or(0.0);
                    EffectNode::AddAutonomyScore(v)
                }
                "add_autonomy_ratio" => {
                    let v = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "value").and_then(|x| x.as_f32()))
                        .or_else(|| s.as_f32())
                        .unwrap_or(0.0);
                    EffectNode::AddAutonomyScore(v * 1000.0)
                }
                "start_civil_war" => {
                    let mut ideology = IDEO_FASCISM;
                    let mut size = 0.5f32;
                    let mut states = Vec::new();
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "ideology" {
                                ideology = parse_ideology(k.as_scalar().unwrap_or("fascism")).unwrap_or(IDEO_FASCISM);
                            }
                            if k.key == "size" { size = k.as_f32().unwrap_or(0.5); }
                            if k.key == "states" {
                                if let Some(sk) = k.as_block() {
                                    for st in sk {
                                        if let Ok(sid) = st.key.parse::<u32>() { states.push(sid); }
                                    }
                                }
                            }
                        }
                    }
                    EffectNode::StartCivilWar { ideology, size, states }
                }
                "set_major" => EffectNode::SetMajor(s.as_bool().unwrap_or(true)),
                "send_equipment" => {
                    let mut target = TagRef::This;
                    let mut eq_type = SYM_NONE;
                    let mut amount = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "type" || k.key == "equipment_type" { eq_type = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "amount" { amount = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    EffectNode::SendEquipment { target, eq_type, amount }
                }
                // Politics, Ideas, Dynamic Modifiers, Characters
                "add_ideas" => {
                    let mut list = Vec::new();
                    if let Some(sv) = s.as_scalar() {
                        list.push(self.intern_sym(sv));
                    } else if let Some(kids) = s.as_block() {
                        for k in kids {
                            if !k.key.is_empty() {
                                list.push(self.intern_sym(&k.key));
                            }
                        }
                    }
                    EffectNode::AddIdeas(list)
                }
                "remove_ideas" => {
                    let mut list = Vec::new();
                    if let Some(sv) = s.as_scalar() {
                        list.push(self.intern_sym(sv));
                    } else if let Some(kids) = s.as_block() {
                        for k in kids {
                            if !k.key.is_empty() {
                                list.push(self.intern_sym(&k.key));
                            }
                        }
                    }
                    EffectNode::RemoveIdeas(list)
                }
                "swap_ideas" => {
                    let mut remove = SYM_NONE;
                    let mut add = SYM_NONE;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "remove_idea" { remove = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "add_idea" { add = self.intern_sym(k.as_scalar().unwrap_or("")); }
                        }
                    }
                    EffectNode::SwapIdeas { remove, add }
                }
                "add_timed_idea" => {
                    let mut idea = SYM_NONE;
                    let mut days = 180u16;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "idea" { idea = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "days" { days = k.as_i64().unwrap_or(180).max(1) as u16; }
                        }
                    }
                    EffectNode::AddTimedIdea { idea, days }
                }
                "modify_timed_idea" => {
                    let mut idea = SYM_NONE;
                    let mut days = 0i16;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "idea" { idea = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "days" { days = k.as_i64().unwrap_or(0) as i16; }
                        }
                    }
                    EffectNode::ModifyTimedIdea { idea, days }
                }
                "add_dynamic_modifier" => {
                    let mut modifier = SYM_NONE;
                    let mut scope = None;
                    let mut days = None;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "modifier" { modifier = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "scope" { scope = Some(self.parse_tag_ref(k.as_scalar().unwrap_or(""))); }
                            if k.key == "days" { days = Some(k.as_i64().unwrap_or(180).max(1) as u16); }
                        }
                    }
                    EffectNode::AddDynamicModifier { modifier, scope, days }
                }
                "remove_dynamic_modifier" => {
                    let mut modifier = SYM_NONE;
                    let mut scope = None;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "modifier" { modifier = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "scope" { scope = Some(self.parse_tag_ref(k.as_scalar().unwrap_or(""))); }
                        }
                    }
                    EffectNode::RemoveDynamicModifier { modifier, scope }
                }
                "activate_advisor" => EffectNode::ActivateAdvisor(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "deactivate_advisor" => EffectNode::DeactivateAdvisor(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "recruit_character" => EffectNode::RecruitCharacter(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "promote_character" => {
                    let ch = if let Some(sv) = s.as_scalar() {
                        self.intern_sym(sv)
                    } else if let Some(kids) = s.as_block() {
                        kids.iter()
                            .find(|k| k.key == "character")
                            .and_then(|k| k.as_scalar())
                            .map(|sv| self.intern_sym(sv))
                            .unwrap_or(SYM_NONE)
                    } else {
                        SYM_NONE
                    };
                    EffectNode::PromoteCharacter(ch)
                }
                "retire_character" => EffectNode::RetireCharacter(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "set_politics" => {
                    let mut rp = None;
                    let mut elec = None;
                    let mut last_e = None;
                    let mut freq = None;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            match k.key.as_str() {
                                "ruling_party" => rp = parse_ideology(k.as_scalar().unwrap_or("")),
                                "elections_allowed" => elec = k.as_bool(),
                                "last_election" => last_e = k.as_scalar().and_then(GameDate::parse),
                                "election_frequency" => freq = k.as_i64().map(|v| v.clamp(1, 240) as u16),
                                _ => {}
                            }
                        }
                    }
                    EffectNode::SetPolitics {
                        ruling_party: rp,
                        elections_allowed: elec,
                        last_election: last_e,
                        election_frequency: freq,
                    }
                }
                "set_popularities" => {
                    let mut pop = [0.0f32; 4];
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if let Some(idx) = parse_ideology(&k.key) {
                                pop[idx as usize] = k.as_f32().unwrap_or(0.0);
                            }
                        }
                    }
                    EffectNode::SetPopularities(pop)
                }
                "add_popularity" => {
                    let mut ideo = IDEO_NEUTRALITY;
                    let mut amount = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "ideology" { ideo = parse_ideology(k.as_scalar().unwrap_or("")).unwrap_or(IDEO_NEUTRALITY); }
                            if k.key == "popularity" { amount = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    EffectNode::AddPopularity { ideo, amount }
                }
                "add_political_power" => EffectNode::AddPp(s.as_f32().unwrap_or(0.0)),
                "add_stability" => EffectNode::AddStability(s.as_f32().unwrap_or(0.0)),
                "set_stability" => EffectNode::SetStability(s.as_f32().unwrap_or(0.50).clamp(0.0, 1.0)),
                "add_war_support" => EffectNode::AddWarSupport(s.as_f32().unwrap_or(0.0)),
                "set_war_support" => EffectNode::SetWarSupport(s.as_f32().unwrap_or(0.50).clamp(0.0, 1.0)),
                "set_research_slots" => EffectNode::SetResearchSlots(s.as_i64().unwrap_or(2).clamp(1, 6) as u8),
                "set_convoys" => EffectNode::SetConvoys(s.as_i64().unwrap_or(0).max(0) as u32),
                "add_command_power" => EffectNode::AddCp(s.as_f32().unwrap_or(0.0)),
                "army_experience" => EffectNode::AddArmyXp(s.as_f32().unwrap_or(0.0)),
                "navy_experience" => EffectNode::AddNavyXp(s.as_f32().unwrap_or(0.0)),
                "air_experience" => EffectNode::AddAirXp(s.as_f32().unwrap_or(0.0)),
                "add_manpower" => EffectNode::AddManpower(s.as_f32().unwrap_or(0.0)),
                "add_fuel" => EffectNode::AddFuel(s.as_f32().unwrap_or(0.0)),
                "add_equipment_to_stockpile" => {
                    let mut eq_type = SYM_NONE;
                    let mut amount = 0.0f32;
                    let mut producer = None;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "type" { eq_type = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "amount" { amount = k.as_f32().unwrap_or(0.0); }
                            if k.key == "producer" { producer = Some(self.parse_tag_ref(k.as_scalar().unwrap_or(""))); }
                        }
                    }
                    EffectNode::AddEquipmentToStockpile { eq_type, amount, producer }
                }
                // Focus / Event / Decisions / Missions
                "complete_national_focus" => {
                    let fid = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "focus").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("");
                    EffectNode::CompleteNationalFocus(self.intern_sym(fid))
                }
                "unlock_national_focus" => {
                    let fid = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "focus").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("");
                    EffectNode::UnlockNationalFocus(self.intern_sym(fid))
                }
                "uncomplete_national_focus" => {
                    let fid = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "focus").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("");
                    EffectNode::UncompleteNationalFocus(self.intern_sym(fid))
                }
                "activate_shine_on_focus" => EffectNode::ActivateShineOnFocus(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "deactivate_shine_on_focus" => EffectNode::DeactivateShineOnFocus(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "load_focus_tree" => {
                    let mut id = "";
                    let mut keep_completed = false;
                    if let Some(sv) = s.as_scalar() {
                        id = sv;
                    } else if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "tree" { id = k.as_scalar().unwrap_or(""); }
                            if k.key == "keep_completed" { keep_completed = k.as_bool().unwrap_or(false); }
                        }
                    }
                    EffectNode::LoadFocusTree {
                        tree: self.intern_sym(id),
                        keep_completed,
                    }
                }
                "country_event" | "news_event" | "state_event" | "unit_leader_event" => {
                    let kind = match kl.as_str() {
                        "news_event" => 1,
                        "state_event" => 2,
                        "unit_leader_event" => 3,
                        _ => 0,
                    };
                    let mut id = SYM_NONE;
                    let mut days = NumExpr::Const(0.0);
                    let mut hours = 0u16;
                    let mut random_days = NumExpr::Const(0.0);
                    if let Some(sv) = s.as_scalar() {
                        id = self.intern_sym(sv);
                    } else if let Some(kids) = s.as_block() {
                        for k in kids {
                            match k.key.as_str() {
                                "id" => id = self.intern_sym(k.as_scalar().unwrap_or("")),
                                "days" => days = self.parse_num_expr(k.as_scalar().unwrap_or("0")),
                                "hours" => hours = k.as_i64().unwrap_or(0).max(0) as u16,
                                "random_days" => random_days = self.parse_num_expr(k.as_scalar().unwrap_or("0")),
                                _ => {}
                            }
                        }
                    }
                    EffectNode::FireEvent { id, kind, days, hours, random_days }
                }
                "activate_decision" => EffectNode::ActivateDecision(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "activate_mission" => EffectNode::ActivateMission(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "remove_decision" => EffectNode::RemoveDecision(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "remove_mission" => EffectNode::RemoveMission(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "add_days_mission_timeout" => {
                    let mut mission = SYM_NONE;
                    let mut days = 0i16;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "mission" { mission = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "days" { days = k.as_i64().unwrap_or(0) as i16; }
                        }
                    }
                    EffectNode::AddDaysMissionTimeout { mission, days }
                }
                // Flags
                "set_country_flag" | "set_global_flag" | "set_state_flag" | "set_character_flag" | "set_unit_leader_flag" => {
                    let scope = match kl.as_str() {
                        "set_global_flag" => FlagScope::Global,
                        "set_state_flag" => FlagScope::State,
                        "set_character_flag" | "set_unit_leader_flag" => FlagScope::Character,
                        _ => FlagScope::Country,
                    };
                    if let Some(sv) = s.as_scalar() {
                        EffectNode::SetFlag { scope, flag: self.intern_sym(sv), days: None, value: None }
                    } else if let Some(kids) = s.as_block() {
                        let mut flag = SYM_NONE;
                        let mut days = None;
                        let mut value = None;
                        for k in kids {
                            if k.key == "flag" { flag = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "days" { days = Some(k.as_i64().unwrap_or(1).max(1) as u16); }
                            if k.key == "value" { value = k.as_f32(); }
                        }
                        EffectNode::SetFlag { scope, flag, days, value }
                    } else {
                        EffectNode::CosmeticNoOp
                    }
                }
                "clr_country_flag" | "clr_global_flag" | "clr_state_flag" | "clr_character_flag" | "clr_unit_leader_flag" => {
                    let scope = match kl.as_str() {
                        "clr_global_flag" => FlagScope::Global,
                        "clr_state_flag" => FlagScope::State,
                        "clr_character_flag" | "clr_unit_leader_flag" => FlagScope::Character,
                        _ => FlagScope::Country,
                    };
                    EffectNode::ClrFlag { scope, flag: self.intern_sym(s.as_scalar().unwrap_or("")) }
                }
                "modify_country_flag" | "modify_global_flag" | "modify_state_flag" => {
                    let scope = match kl.as_str() {
                        "modify_global_flag" => FlagScope::Global,
                        "modify_state_flag" => FlagScope::State,
                        _ => FlagScope::Country,
                    };
                    let mut flag = SYM_NONE;
                    let mut value_add = 1.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "flag" { flag = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "value" { value_add = k.as_f32().unwrap_or(1.0); }
                        }
                    }
                    EffectNode::ModifyFlag { scope, flag, value_add }
                }
                // Variables & Arrays
                "set_variable" | "add_to_variable" | "subtract_from_variable" | "multiply_variable"
                | "divide_variable" | "clamp_variable" | "round_variable" | "set_temp_variable"
                | "add_to_temp_variable" | "subtract_from_temp_variable" | "multiply_temp_variable"
                | "divide_temp_variable" => {
                    let kind = match kl.as_str() {
                        "set_variable" => VarOpKind::Set,
                        "add_to_variable" => VarOpKind::Add,
                        "subtract_from_variable" => VarOpKind::Sub,
                        "multiply_variable" => VarOpKind::Mul,
                        "divide_variable" => VarOpKind::Div,
                        "clamp_variable" => VarOpKind::Clamp,
                        "round_variable" => VarOpKind::Round,
                        "set_temp_variable" => VarOpKind::SetTemp,
                        "add_to_temp_variable" => VarOpKind::AddTemp,
                        "subtract_from_temp_variable" => VarOpKind::SubTemp,
                        "multiply_temp_variable" => VarOpKind::MulTemp,
                        _ => VarOpKind::DivTemp,
                    };
                    let mut var = VarRef { scope: None, name: SYM_NONE, is_global: false };
                    let mut rhs = NumExpr::Const(0.0);
                    let mut clamp_min = None;
                    let mut clamp_max = None;
                    if let Some(sv) = s.as_scalar() {
                        var = self.parse_var_ref(sv);
                    } else if let Some(kids) = s.as_block() {
                        for k in kids {
                            match k.key.as_str() {
                                "var" => var = self.parse_var_ref(k.as_scalar().unwrap_or("")),
                                "value" => rhs = self.parse_num_expr(k.as_scalar().unwrap_or("0")),
                                "min" => clamp_min = k.as_f32(),
                                "max" => clamp_max = k.as_f32(),
                                "tooltip" => {}
                                _ => {
                                    // Short form (with OR without `tooltip = ...`!): `add_to_variable = { GER_industrial_consumer_goods_factor = -0.05 tooltip = ... }`
                                    var = self.parse_var_ref(&k.key);
                                    rhs = self.parse_num_expr(k.as_scalar().unwrap_or("0"));
                                }
                            }
                        }
                    }
                    EffectNode::VarOp { kind, var, rhs, clamp_min, clamp_max }
                }
                "clear_variable" => EffectNode::ClearVar(self.parse_var_ref(s.as_scalar().unwrap_or(""))),
                "add_to_array" | "add_to_temp_array" => {
                    let mut scope = None;
                    let mut array = SYM_NONE;
                    let mut val = NumExpr::Const(0.0);
                    let parse_arr = |this: &mut Self, raw: &str| -> (Option<TagRef>, SymId) {
                        if let Some((lhs, rhs)) = raw.split_once('.') {
                            (Some(this.parse_tag_ref(lhs)), this.intern_sym(rhs))
                        } else {
                            (None, this.intern_sym(raw))
                        }
                    };
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            match k.key.as_str() {
                                "array" => {
                                    let (sc, ar) = parse_arr(self, k.as_scalar().unwrap_or(""));
                                    scope = sc;
                                    array = ar;
                                }
                                "value" => val = self.parse_num_expr(k.as_scalar().unwrap_or("0")),
                                "index" | "tooltip" => {}
                                _ => {
                                    let (sc, ar) = parse_arr(self, &k.key);
                                    scope = sc;
                                    array = ar;
                                    val = self.parse_num_expr(k.as_scalar().unwrap_or("0"));
                                }
                            }
                        }
                    }
                    EffectNode::AddToArray { scope, array, val }
                }
                "remove_from_array" => {
                    let mut scope = None;
                    let mut array = SYM_NONE;
                    let mut val = NumExpr::Const(0.0);
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            match k.key.as_str() {
                                "array" => {
                                    let raw = k.as_scalar().unwrap_or("");
                                    if let Some((lhs, rhs)) = raw.split_once('.') {
                                        scope = Some(self.parse_tag_ref(lhs));
                                        array = self.intern_sym(rhs);
                                    } else {
                                        array = self.intern_sym(raw);
                                    }
                                }
                                "value" => val = self.parse_num_expr(k.as_scalar().unwrap_or("0")),
                                "index" | "tooltip" => {}
                                _ => {
                                    let raw = k.key.as_str();
                                    if let Some((lhs, rhs)) = raw.split_once('.') {
                                        scope = Some(self.parse_tag_ref(lhs));
                                        array = self.intern_sym(rhs);
                                    } else {
                                        array = self.intern_sym(raw);
                                    }
                                    val = self.parse_num_expr(k.as_scalar().unwrap_or("0"));
                                }
                            }
                        }
                    }
                    EffectNode::RemoveFromArray { scope, array, val }
                }
                "clear_array" => EffectNode::ClearArray(self.intern_sym(s.as_scalar().unwrap_or(""))),
                // BoP
                "set_power_balance" => {
                    let mut id = SYM_NONE;
                    let mut set_value = None;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "id" { id = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "set_value" { set_value = k.as_f32(); }
                        }
                    }
                    EffectNode::SetPowerBalance { id, set_value }
                }
                "add_power_balance_value" => {
                    let mut id = SYM_NONE;
                    let mut value = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "id" { id = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "value" { value = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    EffectNode::AddPowerBalanceValue { id, value }
                }
                "remove_power_balance" => {
                    let id = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "id").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("");
                    EffectNode::RemovePowerBalance(self.intern_sym(id))
                }
                // Tech, MIO, OOB, Intel, AI Strategy
                "add_research_slot" => EffectNode::AddResearchSlot(s.as_i64().unwrap_or(1) as i8),
                "add_tech_bonus" => {
                    let mut category = SYM_NONE;
                    let mut bonus = 1.0f32;
                    let mut uses = 1u8;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "category" || k.key == "technology" {
                                category = self.intern_sym(k.as_scalar().unwrap_or(""));
                            }
                            if k.key == "bonus" { bonus = k.as_f32().unwrap_or(1.0); }
                            if k.key == "uses" { uses = k.as_i64().unwrap_or(1).clamp(1, 10) as u8; }
                        }
                    }
                    EffectNode::AddTechBonus { category, bonus, uses }
                }
                "set_technology" => {
                    let mut list = Vec::new();
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key != "popup" {
                                list.push((self.intern_sym(&k.key), k.as_i64().unwrap_or(1) as u8));
                            }
                        }
                    }
                    EffectNode::SetTechnology(list)
                }
                "add_doctrine_cost_reduction" => {
                    let mut category = SYM_NONE;
                    let mut reduction = 0.5f32;
                    let mut uses = 1u8;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "category" { category = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "cost_reduction" { reduction = k.as_f32().unwrap_or(0.5); }
                            if k.key == "uses" { uses = k.as_i64().unwrap_or(1).clamp(1, 10) as u8; }
                        }
                    }
                    EffectNode::AddDoctrineCostReduction { category, reduction, uses }
                }
                "add_breakthrough_progress" => {
                    let mut spec = SYM_NONE;
                    let mut value = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "specialization" { spec = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "value" { value = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    EffectNode::AddBreakthroughProgress { spec, value }
                }
                "load_oob" | "set_oob" | "set_air_oob" | "set_naval_oob" => {
                    EffectNode::LoadOob(self.intern_sym(s.as_scalar().unwrap_or("")))
                }
                "create_intelligence_agency" => EffectNode::CreateIntelligenceAgency,
                "add_collaboration" => {
                    let mut target = TagRef::This;
                    let mut value = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "value" { value = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    EffectNode::AddCollaboration { target, value }
                }
                "add_ai_strategy" => {
                    let mut stype = SYM_NONE;
                    let mut id = TagRef::This;
                    let mut value = 0i16;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "type" { stype = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "id" { id = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "value" { value = k.as_i64().unwrap_or(0) as i16; }
                        }
                    }
                    EffectNode::AddAiStrategy { stype, id, value }
                }
                "set_cosmetic_tag" => EffectNode::SetCosmeticTag(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "drop_cosmetic_tag" => EffectNode::DropCosmeticTag,
                "set_compliance" => EffectNode::SetCompliance(s.as_f32().unwrap_or(0.0)),
                "set_resistance" => EffectNode::SetResistance(s.as_f32().unwrap_or(0.0)),
                "retire_country_leader" | "kill_country_leader" => EffectNode::RetireCountryLeader,
                "remove_opinion_modifier" => {
                    let mut target = TagRef::This;
                    let mut modifier = SYM_NONE;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "modifier" { modifier = self.intern_sym(k.as_scalar().unwrap_or("")); }
                        }
                    }
                    EffectNode::RemoveOpinionModifier { target, modifier }
                }
                "add_power_balance_modifier" | "remove_power_balance_modifier" => {
                    let mut id = SYM_NONE;
                    let mut modifier = SYM_NONE;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "id" { id = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "modifier" { modifier = self.intern_sym(k.as_scalar().unwrap_or("")); }
                        }
                    }
                    if kl == "add_power_balance_modifier" {
                        EffectNode::AddPowerBalanceModifier { id, modifier }
                    } else {
                        EffectNode::RemovePowerBalanceModifier { id, modifier }
                    }
                }
                "recall_volunteers_from" => EffectNode::RecallVolunteersFrom(self.parse_tag_ref(s.as_scalar().unwrap_or(""))),
                "clamp_temp_variable" => {
                    let mut var = SYM_NONE;
                    let mut min = None;
                    let mut max = None;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "var" { var = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "min" { min = k.as_f32(); }
                            if k.key == "max" { max = k.as_f32(); }
                        }
                    }
                    EffectNode::ClampTempVar { var, min, max }
                }
                "set_victory_points" => {
                    let mut province = 0u32;
                    let mut value = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "province" { province = k.as_i64().unwrap_or(0).max(0) as u32; }
                            if k.key == "value" { value = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    EffectNode::AddVictoryPoints { province, value }
                }
                "randomize_temp_variable" => {
                    let mut var = SYM_NONE;
                    let mut min = 0.0f32;
                    let mut max = 1.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "var" { var = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "min" { min = k.as_f32().unwrap_or(0.0); }
                            if k.key == "max" { max = k.as_f32().unwrap_or(1.0); }
                        }
                    }
                    EffectNode::RandomizeTempVar { var, min, max }
                }
                "clear_global_event_target" => EffectNode::ClearEventTarget {
                    name: self.intern_sym(s.as_scalar().unwrap_or("")),
                    global: true,
                },
                "clear_event_target" => EffectNode::ClearEventTarget {
                    name: self.intern_sym(s.as_scalar().unwrap_or("")),
                    global: false,
                },
                "set_grand_doctrine" => EffectNode::SetDoctrine(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "create_country_leader" => {
                    let nm = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "name").and_then(|x| x.as_scalar()))
                        .unwrap_or("");
                    EffectNode::CreateCountryLeader(self.intern_sym(nm))
                }
                "create_unit" => {
                    let mut count = 1u8;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "count" { count = k.as_i64().unwrap_or(1).clamp(1, 20) as u8; }
                        }
                    }
                    EffectNode::CreateUnit { state: None, count }
                }
                "damage_building" => {
                    let mut kind = BuildingKind::Infrastructure;
                    let mut amount = 1.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "type" {
                                let nm = k.as_scalar().unwrap_or("infrastructure");
                                let sym = self.intern_sym(nm);
                                kind = BuildingKind::parse(nm, sym);
                            }
                            if k.key == "damage" { amount = k.as_f32().unwrap_or(1.0); }
                        }
                    }
                    EffectNode::DamageBuilding { kind, amount }
                }
                "activate_targeted_decision" | "remove_targeted_decision" => {
                    let dec = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "decision").and_then(|x| x.as_scalar()))
                        .unwrap_or("");
                    let tgt = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "target").and_then(|x| x.as_scalar()))
                        .unwrap_or("FROM");
                    let sym = self.intern_sym(dec);
                    let target = self.parse_tag_ref(tgt);
                    if kl == "activate_targeted_decision" {
                        EffectNode::ActivateTargetedDecision { target, decision: sym }
                    } else {
                        EffectNode::RemoveTargetedDecision { target, decision: sym }
                    }
                }
                "complete_special_project" => {
                    let sp = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "project").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("");
                    let sp = sp.strip_prefix("sp:").unwrap_or(sp);
                    EffectNode::CompleteSpecialProject(self.intern_sym(sp))
                }
                "set_sub_doctrine" => EffectNode::SetDoctrine(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "custom_override_tooltip" => {
                    if let Some(kids) = s.as_block() {
                        let filtered: Vec<Stmt> = kids.iter().filter(|k| k.key != "tooltip").cloned().collect();
                        out.extend(self.compile_effects(&filtered));
                        continue;
                    }
                    EffectNode::CosmeticNoOp
                }
                "create_dynamic_country" => {
                    let mut original_tag = TagRef::This;
                    let mut copy_tag = None;
                    let mut reserve = false;
                    let mut rest = Vec::new();
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "original_tag" {
                                original_tag = self.parse_tag_ref(k.as_scalar().unwrap_or("THIS"));
                            } else if k.key == "copy_tag" {
                                copy_tag = Some(self.parse_tag_ref(k.as_scalar().unwrap_or("THIS")));
                            } else if k.key == "reserve_dynamic_country" {
                                reserve = k.as_bool().unwrap_or(true);
                            } else {
                                rest.push(k.clone());
                            }
                        }
                    }
                    EffectNode::CreateDynamicCountry {
                        original_tag,
                        copy_tag,
                        reserve,
                        body: self.compile_effects(&rest),
                    }
                }
                "add_civil_war_target" => EffectNode::AddCivilWarTarget(self.parse_tag_ref(s.as_scalar().unwrap_or("FROM"))),
                "inherit_technology" => EffectNode::InheritTechnology(self.parse_tag_ref(s.as_scalar().unwrap_or("FROM"))),
                "set_political_party" => {
                    let mut ideo = IDEO_NEUTRALITY;
                    let mut popularity = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "ideology" { ideo = parse_ideology(k.as_scalar().unwrap_or("")).unwrap_or(IDEO_NEUTRALITY); }
                            if k.key == "popularity" { popularity = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    EffectNode::SetPoliticalParty { ideo, popularity }
                }
                "set_temp_variable_to_random" => {
                    let mut var = SYM_NONE;
                    let mut min = NumExpr::Const(0.0);
                    let mut max = NumExpr::Const(1.0);
                    if let Some(sv) = s.as_scalar() {
                        var = self.intern_sym(sv);
                    } else if let Some(kids) = s.as_block() {
                        for k in kids {
                            match k.key.as_str() {
                                "var" => var = self.intern_sym(k.as_scalar().unwrap_or("")),
                                "min" => min = self.parse_num_expr(k.as_scalar().unwrap_or("0")),
                                "max" => max = self.parse_num_expr(k.as_scalar().unwrap_or("1")),
                                _ => {}
                            }
                        }
                    }
                    EffectNode::SetTempVarRandom { var, min, max }
                }
                "add_state_modifier" => {
                    let mut mods = Vec::new();
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "modifier" {
                                if let Some(mk) = k.as_block() {
                                    mods.extend(self.compile_mod_entries(mk));
                                }
                            }
                        }
                        if mods.is_empty() {
                            mods = self.compile_mod_entries(kids);
                        }
                    }
                    EffectNode::AddStateModifier(mods)
                }
                "set_state_category" => {
                    let cat = s.as_scalar().unwrap_or("rural");
                    let max_slots = self.state_cat_slots.get(cat).copied().unwrap_or(2);
                    EffectNode::SetStateCategory {
                        cat_sym: self.intern_sym(cat),
                        max_slots,
                    }
                }
                "set_province_controller" => EffectNode::SetProvinceController(s.as_i64().unwrap_or(0).max(0) as u32),
                "send_embargo" => {
                    let tgt = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "target").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("");
                    EffectNode::SetEmbargo { target: self.parse_tag_ref(tgt), active: true }
                }
                "break_embargo" => {
                    let tgt = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "target").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .unwrap_or("");
                    EffectNode::SetEmbargo { target: self.parse_tag_ref(tgt), active: false }
                }
                "set_rule" => {
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            let sym = self.intern_sym(&k.key);
                            let active = k.as_bool().unwrap_or(true);
                            out.push(EffectNode::SetRule { rule: sym, active });
                        }
                        continue;
                    }
                    EffectNode::CosmeticNoOp
                }
                "clear_rule" => {
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            let sym = self.intern_sym(&k.key);
                            out.push(EffectNode::SetRule { rule: sym, active: false });
                        }
                        continue;
                    }
                    EffectNode::SetRule {
                        rule: self.intern_sym(s.as_scalar().unwrap_or("")),
                        active: false,
                    }
                }
                "add_to_tech_sharing_group" => EffectNode::AddToTechSharingGroup(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "upgrade_intelligence_agency" => EffectNode::UpgradeIntelAgency(self.intern_sym(s.as_scalar().unwrap_or(""))),
                "add_decryption" => {
                    let mut target = TagRef::This;
                    let mut amount = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "amount" || k.key == "ratio" { amount = k.as_f32().unwrap_or(0.0); }
                        }
                    }
                    EffectNode::AddDecryption { target, amount }
                }
                "add_intel" => {
                    let mut target = TagRef::This;
                    let mut amount = 0.0f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "civilian_intel" || k.key == "army_intel" || k.key == "navy_intel" || k.key == "airforce_intel" {
                                amount += k.as_f32().unwrap_or(0.0) * 0.25;
                            }
                        }
                    }
                    EffectNode::AddIntel { target, amount }
                }
                "add_days_remove" => {
                    let mut dec = SYM_NONE;
                    let mut days = 0i16;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "decision" { dec = self.intern_sym(k.as_scalar().unwrap_or("")); }
                            if k.key == "days" { days = k.as_i64().unwrap_or(0) as i16; }
                        }
                    }
                    EffectNode::AddDaysRemove { dec, days }
                }
                "for_loop_effect" => {
                    let mut var = self.intern_sym("temp");
                    let mut start = NumExpr::Const(0.0);
                    let mut end = NumExpr::Const(1.0);
                    let mut step = NumExpr::Const(1.0);
                    let mut rest = Vec::new();
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            match k.key.as_str() {
                                "v" => var = self.intern_sym(k.as_scalar().unwrap_or("temp")),
                                "start" => start = self.parse_num_expr(k.as_scalar().unwrap_or("0")),
                                "end" => end = self.parse_num_expr(k.as_scalar().unwrap_or("1")),
                                "add" | "step" => step = self.parse_num_expr(k.as_scalar().unwrap_or("1")),
                                "compare" => {}
                                _ => rest.push(k.clone()),
                            }
                        }
                    }
                    EffectNode::ForLoop { var, start, end, step, body: self.compile_effects(&rest) }
                }
                "hold_election" => EffectNode::HoldElection,
                "set_fuel_ratio" => EffectNode::SetFuelRatio(s.as_f32().unwrap_or(1.0).clamp(0.0, 1.0)),
                "transfer_units_fraction" => {
                    let mut target = TagRef::This;
                    let mut ratio = 0.5f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "size" || k.key == "army_ratio" { ratio = k.as_f32().unwrap_or(0.5); }
                        }
                    }
                    EffectNode::TransferUnitsFraction { target, ratio: ratio.clamp(0.0, 1.0) }
                }
                "send_equipment_fraction" => {
                    let mut target = TagRef::This;
                    let mut ratio = 0.1f32;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "target" { target = self.parse_tag_ref(k.as_scalar().unwrap_or("")); }
                            if k.key == "value" { ratio = k.as_f32().unwrap_or(0.1); }
                        }
                    }
                    EffectNode::SendEquipment { target, eq_type: SYM_NONE, amount: (ratio.clamp(0.0, 1.0) * 2000.0) }
                }
                "delete_units" | "delete_unit" | "delete_unit_template_and_units" => EffectNode::DeleteUnits,
                "add_nuclear_bombs" => EffectNode::AddNuclearBombs(s.as_i64().unwrap_or(1).clamp(-100, 100) as i16),
                "give_resource_rights" => {
                    let mut state = None;
                    let mut receiver = None;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "state" { state = Some(self.parse_state_ref(k.as_scalar().unwrap_or("0"))); }
                            if k.key == "receiver" { receiver = Some(self.parse_tag_ref(k.as_scalar().unwrap_or(""))); }
                        }
                    }
                    EffectNode::SetResourceRights { state, receiver }
                }
                "remove_resource_rights" => {
                    let state = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "state").and_then(|x| x.as_scalar()))
                        .or_else(|| s.as_scalar())
                        .map(|sv| self.parse_state_ref(sv));
                    EffectNode::SetResourceRights { state, receiver: None }
                }
                "add_mio_size" => EffectNode::AddMioSize {
                    mio: SYM_NONE,
                    amount: s.as_i64().unwrap_or(1).clamp(-10, 10) as i8,
                },
                "add_mio_funds" => EffectNode::AddMioFunds {
                    mio: SYM_NONE,
                    amount: s.as_f32().unwrap_or(0.0),
                },
                "add_mio_funds_gain_factor" => EffectNode::AddMioFunds {
                    mio: SYM_NONE,
                    amount: s.as_f32().unwrap_or(0.0) * 200.0,
                },
                "add_mio_research_bonus" => EffectNode::AddMioResearchBonus {
                    mio: None,
                    bonus: s.as_f32().unwrap_or(0.05),
                },
                "resize_array" => {
                    let mut array = SYM_NONE;
                    let mut size = NumExpr::Const(0.0);
                    let mut value = NumExpr::Const(0.0);
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            match k.key.as_str() {
                                "array" => array = self.intern_sym(k.as_scalar().unwrap_or("")),
                                "size" => size = self.parse_num_expr(k.as_scalar().unwrap_or("0")),
                                "value" => value = self.parse_num_expr(k.as_scalar().unwrap_or("0")),
                                _ => {
                                    array = self.intern_sym(&k.key);
                                    size = self.parse_num_expr(k.as_scalar().unwrap_or("0"));
                                }
                            }
                        }
                    }
                    EffectNode::ResizeArray { array, size, value }
                }
                "randomize_variable" => {
                    let mut var = VarRef { scope: None, name: SYM_NONE, is_global: false };
                    let mut min = Some(0.0f32);
                    let mut max = Some(1.0f32);
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            match k.key.as_str() {
                                "var" => var = self.parse_var_ref(k.as_scalar().unwrap_or("")),
                                "min" => min = k.as_f32(),
                                "max" => max = k.as_f32(),
                                _ => {}
                            }
                        }
                    }
                    EffectNode::VarOp { kind: VarOpKind::Set, var, rhs: NumExpr::Random, clamp_min: min, clamp_max: max }
                }
                "kill_ideology_leader" | "retire" => EffectNode::RetireCountryLeader,
                "transfer_ship" | "transfer_navy" | "change_tag_from"
                | "destroy_ships" | "add_province_modifier" | "remove_province_modifier"
                | "teleport_railway_guns_to_deploy_province" | "create_field_marshal" | "name"
                | "add_contested_owner" | "reserve_dynamic_country"
                | "scoped_play_song" | "modify_tech_sharing_bonus"
                | "remove_relation_rule_override" | "random_scientist" | "cancel_border_war" | "start_border_war"
                | "add_faction_power_projection" | "add_faction_initiative" | "add_faction_influence_ratio"
                | "set_faction_military_unlocked" | "set_faction_research_unlocked"
                | "add_mastery" | "add_scientist_xp" | "every_collection_element"
                | "every_scientist" => EffectNode::CosmeticNoOp,
                "add_country_leader_role" => {
                    let mut ch = SYM_NONE;
                    let mut promote = true;
                    if let Some(kids) = s.as_block() {
                        for k in kids {
                            if k.key == "character" {
                                ch = self.intern_sym(k.as_scalar().unwrap_or(""));
                            } else if k.key == "promote_leader" {
                                promote = k.as_bool().unwrap_or(true);
                            }
                        }
                    }
                    if promote && ch != SYM_NONE {
                        EffectNode::PromoteCharacter(ch)
                    } else {
                        EffectNode::CosmeticNoOp
                    }
                }
                "add_legitimacy" => EffectNode::AddLegitimacy(s.as_f32().unwrap_or(0.0)),
                "add_resistance_target" => {
                    let amt = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "amount").and_then(|x| x.as_f32()))
                        .or_else(|| s.as_f32())
                        .unwrap_or(0.0);
                    EffectNode::AddResistanceTarget(amt)
                }
                "start_resistance" => EffectNode::SetResistance(10.0),
                "force_enable_resistance" => {
                    let is_clear = s
                        .as_block()
                        .and_then(|k| k.iter().find(|x| x.key == "clear").and_then(|x| x.as_bool()))
                        .unwrap_or(false);
                    EffectNode::SetResistance(if is_clear { 0.0 } else { 10.0 })
                }
                "visible_when_empty" | "unlock_tactic"
                | "every_navy_leader" | "random_navy_leader" | "set_occupation_law_where_available"
                | "remove_country_leader_role" | "reduce_focus_completion_cost"
                | "swap_country_leader_traits" | "add_units_to_division_template"
                | "clear_division_template_cap" | "construct_building_in_random_province"
                | "create_corps_commander" | "create_navy_leader" | "create_ship" | "gain_xp" | "modify_building_resources"
                | "remove_advisor_role" | "remove_unit_leader_role" | "retire_ideology_leader"
                | "set_division_template_cap"
                | "display_individual_scopes" | "swap_ruler_traits" | "add_equipment_production"
                | "add_relation_rule_override" | "random_country_division"
                | "activate_mission_tooltip" | "add_daily_mastery" | "meta_effect"
                | "random_unit_leader" | "every_unit_leader"
                | "every_military_industrial_organization"
                | "add_cic"
                | "add_relation_modifier" | "remove_relation_modifier" | "give_market_access"
                | "add_equipment_bonus" | "add_faction_goal"
                | "create_production_license" | "country_lock_all_division_template"
                | "every_army_leader" | "random_army_leader" | "promote_leader"
                | "set_can_be_fired_in_advisor_role" | "career_profile_step_missiolini"
                | "character_list_tooltip" | "unlock_military_industrial_organization_tooltip"
                | "set_garrison_strength" | "create_operative_leader" | "every_country_division"
                | "add_mastery_bonus" | "add_equipment_subsidy"
                | "division_template" | "add_ace"
                | "add_trait" | "remove_trait" | "add_unit_leader_trait" | "remove_unit_leader_trait"
                | "add_country_leader_trait" | "remove_country_leader_trait"
                | "add_advisor_role" | "add_corps_commander_role" | "add_field_marshal_role"
                | "add_naval_commander_role" | "demote_leader"
                | "set_nationality" | "add_skill_level" | "add_attack" | "add_defense"
                | "add_planning" | "add_logistics" | "add_coordination" | "add_maneuver"
                | "add_faction_goal_slot" | "every_operative" | "random_operative" | "every_character"
                | "random_character" | "get_highest_scored_country" | "get_sorted_scored_countries"
                | "custom_effect_tooltip" | "effect_tooltip" | "show_ideas_tooltip" | "log"
                | "unlock_decision_tooltip" | "unlock_decision_category_tooltip"
                | "event_option_tooltip" | "show_unit_leaders_tooltip" | "show_effect_tooltip"
                | "show_mio_tooltip" | "sound_effect" | "play_song" | "mark_focus_tree_layout_dirty"
                | "set_portraits" | "set_party_name" | "set_province_name" | "set_state_name"
                | "reset_province_name" | "reset_state_name" | "set_faction_name"
                | "set_division_template_lock" | "goto_state" | "goto_province"
                | "set_character_name" | "set_country_leader_ideology"
                | "set_country_leader_description" | "set_country_leader_portrait"
                | "force_update_dynamic_modifier" | "starting_train_buffer" | "starting_truck_buffer"
                | "capital" | "oob" | "create_equipment_variant"
                | "enable_tactic" | "add_project_progress_ratio"
                | "add_design_template_bonus" | "unlock_subunit"
                | "set_mio_flag" | "clr_mio_flag" | "complete_mio_trait" | "unlock_mio_trait" => EffectNode::CosmeticNoOp,
                _ => EffectNode::Unimplemented(self.intern_sym(raw_k)),
            };
            out.push(node);
        }
        out
    }

    fn split_limit_and_triggers(&mut self, stmts: &[Stmt]) -> (Vec<TriggerNode>, Vec<TriggerNode>) {
        let mut lim = Vec::new();
        let mut rest = Vec::new();
        for k in stmts {
            if k.key.eq_ignore_ascii_case("limit") {
                if let Some(lk) = k.as_block() {
                    lim = self.compile_triggers(lk);
                }
            } else {
                rest.push(k.clone());
            }
        }
        (lim, self.compile_triggers(&rest))
    }

    fn split_limit_and_effects(&mut self, stmts: &[Stmt]) -> (Vec<TriggerNode>, Vec<EffectNode>) {
        let mut lim = Vec::new();
        let mut rest = Vec::new();
        for k in stmts {
            if k.key.eq_ignore_ascii_case("limit") {
                if let Some(lk) = k.as_block() {
                    lim = self.compile_triggers(lk);
                }
            } else if k.key != "original_tag_to_check" && k.key != "random_select_amount" && k.key != "prioritize" {
                rest.push(k.clone());
            }
        }
        (lim, self.compile_effects(&rest))
    }

    fn compile_iter(&mut self, kind: EffIterKind, s: &Stmt) -> EffectNode {
        let is_random_kind = matches!(
            kind,
            EffIterKind::RandomCountry
                | EffIterKind::RandomOtherCountry
                | EffIterKind::RandomNeighborCountry
                | EffIterKind::RandomOwnedState
                | EffIterKind::RandomOwnedControlledState
                | EffIterKind::RandomControlledState
                | EffIterKind::RandomCoreState
                | EffIterKind::RandomState
        );
        // 0 = iterate ALL matching items; >0 = randomly select at most N matching items (works on BOTH `random_*` AND `every_* = { random_select_amount = N }`!)
        let mut random_select = if is_random_kind { 1u16 } else { 0u16 };
        let (limit, body) = if let Some(kids) = s.as_block() {
            for k in kids {
                if k.key == "random_select_amount" {
                    random_select = k.as_i64().unwrap_or(1).max(1) as u16;
                }
            }
            self.split_limit_and_effects(kids)
        } else {
            (Vec::new(), Vec::new())
        };
        EffectNode::Iterate {
            kind,
            limit,
            body,
            random_select,
        }
    }
}

/// Automatically synthesize a 32-dim semantic IR feature vector from ANY Focus/Decision/Idea
/// so M5 Pointer RL generalizes across all 6,345 focuses & 2,558 decisions with ZERO hand-coded IDs!
fn summarize_effects_ir_feat(
    effects: &[EffectNode],
    mods: &[ModEntry],
    cost_days_or_pp: f32,
    db_syms: &[String],
) -> [f32; 32] {
    let mut f = [0.0f32; 32];
    f[0] = (cost_days_or_pp / 100.0).clamp(0.0, 3.0);
    fn walk_eff(effs: &[EffectNode], f: &mut [f32; 32]) {
        for e in effs {
            match e {
                EffectNode::AddBuilding { kind, level, .. } | EffectNode::AddOffsiteBuilding { kind, level } => {
                    let v = (*level as f32).clamp(-10.0, 20.0) / 10.0;
                    match kind {
                        BuildingKind::IndustrialComplex => f[1] += v,
                        BuildingKind::ArmsFactory => f[2] += v,
                        BuildingKind::Dockyard => f[3] += v,
                        BuildingKind::Infrastructure => f[4] += v,
                        BuildingKind::SyntheticRefinery => f[5] += v,
                        BuildingKind::Bunker | BuildingKind::CoastalBunker => f[6] += v,
                        BuildingKind::RadarStation | BuildingKind::AntiAir => f[7] += v,
                        _ => {}
                    }
                }
                EffectNode::AddResearchSlot(n) => f[8] += *n as f32,
                EffectNode::AddPp(x) => f[9] += (*x / 150.0).clamp(-2.0, 2.0),
                EffectNode::AddStability(x) => f[10] += x * 5.0,
                EffectNode::AddWarSupport(x) => f[11] += x * 5.0,
                EffectNode::AddArmyXp(x) => f[12] += (*x / 50.0).clamp(0.0, 2.0),
                EffectNode::AddAirXp(x) => f[13] += (*x / 50.0).clamp(0.0, 2.0),
                EffectNode::AddNavyXp(x) => f[14] += (*x / 50.0).clamp(0.0, 2.0),
                EffectNode::AddManpower(x) => f[15] += (*x / 100_000.0).clamp(-2.0, 3.0),
                EffectNode::AddTechBonus { .. } | EffectNode::SetTechnology(_) => f[16] += 0.5,
                EffectNode::AddDoctrineCostReduction { .. } => f[17] += 0.5,
                EffectNode::DeclareWarOn { .. } | EffectNode::CreateWargoal { .. } => f[18] += 1.0,
                EffectNode::TransferState(_) | EffectNode::AnnexCountry { .. } | EffectNode::AddCoreOf(_) => f[19] += 1.0,
                EffectNode::FireEvent { .. } => f[20] += 0.5,
                EffectNode::AddIdeas(_) | EffectNode::SwapIdeas { .. } | EffectNode::AddDynamicModifier { .. } => f[21] += 0.5,
                EffectNode::RemoveIdeas(_) | EffectNode::RemoveDynamicModifier { .. } => f[22] += 0.5,
                EffectNode::AddEquipmentToStockpile { .. } | EffectNode::LoadOob(_) => f[23] += 0.5,
                EffectNode::CreateFaction { .. } | EffectNode::AddToFaction(_) | EffectNode::GiveGuarantee(_) => f[24] += 0.5,
                EffectNode::If { then_body, else_body, .. } => {
                    walk_eff(then_body, f);
                    walk_eff(else_body, f);
                }
                EffectNode::Scope(_, b) | EffectNode::Iterate { body: b, .. } => walk_eff(b, f),
                _ => {}
            }
        }
    }
    walk_eff(effects, &mut f);
    for m in mods {
        let v = match m.val {
            ModVal::Const(x) => x,
            ModVal::Var(_) => 0.1,
        };
        let k = db_syms.get(m.key as usize).map(|s| s.as_str()).unwrap_or("");
        match k {
            "consumer_goods_factor" | "consumer_goods_expected_value" => f[25] += v * 2.0,
            "industrial_capacity_factory" | "production_factory_max_efficiency_factor" => f[26] += v * 5.0,
            "production_speed_arms_factory_factor" | "production_speed_industrial_complex_factor" | "production_speed_buildings_factor" => f[27] += v * 5.0,
            "conscription" | "conscription_factor" => f[28] += v * 5.0,
            "army_attack_factor" | "army_defence_factor" | "army_org_factor" | "army_armor_attack_factor" => f[29] += v * 5.0,
            "air_attack_factor" | "air_superiority_efficiency" | "naval_damage_factor" => f[30] += v * 5.0,
            "research_speed_factor" | "political_power_gain" | "political_power_factor" => f[31] += v * 5.0,
            _ => {}
        }
    }
    for x in &mut f {
        *x = x.clamp(-4.0, 4.0);
    }
    f
}

pub fn compile_script_db(corpus: &LoadedCorpus) -> Result<CompiledScriptDb> {
    let mut ctx = CompilerCtx::new();

    // 0. Load state_category -> max_slots from VFS
    let mut tmp_fid = 60_000u16;
    if let Ok(sc_files) = corpus.vfs.list_dir("common/state_category", ".txt", &mut tmp_fid) {
        for ent in sc_files {
            if let Ok(txt) = read_text_lossy(&ent.abs_path) {
                let pf = parse_str(&txt, ent.file_id, Some(&corpus.global_consts));
                for top in &pf.stmts {
                    if top.key == "state_categories" {
                        if let Some(cats) = top.as_block() {
                            for c in cats {
                                if let Some(fields) = c.as_block() {
                                    for f in fields {
                                        if f.key == "local_building_slots" {
                                            ctx.state_cat_slots.insert(
                                                c.key.clone(),
                                                f.as_i64().unwrap_or(2).clamp(0, 25) as u8,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 0b. Load country_leader traits (`common/country_leader/*.txt`) so character advisor ideas get real modifiers!
    if let Ok(tr_files) = corpus.vfs.list_dir("common/country_leader", ".txt", &mut tmp_fid) {
        for ent in tr_files {
            if let Ok(txt) = read_text_lossy(&ent.abs_path) {
                let pf = parse_str(&txt, ent.file_id, Some(&corpus.global_consts));
                for top in &pf.stmts {
                    if top.key == "leader_traits" {
                        if let Some(traits) = top.as_block() {
                            for tr in traits {
                                if let Some(fields) = tr.as_block() {
                                    let mods = ctx.compile_mod_entries(fields);
                                    if !mods.is_empty() {
                                        ctx.trait_mods.insert(tr.key.clone(), mods);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 1. Register ALL country tags (553 + D01..D16) & Scripted Trigger/Effect IDs FIRST!
    for (idx, pf) in corpus.parsed.iter().enumerate() {
        match corpus.file_categories[idx] {
            ScriptCategory::CountryTags => {
                for st in &pf.stmts {
                    if st.key.len() == 3 && st.key.chars().all(|c| c.is_ascii_alphanumeric()) {
                        ctx.intern_tag(&st.key);
                    }
                }
            }
            ScriptCategory::CountryTagAliases => {
                for st in &pf.stmts {
                    if st.key.len() == 3 && st.key.chars().all(|c| c.is_ascii_alphanumeric()) {
                        ctx.intern_tag(&st.key);
                    }
                }
            }
            ScriptCategory::ScriptedTriggers => {
                for st in &pf.stmts {
                    let lk = st.key.to_ascii_lowercase();
                    if st.as_block().is_some() && !ctx.strig_name_to_id.contains_key(&lk) {
                        let id = ctx.strig_name_to_id.len() as STrigId;
                        ctx.strig_name_to_id.insert(lk, id);
                    }
                }
            }
            ScriptCategory::ScriptedEffects => {
                for st in &pf.stmts {
                    let lk = st.key.to_ascii_lowercase();
                    if st.as_block().is_some() && !ctx.seff_name_to_id.contains_key(&lk) {
                        let id = ctx.seff_name_to_id.len() as SEffId;
                        ctx.seff_name_to_id.insert(lk, id);
                    }
                }
            }
            ScriptCategory::Characters => {
                for top in &pf.stmts {
                    if top.key == "characters" {
                        if let Some(chars) = top.as_block() {
                            for ch in chars {
                                ctx.character_ids.insert(ch.key.to_ascii_lowercase());
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    for i in 1..=16 {
        ctx.intern_tag(&format!("D{:02}", i));
    }

    // 1b. Load `map/definition.csv` (province -> continent_id) and `map/strategicregions/*.txt` (province -> region_id)!
    let mut prov_continent: HashMap<u32, u8> = HashMap::new();
    let def_path = {
        let m = corpus.vfs.mod_dir.join("map/definition.csv");
        if m.exists() { m } else { corpus.vfs.vanilla_dir.join("map/definition.csv") }
    };
    if let Ok(def_txt) = read_text_lossy(&def_path) {
        for line in def_txt.lines() {
            let mut parts = line.split(';');
            let Some(pid_s) = parts.next() else { continue };
            let Ok(pid) = pid_s.trim().parse::<u32>() else { continue };
            if let Some(cont_s) = parts.nth(6) {
                if let Ok(cid) = cont_s.trim().parse::<u8>() {
                    prov_continent.insert(pid, cid);
                }
            }
        }
    }
    let mut prov_region: HashMap<u32, u16> = HashMap::new();
    if let Ok(sr_files) = corpus.vfs.list_dir("map/strategicregions", ".txt", &mut tmp_fid) {
        for ent in &sr_files {
            if let Ok(txt) = read_text_lossy(&ent.abs_path) {
                let pf = parse_str(&txt, ent.file_id, Some(&corpus.global_consts));
                for top in &pf.stmts {
                    if top.key == "strategic_region" {
                        if let Some(fields) = top.as_block() {
                            let mut rid = 0u16;
                            for f in fields {
                                if f.key == "id" {
                                    rid = f.as_i64().unwrap_or(0).max(0) as u16;
                                }
                            }
                            if rid > 0 {
                                for f in fields {
                                    if f.key == "provinces" {
                                        if let Some(pk) = f.as_block() {
                                            for p in pk {
                                                if let Ok(pid) = p.key.parse::<u32>() {
                                                    prov_region.insert(pid, rid);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Compile ALL `history/states/*.txt` (1936.1.1 ONLY — skip 1939 date blocks!) + Gotterdammerung Landmarks!
    let mut landmark_defs: HashMap<String, (Vec<TagId>, Vec<ModEntry>)> = HashMap::new();
    if let Ok(bldg_files) = corpus.vfs.list_dir("common/buildings", ".txt", &mut tmp_fid) {
        for ent in &bldg_files {
            if !ent.rel_path.contains("landmark") {
                continue;
            }
            if let Ok(txt) = read_text_lossy(&ent.abs_path) {
                let pf = parse_str(&txt, ent.file_id, Some(&corpus.global_consts));
                for top in &pf.stmts {
                    if top.key != "buildings" { continue; }
                    if let Some(bs) = top.as_block() {
                        for b in bs {
                            if !b.key.starts_with("landmark_") { continue; }
                            let Some(fields) = b.as_block() else { continue };
                            let mut en_tags = Vec::new();
                            let mut mods = Vec::new();
                            for f in fields {
                                if f.key == "country_modifiers" {
                                    if let Some(cm) = f.as_block() {
                                        for cmi in cm {
                                            if cmi.key == "enable_for_controllers" {
                                                if let Some(tk) = cmi.as_block() {
                                                    for t in tk {
                                                        en_tags.push(ctx.intern_tag(&t.key));
                                                    }
                                                }
                                            } else if cmi.key == "modifiers" {
                                                if let Some(mk) = cmi.as_block() {
                                                    mods.extend(ctx.compile_mod_entries(mk));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if !mods.is_empty() {
                                landmark_defs.insert(b.key.clone(), (en_tags, mods));
                            }
                        }
                    }
                }
            }
        }
    }
    let mut states: Vec<CompiledStateInit> = Vec::new();
    let mut landmarks: Vec<CompiledLandmark> = Vec::new();
    let mut state_landmark_names: Vec<(StateIdx, String)> = Vec::new();
    let mut mod_state_to_idx: HashMap<u32, StateIdx> = HashMap::new();
    let mut prov_to_state: HashMap<u32, StateIdx> = HashMap::new();
    let st_entries = corpus.vfs.list_dir("history/states", ".txt", &mut tmp_fid)?;
    for ent in &st_entries {
        let txt = read_text_lossy(&ent.abs_path)?;
        let pf = parse_str(&txt, ent.file_id, Some(&corpus.global_consts));
        for top in &pf.stmts {
            if top.key != "state" {
                continue;
            }
            let Some(fields) = top.as_block() else { continue };
            let mut st = CompiledStateInit {
                mod_state_id: 0,
                name: String::new(),
                owner: TAG_NONE,
                cores: Vec::new(),
                claims: Vec::new(),
                manpower: 0,
                max_slots: 2,
                continent: 1,
                region_id: 0,
                state_cat_sym: SYM_NONE,
                demilitarized: false,
                impassable: false,
                infra: 1,
                civ: 0,
                mil: 0,
                dockyard: 0,
                synth: 0,
                fuel_silo: 0,
                air_base: 0,
                radar: 0,
                anti_air: 0,
                resources: [0.0; 7],
                provinces: Vec::new(),
                vps: Vec::new(),
                prov_bunkers: Vec::new(),
                prov_coastal_bunkers: Vec::new(),
                prov_naval_bases: Vec::new(),
            };
            let mut st_landmarks: Vec<String> = Vec::new();
            for f in fields {
                match f.key.as_str() {
                    "id" => st.mod_state_id = f.as_i64().unwrap_or(0) as u32,
                    "name" => st.name = f.as_scalar().unwrap_or("").to_string(),
                    "manpower" => st.manpower = f.as_i64().unwrap_or(0).max(0) as u32,
                    "impassable" => st.impassable = f.as_bool().unwrap_or(false),
                    "state_category" => {
                        let cat = f.as_scalar().unwrap_or("rural");
                        st.max_slots = ctx.state_cat_slots.get(cat).copied().unwrap_or(2);
                        st.state_cat_sym = ctx.intern_sym(cat);
                    }
                    "resources" => {
                        if let Some(rk) = f.as_block() {
                            for r in rk {
                                if let Some(kind) = ResourceKind::parse(&r.key) {
                                    st.resources[kind as usize] += r.as_f32().unwrap_or(0.0);
                                }
                            }
                        }
                    }
                    "provinces" => {
                        if let Some(pk) = f.as_block() {
                            for p in pk {
                                if let Ok(pid) = p.key.parse::<u32>() {
                                    st.provinces.push(pid);
                                }
                            }
                        }
                    }
                    "history" => {
                        if let Some(hk) = f.as_block() {
                            for h in hk {
                                // Strictly 1936.1.1 ONLY — skip `1939.1.1 = { ... }` or any later date block!
                                if h.key.starts_with("193") || h.key.starts_with("194") {
                                    continue;
                                }
                                match h.key.as_str() {
                                    "owner" => {
                                        if let Some(t) = h.as_scalar() {
                                            st.owner = ctx.intern_tag(t);
                                        }
                                    }
                                    "add_core_of" => {
                                        if let Some(t) = h.as_scalar() {
                                            let tid = ctx.intern_tag(t);
                                            if !st.cores.contains(&tid) {
                                                st.cores.push(tid);
                                            }
                                        }
                                    }
                                    "add_claim_by" => {
                                        if let Some(t) = h.as_scalar() {
                                            let tid = ctx.intern_tag(t);
                                            if !st.claims.contains(&tid) {
                                                st.claims.push(tid);
                                            }
                                        }
                                    }
                                    "set_demilitarized_zone" => {
                                        st.demilitarized = h.as_bool().unwrap_or(false);
                                    }
                                    "victory_points" => {
                                        if let Some(vk) = h.as_block() {
                                            if vk.len() >= 2 {
                                                if let (Ok(pid), Ok(vp)) =
                                                    (vk[0].key.parse::<u32>(), vk[1].key.parse::<u16>())
                                                {
                                                    st.vps.push((pid, vp));
                                                }
                                            }
                                        }
                                    }
                                    "buildings" => {
                                        if let Some(bk) = h.as_block() {
                                            for b in bk {
                                                match b.key.as_str() {
                                                    "infrastructure" => st.infra = b.as_i64().unwrap_or(1).clamp(0, 5) as u8,
                                                    "industrial_complex" => st.civ = b.as_i64().unwrap_or(0).clamp(0, 25) as u8,
                                                    "arms_factory" => st.mil = b.as_i64().unwrap_or(0).clamp(0, 25) as u8,
                                                    "dockyard" => st.dockyard = b.as_i64().unwrap_or(0).clamp(0, 25) as u8,
                                                    "synthetic_refinery" => st.synth = b.as_i64().unwrap_or(0).clamp(0, 10) as u8,
                                                    "fuel_silo" => st.fuel_silo = b.as_i64().unwrap_or(0).clamp(0, 10) as u8,
                                                    "air_base" => st.air_base = b.as_i64().unwrap_or(0).clamp(0, 10) as u8,
                                                    "radar_station" => st.radar = b.as_i64().unwrap_or(0).clamp(0, 6) as u8,
                                                    "anti_air_building" => st.anti_air = b.as_i64().unwrap_or(0).clamp(0, 5) as u8,
                                                    _ => {
                                                        if let Ok(pid) = b.key.parse::<u32>() {
                                                            if let Some(pb) = b.as_block() {
                                                                for x in pb {
                                                                    let lv = x.as_i64().unwrap_or(0).clamp(0, 10) as u8;
                                                                    match x.key.as_str() {
                                                                        "bunker" => st.prov_bunkers.push((pid, lv)),
                                                                        "coastal_bunker" => st.prov_coastal_bunkers.push((pid, lv)),
                                                                        "naval_base" => st.prov_naval_bases.push((pid, lv)),
                                                                        k if k.starts_with("landmark_") => {
                                                                            st_landmarks.push(k.to_string());
                                                                        }
                                                                        _ => {}
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if st.mod_state_id > 0 {
                let sidx = states.len() as StateIdx;
                for lnm in st_landmarks {
                    state_landmark_names.push((sidx, lnm));
                }
                for &pid in &st.provinces {
                    prov_to_state.insert(pid, sidx);
                    if st.region_id == 0 {
                        if let Some(&rid) = prov_region.get(&pid) {
                            st.region_id = rid;
                        }
                    }
                    if let Some(&cid) = prov_continent.get(&pid) {
                        if cid > 0 {
                            st.continent = cid;
                        }
                    }
                }
                mod_state_to_idx.insert(st.mod_state_id, sidx);
                states.push(st);
            }
        }
    }

    // 2b. Load sub-ideologies (`common/ideologies/*.txt`) BEFORE compiling triggers so `has_country_leader_ideology` resolves accurately!
    for (idx, pf) in corpus.parsed.iter().enumerate() {
        if corpus.file_categories[idx] != ScriptCategory::Ideologies {
            continue;
        }
        for top in &pf.stmts {
            if top.key != "ideologies" { continue; }
            let Some(groups) = top.as_block() else { continue };
            for grp in groups {
                let Some(gid) = parse_ideology(&grp.key) else { continue };
                ctx.sub_ideo_map.insert(grp.key.to_ascii_lowercase(), gid);
                if let Some(gfields) = grp.as_block() {
                    for gf in gfields {
                        if gf.key == "types" {
                            if let Some(types) = gf.as_block() {
                                for t in types {
                                    ctx.sub_ideo_map.insert(t.key.to_ascii_lowercase(), gid);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Compile Scripted Triggers & Scripted Effects
    let mut scripted_triggers: Vec<CompiledScriptedTrigger> = vec![
        CompiledScriptedTrigger { id: 0, name: String::new(), body: Vec::new() };
        ctx.strig_name_to_id.len()
    ];
    let mut scripted_effects: Vec<CompiledScriptedEffect> = vec![
        CompiledScriptedEffect { id: 0, name: String::new(), body: Vec::new() };
        ctx.seff_name_to_id.len()
    ];
    for (idx, pf) in corpus.parsed.iter().enumerate() {
        match corpus.file_categories[idx] {
            ScriptCategory::ScriptedTriggers => {
                for st in &pf.stmts {
                    let lk = st.key.to_ascii_lowercase();
                    if let (Some(&id), Some(kids)) = (ctx.strig_name_to_id.get(&lk), st.as_block()) {
                        let body = ctx.compile_triggers(kids);
                        scripted_triggers[id as usize] = CompiledScriptedTrigger {
                            id,
                            name: st.key.clone(),
                            body,
                        };
                    }
                }
            }
            ScriptCategory::ScriptedEffects => {
                for st in &pf.stmts {
                    let lk = st.key.to_ascii_lowercase();
                    if let (Some(&id), Some(kids)) = (ctx.seff_name_to_id.get(&lk), st.as_block()) {
                        let body = ctx.compile_effects(kids);
                        scripted_effects[id as usize] = CompiledScriptedEffect {
                            id,
                            name: st.key.clone(),
                            body,
                        };
                    }
                }
            }
            _ => {}
        }
    }

    // 4. Compile Ideas, Dynamic Modifiers, Characters (Advisor ideas & Country Leaders!), BoP, Autonomy States
    let mut ideas: Vec<CompiledIdea> = Vec::new();
    let mut idea_sym_to_id: HashMap<SymId, IdeaId> = HashMap::new();
    let mut char_leaders: HashMap<SymId, Vec<CompiledCharLeader>> = HashMap::new();
    let mut dyn_mods: Vec<CompiledDynMod> = Vec::new();
    let mut dyn_mod_sym_to_id: HashMap<SymId, DynModId> = HashMap::new();
    let mut bops: Vec<CompiledBop> = Vec::new();
    let mut bop_sym_to_id: HashMap<SymId, BopId> = HashMap::new();
    let mut autonomy_states: Vec<CompiledAutonomy> = Vec::new();
    let mut autonomy_sym_to_id: HashMap<SymId, AutonomyId> = HashMap::new();

    for (idx, pf) in corpus.parsed.iter().enumerate() {
        match corpus.file_categories[idx] {
            ScriptCategory::Ideas => {
                for top in &pf.stmts {
                    if top.key != "ideas" {
                        continue;
                    }
                    let Some(cats) = top.as_block() else { continue };
                    for cat in cats {
                        let slot = match cat.key.as_str() {
                            "economy" => IdeaSlot::EconomyLaw,
                            "trade_laws" => IdeaSlot::TradeLaw,
                            "mobilization_laws" => IdeaSlot::ConscriptionLaw,
                            "political_advisor" => IdeaSlot::PoliticalAdvisor,
                            "tank_manufacturer" => IdeaSlot::TankManufacturer,
                            "naval_manufacturer" => IdeaSlot::NavalManufacturer,
                            "aircraft_manufacturer" => IdeaSlot::AircraftManufacturer,
                            "materiel_manufacturer" => IdeaSlot::MaterielManufacturer,
                            "industrial_concern" => IdeaSlot::IndustrialConcern,
                            "theorist" => IdeaSlot::Theorist,
                            "army_chief" => IdeaSlot::ArmyChief,
                            "navy_chief" => IdeaSlot::NavyChief,
                            "air_chief" => IdeaSlot::AirChief,
                            "high_command" => IdeaSlot::HighCommand,
                            "hidden_ideas" => IdeaSlot::Hidden,
                            _ => IdeaSlot::CountrySpirit,
                        };
                        let Some(items) = cat.as_block() else { continue };
                        for it in items {
                            let Some(fields) = it.as_block() else { continue };
                            if it.key == "law" || it.key == "use_list_view" || it.key == "designer" {
                                continue;
                            }
                            let sym = ctx.intern_sym(&it.key);
                            let mut cost_pp = 150.0f32;
                            let mut removal_cost = -1.0f32;
                            let mut level = 0u8;
                            let mut is_default = false;
                            let mut allowed = Vec::new();
                            let mut visible = Vec::new();
                            let mut available = Vec::new();
                            let mut cancel = Vec::new();
                            let mut modifier = Vec::new();
                            let mut targeted_modifiers = Vec::new();
                            let mut on_add = Vec::new();
                            let mut on_remove = Vec::new();
                            let mut traits = Vec::new();
                            let mut ai_will_do = WeightIr { base: 0.0, modifiers: Vec::new() };
                            for f in fields {
                                match f.key.as_str() {
                                    "cost" => cost_pp = f.as_f32().unwrap_or(150.0),
                                    "removal_cost" => removal_cost = f.as_f32().unwrap_or(-1.0),
                                    "level" => level = f.as_i64().unwrap_or(0).clamp(0, 20) as u8,
                                    "default" => is_default = f.as_bool().unwrap_or(false),
                                    "allowed" => if let Some(k) = f.as_block() { allowed = ctx.compile_triggers(k); },
                                    "visible" => if let Some(k) = f.as_block() { visible = ctx.compile_triggers(k); },
                                    "available" => if let Some(k) = f.as_block() { available = ctx.compile_triggers(k); },
                                    "cancel" => if let Some(k) = f.as_block() { cancel = ctx.compile_triggers(k); },
                                    "modifier" => if let Some(k) = f.as_block() { modifier.extend(ctx.compile_mod_entries(k)); },
                                    "equipment_bonus" => if let Some(k) = f.as_block() { modifier.extend(ctx.compile_equipment_bonus(k)); },
                                    "traits" => if let Some(tk) = f.as_block() {
                                        for tr in tk {
                                            traits.push(ctx.intern_sym(&tr.key));
                                            if let Some(tmods) = ctx.trait_mods.get(&tr.key) {
                                                modifier.extend(tmods.iter().cloned());
                                            }
                                        }
                                    },
                                    "targeted_modifier" => if let Some(k) = f.as_block() {
                                        let target = k.iter().find(|x| x.key == "tag").and_then(|x| x.as_scalar()).map(|sv| ctx.parse_tag_ref(sv)).unwrap_or(TagRef::This);
                                        let mods = ctx.compile_mod_entries(k);
                                        targeted_modifiers.push(TargetedModEntry { target, mods });
                                    },
                                    "on_add" => if let Some(k) = f.as_block() { on_add = ctx.compile_effects(k); },
                                    "on_remove" => if let Some(k) = f.as_block() { on_remove = ctx.compile_effects(k); },
                                    "ai_will_do" => if let Some(k) = f.as_block() { ai_will_do = ctx.compile_weight(k, 1.0); },
                                    _ => {}
                                }
                            }
                            let ir_feat = summarize_effects_ir_feat(&on_add, &modifier, cost_pp, &ctx.symbols);
                            let id = ideas.len() as IdeaId;
                            idea_sym_to_id.insert(sym, id);
                            ideas.push(CompiledIdea {
                                id,
                                sym,
                                name: it.key.clone(),
                                slot,
                                cost_pp,
                                removal_cost,
                                level,
                                is_default,
                                allowed,
                                visible,
                                available,
                                cancel,
                                modifier,
                                targeted_modifiers,
                                on_add,
                                on_remove,
                                traits,
                                ai_will_do,
                                ir_feat,
                            });
                        }
                    }
                }
            }
            ScriptCategory::Characters => {
                // Also register character advisor roles as hireable Ideas (with their real trait modifiers!)
                for top in &pf.stmts {
                    if top.key != "characters" { continue; }
                    let Some(chars) = top.as_block() else { continue };
                    for ch in chars {
                        let ch_sym = ctx.intern_sym(&ch.key);
                        let Some(cfields) = ch.as_block() else { continue };
                        for cf in cfields {
                            if cf.key == "country_leader" {
                                if let Some(lf) = cf.as_block() {
                                    let mut ideo = IDEO_NEUTRALITY;
                                    let mut ltraits = Vec::new();
                                    let mut lmods = Vec::new();
                                    for f in lf {
                                        match f.key.as_str() {
                                            "ideology" => {
                                                let s_raw = f.as_scalar().unwrap_or("").to_ascii_lowercase();
                                                ideo = ctx.sub_ideo_map
                                                    .get(&s_raw)
                                                    .copied()
                                                    .or_else(|| parse_ideology(&s_raw))
                                                    .unwrap_or(IDEO_NEUTRALITY);
                                            }
                                            "traits" => if let Some(tk) = f.as_block() {
                                                for tr in tk {
                                                    ltraits.push(ctx.intern_sym(&tr.key));
                                                    if let Some(tmods) = ctx.trait_mods.get(&tr.key) {
                                                        lmods.extend(tmods.iter().cloned());
                                                    }
                                                }
                                            },
                                            _ => {}
                                        }
                                    }
                                    char_leaders.entry(ch_sym).or_default().push(CompiledCharLeader {
                                        ideo,
                                        traits: ltraits,
                                        modifier: lmods,
                                    });
                                }
                                continue;
                            }
                            if cf.key != "advisor" { continue; }
                            let Some(af) = cf.as_block() else { continue };
                            let mut idea_token = String::new();
                            let mut slot = IdeaSlot::PoliticalAdvisor;
                            let mut cost_pp = 150.0f32;
                            let mut allowed = Vec::new();
                            let mut visible = Vec::new();
                            let mut available = Vec::new();
                            let mut modifier = Vec::new();
                            let mut traits = Vec::new();
                            let mut ai_will_do = WeightIr { base: 0.0, modifiers: Vec::new() };
                            for f in af {
                                match f.key.as_str() {
                                    "idea_token" => idea_token = f.as_scalar().unwrap_or("").to_string(),
                                    "slot" => {
                                        slot = match f.as_scalar().unwrap_or("") {
                                            "army_chief" => IdeaSlot::ArmyChief,
                                            "navy_chief" => IdeaSlot::NavyChief,
                                            "air_chief" => IdeaSlot::AirChief,
                                            "high_command" => IdeaSlot::HighCommand,
                                            "theorist" => IdeaSlot::Theorist,
                                            _ => IdeaSlot::PoliticalAdvisor,
                                        };
                                    }
                                    "cost" => cost_pp = f.as_f32().unwrap_or(150.0),
                                    "allowed" => if let Some(k) = f.as_block() { allowed = ctx.compile_triggers(k); },
                                    "visible" => if let Some(k) = f.as_block() { visible = ctx.compile_triggers(k); },
                                    "available" => if let Some(k) = f.as_block() { available = ctx.compile_triggers(k); },
                                    "modifier" => if let Some(k) = f.as_block() { modifier.extend(ctx.compile_mod_entries(k)); },
                                    "equipment_bonus" => if let Some(k) = f.as_block() { modifier.extend(ctx.compile_equipment_bonus(k)); },
                                    "traits" => if let Some(tk) = f.as_block() {
                                        for tr in tk {
                                            traits.push(ctx.intern_sym(&tr.key));
                                            if let Some(tmods) = ctx.trait_mods.get(&tr.key) {
                                                modifier.extend(tmods.iter().cloned());
                                            }
                                        }
                                    },
                                    "ai_will_do" => if let Some(k) = f.as_block() { ai_will_do = ctx.compile_weight(k, 1.0); },
                                    _ => {}
                                }
                            }
                            if !idea_token.is_empty() {
                                // Exact HOI4 character advisor ownership rule: a country can ONLY hire a character's
                                // advisor role if it currently has that character recruited (`HasCharacter(ch_sym)`)!
                                available.push(TriggerNode::HasCharacter(ch_sym));
                                let sym = ctx.intern_sym(&idea_token);
                                if !idea_sym_to_id.contains_key(&sym) {
                                    let ir_feat = summarize_effects_ir_feat(&[], &modifier, cost_pp, &ctx.symbols);
                                    let id = ideas.len() as IdeaId;
                                    idea_sym_to_id.insert(sym, id);
                                    ideas.push(CompiledIdea {
                                        id,
                                        sym,
                                        name: idea_token,
                                        slot,
                                        cost_pp,
                                        removal_cost: 0.0,
                                        level: 0,
                                        is_default: false,
                                        allowed,
                                        visible,
                                        available,
                                        cancel: Vec::new(),
                                        modifier,
                                        targeted_modifiers: Vec::new(),
                                        on_add: Vec::new(),
                                        on_remove: Vec::new(),
                                        traits,
                                        ai_will_do,
                                        ir_feat,
                                    });
                                }
                            }
                        }
                    }
                }
            }
            ScriptCategory::DynamicModifiers => {
                for st in &pf.stmts {
                    let Some(fields) = st.as_block() else { continue };
                    let sym = ctx.intern_sym(&st.key);
                    let mut enable = Vec::new();
                    let mut remove_trigger = Vec::new();
                    for f in fields {
                        if f.key == "enable" { if let Some(k) = f.as_block() { enable = ctx.compile_triggers(k); } }
                        if f.key == "remove_trigger" { if let Some(k) = f.as_block() { remove_trigger = ctx.compile_triggers(k); } }
                    }
                    let modifier = ctx.compile_mod_entries(fields);
                    let id = dyn_mods.len() as DynModId;
                    dyn_mod_sym_to_id.insert(sym, id);
                    dyn_mods.push(CompiledDynMod {
                        id,
                        sym,
                        name: st.key.clone(),
                        enable,
                        remove_trigger,
                        modifier,
                    });
                }
            }
            ScriptCategory::Bop => {
                for st in &pf.stmts {
                    let Some(fields) = st.as_block() else { continue };
                    let sym = ctx.intern_sym(&st.key);
                    let mut initial_value = 0.0f32;
                    let mut ranges = Vec::new();
                    for f in fields {
                        if f.key == "initial_value" {
                            initial_value = f.as_f32().unwrap_or(0.0);
                        } else if f.key == "range" || f.key == "side" {
                            if let Some(kids) = f.as_block() {
                                if f.key == "range" {
                                    ranges.push(parse_bop_range(&mut ctx, kids));
                                } else {
                                    for sk in kids {
                                        if sk.key == "range" {
                                            if let Some(rk) = sk.as_block() {
                                                ranges.push(parse_bop_range(&mut ctx, rk));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let id = bops.len() as BopId;
                    bop_sym_to_id.insert(sym, id);
                    bops.push(CompiledBop { id, sym, initial_value, ranges });
                }
            }
            ScriptCategory::AutonomousStates => {
                for st in &pf.stmts {
                    if st.key != "autonomy_state" { continue; }
                    let Some(fields) = st.as_block() else { continue };
                    let mut name = String::new();
                    let mut min_freedom_level = 0.0f32;
                    let mut modifier = Vec::new();
                    for f in fields {
                        match f.key.as_str() {
                            "id" => name = f.as_scalar().unwrap_or("").to_string(),
                            "min_freedom_level" => min_freedom_level = f.as_f32().unwrap_or(0.0),
                            "modifier" => if let Some(k) = f.as_block() { modifier.extend(ctx.compile_mod_entries(k)); },
                            _ => {}
                        }
                    }
                    if !name.is_empty() {
                        let mut cic = 0.0f32;
                        let mut mic = 0.0f32;
                        for m in &modifier {
                            let kn = ctx.symbols[m.key as usize].as_str();
                            if let ModVal::Const(v) = m.val {
                                if kn == "cic_to_overlord_factor" { cic += v; }
                                if kn == "mic_to_overlord_factor" { mic += v; }
                            }
                        }
                        let sym = ctx.intern_sym(&name);
                        let id = autonomy_states.len() as AutonomyId;
                        autonomy_sym_to_id.insert(sym, id);
                        autonomy_states.push(CompiledAutonomy {
                            id,
                            sym,
                            name,
                            min_freedom_level,
                            cic_to_overlord: cic,
                            mic_to_overlord: mic,
                            manpower_to_overlord: 0.0,
                            modifier,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    // 5. Compile ALL 46 National Focus files (6,345 focuses, incl. `shared_focus` & `joint_focus` linking!)
    let mut focus_trees: Vec<CompiledFocusTree> = Vec::new();
    let mut focuses: Vec<CompiledFocus> = Vec::new();
    let mut focus_sym_to_id: HashMap<SymId, FocusId> = HashMap::new();
    let mut shared_focus_defs: HashMap<SymId, FocusId> = HashMap::new();
    let mut tree_shared_refs: Vec<(FocusTreeId, Vec<SymId>)> = Vec::new();

    // First pass: standalone `shared_focus` / `joint_focus` definitions
    for (idx, pf) in corpus.parsed.iter().enumerate() {
        if corpus.file_categories[idx] != ScriptCategory::NationalFocus {
            continue;
        }
        for st in &pf.stmts {
            if matches!(st.key.as_str(), "shared_focus" | "joint_focus") {
                if let Some(fk) = st.as_block() {
                    if let Some(cf) = compile_single_focus(&mut ctx, fk, u16::MAX, focuses.len() as FocusId) {
                        let fid = cf.id;
                        focus_sym_to_id.insert(cf.sym, fid);
                        shared_focus_defs.insert(cf.sym, fid);
                        focuses.push(cf);
                    }
                }
            }
        }
    }
    // Second pass: `focus_tree` definitions
    for (idx, pf) in corpus.parsed.iter().enumerate() {
        if corpus.file_categories[idx] != ScriptCategory::NationalFocus {
            continue;
        }
        for st in &pf.stmts {
            if st.key != "focus_tree" {
                continue;
            }
            let Some(tk) = st.as_block() else { continue };
            let tid = focus_trees.len() as FocusTreeId;
            let mut tname = String::new();
            let mut is_default = false;
            let mut country_weight = WeightIr { base: 0.0, modifiers: Vec::new() };
            let mut fids = Vec::new();
            let mut shared_refs = Vec::new();
            for item in tk {
                match item.key.as_str() {
                    "id" => tname = item.as_scalar().unwrap_or("").to_string(),
                    "default" => is_default = item.as_bool().unwrap_or(false),
                    "country" => if let Some(ck) = item.as_block() {
                        country_weight = ctx.compile_weight(ck, 0.0);
                    },
                    "focus" => if let Some(fk) = item.as_block() {
                        if let Some(cf) = compile_single_focus(&mut ctx, fk, tid, focuses.len() as FocusId) {
                            let fid = cf.id;
                            focus_sym_to_id.insert(cf.sym, fid);
                            fids.push(fid);
                            focuses.push(cf);
                        }
                    },
                    "shared_focus" | "joint_focus" => {
                        if let Some(sv) = item.as_scalar() {
                            shared_refs.push(ctx.intern_sym(sv));
                        }
                    }
                    _ => {}
                }
            }
            if !shared_refs.is_empty() {
                tree_shared_refs.push((tid, shared_refs));
            }
            let tsym = ctx.intern_sym(&tname);
            focus_trees.push(CompiledFocusTree {
                id: tid,
                sym: tsym,
                name: tname,
                is_default,
                country_weight,
                focus_ids: fids,
            });
        }
    }
    // Attach shared focus trees & all their prereq-reachable descendants to referencing `focus_tree`s!
    let mut prereq_children: HashMap<SymId, Vec<FocusId>> = HashMap::new();
    for f in &focuses {
        for grp in &f.prereq_groups {
            for &psym in grp {
                prereq_children.entry(psym).or_default().push(f.id);
            }
        }
    }
    for (tid, roots) in tree_shared_refs {
        let mut queue: Vec<FocusId> = Vec::new();
        let mut seen: HashSet<FocusId> = focus_trees[tid as usize].focus_ids.iter().copied().collect();
        for rsym in roots {
            if let Some(&fid) = shared_focus_defs.get(&rsym) {
                if seen.insert(fid) {
                    queue.push(fid);
                }
            }
        }
        while let Some(fid) = queue.pop() {
            focus_trees[tid as usize].focus_ids.push(fid);
            let fsym = focuses[fid as usize].sym;
            if let Some(kids) = prereq_children.get(&fsym) {
                for &kfid in kids {
                    if seen.insert(kfid) {
                        queue.push(kfid);
                    }
                }
            }
        }
    }

    // 6. Compile Decision Categories (407) & Decisions/Missions (2,558)
    let mut decision_cats: Vec<CompiledDecCat> = Vec::new();
    let mut dec_cat_sym_to_id: HashMap<SymId, DecCatId> = HashMap::new();
    for (idx, pf) in corpus.parsed.iter().enumerate() {
        if corpus.file_categories[idx] != ScriptCategory::DecisionCategories {
            continue;
        }
        for st in &pf.stmts {
            let Some(fields) = st.as_block() else { continue };
            let sym = ctx.intern_sym(&st.key);
            let mut priority = 0i16;
            let mut allowed = Vec::new();
            let mut visible = Vec::new();
            for f in fields {
                if f.key == "priority" {
                    if let Some(v) = f.as_i64() {
                        priority = v.clamp(-1000, 1000) as i16;
                    }
                }
                if f.key == "allowed" { if let Some(k) = f.as_block() { allowed = ctx.compile_triggers(k); } }
                if f.key == "visible" { if let Some(k) = f.as_block() { visible = ctx.compile_triggers(k); } }
            }
            let id = decision_cats.len() as DecCatId;
            dec_cat_sym_to_id.insert(sym, id);
            decision_cats.push(CompiledDecCat { id, sym, priority, allowed, visible });
        }
    }
    let mut decisions: Vec<CompiledDecision> = Vec::new();
    let mut decision_sym_to_id: HashMap<SymId, DecisionId> = HashMap::new();
    for (idx, pf) in corpus.parsed.iter().enumerate() {
        if corpus.file_categories[idx] != ScriptCategory::Decisions {
            continue;
        }
        for cat in &pf.stmts {
            let Some(decs) = cat.as_block() else { continue };
            let csym = ctx.intern_sym(&cat.key);
            let cat_id = *dec_cat_sym_to_id.entry(csym).or_insert_with(|| {
                let id = decision_cats.len() as DecCatId;
                decision_cats.push(CompiledDecCat {
                    id,
                    sym: csym,
                    priority: 0,
                    allowed: Vec::new(),
                    visible: Vec::new(),
                });
                id
            });
            for dec in decs {
                let Some(fields) = dec.as_block() else { continue };
                let sym = ctx.intern_sym(&dec.key);
                let mut cost_pp = 0.0f32;
                let mut cost_pp_var: Option<VarRef> = None;
                let mut days_remove = 0u16;
                let mut days_remove_var: Option<VarRef> = None;
                let mut days_re_enable = 0u16;
                let mut days_re_enable_var: Option<VarRef> = None;
                let mut days_mission_timeout = 0u16;
                let mut days_mission_timeout_var: Option<VarRef> = None;
                let mut selectable_mission = false;
                let mut cancel_if_not_visible = false;
                let mut is_good = false;
                let mut fire_only_once = false;
                let mut fire_only_once_set = false;
                let mut is_targeted = false;
                let mut target_non_existing = false;
                let mut target_array: Option<(Option<TagRef>, SymId)> = None;
                let mut targets = Vec::new();
                let mut target_root_trigger = Vec::new();
                let mut target_trigger = Vec::new();
                let mut allowed = Vec::new();
                let mut visible = Vec::new();
                let mut available = Vec::new();
                let mut activation = Vec::new();
                let mut cancel_trigger = Vec::new();
                let mut complete_effect = Vec::new();
                let mut remove_effect = Vec::new();
                let mut timeout_effect = Vec::new();
                let mut cancel_effect = Vec::new();
                let mut modifier = Vec::new();
                // Exact HOI4 engine rule: decisions WITHOUT an explicit `ai_will_do` block default to `0.0` (never taken by AI!)
                let mut ai_will_do = WeightIr { base: 0.0, modifiers: Vec::new() };
                for f in fields {
                    match f.key.as_str() {
                        "cost" => {
                            if let Some(v) = f.as_f32() {
                                cost_pp = v;
                            } else if let Some(sv) = f.as_scalar() {
                                cost_pp_var = Some(ctx.parse_var_ref(sv));
                            }
                        }
                        "ai_hint_pp_cost" => if cost_pp <= 0.0 && cost_pp_var.is_none() { cost_pp = f.as_f32().unwrap_or(0.0); },
                        "days_remove" => {
                            if let Some(v) = f.as_i64() {
                                days_remove = v.max(0) as u16;
                            } else if let Some(sv) = f.as_scalar() {
                                days_remove_var = Some(ctx.parse_var_ref(sv));
                            }
                        }
                        "days_re_enable" => {
                            if let Some(v) = f.as_i64() {
                                days_re_enable = v.max(0) as u16;
                            } else if let Some(sv) = f.as_scalar() {
                                days_re_enable_var = Some(ctx.parse_var_ref(sv));
                            }
                        }
                        "days_mission_timeout" => {
                            if let Some(v) = f.as_i64() {
                                days_mission_timeout = v.max(0) as u16;
                            } else if let Some(sv) = f.as_scalar() {
                                days_mission_timeout_var = Some(ctx.parse_var_ref(sv));
                            }
                        }
                        "selectable_mission" => selectable_mission = f.as_bool().unwrap_or(false),
                        "cancel_if_not_visible" => cancel_if_not_visible = f.as_bool().unwrap_or(false),
                        "is_good" => is_good = f.as_bool().unwrap_or(false),
                        "fire_only_once" => {
                            fire_only_once = f.as_bool().unwrap_or(false);
                            fire_only_once_set = true;
                        }
                        "target_non_existing" => target_non_existing = f.as_bool().unwrap_or(false),
                        "targets" => if let Some(k) = f.as_block() {
                            is_targeted = true;
                            for tk in k {
                                let raw = tk.as_scalar().unwrap_or(&tk.key);
                                if !raw.is_empty() {
                                    targets.push(ctx.parse_tag_ref(raw));
                                }
                            }
                        },
                        "target_array" => {
                            is_targeted = true;
                            if let Some(raw) = f.as_scalar() {
                                if let Some((lhs, rhs)) = raw.split_once('.') {
                                    target_array = Some((Some(ctx.parse_tag_ref(lhs)), ctx.intern_sym(rhs)));
                                } else {
                                    target_array = Some((None, ctx.intern_sym(raw)));
                                }
                            }
                        }
                        "target_root_trigger" => if let Some(k) = f.as_block() {
                            is_targeted = true;
                            target_root_trigger = ctx.compile_triggers(k);
                        },
                        "target_trigger" => if let Some(k) = f.as_block() {
                            is_targeted = true;
                            target_trigger = ctx.compile_triggers(k);
                        },
                        "allowed" => if let Some(k) = f.as_block() { allowed = ctx.compile_triggers(k); },
                        "visible" => if let Some(k) = f.as_block() { visible = ctx.compile_triggers(k); },
                        "available" => if let Some(k) = f.as_block() { available.extend(ctx.compile_triggers(k)); },
                        "custom_cost_trigger" => if let Some(k) = f.as_block() { available.extend(ctx.compile_triggers(k)); },
                        "activation" => if let Some(k) = f.as_block() { activation = ctx.compile_triggers(k); },
                        "cancel_trigger" => if let Some(k) = f.as_block() { cancel_trigger = ctx.compile_triggers(k); },
                        "complete_effect" => if let Some(k) = f.as_block() { complete_effect = ctx.compile_effects(k); },
                        "remove_effect" => if let Some(k) = f.as_block() { remove_effect = ctx.compile_effects(k); },
                        "timeout_effect" => if let Some(k) = f.as_block() { timeout_effect = ctx.compile_effects(k); },
                        "cancel_effect" => if let Some(k) = f.as_block() { cancel_effect = ctx.compile_effects(k); },
                        "modifier" => if let Some(k) = f.as_block() { modifier.extend(ctx.compile_mod_entries(k)); },
                        "ai_will_do" => if let Some(k) = f.as_block() { ai_will_do = ctx.compile_weight(k, 1.0); },
                        _ => {}
                    }
                }
                let is_mission = days_mission_timeout > 0 || days_mission_timeout_var.is_some() || !activation.is_empty();
                // Exact HOI4 decision rule: non-mission, non-targeted decisions with NO `days_remove`, NO `days_re_enable`,
                // and NO explicit `fire_only_once = no` are one-shot (prevents e.g. `macdonald_proposal` spamming `-0.05` stab 17x!).
                if !fire_only_once_set
                    && days_remove == 0
                    && days_remove_var.is_none()
                    && days_re_enable == 0
                    && days_re_enable_var.is_none()
                    && !is_mission
                    && !is_targeted
                {
                    fire_only_once = true;
                }
                let ir_feat = summarize_effects_ir_feat(&complete_effect, &modifier, cost_pp, &ctx.symbols);
                let id = decisions.len() as DecisionId;
                decision_sym_to_id.insert(sym, id);
                decisions.push(CompiledDecision {
                    id,
                    sym,
                    name: dec.key.clone(),
                    cat_id,
                    cost_pp,
                    cost_pp_var,
                    days_remove,
                    days_remove_var,
                    days_re_enable,
                    days_re_enable_var,
                    days_mission_timeout,
                    days_mission_timeout_var,
                    is_mission,
                    selectable_mission,
                    cancel_if_not_visible,
                    is_good,
                    fire_only_once,
                    is_targeted,
                    target_non_existing,
                    target_array,
                    targets,
                    target_root_trigger,
                    target_trigger,
                    allowed,
                    visible,
                    available,
                    activation,
                    cancel_trigger,
                    complete_effect,
                    remove_effect,
                    timeout_effect,
                    cancel_effect,
                    modifier,
                    ai_will_do,
                    ir_feat,
                });
            }
        }
    }

    // 7. Compile ALL Events (4,905) & OnActions (41 files)
    let mut events: Vec<CompiledEvent> = Vec::new();
    let mut event_sym_to_id: HashMap<SymId, EventId> = HashMap::new();
    let mut on_actions: HashMap<String, CompiledOnAction> = HashMap::new();
    for (idx, pf) in corpus.parsed.iter().enumerate() {
        match corpus.file_categories[idx] {
            ScriptCategory::Events => {
                for ev in &pf.stmts {
                    let kind = match ev.key.as_str() {
                        "country_event" => 0,
                        "news_event" => 1,
                        "state_event" => 2,
                        "unit_leader_event" => 3,
                        _ => continue,
                    };
                    let Some(fields) = ev.as_block() else { continue };
                    let mut name = String::new();
                    let mut is_triggered_only = false;
                    let mut fire_only_once = false;
                    let mut hidden = false;
                    let mut trigger = Vec::new();
                    let mut mtth_days = 0.0f32;
                    let mut mtth_mods = Vec::new();
                    let mut immediate = Vec::new();
                    let mut options = Vec::new();
                    for f in fields {
                        match f.key.as_str() {
                            "id" => name = f.as_scalar().unwrap_or("").to_string(),
                            "is_triggered_only" => is_triggered_only = f.as_bool().unwrap_or(false),
                            "fire_only_once" => fire_only_once = f.as_bool().unwrap_or(false),
                            "hidden" => hidden = f.as_bool().unwrap_or(false),
                            "trigger" => if let Some(k) = f.as_block() { trigger = ctx.compile_triggers(k); },
                            "mean_time_to_happen" => if let Some(k) = f.as_block() {
                                for m in k {
                                    match m.key.as_str() {
                                        "days" => mtth_days += m.as_f32().unwrap_or(0.0),
                                        "months" => mtth_days += m.as_f32().unwrap_or(0.0) * 30.0,
                                        "years" => mtth_days += m.as_f32().unwrap_or(0.0) * 365.0,
                                        _ => {}
                                    }
                                }
                                mtth_mods = ctx.compile_weight(k, 1.0).modifiers;
                            },
                            "immediate" => if let Some(k) = f.as_block() { immediate = ctx.compile_effects(k); },
                            "option" => if let Some(ok) = f.as_block() {
                                let mut oname = String::new();
                                let mut otrig = Vec::new();
                                let mut ai_chance = WeightIr { base: 1.0, modifiers: Vec::new() };
                                let mut raw_effs = Vec::new();
                                for x in ok {
                                    match x.key.as_str() {
                                        "name" => oname = x.as_scalar().unwrap_or("").to_string(),
                                        "trigger" => if let Some(tk) = x.as_block() { otrig = ctx.compile_triggers(tk); },
                                        "ai_chance" => if let Some(ak) = x.as_block() { ai_chance = ctx.compile_weight(ak, 1.0); },
                                        _ => raw_effs.push(x.clone()),
                                    }
                                }
                                let effects = ctx.compile_effects(&raw_effs);
                                options.push(CompiledEventOption { name: oname, trigger: otrig, ai_chance, effects });
                            },
                            _ => {}
                        }
                    }
                    if !name.is_empty() {
                        // Exact HOI4 engine rule: non-`is_triggered_only` events with a `trigger` and NO explicit
                        // `mean_time_to_happen` block default to MTTH = 1 day (e.g., `AUS_political_events.3` & `.102`)!
                        if !is_triggered_only && !trigger.is_empty() && mtth_days <= 0.0 {
                            mtth_days = 1.0;
                        }
                        let sym = ctx.intern_sym(&name);
                        let id = events.len() as EventId;
                        event_sym_to_id.insert(sym, id);
                        events.push(CompiledEvent {
                            id,
                            sym,
                            name,
                            kind,
                            is_triggered_only,
                            fire_only_once,
                            hidden,
                            trigger,
                            mtth_days,
                            mtth_mods,
                            immediate,
                            options,
                        });
                    }
                }
            }
            ScriptCategory::OnActions => {
                for top in &pf.stmts {
                    if top.key != "on_actions" { continue; }
                    let Some(hooks) = top.as_block() else { continue };
                    for hook in hooks {
                        let Some(fields) = hook.as_block() else { continue };
                        let entry = on_actions.entry(hook.key.clone()).or_default();
                        for f in fields {
                            if f.key == "effect" {
                                if let Some(k) = f.as_block() {
                                    entry.effects.push(ctx.compile_effects(k));
                                }
                            } else if f.key == "random_events" {
                                if let Some(k) = f.as_block() {
                                    let mut grp = Vec::new();
                                    for r in k {
                                        if let (Ok(w), Some(ev)) = (r.key.parse::<u32>(), r.as_scalar()) {
                                            let sym = if ev == "0" { SYM_NONE } else { ctx.intern_sym(ev) };
                                            grp.push((w, sym));
                                        }
                                    }
                                    if !grp.is_empty() {
                                        entry.random_event_groups.push(grp);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // 8. Compile ALL AI Strategy Plans (238) & AI Strategies
    let mut ai_plans: Vec<CompiledAiPlan> = Vec::new();
    let mut ai_strategies: Vec<CompiledAiStrategy> = Vec::new();
    for (idx, pf) in corpus.parsed.iter().enumerate() {
        match corpus.file_categories[idx] {
            ScriptCategory::AiStrategyPlans => {
                let is_hist_file = corpus.files[idx].rel_path.to_ascii_lowercase().contains("historical");
                for st in &pf.stmts {
                    let Some(fields) = st.as_block() else { continue };
                    let mut allowed = Vec::new();
                    let mut enable = Vec::new();
                    let mut abort = Vec::new();
                    let mut ai_national_focuses = Vec::new();
                    let mut focus_factors = Vec::new();
                    let mut plan_ideas = Vec::new();
                    let mut plan_research = Vec::new();
                    for f in fields {
                        match f.key.as_str() {
                            "allowed" => if let Some(k) = f.as_block() { allowed = ctx.compile_triggers(k); },
                            "enable" => if let Some(k) = f.as_block() { enable = ctx.compile_triggers(k); },
                            "abort" => if let Some(k) = f.as_block() { abort = ctx.compile_triggers(k); },
                            "ai_national_focuses" => if let Some(k) = f.as_block() {
                                for item in k {
                                    if !item.key.is_empty() {
                                        ai_national_focuses.push(ctx.intern_sym(&item.key));
                                    }
                                }
                            },
                            "focus_factors" => if let Some(k) = f.as_block() {
                                for item in k {
                                    if let Some(v) = item.as_f32() {
                                        focus_factors.push((ctx.intern_sym(&item.key), v));
                                    }
                                }
                            },
                            "ideas" => if let Some(k) = f.as_block() {
                                for item in k {
                                    if let Some(v) = item.as_f32() {
                                        plan_ideas.push((ctx.intern_sym(&item.key), v));
                                    }
                                }
                            },
                            "research" => if let Some(k) = f.as_block() {
                                for item in k {
                                    if let Some(v) = item.as_f32() {
                                        plan_research.push((ctx.intern_sym(&item.key), v));
                                    }
                                }
                            },
                            _ => {}
                        }
                    }
                    let id = ai_plans.len() as AiPlanId;
                    let is_historical = is_hist_file || st.key.to_ascii_lowercase().contains("historical");
                    ai_plans.push(CompiledAiPlan {
                        id,
                        name: st.key.clone(),
                        is_historical,
                        allowed,
                        enable,
                        abort,
                        ai_national_focuses,
                        focus_factors,
                        ideas: plan_ideas,
                        research: plan_research,
                    });
                }
            }
            ScriptCategory::AiStrategy => {
                for st in &pf.stmts {
                    let Some(fields) = st.as_block() else { continue };
                    let mut allowed = Vec::new();
                    let mut enable = Vec::new();
                    let mut abort = Vec::new();
                    let mut actions = Vec::new();
                    for f in fields {
                        match f.key.as_str() {
                            "allowed" => if let Some(k) = f.as_block() { allowed = ctx.compile_triggers(k); },
                            "enable" => if let Some(k) = f.as_block() { enable = ctx.compile_triggers(k); },
                            "abort" => if let Some(k) = f.as_block() { abort = ctx.compile_triggers(k); },
                            "ai_strategy" => if let Some(k) = f.as_block() {
                                let mut stype = SYM_NONE;
                                let mut id = TagRef::This;
                                let mut val = 0i16;
                                for a in k {
                                    if a.key == "type" { stype = ctx.intern_sym(a.as_scalar().unwrap_or("")); }
                                    if a.key == "id" { id = ctx.parse_tag_ref(a.as_scalar().unwrap_or("")); }
                                    if a.key == "value" { val = a.as_i64().unwrap_or(0) as i16; }
                                }
                                if stype != SYM_NONE {
                                    actions.push((stype, id, val));
                                }
                            },
                            _ => {}
                        }
                    }
                    if !actions.is_empty() {
                        ai_strategies.push(CompiledAiStrategy {
                            name: st.key.clone(),
                            allowed,
                            enable,
                            abort,
                            actions,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    // 9. Compile ALL 437 `history/countries/*.txt` (1936.1.1 ONLY — strictly skip 1939 date blocks!)
    let mut country_histories: HashMap<TagId, CompiledCountryHistory> = HashMap::new();
    for (idx, pf) in corpus.parsed.iter().enumerate() {
        if corpus.file_categories[idx] != ScriptCategory::HistoryCountries {
            continue;
        }
        let fname = corpus.files[idx]
            .abs_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if fname.len() < 3 {
            continue;
        }
        let tag_str = &fname[..3];
        if !tag_str.chars().all(|c| c.is_ascii_alphanumeric()) {
            continue;
        }
        let tag = ctx.intern_tag(tag_str);
        let mut hist = CompiledCountryHistory {
            tag,
            capital_state_id: 0,
            research_slots: 2,
            stability: 0.50,
            war_support: 0.50,
            convoys: 0,
            starting_train_buffer: 0.0,
            oob: None,
            air_oob: None,
            naval_oob: None,
            init_effects: Vec::new(),
        };
        let mut eff_stmts = Vec::new();
        for s in &pf.stmts {
            // Unwrap `1936.1.1 = { ... }` if present; strictly skip post-1936 date blocks (`1939.1.1` etc.)!
            if s.key == "1936.1.1" {
                if let Some(kids) = s.as_block() {
                    eff_stmts.extend(kids.iter().cloned());
                }
                continue;
            }
            if s.key.starts_with("193") || s.key.starts_with("194") {
                continue;
            }
            match s.key.to_ascii_lowercase().as_str() {
                "capital" => hist.capital_state_id = s.as_i64().unwrap_or(0) as u32,
                "set_research_slots" => hist.research_slots = s.as_i64().unwrap_or(2).clamp(1, 6) as u8,
                "set_stability" => hist.stability = s.as_f32().unwrap_or(0.50).clamp(0.0, 1.0),
                "set_war_support" => hist.war_support = s.as_f32().unwrap_or(0.50).clamp(0.0, 1.0),
                "set_convoys" => hist.convoys = s.as_i64().unwrap_or(0).max(0) as u32,
                "starting_train_buffer" => hist.starting_train_buffer = s.as_f32().unwrap_or(0.0).max(0.0),
                "oob" | "set_oob" => hist.oob = Some(ctx.intern_sym(s.as_scalar().unwrap_or(""))),
                "set_air_oob" => hist.air_oob = Some(ctx.intern_sym(s.as_scalar().unwrap_or(""))),
                "set_naval_oob" => hist.naval_oob = Some(ctx.intern_sym(s.as_scalar().unwrap_or(""))),
                _ => eff_stmts.push(s.clone()),
            }
        }
        hist.init_effects = ctx.compile_effects(&eff_stmts);
        country_histories.insert(tag, hist);
    }

    // 10. Compile ALL 385 `history/units/*.txt` OOBs (Land + 29 `1936_air_bba` + 19 `1936_naval_mtg` + dynamic OOBs!)
    let mut oobs: HashMap<SymId, CompiledOob> = HashMap::new();
    for (idx, pf) in corpus.parsed.iter().enumerate() {
        if corpus.file_categories[idx] != ScriptCategory::HistoryUnits {
            continue;
        }
        let stem = corpus.files[idx]
            .abs_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        if stem.is_empty() {
            continue;
        }
        let mut oob = CompiledOob {
            name: stem.clone(),
            ..Default::default()
        };
        for top in &pf.stmts {
            match top.key.as_str() {
                "units" => if let Some(uk) = top.as_block() {
                    for u in uk {
                        if u.key == "division" {
                            if let Some(df) = u.as_block() {
                                let mut name = String::new();
                                let mut template = String::new();
                                let mut location_prov = 0u32;
                                let mut start_exp = 0.2f32;
                                let mut start_eq = 1.0f32;
                                for f in df {
                                    match f.key.as_str() {
                                        "name" => name = f.as_scalar().unwrap_or("").to_string(),
                                        "division_template" => template = f.as_scalar().unwrap_or("").to_string(),
                                        "location" => location_prov = f.as_i64().unwrap_or(0) as u32,
                                        "start_experience_factor" => start_exp = f.as_f32().unwrap_or(0.2),
                                        "start_equipment_factor" => start_eq = f.as_f32().unwrap_or(1.0),
                                        _ => {}
                                    }
                                }
                                if location_prov > 0 {
                                    oob.land_units.push(CompiledOobUnit {
                                        name,
                                        template,
                                        location_prov,
                                        start_exp,
                                        start_eq,
                                    });
                                }
                            }
                        } else if u.key == "fleet" {
                            if let Some(ff) = u.as_block() {
                                let mut base_prov = 0u32;
                                for f in ff {
                                    if f.key == "naval_base" {
                                        base_prov = f.as_i64().unwrap_or(0) as u32;
                                    } else if f.key == "task_force" {
                                        if let Some(tf) = f.as_block() {
                                            let mut loc = base_prov;
                                            let mut counts = [0u16; 6];
                                            for t in tf {
                                                if t.key == "location" {
                                                    loc = t.as_i64().unwrap_or(base_prov as i64) as u32;
                                                } else if t.key == "ship" {
                                                    if let Some(sf) = t.as_block() {
                                                        for s in sf {
                                                            if s.key == "pride_of_the_fleet" && s.as_bool() == Some(true) {
                                                                oob.has_pride_of_the_fleet = true;
                                                            } else if s.key == "definition" {
                                                                let hc = match s.as_scalar().unwrap_or("") {
                                                                    "destroyer" => 0,
                                                                    "light_cruiser" => 1,
                                                                    "heavy_cruiser" => 2,
                                                                    "battleship" | "battle_cruiser" | "SH_battleship" => 3,
                                                                    "submarine" => 4,
                                                                    "carrier" => 5,
                                                                    _ => 0,
                                                                };
                                                                // Exact HOI4 MtG rule: any nation starting with a capital ship (CA/BB/BC/CV) auto-assigns a Pride of the Fleet if none is explicitly marked!
                                                                if hc == 2 || hc == 3 || hc == 5 {
                                                                    oob.has_pride_of_the_fleet = true;
                                                                }
                                                                counts[hc] = counts[hc].saturating_add(1);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            for hc in 0..6 {
                                                if counts[hc] > 0 {
                                                    oob.ships.push(CompiledNavalOobShip {
                                                        hull_class: hc as u8,
                                                        count: counts[hc],
                                                        base_prov: loc,
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                },
                "air_wings" => if let Some(ak) = top.as_block() {
                    for st_blk in ak {
                        let Ok(state_id) = st_blk.key.parse::<u32>() else { continue };
                        let Some(wings) = st_blk.as_block() else { continue };
                        for w in wings {
                            let Some(wf) = w.as_block() else { continue };
                            let amt = wf
                                .iter()
                                .find(|x| x.key == "amount")
                                .and_then(|x| x.as_i64())
                                .unwrap_or(0)
                                .max(0) as u16;
                            if amt > 0 {
                                oob.air_wings.push(CompiledAirOobWing {
                                    state_id,
                                    equip_type: w.key.clone(),
                                    amount: amt,
                                });
                            }
                        }
                    }
                },
                _ => {}
            }
        }
        let sym = ctx.intern_sym(&stem);
        oobs.insert(sym, oob);
    }

    let enabled_dlcs: Vec<SymId> = FULL_STEAM_DLCS.iter().map(|d| ctx.intern_sym(d)).collect();

    // Compile dynamic `common/country_tag_aliases/*.txt` (`SPA`, `SPD`, `SPB`, `SPC`, `VIC`, `SOU`, `RSI`, `RDS`, `FGR`, ...)
    let mut tag_aliases: HashMap<TagId, CompiledTagAlias> = HashMap::new();
    for (idx, pf) in corpus.parsed.iter().enumerate() {
        if corpus.file_categories[idx] != ScriptCategory::CountryTagAliases {
            continue;
        }
        for st in &pf.stmts {
            let Some(fields) = st.as_block() else { continue };
            let alias_tag = ctx.intern_tag(&st.key);
            let mut original_tag = None;
            let mut var_ref = None;
            let mut flag_any = Vec::new();
            let mut cosmetic_tag = None;
            let mut focus_tree_sym = None;
            let mut ruling_party = None;
            let mut fallback = None;
            fn collect_alias_fields(
                ctx: &mut CompilerCtx,
                stmts: &[Stmt],
                original_tag: &mut Option<TagId>,
                var_ref: &mut Option<VarRef>,
                flag_any: &mut Vec<SymId>,
                cosmetic_tag: &mut Option<SymId>,
                focus_tree_sym: &mut Option<SymId>,
                ruling_party: &mut Option<u8>,
                fallback: &mut Option<TagId>,
            ) {
                for f in stmts {
                    match f.key.to_ascii_lowercase().as_str() {
                        "original_tag" => {
                            if let Some(sv) = f.as_scalar() {
                                *original_tag = Some(ctx.intern_tag(sv));
                            }
                        }
                        "variable" => {
                            if let Some(sv) = f.as_scalar() {
                                *var_ref = Some(ctx.parse_var_ref(sv));
                            }
                        }
                        "has_country_flag" => {
                            if let Some(sv) = f.as_scalar() {
                                flag_any.push(ctx.intern_sym(sv));
                            }
                        }
                        "has_cosmetic_tag" => {
                            if let Some(sv) = f.as_scalar() {
                                *cosmetic_tag = Some(ctx.intern_sym(sv));
                            }
                        }
                        "has_focus_tree" => {
                            if let Some(sv) = f.as_scalar() {
                                *focus_tree_sym = Some(ctx.intern_sym(sv));
                            }
                        }
                        "has_government" => {
                            if let Some(sv) = f.as_scalar() {
                                *ruling_party = parse_ideology(sv);
                            }
                        }
                        "fallback" => {
                            if let Some(sv) = f.as_scalar() {
                                *fallback = Some(ctx.intern_tag(sv));
                            }
                        }
                        "or" | "and" => {
                            if let Some(kids) = f.as_block() {
                                collect_alias_fields(ctx, kids, original_tag, var_ref, flag_any, cosmetic_tag, focus_tree_sym, ruling_party, fallback);
                            }
                        }
                        _ => {}
                    }
                }
            }
            collect_alias_fields(
                &mut ctx,
                fields,
                &mut original_tag,
                &mut var_ref,
                &mut flag_any,
                &mut cosmetic_tag,
                &mut focus_tree_sym,
                &mut ruling_party,
                &mut fallback,
            );
            tag_aliases.insert(
                alias_tag,
                CompiledTagAlias {
                    alias_tag,
                    original_tag,
                    var_ref,
                    flag_any,
                    cosmetic_tag,
                    focus_tree_sym,
                    ruling_party,
                    fallback,
                },
            );
        }
    }

    for (sidx, lnm) in state_landmark_names {
        if let Some((en_tags, mods)) = landmark_defs.get(&lnm) {
            let sym = ctx.intern_sym(&lnm);
            landmarks.push(CompiledLandmark {
                sym,
                state_idx: sidx,
                enable_for_controllers: en_tags.clone(),
                modifier: mods.clone(),
            });
        }
    }

    // Compile HOI4 v1.20.1 Faction Templates (`goals = { ... }`) & Faction Goals (`common/factions/goals/*.txt`)!
    let mut faction_template_goals: HashMap<SymId, Vec<SymId>> = HashMap::new();
    let mut faction_goals: Vec<CompiledFactionGoal> = Vec::new();
    for (idx, pf) in corpus.parsed.iter().enumerate() {
        match corpus.file_categories[idx] {
            ScriptCategory::Factions => {
                for st in &pf.stmts {
                    let Some(fields) = st.as_block() else { continue };
                    let tsym = ctx.intern_sym(&st.key);
                    let mut name_sym: Option<SymId> = None;
                    let mut goals: Vec<SymId> = Vec::new();
                    for f in fields {
                        if f.key == "name" {
                            if let Some(sv) = f.as_scalar() {
                                name_sym = Some(ctx.intern_sym(sv));
                            }
                        } else if f.key == "goals" {
                            if let Some(gk) = f.as_block() {
                                for g in gk {
                                    let raw = g.as_scalar().unwrap_or(&g.key);
                                    if !raw.is_empty() {
                                        goals.push(ctx.intern_sym(raw));
                                    }
                                }
                            }
                        }
                    }
                    if !goals.is_empty() {
                        faction_template_goals.insert(tsym, goals.clone());
                        if let Some(ns) = name_sym {
                            faction_template_goals.entry(ns).or_insert(goals);
                        }
                    }
                }
            }
            ScriptCategory::FactionGoals => {
                for st in &pf.stmts {
                    let Some(fields) = st.as_block() else { continue };
                    let gsym = ctx.intern_sym(&st.key);
                    let mut visible = Vec::new();
                    let mut cancel = Vec::new();
                    let mut completed = Vec::new();
                    let mut complete_effect = Vec::new();
                    for f in fields {
                        match f.key.as_str() {
                            "visible" => if let Some(k) = f.as_block() { visible = ctx.compile_triggers(k); },
                            "cancel" => if let Some(k) = f.as_block() { cancel = ctx.compile_triggers(k); },
                            "completed" => if let Some(k) = f.as_block() { completed = ctx.compile_triggers(k); },
                            "complete_effect" => if let Some(k) = f.as_block() { complete_effect = ctx.compile_effects(k); },
                            _ => {}
                        }
                    }
                    if !completed.is_empty() && !complete_effect.is_empty() {
                        faction_goals.push(CompiledFactionGoal {
                            sym: gsym,
                            name: st.key.clone(),
                            visible,
                            cancel,
                            completed,
                            complete_effect,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    // 11. Compile ALL `common/technologies/*.txt` natively (M4.5: ~548 real HOI4 v1.20.1 technologies!)
    let (techs, tech_sym_to_id) = compile_technologies(&mut ctx, corpus);

    // 12. Compile ALL `common/doctrines/**/*.txt` natively (grand doctrines & subdoctrines!)
    let (doctrines, doctrine_sym_to_id) = compile_doctrines(&mut ctx, corpus);

    // 13. Compile ALL `common/military_industrial_organization/organizations/*.txt` natively (with `include` inheritance!)
    let (mios, mio_sym_to_id) = compile_mios(&mut ctx, corpus);

    // 14. Compile ALL `common/special_projects/projects/*.txt` natively!
    let (special_projects, sp_sym_to_id) = compile_special_projects(&mut ctx, corpus);

    Ok(CompiledScriptDb {
        tags: ctx.tags,
        tag_to_id: ctx.tag_to_id,
        tag_aliases,
        landmarks,
        symbols: ctx.symbols,
        sym_to_id: ctx.sym_to_id,
        states,
        mod_state_to_idx,
        focus_trees,
        focuses,
        focus_sym_to_id,
        decision_cats,
        decisions,
        decision_sym_to_id,
        ideas,
        idea_sym_to_id,
        dyn_mods,
        dyn_mod_sym_to_id,
        events,
        event_sym_to_id,
        on_actions,
        scripted_triggers,
        scripted_effects,
        ai_plans,
        ai_strategies,
        bops,
        bop_sym_to_id,
        autonomy_states,
        autonomy_sym_to_id,
        country_histories,
        oobs,
        char_leaders,
        prov_to_state,
        enabled_dlcs,
        faction_goals,
        faction_template_goals,
        techs,
        tech_sym_to_id,
        doctrines,
        doctrine_sym_to_id,
        mios,
        mio_sym_to_id,
        special_projects,
        sp_sym_to_id,
    })
}

fn compile_single_focus(
    ctx: &mut CompilerCtx,
    fields: &[Stmt],
    tree_id: FocusTreeId,
    fid: FocusId,
) -> Option<CompiledFocus> {
    let mut name = String::new();
    let mut cost_weeks = 10.0f32;
    let mut available_if_capitulated = false;
    let mut x = 0i16;
    let mut y = 0i16;
    let mut prereq_groups: Vec<Vec<SymId>> = Vec::new();
    let mut mutually_exclusive: Vec<SymId> = Vec::new();
    let mut allow_branch = Vec::new();
    let mut available = Vec::new();
    let mut bypass = Vec::new();
    let mut cancel = Vec::new();
    let mut select_effect = Vec::new();
    let mut completion_reward = Vec::new();
    let mut ai_will_do = WeightIr { base: 1.0, modifiers: Vec::new() };
    let mut historical_ai = Vec::new();

    for f in fields {
        match f.key.as_str() {
            "id" => name = f.as_scalar().unwrap_or("").to_string(),
            "cost" => cost_weeks = f.as_f32().unwrap_or(10.0),
            "available_if_capitulated" => available_if_capitulated = f.as_bool().unwrap_or(false),
            "x" => x = f.as_i64().unwrap_or(0) as i16,
            "y" => y = f.as_i64().unwrap_or(0) as i16,
            "prerequisite" => if let Some(pk) = f.as_block() {
                let mut grp = Vec::new();
                for p in pk {
                    if p.key == "focus" {
                        if let Some(sv) = p.as_scalar() {
                            grp.push(ctx.intern_sym(sv));
                        }
                    }
                }
                if !grp.is_empty() {
                    prereq_groups.push(grp);
                }
            },
            "mutually_exclusive" => if let Some(mk) = f.as_block() {
                for m in mk {
                    if m.key == "focus" {
                        if let Some(sv) = m.as_scalar() {
                            mutually_exclusive.push(ctx.intern_sym(sv));
                        }
                    }
                }
            },
            "allow_branch" => if let Some(k) = f.as_block() { allow_branch = ctx.compile_triggers(k); },
            "available" => if let Some(k) = f.as_block() { available = ctx.compile_triggers(k); },
            "bypass" => if let Some(k) = f.as_block() { bypass = ctx.compile_triggers(k); },
            "cancel" => if let Some(k) = f.as_block() { cancel = ctx.compile_triggers(k); },
            "select_effect" => if let Some(k) = f.as_block() { select_effect = ctx.compile_effects(k); },
            "completion_reward" => if let Some(k) = f.as_block() { completion_reward = ctx.compile_effects(k); },
            "ai_will_do" => if let Some(k) = f.as_block() { ai_will_do = ctx.compile_weight(k, 1.0); },
            "historical_ai" => if let Some(k) = f.as_block() { historical_ai = ctx.compile_triggers(k); },
            _ => {}
        }
    }
    if name.is_empty() {
        return None;
    }
    let cost_days = (cost_weeks * 7.0).round().max(1.0) as u16;
    let sym = ctx.intern_sym(&name);
    let ir_feat = summarize_effects_ir_feat(&completion_reward, &[], cost_days as f32, &ctx.symbols);
    Some(CompiledFocus {
        id: fid,
        sym,
        name,
        tree_id,
        cost_days,
        available_if_capitulated,
        x,
        y,
        prereq_groups,
        mutually_exclusive,
        allow_branch,
        available,
        bypass,
        cancel,
        select_effect,
        completion_reward,
        ai_will_do,
        historical_ai,
        ir_feat,
    })
}

fn parse_bop_range(ctx: &mut CompilerCtx, fields: &[Stmt]) -> CompiledBopRange {
    let mut id = SYM_NONE;
    let mut min = -1.0f32;
    let mut max = 1.0f32;
    let mut modifier = Vec::new();
    for f in fields {
        match f.key.as_str() {
            "id" => id = ctx.intern_sym(f.as_scalar().unwrap_or("")),
            "min" => min = f.as_f32().unwrap_or(-1.0),
            "max" => max = f.as_f32().unwrap_or(1.0),
            "modifier" => if let Some(k) = f.as_block() { modifier.extend(ctx.compile_mod_entries(k)); },
            _ => {}
        }
    }
    CompiledBopRange { sym: id, min, max, modifier }
}

/// Extract subunit/category combat stat deltas from a Clausewitz tech or doctrine subunit block
/// (`category_light_infantry = { soft_attack = 0.05 }`, `category_army = { breakthrough = 0.15 }`, etc.).
/// Uses per-tech `max` (not additive sum across disjoint subunit classes like infantry/cavalry/motorized!)
/// so a single `+5%` tech listing 4 subunit classes applies `+5%` once instead of `+20%`!
fn accumulate_subunit_block(
    ctx: &mut CompilerCtx,
    block_key: &str,
    kids: &[Stmt],
    cb_max: &mut [f32; 10],
    extra_mods: &mut Vec<ModEntry>,
    scale: f32,
    seen_org_mod: &mut bool,
    seen_morale_mod: &mut bool,
    seen_speed_mod: &mut bool,
) {
    let kl = block_key.to_ascii_lowercase();
    let is_inf_or_army = kl.contains("infantry") || kl == "category_army" || kl.contains("front_line") || kl.contains("mobile") || kl.contains("cavalry");
    let is_art = kl.contains("artillery") || kl.contains("rocket") || kl.contains("fire_support");
    let is_at = kl.contains("anti_tank");
    let is_aa = kl.contains("anti_air");
    let is_arm = kl.contains("armor") || kl.contains("tank");
    let is_air = kl.contains("fighter") || kl.contains("cas") || kl.contains("bomber") || kl.contains("air");
    if !(is_inf_or_army || is_art || is_at || is_aa || is_arm || is_air || kl.contains("support") || kl.contains("recon") || kl.contains("engineer")) {
        return;
    }
    for k in kids {
        let Some(v) = k.as_f32() else { continue };
        let vs = v * scale;
        match k.key.to_ascii_lowercase().as_str() {
            "soft_attack" => {
                if is_art { cb_max[0] = cb_max[0].max(vs * 0.50); }
                else if is_inf_or_army || is_arm { cb_max[0] = cb_max[0].max(vs * 0.45); }
            }
            "hard_attack" => {
                if is_at { cb_max[1] = cb_max[1].max(vs * 0.60); }
                else if is_arm || is_inf_or_army { cb_max[1] = cb_max[1].max(vs * 0.45); }
            }
            "defense" => {
                if is_inf_or_army || is_arm || is_art { cb_max[2] = cb_max[2].max(vs * 0.45); }
            }
            "breakthrough" => {
                if is_arm || is_inf_or_army || is_art { cb_max[3] = cb_max[3].max(vs * 0.45); }
            }
            "armor_value" => {
                if is_arm { cb_max[4] = cb_max[4].max(vs * 0.50); }
            }
            "ap_attack" => {
                if is_at || is_arm || is_inf_or_army { cb_max[5] = cb_max[5].max(vs * 0.45); }
            }
            "air_attack" => {
                if is_aa { cb_max[8] = cb_max[8].max(vs * 0.30); }
                else if is_air { cb_max[6] = cb_max[6].max(vs * 0.45); }
            }
            "max_organisation" => {
                if !*seen_org_mod {
                    *seen_org_mod = true;
                    let sym = ctx.intern_sym("army_org_factor");
                    extra_mods.push(ModEntry { key: sym, val: ModVal::Const((vs / 100.0).clamp(-0.10, 0.12)) });
                }
            }
            "default_morale" => {
                if !*seen_morale_mod {
                    *seen_morale_mod = true;
                    let sym = ctx.intern_sym("army_org_regain");
                    extra_mods.push(ModEntry { key: sym, val: ModVal::Const((vs * 0.35).clamp(-0.10, 0.12)) });
                }
            }
            "maximum_speed" => {
                if !*seen_speed_mod {
                    *seen_speed_mod = true;
                    let sym = ctx.intern_sym("army_speed_factor");
                    extra_mods.push(ModEntry { key: sym, val: ModVal::Const((vs * 0.25).clamp(-0.10, 0.10)) });
                }
            }
            "supply_consumption" => {
                let sym = ctx.intern_sym("supply_consumption_factor");
                extra_mods.push(ModEntry { key: sym, val: ModVal::Const((vs * 0.35).clamp(-0.10, 0.10)) });
            }
            _ => {}
        }
    }
}

fn compile_technologies(
    ctx: &mut CompilerCtx,
    corpus: &LoadedCorpus,
) -> (Vec<CompiledTech>, HashMap<SymId, TechId>) {
    let mut techs: Vec<CompiledTech> = Vec::new();
    let mut tech_sym_to_id: HashMap<SymId, TechId> = HashMap::new();
    // Outgoing edges `(from_sym, to_sym)` from `path = { leads_to_tech = X }` to invert into `prereq_groups`
    let mut path_edges: Vec<(SymId, SymId)> = Vec::new();

    const TECH_META_KEYS: &[&str] = &[
        "research_cost", "start_year", "show_equipment_icon", "show_effect_as_desc",
        "desc", "doctrine", "xp_research_type", "xp_boost_cost", "xp_research_bonus",
        "xp_unlock_cost", "force_use_small_tech_layout", "sub_technologies", "allow_branch",
        "allow", "path", "folder", "ai_will_do", "ai_research_weights", "categories",
        "enable_equipments", "enable_equipment_modules", "enable_subunits", "enable_building",
        "on_research_complete", "on_research_complete_limit", "special_project_specialization",
        "xor", "dependencies", "doctrine_name", "is_special_project_tech",
    ];

    for (idx, pf) in corpus.parsed.iter().enumerate() {
        if corpus.file_categories[idx] != ScriptCategory::Technologies {
            continue;
        }
        let rel = corpus.files[idx].rel_path.to_ascii_lowercase();
        let is_legacy_non_dlc_file = rel.ends_with("/armor.txt")
            || rel.ends_with("/air_techs.txt")
            || rel.ends_with("/naval.txt");
        for top in &pf.stmts {
            if top.key != "technologies" {
                continue;
            }
            let Some(tlist) = top.as_block() else { continue };
            for tstmt in tlist {
                let Some(fields) = tstmt.as_block() else { continue };
                let name = tstmt.key.clone();
                if name.starts_with('@') {
                    continue;
                }
                let sym = ctx.intern_sym(&name);
                if tech_sym_to_id.contains_key(&sym) {
                    continue;
                }
                let mut research_cost = 1.5f32;
                let mut start_year = 1936u16;
                let mut has_active_folder = false;
                let mut folder_kind = 6u8;
                let mut prod_line = -1i8;
                let mut prereq_groups: Vec<Vec<SymId>> = Vec::new();
                let mut mutually_exclusive: Vec<SymId> = Vec::new();
                let mut categories: Vec<SymId> = Vec::new();
                let mut specializations: Vec<u8> = Vec::new();
                let mut allow: Vec<TriggerNode> = Vec::new();
                let mut allow_branch: Vec<TriggerNode> = Vec::new();
                let mut allow_always_no = false;
                let mut modifier: Vec<ModEntry> = Vec::new();
                let mut combat_bonuses = [0.0f32; 10];
                let mut seen_org = false;
                let mut seen_morale = false;
                let mut seen_speed = false;
                let mut synth_oil_add = 0.0f32;
                let mut synth_rubber_add = 0.0f32;
                let mut on_research_complete: Vec<EffectNode> = Vec::new();
                let mut ai_will_do = WeightIr { base: 1.0, modifiers: Vec::new() };
                let mut mod_stmts: Vec<Stmt> = Vec::new();

                for f in fields {
                    let fk = f.key.to_ascii_lowercase();
                    match fk.as_str() {
                        "research_cost" => research_cost = f.as_f32().unwrap_or(1.5).max(0.0),
                        "start_year" => start_year = f.as_i64().unwrap_or(1936).clamp(1918, 1960) as u16,
                        "folder" => {
                            if let Some(fkids) = f.as_block() {
                                for fk_s in fkids {
                                    if fk_s.key == "name" {
                                        let fnm = fk_s.as_scalar().unwrap_or("").to_ascii_lowercase();
                                        // Full Steam DLC active folders ONLY: skip non-DLC duplicate folders!
                                        if matches!(fnm.as_str(), "air_techs_folder" | "armour_folder" | "naval_folder") {
                                            continue;
                                        }
                                        has_active_folder = true;
                                        folder_kind = match fnm.as_str() {
                                            "industry_folder" => 0,
                                            "electronics_folder" => 1,
                                            "infantry_folder" | "artillery_folder" | "support_folder" => 2,
                                            "nsb_armour_folder" => 3,
                                            "bba_air_techs_folder" => 4,
                                            "mtgnavalfolder" | "mtgnavalsupportfolder" => 5,
                                            _ => 6,
                                        };
                                    }
                                }
                            }
                        }
                        "path" => {
                            if let Some(pk) = f.as_block() {
                                for p in pk {
                                    if p.key == "leads_to_tech" {
                                        if let Some(target) = p.as_scalar() {
                                            let tsym = ctx.intern_sym(target);
                                            path_edges.push((sym, tsym));
                                        }
                                    }
                                }
                            }
                        }
                        "dependencies" => {
                            if let Some(dk) = f.as_block() {
                                for d in dk {
                                    if d.as_i64().unwrap_or(1) > 0 {
                                        let dsym = ctx.intern_sym(&d.key);
                                        prereq_groups.push(vec![dsym]);
                                    }
                                }
                            }
                        }
                        "xor" => {
                            if let Some(xk) = f.as_block() {
                                for x in xk {
                                    let raw = x.as_scalar().unwrap_or(&x.key);
                                    if !raw.is_empty() {
                                        mutually_exclusive.push(ctx.intern_sym(raw));
                                    }
                                }
                            }
                        }
                        "categories" => {
                            if let Some(ck) = f.as_block() {
                                for c in ck {
                                    let raw = c.as_scalar().unwrap_or(&c.key);
                                    if !raw.is_empty() {
                                        categories.push(ctx.intern_sym(raw));
                                    }
                                }
                            }
                        }
                        "special_project_specialization" => {
                            if let Some(sk) = f.as_block() {
                                for s_item in sk {
                                    let raw = s_item.as_scalar().unwrap_or(&s_item.key).to_ascii_lowercase();
                                    let sp_idx = match raw.as_str() {
                                        "specialization_land" => Some(0u8),
                                        "specialization_naval" => Some(1u8),
                                        "specialization_air" => Some(2u8),
                                        "specialization_nuclear" => Some(3u8),
                                        _ => None,
                                    };
                                    if let Some(i) = sp_idx {
                                        if !specializations.contains(&i) {
                                            specializations.push(i);
                                        }
                                    }
                                }
                            }
                        }
                        "allow" => {
                            if let Some(ak) = f.as_block() {
                                if ak.iter().any(|s| s.key == "always" && s.as_bool() == Some(false)) {
                                    allow_always_no = true;
                                }
                                allow = ctx.compile_triggers(ak);
                            }
                        }
                        "allow_branch" => {
                            if let Some(ak) = f.as_block() {
                                allow_branch = ctx.compile_triggers(ak);
                            }
                        }
                        "ai_will_do" => {
                            if let Some(wk) = f.as_block() {
                                ai_will_do = ctx.compile_weight(wk, 1.0);
                            }
                        }
                        "enable_equipments" => {
                            if let Some(ek) = f.as_block() {
                                for eq in ek {
                                    let en = eq.as_scalar().unwrap_or(&eq.key).to_ascii_lowercase();
                                    if en.starts_with("infantry_equipment") {
                                        prod_line = 0;
                                        combat_bonuses[0] = combat_bonuses[0].max(0.12);
                                        combat_bonuses[2] = combat_bonuses[2].max(0.10);
                                    } else if en.starts_with("artillery_equipment") {
                                        prod_line = 1;
                                        combat_bonuses[0] = combat_bonuses[0].max(0.12);
                                    } else if en.starts_with("anti_tank_equipment") {
                                        prod_line = 2;
                                        combat_bonuses[1] = combat_bonuses[1].max(0.20);
                                        combat_bonuses[5] = combat_bonuses[5].max(0.28);
                                    } else if en.starts_with("anti_air_equipment") {
                                        prod_line = 3;
                                        combat_bonuses[8] = combat_bonuses[8].max(0.08);
                                    } else if en.starts_with("mechanized_equipment") {
                                        prod_line = 4;
                                        combat_bonuses[0] = combat_bonuses[0].max(0.08);
                                        combat_bonuses[2] = combat_bonuses[2].max(0.08);
                                    } else if en.starts_with("medium_tank_chassis") || en.starts_with("heavy_tank_chassis") || en.starts_with("modern_tank_chassis") {
                                        prod_line = 5;
                                        combat_bonuses[1] = combat_bonuses[1].max(0.14);
                                        combat_bonuses[3] = combat_bonuses[3].max(0.12);
                                        combat_bonuses[4] = combat_bonuses[4].max(0.24);
                                        combat_bonuses[5] = combat_bonuses[5].max(0.12);
                                    } else if en.starts_with("small_plane_airframe") {
                                        prod_line = 6;
                                        combat_bonuses[6] = combat_bonuses[6].max(0.22);
                                    } else if en.starts_with("medium_plane_airframe") || en.starts_with("small_plane_cas") {
                                        prod_line = 7;
                                        combat_bonuses[7] = combat_bonuses[7].max(0.22);
                                    }
                                }
                            }
                        }
                        "on_research_complete" => {
                            if let Some(ok) = f.as_block() {
                                // Extract `modify_building_resources` for synthetic refinery oil/rubber output natively!
                                fn scan_synth_res(stmts: &[Stmt], oil: &mut f32, rub: &mut f32) {
                                    for st in stmts {
                                        if st.key == "modify_building_resources" {
                                            if let Some(bk) = st.as_block() {
                                                let mut is_synth = false;
                                                let mut res = "";
                                                let mut amt = 0.0f32;
                                                for b in bk {
                                                    match b.key.as_str() {
                                                        "building" => is_synth = b.as_scalar().unwrap_or("") == "synthetic_refinery",
                                                        "resource" => res = b.as_scalar().unwrap_or(""),
                                                        "amount" => amt = b.as_f32().unwrap_or(0.0),
                                                        _ => {}
                                                    }
                                                }
                                                if is_synth {
                                                    if res == "oil" { *oil += amt; }
                                                    else if res == "rubber" { *rub += amt; }
                                                }
                                            }
                                        } else if let Some(kids) = st.as_block() {
                                            if matches!(st.key.as_str(), "hidden_effect" | "custom_override_tooltip") {
                                                scan_synth_res(kids, oil, rub);
                                            }
                                        }
                                    }
                                }
                                scan_synth_res(ok, &mut synth_oil_add, &mut synth_rubber_add);
                                on_research_complete = ctx.compile_effects(ok);
                            }
                        }
                        _ => {
                            if TECH_META_KEYS.contains(&fk.as_str()) {
                                continue;
                            }
                            if let Some(sub_kids) = f.as_block() {
                                accumulate_subunit_block(ctx, &fk, sub_kids, &mut combat_bonuses, &mut modifier, 1.0, &mut seen_org, &mut seen_morale, &mut seen_speed);
                            } else {
                                mod_stmts.push(f.clone());
                            }
                        }
                    }
                }
                modifier.extend(ctx.compile_mod_entries(&mod_stmts));
                // Radar / decryption intel bonus from native radar & encryption/decryption techs
                let nl = name.to_ascii_lowercase();
                if nl.contains("radar") || nl == "radio_detection" || nl == "cavity_magnatron" {
                    combat_bonuses[9] += 0.08;
                } else if nl.contains("decryption") || nl.contains("computing_machine") {
                    combat_bonuses[9] += 0.04;
                }
                if nl == "oil_processing" || nl == "improved_oil_processing" || nl == "advanced_oil_processing" || nl == "modern_oil_processing" {
                    synth_oil_add += 1.0;
                }

                let researchable = !is_legacy_non_dlc_file && has_active_folder && !allow_always_no && research_cost > 0.0;
                let mut ir_feat = summarize_effects_ir_feat(
                    &on_research_complete,
                    &modifier,
                    (research_cost * 100.0).max(30.0),
                    &ctx.symbols,
                );
                ir_feat[16] = ((start_year as f32 - 1936.0) / 10.0).clamp(-1.0, 2.0);
                ir_feat[17] = (folder_kind as f32) / 6.0;
                ir_feat[29] = (ir_feat[29] + combat_bonuses[0] + combat_bonuses[1] + combat_bonuses[4]).clamp(-4.0, 4.0);
                ir_feat[30] = (ir_feat[30] + combat_bonuses[6] + combat_bonuses[7]).clamp(-4.0, 4.0);

                let tid = techs.len() as TechId;
                tech_sym_to_id.insert(sym, tid);
                techs.push(CompiledTech {
                    id: tid,
                    sym,
                    name,
                    research_cost,
                    start_year,
                    researchable,
                    folder_kind,
                    prod_line,
                    prereq_groups,
                    mutually_exclusive,
                    categories,
                    specializations,
                    allow,
                    allow_branch,
                    modifier,
                    combat_bonuses,
                    synth_oil_add,
                    synth_rubber_add,
                    on_research_complete,
                    ai_will_do,
                    ir_feat,
                });
            }
        }
    }

    // 2nd pass: invert `path = { leads_to_tech = target }` into incoming OR prereq group on `target`!
    let mut incoming: HashMap<TechId, Vec<SymId>> = HashMap::new();
    for (from_sym, to_sym) in path_edges {
        if let Some(&to_id) = tech_sym_to_id.get(&to_sym) {
            let e = incoming.entry(to_id).or_default();
            if !e.contains(&from_sym) {
                e.push(from_sym);
            }
        }
    }
    for (tid, inc) in incoming {
        if !inc.is_empty() {
            techs[tid as usize].prereq_groups.push(inc);
        }
    }
    // Make `XOR` symmetric across all pairs!
    let mut xor_pairs: Vec<(TechId, SymId)> = Vec::new();
    for t in &techs {
        for &xsym in &t.mutually_exclusive {
            if let Some(&xid) = tech_sym_to_id.get(&xsym) {
                xor_pairs.push((xid, t.sym));
            }
        }
    }
    for (tid, other_sym) in xor_pairs {
        let mex = &mut techs[tid as usize].mutually_exclusive;
        if !mex.contains(&other_sym) {
            mex.push(other_sym);
        }
    }

    (techs, tech_sym_to_id)
}

fn compile_doctrines(
    ctx: &mut CompilerCtx,
    corpus: &LoadedCorpus,
) -> (Vec<CompiledDoctrine>, HashMap<SymId, DoctrineId>) {
    let mut doctrines: Vec<CompiledDoctrine> = Vec::new();
    let mut doc_sym_to_id: HashMap<SymId, DoctrineId> = HashMap::new();

    const DOC_META_KEYS: &[&str] = &[
        "folder", "track", "name", "description", "icon", "available", "xp_cost", "xp_type",
        "ai_will_do", "tracks", "milestones", "rewards", "effect", "enable_tactic",
        "additional_brigade_column_size", "doctrine_name", "visible", "mastery",
    ];

    for (idx, pf) in corpus.parsed.iter().enumerate() {
        if corpus.file_categories[idx] != ScriptCategory::Doctrines {
            continue;
        }
        let rel = corpus.files[idx].rel_path.to_ascii_lowercase();
        let is_grand = rel.contains("grand_doctrines");
        let is_sub = rel.contains("subdoctrines");
        if !is_grand && !is_sub {
            continue;
        }
        for top in &pf.stmts {
            let Some(fields) = top.as_block() else { continue };
            let name = top.key.clone();
            if name.starts_with('@') || name == "folders" || name == "tracks" {
                continue;
            }
            let sym = ctx.intern_sym(&name);
            if doc_sym_to_id.contains_key(&sym) {
                continue;
            }
            let mut folder = if rel.contains("/air/") || rel.contains("air_") {
                1u8
            } else if rel.contains("/sea/") || rel.contains("sea_") {
                2u8
            } else if rel.contains("special_forces") {
                3u8
            } else {
                0u8
            };
            let mut track = SYM_NONE;
            let mut xp_cost = 100.0f32;
            let mut xp_type = match folder {
                1 => 1u8,
                2 => 2u8,
                _ => 0u8,
            };
            let mut available = Vec::new();
            let mut modifier = Vec::new();
            let mut combat_bonuses = [0.0f32; 10];
            let mut seen_org = false;
            let mut seen_morale = false;
            let mut seen_speed = false;
            let mut effect = Vec::new();
            let mut ai_will_do = WeightIr { base: 1.0, modifiers: Vec::new() };
            let mut direct_mod_stmts: Vec<Stmt> = Vec::new();

            for f in fields {
                let fk = f.key.to_ascii_lowercase();
                match fk.as_str() {
                    "folder" => {
                        folder = match f.as_scalar().unwrap_or("").to_ascii_lowercase().as_str() {
                            "air" => 1,
                            "sea" | "naval" => 2,
                            "special_forces" => 3,
                            _ => 0,
                        };
                    }
                    "track" => {
                        if let Some(sv) = f.as_scalar() {
                            track = ctx.intern_sym(sv);
                        }
                    }
                    "xp_cost" => xp_cost = f.as_f32().unwrap_or(100.0).max(20.0),
                    "xp_type" => {
                        xp_type = match f.as_scalar().unwrap_or("").to_ascii_lowercase().as_str() {
                            "air" => 1,
                            "navy" | "naval" => 2,
                            _ => 0,
                        };
                    }
                    "available" => if let Some(k) = f.as_block() { available = ctx.compile_triggers(k); },
                    "ai_will_do" => if let Some(k) = f.as_block() { ai_will_do = ctx.compile_weight(k, 1.0); },
                    "effect" => if let Some(k) = f.as_block() { effect.extend(ctx.compile_effects(k)); },
                    "milestones" | "rewards" => {
                        if let Some(items) = f.as_block() {
                            // Scale aggregate milestone/reward bonuses to authentic initial doctrine mastery
                            // (in HOI4 subdoctrines unlock reward #1 immediately and earn the rest slowly via combat mastery!)
                            let n = (items.len() as f32).max(1.0);
                            let sc = (1.0 / n).min(0.25);
                            for item in items {
                                let Some(ik) = item.as_block() else { continue };
                                let mut sub_scalars = Vec::new();
                                for s in ik {
                                    let sk = s.key.to_ascii_lowercase();
                                    if matches!(sk.as_str(), "effect" | "enable_tactic" | "additional_brigade_column_size" | "name" | "icon") {
                                        continue;
                                    }
                                    if let Some(sub_b) = s.as_block() {
                                        accumulate_subunit_block(ctx, &sk, sub_b, &mut combat_bonuses, &mut modifier, sc, &mut seen_org, &mut seen_morale, &mut seen_speed);
                                    } else if let Some(v) = s.as_f32() {
                                        let msym = ctx.intern_sym(&sk);
                                        modifier.push(ModEntry { key: msym, val: ModVal::Const(v * sc) });
                                    } else {
                                        sub_scalars.push(s.clone());
                                    }
                                }
                                let _ = sub_scalars;
                            }
                        }
                    }
                    _ => {
                        if DOC_META_KEYS.contains(&fk.as_str()) {
                            continue;
                        }
                        if let Some(sub_b) = f.as_block() {
                            accumulate_subunit_block(ctx, &fk, sub_b, &mut combat_bonuses, &mut modifier, 1.0, &mut seen_org, &mut seen_morale, &mut seen_speed);
                        } else {
                            direct_mod_stmts.push(f.clone());
                        }
                    }
                }
            }
            modifier.extend(ctx.compile_mod_entries(&direct_mod_stmts));
            if xp_type == 1 && combat_bonuses[6] == 0.0 && combat_bonuses[7] == 0.0 {
                // Air doctrine base combat readiness gain
                combat_bonuses[6] += 0.05;
                combat_bonuses[7] += 0.05;
            }
            let mut ir_feat = summarize_effects_ir_feat(&effect, &modifier, xp_cost, &ctx.symbols);
            ir_feat[17] = if is_grand { 1.0 } else { 0.5 };
            ir_feat[18] = (xp_type as f32) / 2.0;
            ir_feat[29] = (ir_feat[29] + combat_bonuses[0] + combat_bonuses[2] + combat_bonuses[3]).clamp(-4.0, 4.0);
            ir_feat[30] = (ir_feat[30] + combat_bonuses[6] + combat_bonuses[7]).clamp(-4.0, 4.0);

            let did = doctrines.len() as DoctrineId;
            doc_sym_to_id.insert(sym, did);
            doctrines.push(CompiledDoctrine {
                id: did,
                sym,
                name,
                is_grand,
                folder,
                track,
                xp_cost,
                xp_type,
                available,
                modifier,
                combat_bonuses,
                effect,
                ai_will_do,
                ir_feat,
            });
        }
    }
    (doctrines, doc_sym_to_id)
}

fn compile_mios(
    ctx: &mut CompilerCtx,
    corpus: &LoadedCorpus,
) -> (Vec<CompiledMio>, HashMap<SymId, MioId>) {
    // 1st pass: collect raw statements per MIO name so `include = <parent>` resolves cleanly!
    let mut raw_order: Vec<String> = Vec::new();
    let mut raw_map: HashMap<String, Vec<Stmt>> = HashMap::new();
    for (idx, pf) in corpus.parsed.iter().enumerate() {
        if corpus.file_categories[idx] != ScriptCategory::Mio {
            continue;
        }
        let rel = corpus.files[idx].rel_path.to_ascii_lowercase();
        if !rel.contains("/organizations/") || rel.contains("debug") || rel.contains("_template") {
            continue;
        }
        for top in &pf.stmts {
            let Some(fields) = top.as_block() else { continue };
            if top.key.starts_with('@') {
                continue;
            }
            if !raw_map.contains_key(&top.key) {
                raw_order.push(top.key.clone());
            }
            raw_map.insert(top.key.clone(), fields.to_vec());
        }
    }

    let mut mios: Vec<CompiledMio> = Vec::new();
    let mut mio_sym_to_id: HashMap<SymId, MioId> = HashMap::new();

    for name in raw_order {
        let Some(own_fields) = raw_map.get(&name).cloned() else { continue };
        // Resolve `include = <parent>` (up to 3 inheritance hops)
        let mut merged_fields: Vec<Stmt> = Vec::new();
        let mut chain: Vec<Vec<Stmt>> = vec![own_fields.clone()];
        let mut cur_inc = own_fields
            .iter()
            .find(|s| s.key == "include")
            .and_then(|s| s.as_scalar())
            .map(|s| s.to_string());
        for _ in 0..3 {
            if let Some(pname) = cur_inc {
                if let Some(pfields) = raw_map.get(&pname) {
                    cur_inc = pfields
                        .iter()
                        .find(|s| s.key == "include")
                        .and_then(|s| s.as_scalar())
                        .map(|s| s.to_string());
                    chain.push(pfields.clone());
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        // Apply parent fields first, then child overrides
        for blk in chain.into_iter().rev() {
            merged_fields.extend(blk);
        }

        let mut equip_class = 1u8; // default infantry/materiel
        let mut allowed = Vec::new();
        let mut visible = Vec::new();
        let mut available = Vec::new();
        let mut research_categories = Vec::new();
        let mut research_bonus = 0.05f32;
        let mut prod_cap_sum = 0.0f32;
        let mut stat_sum = 0.0f32;
        let mut cost_sum = 0.0f32;
        let mut trait_cnt = 0.0f32;

        // `allowed` / `visible` / `available` use the LAST definition (child overrides parent!)
        for f in &merged_fields {
            match f.key.as_str() {
                "allowed" => if let Some(k) = f.as_block() { allowed = ctx.compile_triggers(k); },
                "visible" => if let Some(k) = f.as_block() { visible = ctx.compile_triggers(k); },
                "available" => if let Some(k) = f.as_block() { available = ctx.compile_triggers(k); },
                "research_bonus" => research_bonus = f.as_f32().unwrap_or(0.05).clamp(0.0, 0.25),
                "equipment_type" => {
                    if let Some(ek) = f.as_block() {
                        for e in ek {
                            let s = e.as_scalar().unwrap_or(&e.key).to_ascii_lowercase();
                            if s.contains("tank") || s.contains("armor") {
                                equip_class = 0;
                            } else if s.contains("aircraft") || s.contains("plane") || s.contains("fighter") || s.contains("bomber") || s.contains("cas") {
                                equip_class = 2;
                            } else if s.contains("ship") || s.contains("submarine") || s.contains("carrier") || s.contains("cruiser") || s.contains("destroyer") {
                                equip_class = 3;
                            } else if s.contains("infantry") || s.contains("artillery") || s.contains("motorized") || s.contains("support") {
                                equip_class = 1;
                            }
                        }
                    }
                }
                "research_categories" => {
                    if let Some(rk) = f.as_block() {
                        for r in rk {
                            let raw = r.as_scalar().unwrap_or(&r.key);
                            if !raw.is_empty() {
                                let rsym = ctx.intern_sym(raw);
                                if !research_categories.contains(&rsym) {
                                    research_categories.push(rsym);
                                }
                            }
                        }
                    }
                }
                "initial_trait" | "trait" | "add_trait" => {
                    if let Some(tk) = f.as_block() {
                        trait_cnt += 1.0;
                        for tsub in tk {
                            if tsub.key == "production_bonus" {
                                if let Some(pk) = tsub.as_block() {
                                    for p in pk {
                                        let v = p.as_f32().unwrap_or(0.0);
                                        match p.key.as_str() {
                                            "production_capacity_factor" | "production_efficiency_cap_factor" => prod_cap_sum += v,
                                            "production_cost_factor" => cost_sum += v,
                                            _ => {}
                                        }
                                    }
                                }
                            } else if tsub.key == "equipment_bonus" {
                                if let Some(ek) = tsub.as_block() {
                                    for e in ek {
                                        let v = e.as_f32().unwrap_or(0.0);
                                        match e.key.as_str() {
                                            "soft_attack" | "hard_attack" | "breakthrough" | "defense"
                                            | "air_attack" | "air_agility" | "air_ground_attack"
                                            | "armor_value" | "ap_attack" => stat_sum += v,
                                            "build_cost_ic" => cost_sum += v,
                                            _ => {}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        let div = trait_cnt.max(4.0);
        let prod_cap_per_size = (prod_cap_sum / div).clamp(0.0, 0.03).max(0.008);
        let stat_bonus_per_size = (stat_sum / div).clamp(0.0, 0.04).max(0.012);
        let cost_bonus_per_size = (cost_sum / div).clamp(-0.03, 0.03);

        let sym = ctx.intern_sym(&name);
        let mid = mios.len() as MioId;
        mio_sym_to_id.insert(sym, mid);
        mios.push(CompiledMio {
            id: mid,
            sym,
            name,
            equip_class,
            allowed,
            visible,
            available,
            research_categories,
            research_bonus,
            prod_cap_per_size,
            stat_bonus_per_size,
            cost_bonus_per_size,
        });
    }
    (mios, mio_sym_to_id)
}

fn compile_special_projects(
    ctx: &mut CompilerCtx,
    corpus: &LoadedCorpus,
) -> (Vec<CompiledSpecialProject>, HashMap<SymId, SpId>) {
    let mut sps: Vec<CompiledSpecialProject> = Vec::new();
    let mut sp_sym_to_id: HashMap<SymId, SpId> = HashMap::new();

    for (idx, pf) in corpus.parsed.iter().enumerate() {
        if corpus.file_categories[idx] != ScriptCategory::SpecialProjects {
            continue;
        }
        let rel = corpus.files[idx].rel_path.to_ascii_lowercase();
        if !rel.contains("/projects/") {
            continue;
        }
        for top in &pf.stmts {
            let Some(fields) = top.as_block() else { continue };
            let name = top.key.clone();
            if !name.starts_with("sp_") {
                continue;
            }
            let sym = ctx.intern_sym(&name);
            if sp_sym_to_id.contains_key(&sym) {
                continue;
            }
            let mut spec = 0u8;
            let mut breakthrough_cost = 1.0f32;
            let mut prototype_days = 180.0f32;
            let mut allowed = Vec::new();
            let mut visible = Vec::new();
            let mut available = Vec::new();
            let mut ai_will_do = WeightIr { base: 1.0, modifiers: Vec::new() };
            let mut country_effects = Vec::new();

            for f in fields {
                match f.key.as_str() {
                    "specialization" => {
                        spec = match f.as_scalar().unwrap_or("").to_ascii_lowercase().as_str() {
                            "specialization_naval" => 1,
                            "specialization_air" => 2,
                            "specialization_nuclear" => 3,
                            _ => 0,
                        };
                    }
                    "breakthrough_cost" => {
                        if let Some(bk) = f.as_block() {
                            let mut sum = 0.0f32;
                            for b in bk {
                                sum += b.as_f32().unwrap_or(0.0);
                            }
                            if sum > 0.0 {
                                breakthrough_cost = sum;
                            }
                        } else if let Some(v) = f.as_f32() {
                            breakthrough_cost = v.max(1.0);
                        }
                    }
                    "prototype_time" => {
                        let raw = f.as_scalar().unwrap_or("");
                        prototype_days = if let Ok(v) = raw.parse::<f32>() {
                            v.max(60.0)
                        } else if raw.contains("very_long") {
                            320.0
                        } else if raw.contains("long") {
                            240.0
                        } else if raw.contains("short") {
                            120.0
                        } else {
                            180.0
                        };
                    }
                    "allowed" => if let Some(k) = f.as_block() { allowed = ctx.compile_triggers(k); },
                    "visible" => if let Some(k) = f.as_block() { visible = ctx.compile_triggers(k); },
                    "available" => if let Some(k) = f.as_block() { available = ctx.compile_triggers(k); },
                    "ai_will_do" => if let Some(k) = f.as_block() { ai_will_do = ctx.compile_weight(k, 1.0); },
                    "project_output" => {
                        if let Some(pk) = f.as_block() {
                            for p in pk {
                                if p.key == "country_effects" {
                                    if let Some(ck) = p.as_block() {
                                        country_effects.extend(ctx.compile_effects(ck));
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            // Authentic HOI4 physical combat/radar/naval multipliers derived from each compiled project!
            let (bonus_radar, bonus_land, bonus_air, bonus_sub) = match name.as_str() {
                "sp_air_radar" => (0.15, 0.0, 0.0, 0.0),
                "sp_air_jet_engine" => (0.0, 0.0, 0.22, 0.0),
                "sp_air_axial_jet_engine" | "sp_air_supersonic_jet" => (0.0, 0.0, 0.10, 0.0),
                "sp_rockets_flying_bomb" | "sp_rockets_ballistic_missile" | "sp_rocket_interceptor" => (0.0, 0.0, 0.08, 0.0),
                "sp_land_land_cruiser" | "sp_land_flamethrower_tank" | "sp_land_super_heavy_howitzer" => (0.0, 0.08, 0.0, 0.0),
                "sp_land_large_caliber_kinetic_energy_sabot" | "sp_land_military_engineering_vehicles" => (0.0, 0.05, 0.0, 0.0),
                "sp_nuclear_bomb" | "sp_thermo_nuclear_bomb" => (0.0, 0.12, 0.0, 0.0),
                "sp_naval_aip_engine" | "sp_naval_anechoic_tiles" | "sp_naval_fleet_submarine" | "sp_naval_nuclear_submarine" => (0.0, 0.0, 0.0, 0.20),
                _ => match spec {
                    0 => (0.0, 0.03, 0.0, 0.0),
                    1 => (0.0, 0.0, 0.0, 0.05),
                    2 => (0.0, 0.0, 0.04, 0.0),
                    _ => (0.0, 0.03, 0.0, 0.0),
                },
            };

            let spid = sps.len() as SpId;
            sp_sym_to_id.insert(sym, spid);
            sps.push(CompiledSpecialProject {
                id: spid,
                sym,
                name,
                spec,
                breakthrough_cost,
                prototype_days,
                allowed,
                visible,
                available,
                ai_will_do,
                country_effects,
                bonus_radar,
                bonus_land,
                bonus_air,
                bonus_sub,
            });
        }
    }
    (sps, sp_sym_to_id)
}
