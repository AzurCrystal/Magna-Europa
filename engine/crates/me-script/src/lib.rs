//! `me-script` — Native Clausewitz v1.20.1 VFS Loader, Ordered AST Parser,
//! Mandatory 4-Tier Primitive Coverage Auditor, and (M3) Bytecode IR Compiler & VM.

pub mod audit;
pub mod compiler;
pub mod ir;
pub mod lexer;
pub mod modifiers;
pub mod parser;
pub mod vfs;
pub mod vm;
pub mod world;

pub use compiler::compile_script_db;
pub use ir::CompiledScriptDb;
pub use modifiers::ModifierSet;
pub use vm::{init_world_1936, tick_world_daily};
pub use world::{HistoricalPolicyMode, ScriptWorld, SimBridgeOp};

pub fn save_compiled_db(db: &CompiledScriptDb, path: impl AsRef<Path>) -> Result<()> {
    if let Some(parent) = path.as_ref().parent() {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = bincode::serialize(db)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

pub fn load_compiled_db(path: impl AsRef<Path>) -> Result<CompiledScriptDb> {
    let bytes = std::fs::read(path)?;
    let db = bincode::deserialize(&bytes)?;
    Ok(db)
}

use anyhow::Result;
use audit::{CoverageAuditor, CoverageReport, KnownSymbols};
use parser::{parse_str, ParsedFile};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use vfs::{read_text_lossy, Vfs, VfsEntry};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScriptCategory {
    ScriptConstants,
    CountryTags,
    CountryTagAliases,
    Ideologies,
    Factions,
    FactionGoals,
    AutonomousStates,
    Bop,
    AgencyUpgrades,
    ScriptedTriggers,
    ScriptedEffects,
    DynamicModifiers,
    StaticModifiers,
    Ideas,
    Characters,
    NationalFocus,
    DecisionCategories,
    Decisions,
    Events,
    OnActions,
    AiStrategyPlans,
    AiStrategy,
    HistoryCountries,
    HistoryUnits,
    Technologies,
    Doctrines,
    Mio,
    SpecialProjects,
}

impl ScriptCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ScriptConstants => "common/script_constants",
            Self::CountryTags => "common/country_tags",
            Self::CountryTagAliases => "common/country_tag_aliases",
            Self::Ideologies => "common/ideologies",
            Self::Factions => "common/factions/templates",
            Self::FactionGoals => "common/factions/goals",
            Self::AutonomousStates => "common/autonomous_states",
            Self::Bop => "common/bop",
            Self::AgencyUpgrades => "common/intelligence_agency_upgrades",
            Self::ScriptedTriggers => "common/scripted_triggers",
            Self::ScriptedEffects => "common/scripted_effects",
            Self::DynamicModifiers => "common/dynamic_modifiers",
            Self::StaticModifiers => "common/modifiers",
            Self::Ideas => "common/ideas",
            Self::Characters => "common/characters",
            Self::NationalFocus => "common/national_focus",
            Self::DecisionCategories => "common/decisions/categories",
            Self::Decisions => "common/decisions",
            Self::Events => "events",
            Self::OnActions => "common/on_actions",
            Self::AiStrategyPlans => "common/ai_strategy_plans",
            Self::AiStrategy => "common/ai_strategy",
            Self::HistoryCountries => "history/countries",
            Self::HistoryUnits => "history/units",
            Self::Technologies => "common/technologies",
            Self::Doctrines => "common/doctrines",
            Self::Mio => "common/military_industrial_organization/organizations",
            Self::SpecialProjects => "common/special_projects",
        }
    }
}

pub struct LoadedCorpus {
    pub vfs: Vfs,
    pub files: Vec<VfsEntry>,
    pub file_categories: Vec<ScriptCategory>,
    pub parsed: Vec<ParsedFile>,
    pub global_consts: HashMap<String, String>,
}

impl LoadedCorpus {
    /// Load and parse 100% of the VFS-resolved Clausewitz script corpus in parallel (`rayon`).
    pub fn load_all(mod_dir: impl AsRef<Path>, vanilla_dir: impl AsRef<Path>) -> Result<Self> {
        let vfs = Vfs::new(mod_dir.as_ref(), vanilla_dir.as_ref())?;
        let mut files: Vec<VfsEntry> = Vec::new();
        let mut file_categories: Vec<ScriptCategory> = Vec::new();
        let mut next_fid = 0u16;

        let flat_cats = [
            ScriptCategory::ScriptConstants,
            ScriptCategory::CountryTags,
            ScriptCategory::CountryTagAliases,
            ScriptCategory::Ideologies,
            ScriptCategory::Factions,
            ScriptCategory::FactionGoals,
            ScriptCategory::AutonomousStates,
            ScriptCategory::Bop,
            ScriptCategory::AgencyUpgrades,
            ScriptCategory::ScriptedTriggers,
            ScriptCategory::ScriptedEffects,
            ScriptCategory::DynamicModifiers,
            ScriptCategory::StaticModifiers,
            ScriptCategory::Ideas,
            ScriptCategory::Characters,
            ScriptCategory::NationalFocus,
            ScriptCategory::DecisionCategories,
            ScriptCategory::Decisions,
            ScriptCategory::Events,
            ScriptCategory::OnActions,
            ScriptCategory::AiStrategyPlans,
            ScriptCategory::AiStrategy,
            ScriptCategory::HistoryCountries,
            ScriptCategory::HistoryUnits,
            ScriptCategory::Technologies,
            ScriptCategory::Mio,
        ];
        for cat in flat_cats {
            let list = vfs.list_dir(cat.as_str(), ".txt", &mut next_fid)?;
            for ent in list {
                files.push(ent);
                file_categories.push(cat);
            }
        }
        // Recursive directories (HOI4 v1.20 uses nested subdirs for doctrines & special_projects)
        for cat in [ScriptCategory::Doctrines, ScriptCategory::SpecialProjects] {
            let list = vfs.list_dir_recursive(cat.as_str(), ".txt", &mut next_fid)?;
            for ent in list {
                files.push(ent);
                file_categories.push(cat);
            }
        }

        // Pass 1: Load global `common/script_constants` first so `@const` substitution resolves globally!
        let mut global_consts: HashMap<String, String> = HashMap::new();
        for (ent, &cat) in files.iter().zip(file_categories.iter()) {
            if cat == ScriptCategory::ScriptConstants {
                let text = read_text_lossy(&ent.abs_path)?;
                let pf = parse_str(&text, ent.file_id, None);
                for (k, v) in pf.local_consts {
                    global_consts.insert(k, v);
                }
                for st in &pf.stmts {
                    if let Some(sv) = st.as_scalar() {
                        global_consts.insert(st.key.clone(), sv.to_string());
                        if !st.key.starts_with('@') {
                            global_consts.insert(format!("@{}", st.key), sv.to_string());
                        }
                    }
                }
            }
        }

        // Pass 2: Parallel parse of ALL VFS-resolved script files!
        let parsed: Vec<ParsedFile> = files
            .par_iter()
            .map(|ent| match read_text_lossy(&ent.abs_path) {
                Ok(text) => parse_str(&text, ent.file_id, Some(&global_consts)),
                Err(e) => ParsedFile {
                    file_id: ent.file_id,
                    stmts: Vec::new(),
                    local_consts: HashMap::new(),
                    errors: vec![parser::ParseError {
                        span: lexer::Span {
                            file_id: ent.file_id,
                            line: 0,
                        },
                        message: format!("IO error: {}", e),
                    }],
                },
            })
            .collect();

        Ok(Self {
            vfs,
            files,
            file_categories,
            parsed,
            global_consts,
        })
    }

    /// Run the mandatory 4-tier Primitive Coverage Audit across the entire parsed corpus.
    pub fn run_coverage_audit(&self) -> CoverageReport {
        let mut symbols = KnownSymbols::with_core_registry();
        let mut domain_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_parse_errors = 0usize;
        let mut parse_error_samples = Vec::new();

        // Collect all defined Tags, Scripted Triggers, Scripted Effects, Dynamic Modifiers first!
        for (idx, pf) in self.parsed.iter().enumerate() {
            let cat = self.file_categories[idx];
            for err in &pf.errors {
                total_parse_errors += 1;
                if parse_error_samples.len() < 30 {
                    parse_error_samples.push(format!(
                        "{}:{} — {}",
                        self.files[idx].rel_path, err.span.line, err.message
                    ));
                }
            }
            match cat {
                ScriptCategory::CountryTags => {
                    for st in &pf.stmts {
                        if st.key.len() == 3 && st.key.chars().all(|c| c.is_ascii_alphanumeric()) {
                            symbols.tags.insert(st.key.clone());
                        }
                    }
                    *domain_counts.entry("country_tags".into()).or_default() += pf.stmts.len();
                }
                ScriptCategory::CountryTagAliases => {
                    for st in &pf.stmts {
                        symbols.tags.insert(st.key.clone());
                    }
                }
                ScriptCategory::ScriptedTriggers => {
                    for st in &pf.stmts {
                        if st.as_block().is_some() {
                            symbols.scripted_triggers.insert(st.key.clone());
                            *domain_counts.entry("scripted_triggers".into()).or_default() += 1;
                        }
                    }
                }
                ScriptCategory::ScriptedEffects => {
                    for st in &pf.stmts {
                        if st.as_block().is_some() {
                            symbols.scripted_effects.insert(st.key.clone());
                            *domain_counts.entry("scripted_effects".into()).or_default() += 1;
                        }
                    }
                }
                ScriptCategory::DynamicModifiers => {
                    for st in &pf.stmts {
                        if st.as_block().is_some() {
                            symbols.dynamic_modifiers.insert(st.key.clone());
                            *domain_counts.entry("dynamic_modifiers".into()).or_default() += 1;
                        }
                    }
                }
                ScriptCategory::NationalFocus => {
                    let mut fc = 0usize;
                    for st in &pf.stmts {
                        if st.key == "focus_tree" {
                            if let Some(kids) = st.as_block() {
                                fc += kids
                                    .iter()
                                    .filter(|k| matches!(k.key.as_str(), "focus" | "shared_focus" | "joint_focus"))
                                    .count();
                            }
                        } else if matches!(st.key.as_str(), "shared_focus" | "joint_focus" | "focus") {
                            fc += 1;
                        }
                    }
                    *domain_counts.entry("national_focuses".into()).or_default() += fc;
                }
                ScriptCategory::Decisions => {
                    let mut dc = 0usize;
                    for cat_st in &pf.stmts {
                        if let Some(kids) = cat_st.as_block() {
                            dc += kids.iter().filter(|k| k.as_block().is_some()).count();
                        }
                    }
                    *domain_counts.entry("decisions".into()).or_default() += dc;
                }
                ScriptCategory::Events => {
                    let ec = pf
                        .stmts
                        .iter()
                        .filter(|s| {
                            matches!(
                                s.key.as_str(),
                                "country_event" | "news_event" | "state_event" | "unit_leader_event" | "operative_leader_event"
                            )
                        })
                        .count();
                    *domain_counts.entry("events".into()).or_default() += ec;
                }
                ScriptCategory::Ideas => {
                    let mut ic = 0usize;
                    for top in &pf.stmts {
                        if top.key == "ideas" {
                            if let Some(cats) = top.as_block() {
                                for c in cats {
                                    if let Some(items) = c.as_block() {
                                        ic += items.iter().filter(|k| k.as_block().is_some()).count();
                                    }
                                }
                            }
                        }
                    }
                    *domain_counts.entry("ideas".into()).or_default() += ic;
                }
                ScriptCategory::AiStrategyPlans => {
                    *domain_counts.entry("ai_strategy_plans".into()).or_default() +=
                        pf.stmts.iter().filter(|s| s.as_block().is_some()).count();
                }
                ScriptCategory::HistoryCountries => {
                    *domain_counts.entry("history_countries".into()).or_default() += 1;
                }
                ScriptCategory::HistoryUnits => {
                    *domain_counts.entry("history_units_oob".into()).or_default() += 1;
                }
                ScriptCategory::Bop => {
                    *domain_counts.entry("bop_defs".into()).or_default() +=
                        pf.stmts.iter().filter(|s| s.as_block().is_some()).count();
                }
                ScriptCategory::AutonomousStates => {
                    *domain_counts.entry("autonomous_states".into()).or_default() +=
                        pf.stmts.iter().filter(|s| s.as_block().is_some()).count();
                }
                ScriptCategory::Technologies => {
                    let mut tc = 0usize;
                    for top in &pf.stmts {
                        if top.key == "technologies" {
                            if let Some(kids) = top.as_block() {
                                tc += kids.iter().filter(|k| k.as_block().is_some()).count();
                            }
                        }
                    }
                    *domain_counts.entry("technologies".into()).or_default() += tc;
                }
                _ => {}
            }
        }
        // Always include standard dynamic tags D01..D16
        for i in 1..=16 {
            symbols.tags.insert(format!("D{:02}", i));
        }

        let mut auditor = CoverageAuditor::new(&symbols, &self.files);
        for (idx, pf) in self.parsed.iter().enumerate() {
            match self.file_categories[idx] {
                ScriptCategory::NationalFocus => auditor.audit_focus_tree(&pf.stmts),
                ScriptCategory::Decisions => auditor.audit_decisions(&pf.stmts),
                ScriptCategory::Events => auditor.audit_events(&pf.stmts),
                ScriptCategory::Ideas => auditor.audit_ideas(&pf.stmts),
                ScriptCategory::DynamicModifiers | ScriptCategory::StaticModifiers => {
                    auditor.audit_dynamic_or_static_modifiers(&pf.stmts)
                }
                ScriptCategory::ScriptedTriggers => auditor.audit_scripted_triggers(&pf.stmts),
                ScriptCategory::ScriptedEffects => auditor.audit_scripted_effects(&pf.stmts),
                ScriptCategory::OnActions => auditor.audit_on_actions(&pf.stmts),
                _ => {}
            }
        }

        auditor.build_report(
            self.files.len(),
            total_parse_errors,
            parse_error_samples,
            domain_counts,
        )
    }
}
