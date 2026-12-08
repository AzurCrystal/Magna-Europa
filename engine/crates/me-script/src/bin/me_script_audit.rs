use anyhow::Result;
use me_script::LoadedCorpus;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| -> Option<String> {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };

    let mod_dir = get("--mod-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../mods/Magna-Europa"));
    let vanilla_dir = get("--vanilla-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/mnt/c/Program Files (x86)/Steam/steamapps/common/Hearts of Iron IV"));
    let out_dir = get("--out-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data"));

    let t0 = Instant::now();
    let corpus = LoadedCorpus::load_all(&mod_dir, &vanilla_dir)?;
    let parse_s = t0.elapsed().as_secs_f32();
    let report = corpus.run_coverage_audit();
    let total_s = t0.elapsed().as_secs_f32();

    fs::create_dir_all(&out_dir)?;
    let json_path = out_dir.join("script_coverage_report.json");
    let md_path = out_dir.join("script_coverage_report.md");
    fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
    fs::write(&md_path, report.to_markdown())?;

    println!(
        "=== ME-SCRIPT M1 Full Corpus Parse & Coverage Audit ({:.2}s parse, {:.2}s total) ===",
        parse_s, total_s
    );
    println!(
        "replace_paths={} | files_parsed={} | parse_errors={}",
        corpus.vfs.replace_paths.len(),
        report.total_files_parsed,
        report.total_parse_errors
    );
    if !report.parse_error_samples.is_empty() {
        for e in report.parse_error_samples.iter().take(15) {
            println!("  [PARSE ERR] {}", e);
        }
    }
    println!(
        "Triggers:   occ={:7} | eff_cov={:6.2}% | unimpl_noncrit={} ({} unique) | blocking={}",
        report.triggers.occ_total,
        report.triggers.effective_coverage_pct(),
        report.triggers.occ_unimpl_non_crit,
        report.triggers.unique_unimpl_non_crit,
        report.triggers.occ_unimpl_blocking
    );
    println!(
        "Effects:    occ={:7} | eff_cov={:6.2}% | unimpl_noncrit={} ({} unique) | blocking={}",
        report.effects.occ_total,
        report.effects.effective_coverage_pct(),
        report.effects.occ_unimpl_non_crit,
        report.effects.unique_unimpl_non_crit,
        report.effects.occ_unimpl_blocking
    );
    println!(
        "Modifiers:  occ={:7} | eff_cov={:6.2}% | unimpl_noncrit={} ({} unique) | blocking={}",
        report.modifiers.occ_total,
        report.modifiers.effective_coverage_pct(),
        report.modifiers.occ_unimpl_non_crit,
        report.modifiers.unique_unimpl_non_crit,
        report.modifiers.occ_unimpl_blocking
    );
    println!(
        "OnActions:  occ={:7} | eff_cov={:6.2}% | unimpl_noncrit={} ({} unique) | blocking={}",
        report.on_actions.occ_total,
        report.on_actions.effective_coverage_pct(),
        report.on_actions.occ_unimpl_non_crit,
        report.on_actions.unique_unimpl_non_crit,
        report.on_actions.occ_unimpl_blocking
    );
    println!("Top 15 Unimplemented Non-Critical:");
    for e in report.unimplemented_non_critical.iter().take(15) {
        let loc = e
            .samples
            .first()
            .map(|l| format!("{}:{}", l.file, l.line))
            .unwrap_or_default();
        println!("  {:8?} {:38} count={:6}  ({})", e.domain, e.keyword, e.count, loc);
    }
    println!("Reports written to: {} and {}", json_path.display(), md_path.display());
    Ok(())
}
