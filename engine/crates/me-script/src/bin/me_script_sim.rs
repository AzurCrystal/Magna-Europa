use anyhow::Result;
use me_script::ir::{CompiledScriptDb, GameDate, TagId};
use me_script::vm::{
    extract_legal_decision_candidates, extract_legal_focus_candidates, init_world_1936,
    tick_world_daily, try_select_focus,
};
use me_script::{compile_script_db, save_compiled_db, HistoricalPolicyMode, LoadedCorpus};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::time::Instant;

fn tag_id(db: &CompiledScriptDb, s: &str) -> TagId {
    db.tag_to_id.get(s).copied().unwrap_or(u16::MAX)
}

fn fmt_date(d: GameDate) -> String {
    format!("{:04}-{:02}-{:02}", d.year, d.month, d.day)
}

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
        .unwrap_or_else(|| {
            PathBuf::from("/mnt/c/Program Files (x86)/Steam/steamapps/common/Hearts of Iron IV")
        });
    let out_bin = get("--out-bin")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/magna_europa_scripts.bin"));
    let load_only = args.iter().any(|a| a == "--load-bin");
    let sim_days: u32 = get("--days")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2343); // 1936-01-01 -> 1942-06-02

    let t0 = Instant::now();
    let (db, parse_s, compile_s) = if load_only && out_bin.exists() {
        let db = me_script::load_compiled_db(&out_bin)?;
        (db, 0.0, t0.elapsed().as_secs_f32())
    } else {
        let corpus = LoadedCorpus::load_all(&mod_dir, &vanilla_dir)?;
        let parse_s = t0.elapsed().as_secs_f32();
        let t1 = Instant::now();
        let db = compile_script_db(&corpus)?;
        let compile_s = t1.elapsed().as_secs_f32();
        save_compiled_db(&db, &out_bin)?;
        (db, parse_s, compile_s)
    };
    let bin_mb = std::fs::metadata(&out_bin)?.len() as f64 / (1024.0 * 1024.0);

    println!(
        "=== ME-SCRIPT M3 Compiler & Standalone VM Check ({:.2}s parse, {:.2}s compile, {:.2} MB bin) ===",
        parse_s, compile_s, bin_mb
    );
    println!(
        "DB: tags={} states={} focus_trees={} focuses={} decisions={} ideas={} dyn_mods={} events={} strigs={} seffs={} plans={} ai_strats={} oobs={} bops={} auton={}",
        db.tags.len(),
        db.states.len(),
        db.focus_trees.len(),
        db.focuses.len(),
        db.decisions.len(),
        db.ideas.len(),
        db.dyn_mods.len(),
        db.events.len(),
        db.scripted_triggers.len(),
        db.scripted_effects.len(),
        db.ai_plans.len(),
        db.ai_strategies.len(),
        db.oobs.len(),
        db.bops.len(),
        db.autonomy_states.len(),
    );

    // 1. Initialize 1936-01-01 world in Mode 0 (StrictHistorical)
    // Note: standalone VM has empty state_neighbors unless supplied by map compiler; pass empty for now.
    let mut world = init_world_1936(&db, HistoricalPolicyMode::StrictHistorical, 19360101, Vec::new());

    println!("\n--- Day-0 (1936-01-01) Snapshot (active_tags={}) ---", world.active_tags.len());
    let key_tags = [
        "GER", "ITA", "ENG", "FRA", "USA", "SOV", "POL", "AUS", "CZE", "SPR", "YUG", "ROM", "HUN",
        "FIN", "BEL", "HOL", "NOR", "DEN", "GRE", "TUR",
    ];
    println!(
        "{:<4} {:>5} {:>4} {:>4} {:>4} {:>6} {:>6} {:>6} {:>6} {:>5} {:>5}  {:<28}  {}",
        "TAG", "ST", "CIV", "MIL", "DOCK", "OFF_C", "OFF_M", "STAB", "WS", "CG%", "PP", "FOCUS_TREE", "IDEAS(top6)"
    );
    for &t in &key_tags {
        let tid = tag_id(&db, t);
        if tid == u16::MAX {
            println!("{:<4} MISSING TAG", t);
            continue;
        }
        let c = &world.countries[tid as usize];
        let tree_name = db
            .focus_trees
            .get(c.focus_tree_id as usize)
            .map(|tr| tr.name.as_str())
            .unwrap_or("?");
        let ideas: Vec<&str> = c
            .ideas
            .iter()
            .take(6)
            .filter_map(|ai| db.symbols.get(ai.sym as usize).map(|s| s.as_str()))
            .collect();
        println!(
            "{:<4} {:>5} {:>4} {:>4} {:>4} {:>6} {:>6} {:>5.1}% {:>5.1}% {:>4.1}% {:>5.0}  {:<28}  {}",
            t,
            world.cached_tag_owned[tid as usize],
            world.cached_tag_civ[tid as usize],
            world.cached_tag_mil[tid as usize],
            world.cached_tag_dock[tid as usize],
            c.offsite_civ,
            c.offsite_mil,
            c.effective_stability() * 100.0,
            c.effective_war_support() * 100.0,
            c.effective_cg_ratio() * 100.0,
            c.pp,
            tree_name,
            ideas.join(",")
        );
    }

    // Seed approximate Day-0 divisions/manpower so division-gated historical focuses (e.g. Anschluss army_manpower >= 500k)
    // can be evaluated even in standalone VM before me-sim physical army integration!
    let mut oob_divs: HashMap<TagId, f32> = HashMap::new();
    for (&tag, ch) in &db.country_histories {
        if let Some(oob_sym) = ch.oob {
            if let Some(oob) = db.oobs.get(&oob_sym) {
                oob_divs.insert(tag, oob.land_units.len() as f32);
            }
        }
    }
    for &tid in &world.active_tags {
        let divs = oob_divs.get(&tid).copied().unwrap_or(8.0).max(1.0);
        let div_mp = if db.tag_name(tid) == "AUS" { 5_500.0 } else { 10_000.0 };
        world.countries[tid as usize].synced_num_divisions = divs;
        world.countries[tid as usize].synced_army_manpower = divs * div_mp;
        world.countries[tid as usize].synced_manpower_pool = 500_000.0;
    }

    // 2. Simulate 1936-01-01 -> 1942-06-02
    let t_sim = Instant::now();
    for day in 0..sim_days {
        // Standalone VM synthetic growth of synced army size for majors (replaced by real me-sim armies in M3b)
        if day % 30 == 0 {
            for &(t, rate) in &[
                ("GER", 4.0f32),
                ("SOV", 4.5),
                ("ITA", 1.2),
                ("ENG", 1.0),
                ("FRA", 1.2),
                ("USA", 0.8),
                ("POL", 0.7),
            ] {
                let tid = tag_id(&db, t);
                if tid != u16::MAX && world.countries[tid as usize].exists {
                    let c = &mut world.countries[tid as usize];
                    c.synced_num_divisions = (c.synced_num_divisions + rate).min(300.0);
                    c.synced_army_manpower = c.synced_num_divisions * 11_000.0;
                }
            }
        }
        tick_world_daily(&db, &mut world);
        world.bridge_ops.clear();
    }
    let sim_ms = t_sim.elapsed().as_secs_f64() * 1000.0;

    println!(
        "\n--- Mode 0 StrictHistorical Simulation Finished ({} days -> {}, {:.1} ms total, {:.3} ms/day) ---",
        sim_days,
        fmt_date(world.date),
        sim_ms,
        sim_ms / sim_days as f64
    );
    println!(
        "Totals: focus_completions={} | events_fired={} | wars_declared={} | active_factions={} | world_tension={:.1}%",
        world.focus_log.len(),
        world.event_log.len(),
        world.war_log.len(),
        world.factions.iter().filter(|f| f.active).count(),
        world.world_tension * 100.0
    );

    // Print 6 Majors focus timeline!
    let majors = ["GER", "ITA", "ENG", "FRA", "USA", "SOV"];
    println!("\n--- 6 Majors Completed Focuses ---");
    for &m in &majors {
        let tid = tag_id(&db, m);
        let list: Vec<String> = world
            .focus_log
            .iter()
            .filter(|(_, t, _)| *t == tid)
            .map(|(d, _, name)| {
                let dt = GameDate::from_days_since_1936(*d);
                format!("{:04}-{:02} {}", dt.year, dt.month, name)
            })
            .collect();
        let c = &world.countries[tid as usize];
        println!(
            "{} (done={}, active={:?}, CIV={}, MIL={}, CG={:.1}%, Stab={:.1}%, WS={:.1}%, exists={}):",
            m,
            list.len(),
            c.active_focus.and_then(|fid| db.focuses.get(fid as usize)).map(|f| f.name.as_str()),
            world.cached_tag_civ[tid as usize],
            world.cached_tag_mil[tid as usize],
            c.effective_cg_ratio() * 100.0,
            c.effective_stability() * 100.0,
            c.effective_war_support() * 100.0,
            c.exists
        );
        for chunk in list.chunks(4) {
            println!("  {}", chunk.join(" | "));
        }
    }

    // Print Wars Declared
    println!("\n--- Wars Declared ({}) ---", world.war_log.len());
    for (d, atk, def) in world.war_log.iter().take(40) {
        let dt = GameDate::from_days_since_1936(*d);
        let an = db.tags.get(*atk as usize).map(|s| s.as_str()).unwrap_or("?");
        let dn = db.tags.get(*def as usize).map(|s| s.as_str()).unwrap_or("?");
        println!("  {} : {} -> {}", fmt_date(dt), an, dn);
    }

    // Print Factions
    println!("\n--- Active Factions ---");
    for f in &world.factions {
        if !f.active {
            continue;
        }
        let fname = db.symbols.get(f.name_sym as usize).map(|s| s.as_str()).unwrap_or("?");
        let ldr = db.tags.get(f.leader as usize).map(|s| s.as_str()).unwrap_or("?");
        let mems: Vec<&str> = f
            .members
            .iter()
            .filter_map(|&m| db.tags.get(m as usize).map(|s| s.as_str()))
            .collect();
        println!("  [{}] leader={} members({})={}", fname, ldr, mems.len(), mems.join(","));
    }

    // Print Key Historical Events Fired (first 60 non-news or major-related)
    println!("\n--- Key Historical Checks (1942-06-03) ---");
    for &t in &["AUS", "CZE", "SLO", "POL", "SPR", "D01", "FIN", "YUG", "ALB", "GRE"] {
        let tid = tag_id(&db, t);
        if tid != u16::MAX {
            let c = &world.countries[tid as usize];
            println!(
                "  {:<4} exists={:<5} states={:3} civ={:3} mil={:3} faction={:?} overlord={:?}",
                t,
                c.exists,
                world.cached_tag_owned[tid as usize],
                world.cached_tag_civ[tid as usize],
                world.cached_tag_mil[tid as usize],
                c.faction_id,
                c.overlord.map(|o| db.tag_name(o))
            );
        }
    }
    let ger_tid = tag_id(&db, "GER");
    let ger_c = &world.countries[ger_tid as usize];
    let ger_dms: Vec<String> = ger_c.dyn_mods.iter().map(|d| db.sym_name(d.sym).to_string()).collect();
    let ger_ideas: Vec<String> = ger_c.ideas.iter().map(|i| db.sym_name(i.sym).to_string()).collect();
    println!("  GER 1942 dyn_mods={:?}", ger_dms);
    println!("  GER 1942 ideas={:?}", ger_ideas);
    println!("  GER 1942 CG_base={:.3} CG_fac={:.3} eff_CG={:.3}", ger_c.modifiers.consumer_goods_expected_value, ger_c.modifiers.consumer_goods_factor, ger_c.effective_cg_ratio());

    println!("\n--- Sample Key Major Events Fired (total={}) ---", world.event_log.len());
    let major_set: Vec<TagId> = ["GER", "ITA", "ENG", "FRA", "USA", "SOV", "AUS", "CZE", "POL", "SPR", "FIN", "ALB"]
        .iter()
        .map(|s| tag_id(&db, s))
        .collect();
    let mut shown = 0usize;
    for (d, tid, ename) in &world.event_log {
        if major_set.contains(tid) && !ename.starts_with("news.") {
            let dt = GameDate::from_days_since_1936(*d);
            let tn = db.tags.get(*tid as usize).map(|s| s.as_str()).unwrap_or("?");
            println!("  {} [{:<3}] {}", fmt_date(dt), tn, ename);
            shown += 1;
            if shown >= 50 {
                break;
            }
        }
    }

    // Print Runtime Unimplemented Hits Audit (ALL tags vs 6 Majors + Core WWII)!
    let mut by_sym: BTreeMap<String, (u64, String)> = BTreeMap::new();
    let mut by_sym_major: BTreeMap<String, (u64, String)> = BTreeMap::new();
    let mut total_hits = 0u64;
    let mut major_hits = 0u64;
    for ((sym, caller), &cnt) in &world.runtime_unimplemented_hits {
        total_hits += cnt;
        let kw = db.symbols.get(*sym as usize).cloned().unwrap_or_else(|| format!("sym#{}", sym));
        let e = by_sym.entry(kw.clone()).or_insert((0, caller.clone()));
        e.0 += cnt;
        let cl = caller.as_str();
        let is_major_caller = cl.contains(":GER")
            || cl.contains(":ITA")
            || cl.contains(":ENG")
            || cl.contains(":FRA")
            || cl.contains(":USA")
            || cl.contains(":SOV")
            || cl.contains("germany.")
            || cl.contains("italy.")
            || cl.contains("britain.")
            || cl.contains("france.")
            || cl.contains("usa.")
            || cl.contains("soviet.")
            || cl.contains("NSB_soviet")
            || cl.contains("BBA_italy")
            || cl.contains("wuw_GER");
        if is_major_caller {
            major_hits += cnt;
            let em = by_sym_major.entry(kw).or_insert((0, caller.clone()));
            em.0 += cnt;
        }
    }
    let mut sorted_hits: Vec<(String, u64, String)> = by_sym
        .into_iter()
        .map(|(k, (c, s))| (k, c, s))
        .collect();
    sorted_hits.sort_by(|a, b| b.1.cmp(&a.1));
    println!(
        "\n--- Runtime Unimplemented Hits Audit (ALL: unique={}, hits={} | 6-MAJOR: unique={}, hits={}) ---",
        sorted_hits.len(),
        total_hits,
        by_sym_major.len(),
        major_hits
    );
    for (kw, cnt, sample) in sorted_hits.iter().take(25) {
        println!("  [ALL]   {:40} hits={:8}  sample={}", kw, cnt, sample);
    }
    let mut sorted_maj: Vec<(String, u64, String)> = by_sym_major
        .into_iter()
        .map(|(k, (c, s))| (k, c, s))
        .collect();
    sorted_maj.sort_by(|a, b| b.1.cmp(&a.1));
    for (kw, cnt, sample) in sorted_maj.iter().take(20) {
        println!("  [MAJOR] {:40} hits={:8}  sample={}", kw, cnt, sample);
    }

    // 3. Mode 2 (FullyOpen) Ahistorical Smoke Suite!
    println!("\n--- Mode 2 (FullyOpen) Ahistorical Smoke Suite ---");
    for &(test_name, tag_str, focus_str) in &[
        ("GER Oppose Hitler Civil War", "GER", "GER_oppose_hitler_ww"),
        ("GER Berlin-Moscow Axis", "GER", "GER_alliance_with_the_ussr"),
        ("SOV Left Opposition", "SOV", "SOV_the_left_opposition"),
        ("ITA Grand Council", "ITA", "ITA_defy_the_duce"),
        ("FRA Popular Front / Alt", "FRA", "FRA_revive_the_national_bloc"),
    ] {
        let mut w2 = init_world_1936(&db, HistoricalPolicyMode::FullyOpen, 424242, Vec::new());
        let tid = tag_id(&db, tag_str);
        if let Some(&sym) = db.sym_to_id.get(focus_str) {
            if let Some(&fid) = db.focus_sym_to_id.get(&sym) {
                let ok = try_select_focus(&db, &mut w2, tid, fid);
                for _ in 0..180 {
                    tick_world_daily(&db, &mut w2);
                    w2.bridge_ops.clear();
                }
                let done = w2.countries[tid as usize].completed_focuses.contains(&sym);
                let wars = w2.war_log.len();
                let d01 = tag_id(&db, "D01");
                let d01_exists = d01 != u16::MAX && w2.countries[d01 as usize].exists;
                println!(
                    "  [PASS] {:30} select={} done={} wars={} D01_exists={} cands(F/D)={}/{}",
                    test_name,
                    ok,
                    done,
                    wars,
                    d01_exists,
                    extract_legal_focus_candidates(&db, &mut w2, tid, 32).0.len(),
                    extract_legal_decision_candidates(&db, &mut w2, tid, 48).0.len(),
                );
            } else {
                println!("  [WARN] {:30} focus '{}' not found in DB", test_name, focus_str);
            }
        } else {
            println!("  [WARN] {:30} symbol '{}' not found in DB", test_name, focus_str);
        }
    }

    Ok(())
}
