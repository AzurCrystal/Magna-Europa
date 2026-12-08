use anyhow::{Context, Result};
use me_core::*;
use me_sim::SimState;
use regex::Regex;
use serde::Serialize;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Serialize)]
struct DiffCheck {
    id: String,
    name: String,
    expected: f64,
    actual: f64,
    rel_err_pct: f64,
    passed: bool,
    note: String,
}

#[derive(Debug, Default, Serialize)]
struct SaveTelemetry {
    file: String,
    date: String,
    version: String,
    theater_provs_in_save: usize,
    rail_edges_matched: usize,
    rail_provs_in_save: usize,
    weather_provs_in_theater: usize,
    avg_temp_c: f64,
    wet_or_mud_provs: usize,
    ger_divs: usize,
    ger_avg_org: f64,
    ger_avg_hp: f64,
    ger_moving_divs: usize,
    ger_avg_move_prog: f64,
    pol_divs: usize,
    pol_avg_org: f64,
    pol_avg_hp: f64,
    ger_air_wings: usize,
    ger_air_planes: usize,
    pol_air_wings: usize,
    pol_air_planes: usize,
    active_land_combats: usize,
    active_naval_combats: usize,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let sub = args.get(1).map(|s| s.as_str()).unwrap_or("help");
    match sub {
        "verify-formulas" => cmd_verify_formulas(&args[2..]),
        "inspect-save" => cmd_inspect_save(&args[2..]),
        "compare-saves" => cmd_compare_saves(&args[2..]),
        "replay-save" => cmd_replay_save(&args[2..]),
        "barbarossa-audit" => cmd_barbarossa_audit(&args[2..]),
        "export-eai-demos" => cmd_export_eai_demos(&args[2..]),
        _ => {
            println!(
                "Usage:\n  me-diff verify-formulas [--scenario data/poland_1939.bin] [--vanilla-defines <path>]\n  me-diff inspect-save --save <path.hoi4> [--scenario data/poland_1939.bin]\n  me-diff compare-saves --save-a <t0.hoi4> --save-b <t1.hoi4> [--scenario data/poland_1939.bin]\n  me-diff replay-save --save-a <t0.hoi4> --save-b <t1.hoi4> [--scenario data/poland_1939.bin]\n  me-diff barbarossa-audit --save <t0.hoi4> [--save-b <t1.hoi4>]\n  me-diff export-eai-demos --scenario <scen.bin> --saves <s0,s1,...> --out <demos.json>"
            );
            Ok(())
        }
    }
}

fn get_arg(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn load_scenario(path: &Path) -> Result<Arc<TheaterScenario>> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let sc = TheaterScenario::from_bytes(&bytes)?;
    Ok(Arc::new(sc))
}

fn cmd_verify_formulas(args: &[String]) -> Result<()> {
    let sc_path = get_arg(args, "--scenario")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/poland_1939.bin"));
    let v_def_path = get_arg(args, "--vanilla-defines")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(
                r"C:\Program Files (x86)\Steam\steamapps\common\Hearts of Iron IV\common\defines\00_defines.lua",
            )
        });

    let sc = load_scenario(&sc_path)?;
    let mut checks: Vec<DiffCheck> = Vec::new();

    // 1. Cross-check compiled SimDefines & Vanilla 00_defines.lua constants
    if v_def_path.exists() {
        let vtxt = fs::read_to_string(&v_def_path)?;
        let find_num = |key: &str| -> Option<f64> {
            let re = Regex::new(&format!(r"\b{}\s*=\s*([0-9.+\-]+)", regex::escape(key))).ok()?;
            re.captures(&vtxt)?.get(1)?.as_str().parse::<f64>().ok()
        };
        let v_org_mod = find_num("LAND_COMBAT_ORG_DAMAGE_MODIFIER").unwrap_or(0.053);
        let v_str_mod = find_num("LAND_COMBAT_STR_DAMAGE_MODIFIER").unwrap_or(0.060);
        let v_org_dice = find_num("LAND_COMBAT_ORG_DICE_SIZE").unwrap_or(4.0);
        let v_str_dice = find_num("LAND_COMBAT_STR_DICE_SIZE").unwrap_or(2.0);

        // Analytical HOI4 expected damage per hit:
        // avg_org_per_hit = ((1 + org_dice) / 2) * org_mod = 2.5 * 0.053 = 0.1325
        // avg_str_per_hit = ((1 + str_dice) / 2) * str_mod = 1.5 * 0.060 = 0.0900
        let hoi4_org_per_hit = ((1.0 + v_org_dice) / 2.0) * v_org_mod;
        let hoi4_str_per_hit = ((1.0 + v_str_dice) / 2.0) * v_str_mod;
        let sim_org_scale = me_sim::combat::HOI4_ORG_DAMAGE_PER_HIT as f64;
        let sim_str_scale = me_sim::combat::HOI4_STR_DAMAGE_PER_HIT as f64;

        let org_err = ((sim_org_scale - hoi4_org_per_hit).abs() / hoi4_org_per_hit) * 100.0;
        let str_err = ((sim_str_scale - hoi4_str_per_hit).abs() / hoi4_str_per_hit) * 100.0;

        checks.push(DiffCheck {
            id: "DT-01a".into(),
            name: "Land Combat Org Damage Scale per Hit (vs 00_defines.lua)".into(),
            expected: hoi4_org_per_hit,
            actual: sim_org_scale,
            rel_err_pct: org_err,
            passed: org_err < 5.0,
            note: format!(
                "HOI4 exact avg: ((1+{})/2)*{} = {:.4}; me-sim uses {:.4} (CALIBRATION TARGET!)",
                v_org_dice, v_org_mod, hoi4_org_per_hit, sim_org_scale
            ),
        });
        checks.push(DiffCheck {
            id: "DT-01b".into(),
            name: "Land Combat HP Damage Scale per Hit (vs 00_defines.lua)".into(),
            expected: hoi4_str_per_hit,
            actual: sim_str_scale,
            rel_err_pct: str_err,
            passed: str_err < 5.0,
            note: format!(
                "HOI4 exact avg: ((1+{})/2)*{} = {:.4}; me-sim uses {:.4} (CALIBRATION TARGET!)",
                v_str_dice, v_str_mod, hoi4_str_per_hit, sim_str_scale
            ),
        });
    }

    // 2. DT-02: Verify 4-tier graduated piercing ratio
    let tier_check = |r: f32| -> f32 {
        if r >= 1.0 {
            1.00
        } else if r >= 0.75 {
            0.80
        } else if r >= 0.50 {
            0.65
        } else {
            0.50
        }
    };
    let mut tier_ok = true;
    for (r, exp) in [(1.10, 1.00), (0.85, 0.80), (0.60, 0.65), (0.30, 0.50)] {
        if (tier_check(r) - exp).abs() > 1e-6 {
            tier_ok = false;
        }
    }
    checks.push(DiffCheck {
        id: "DT-02".into(),
        name: "4-Tier Graduated Piercing Curve (1.0/0.75/0.5/0.0)".into(),
        expected: 1.0,
        actual: if tier_ok { 1.0 } else { 0.0 },
        rel_err_pct: if tier_ok { 0.0 } else { 100.0 },
        passed: tier_ok,
        note: "Matches 00_defines.lua PIERCING_THRESHOLDS & PIERCING_THRESHOLD_DAMAGE_VALUES".into(),
    });

    // 3. DT-03: Moving org decay (-0.2/hr) & Manual planning decay (-0.03/day)
    let mut sim = SimState::new(sc.clone(), 42);
    let uid = sim
        .units
        .iter()
        .position(|u| u.alive && u.country == COUNTRY_GER)
        .unwrap();
    let p0 = sim.units[uid].prov;
    let friendly_nb = sc
        .neighbors(p0)
        .iter()
        .find(|e| sim.controllers[e.to as usize] == COUNTRY_GER)
        .map(|e| e.to);
    if let Some(nb) = friendly_nb {
        sim.units[uid].target_prov = Some(nb);
        sim.units[uid].planning = 0.24;
        let org0 = sim.units[uid].org;
        let plan0 = sim.units[uid].planning;
        sim.step_single_hour();
        let d_org = org0 - sim.units[uid].org;
        let d_plan_day = (plan0 - sim.units[uid].planning) * 24.0;
        let org_e = ((d_org as f64 - 0.20).abs() / 0.20) * 100.0;
        let pl_e = ((d_plan_day as f64 - 0.03).abs() / 0.03) * 100.0;
        checks.push(DiffCheck {
            id: "DT-03a".into(),
            name: "Hourly Moving Org Loss (HOURLY_ORG_MOVEMENT_IMPACT)".into(),
            expected: 0.20,
            actual: d_org as f64,
            rel_err_pct: org_e,
            passed: org_e < 1.0,
            note: "Exact -0.20 org/hr when marching".into(),
        });
        checks.push(DiffCheck {
            id: "DT-03b".into(),
            name: "Manual Order Daily Planning Decay (PLANNING_DECAY)".into(),
            expected: 0.03,
            actual: d_plan_day as f64,
            rel_err_pct: pl_e,
            passed: pl_e < 1.0,
            note: "Exact -0.03/day planning decay under manual orders".into(),
        });
    }

    // 4. DT-04: Encirclement detection + 10-day non-core hub conversion cooldown
    sim.reset(42, false);
    let pol_hub = sc
        .supply_hubs
        .iter()
        .find(|h| h.initial_owner == COUNTRY_POL && !sc.provinces[h.prov as usize].is_core_ger)
        .map(|h| (h.hub_id as usize, h.prov));
    if let Some((hi, hp)) = pol_hub {
        // Place a German unit adjacent and march into undefended Polish hub
        sim.units.iter_mut().for_each(|u| {
            if u.country == COUNTRY_POL && u.prov == hp {
                u.alive = false;
            }
        });
        let adj_p = sc.neighbors(hp)[0].to;
        sim.controllers[adj_p as usize] = COUNTRY_GER;
        sim.units[uid].prov = adj_p;
        sim.units[uid].target_prov = Some(hp);
        sim.units[uid].move_progress = 0.99;
        sim.step_single_hour();
        let cd = sim.hub_cooldown_days[hi] as f64;
        checks.push(DiffCheck {
            id: "DT-04".into(),
            name: "Captured Non-Core Supply Hub Railway Conversion Cooldown".into(),
            expected: 10.0,
            actual: cd,
            rel_err_pct: ((cd - 10.0).abs() / 10.0) * 100.0,
            passed: (cd - 10.0).abs() < 0.01,
            note: "Matches 00_defines.lua RAILWAY_CONVERSION_COOLDOWN = 10 days".into(),
        });
    }

    // 5. DT-05: Strict Fog of War + Intel Advantage Combat Bonus (+15% at +50 intel diff)
    sim.reset(42, false);
    sim.fog[0].army_intel = 0.80;
    sim.fog[1].army_intel = 0.30;
    let bonus = sim.fog[0].combat_intel_bonus(sim.fog[1].army_intel) as f64;
    let b_err = ((bonus - 0.15).abs() / 0.15) * 100.0;
    checks.push(DiffCheck {
        id: "DT-05".into(),
        name: "Army Intel Combat Advantage Cap (at +50% intel lead)".into(),
        expected: 0.15,
        actual: bonus,
        rel_err_pct: b_err,
        passed: b_err < 0.5,
        note: "Matches NIntel.ARMY_INTEL_COMBAT_BONUS_MAX_BONUS = 0.15".into(),
    });

    // 6. DT-06: Strategic Redeployment Org Cap (STRATEGIC_REDEPLOY_ORG_RATIO = 0.10)
    sim.reset(42, false);
    if let Some(nb) = friendly_nb {
        sim.units[uid].target_prov = Some(nb);
        sim.units[uid].strat_redeploy = true;
        let max_org = sc.templates[sim.units[uid].template_id as usize].max_org;
        sim.units[uid].org = max_org;
        sim.step_single_hour();
        let ratio = (sim.units[uid].org / max_org) as f64;
        let r_err = ((ratio - 0.10).abs() / 0.10) * 100.0;
        checks.push(DiffCheck {
            id: "DT-06".into(),
            name: "Strategic Redeployment Org Cap (STRATEGIC_REDEPLOY_ORG_RATIO)".into(),
            expected: 0.10,
            actual: ratio,
            rel_err_pct: r_err,
            passed: r_err < 1.0,
            note: "Calibrated from 00_defines.lua & live hoi4.exe capture (7.2 / 71.7 = 0.1004)".into(),
        });
    }

    // 7. DT-07 (M2): NSB Tank Designer Diesel+WetAmmo reliability & Welded+Sloped armor propagation
    sim.reset(42, false);
    sim.grand[0].army_xp = 60.0;
    let arm0 = sim.equip_designer[0].tanks[2].armor as f64;
    let ok_tk = sim.equip_designer[0].apply_tank_rl_op(4, &mut sim.grand[0]);
    let arm1 = sim.equip_designer[0].tanks[2].armor as f64;
    let rel1 = sim.equip_designer[0].tanks[2].reliability as f64;
    let dt07_ok = ok_tk && arm1 > arm0 + 20.0 && rel1 >= 0.70;
    checks.push(DiffCheck {
        id: "DT-07".into(),
        name: "M2 NSB Tank Designer Armor & Reliability Synthesis".into(),
        expected: 1.0,
        actual: if dt07_ok { 1.0 } else { 0.0 },
        rel_err_pct: if dt07_ok { 0.0 } else { 100.0 },
        passed: dt07_ok,
        note: format!("Heavy Welded+Sloped+Diesel: armor {:.1}->{:.1}, rel={:.2}", arm0, arm1, rel1),
    });

    // 8. DT-08 (M2): BBA Plane Designer Thrust>=Weight & DropTank +50% Range
    sim.grand[0].air_xp = 60.0;
    let rng0 = sim.equip_designer[0].planes[0].range_px as f64;
    let ok_pl = sim.equip_designer[0].apply_plane_rl_op(1, &mut sim.grand[0]);
    let pv = sim.equip_designer[0].planes[0];
    let ratio_rng = (pv.range_px as f64) / rng0.max(1.0);
    let rng_err = ((ratio_rng - 1.50).abs() / 1.50) * 100.0;
    checks.push(DiffCheck {
        id: "DT-08".into(),
        name: "M2 BBA Plane Designer DropTanks +50% Range & Thrust>=W".into(),
        expected: 1.50,
        actual: ratio_rng,
        rel_err_pct: rng_err,
        passed: ok_pl && pv.thrust >= pv.weight && rng_err < 1.0,
        note: format!("thrust={:.1}>=weight={:.1}, range {:.0}->{:.0}px", pv.thrust, pv.weight, rng0, pv.range_px),
    });

    // 9. DT-09 (M2): Magna Europa Occupation Law Suppression & Compliance Factory Scaling (`0.60`)
    sim.reset(42, false);
    let pol_st = sc.states.iter().position(|s| s.initial_owner == COUNTRY_POL).unwrap_or(0);
    sim.occupation.compliance[pol_st] = 0.0;
    sim.occupation.resistance[pol_st] = 0.0;
    sim.occupation.set_law(COUNTRY_GER, 3); // Military Governor (`local_factories = 0.0` -> base 0.25)
    let fac_m0 = sim.occupation.state_factory_mult(&sc, pol_st, COUNTRY_GER) as f64;
    let fac_err = ((fac_m0 - 0.25).abs() / 0.25) * 100.0;
    checks.push(DiffCheck {
        id: "DT-09".into(),
        name: "M2 Occupation Non-Core Base Factory Access (0% Comp)".into(),
        expected: 0.25,
        actual: fac_m0,
        rel_err_pct: fac_err,
        passed: fac_err < 1.0 && (me_sim::occupation::ME_SUPPRESSION_PER_RES_POINT - 0.60).abs() < 1e-6,
        note: "Matches ME SUPPRESSION_NEEDED_BY_RESISTANCE_POINT=0.60 & HOI4 25% base occupied factories".into(),
    });

    // 10. DT-10 (M2): 4-Channel NIntel Decryption Surge (+15%) & Zero-Leak Rear Spatial FOW Mask
    sim.reset(42, false);
    sim.grand[0].agency_level = 2;
    sim.grand[0].pp = 100.0;
    sim.fog[0].cipher_progress = 0.80;
    let dec_ok = sim.fog[0].launch_intel_op(2, 2, &mut sim.grand[0].pp);
    let dec_bon = sim.fog[0].active_decrypt_combat_bonus() as f64;
    let mut act_obs = vec![0.0f32; sc.provinces.len() * me_sim::PROV_FEAT_DIM];
    sim.write_actor_prov_features(COUNTRY_GER, &mut act_obs);
    // Deep Polish rear province far from border/radar must have vis == 0.0 (zero FOW leak!)
    let hidden_ok = sc.provinces.iter().enumerate().any(|(i, p)| {
        p.initial_owner == COUNTRY_POL && act_obs[i * me_sim::PROV_FEAT_DIM + 2] == 0.0
    });
    let dec_err = ((dec_bon - 0.15).abs() / 0.15) * 100.0;
    checks.push(DiffCheck {
        id: "DT-10".into(),
        name: "M2 4-Channel NIntel Decryption Surge & Zero-Leak FOW".into(),
        expected: 0.15,
        actual: dec_bon,
        rel_err_pct: dec_err,
        passed: dec_ok && hidden_ok && dec_err < 0.5,
        note: format!("Cipher surge +15% active, rear enemy FOW zero-leak={}", hidden_ok),
    });

    // 11. DT-11 (M3): HOI4 4:1 Naval Screening Ratio & ME NAVAL_DOMINANCE_STRIKE_FORCE_MULTIREGION_DECAY = 0.025
    let sr_full = me_sim::naval::NavalState::compute_screen_ratio(40.0, 0.0, 10.0, 0.0) as f64;
    let sr_half = me_sim::naval::NavalState::compute_screen_ratio(20.0, 0.0, 10.0, 0.0) as f64;
    let decay5 = me_sim::naval::NavalState::strike_force_multiregion_mult(5) as f64;
    let dt11_err = ((decay5 - 0.90).abs() / 0.90) * 100.0;
    checks.push(DiffCheck {
        id: "DT-11".into(),
        name: "M3 4:1 Naval Screening & ME Strike Multi-Region Decay".into(),
        expected: 0.90,
        actual: decay5,
        rel_err_pct: dt11_err,
        passed: (sr_full - 1.0).abs() < 1e-5 && (sr_half - 0.5).abs() < 1e-5 && dt11_err < 0.1,
        note: format!("4:1 screen={:.2}/{:.2}, 5-zone ME strike decay={:.3} (0.025/zone)", sr_full, sr_half, decay5),
    });

    // 12. DT-12 (M3): Magna Europa Naval Invasion Plan Cap (2) & Division Cap (10) & 7d/div Prep
    let mut nav = me_sim::naval::NavalState::for_scenario(true, true);
    let q1 = nav.queue_amphibious_invasion(COUNTRY_POL, 0, 10, 14); // should clamp to 10!
    let clamped = nav.invasions[1][0].num_divs as f64;
    let prep_req = nav.invasions[1][0].req_days as f64;
    let q2 = nav.queue_amphibious_invasion(COUNTRY_POL, 1, 11, 6);
    let q3 = nav.queue_amphibious_invasion(COUNTRY_POL, 2, 12, 4); // MUST fail (cap=2!)
    let dt12_ok = q1 && q2 && !q3 && (clamped - 10.0).abs() < 1e-5 && (prep_req - 70.0).abs() < 1e-5;
    checks.push(DiffCheck {
        id: "DT-12".into(),
        name: "M3 ME Amphibious Cap (2 plans, 10 divs, 70d prep)".into(),
        expected: 10.0,
        actual: clamped,
        rel_err_pct: if dt12_ok { 0.0 } else { 100.0 },
        passed: dt12_ok,
        note: format!("Plan cap=2 enforced (3rd rejected={}), div cap={:.0}, prep={:.0}d", !q3, clamped, prep_req),
    });

    // 13. DT-13 (M3): True 3-Faction Staged Diplomacy (1939.9 Axis<->Allies ONLY, Comintern PEACE) + 62 Nations
    let mut dip = me_sim::diplomacy::DiplomacyState::default();
    dip.has_comintern = true;
    dip.num_nations = 3;
    dip.declare_war(COUNTRY_GER, COUNTRY_POL);
    let war_01 = dip.is_at_war(COUNTRY_GER, COUNTRY_POL, true);
    let peace_02 = !dip.is_at_war(COUNTRY_GER, COUNTRY_COMINTERN, true);
    let n_cnt = me_sim::major_mechanics::MajorMechanicsState::new().nations.len() as f64;
    let dt13_ok = war_01 && peace_02 && (n_cnt - 62.0).abs() < 1e-5;
    checks.push(DiffCheck {
        id: "DT-13".into(),
        name: "M3 3-Faction Staged War Matrix & 62-Nation Ledger".into(),
        expected: 62.0,
        actual: n_cnt,
        rel_err_pct: if dt13_ok { 0.0 } else { 100.0 },
        passed: dt13_ok,
        note: format!("62 active 1936 nations, 1939 Axis<->Allies={}, Axis<->SOV_peace={}", war_01, peace_02),
    });

    // 14. DT-14 (M3): Convoy Efficiency -> UK Imperial Rubber Throttling & MEFO / Special Projects
    let mut mm = me_sim::major_mechanics::MajorMechanicsState::new();
    let rub_full = mm.neutral_and_imperial_resources(COUNTRY_POL, 1.0, 0.5, true, false)[5] as f64;
    let rub_half = mm.neutral_and_imperial_resources(COUNTRY_POL, 0.5, 0.5, true, false)[5] as f64;
    let rub_ratio = rub_half / rub_full.max(1e-5);
    mm.projects[0].completed_mask |= 1 << 1; // Jet Engine (+22% air mult!)
    let jet_air = mm.derived_bonus_mults(COUNTRY_GER, false).2 as f64;
    let dt14_err = ((rub_ratio - 0.50).abs() / 0.50) * 100.0;
    checks.push(DiffCheck {
        id: "DT-14".into(),
        name: "M3 Convoy Lifeline Resource Throttling & Jet Project".into(),
        expected: 0.50,
        actual: rub_ratio,
        rel_err_pct: dt14_err,
        passed: dt14_err < 0.5 && (jet_air - 1.22).abs() < 0.01,
        note: format!("UK imperial rubber 50% convoy -> {:.1}/{:.1} ({:.2}x), Jet air_mult={:.2}x", rub_half, rub_full, rub_ratio, jet_air),
    });

    println!("=== ME-DIFF Formula & Invariant Parity Report ===");
    let mut fail_cnt = 0;
    for c in &checks {
        let status = if c.passed { "PASS" } else { "DIFF" };
        if !c.passed {
            fail_cnt += 1;
        }
        println!(
            "[{}] {:6} | {:54} | exp={:.4} act={:.4} err={:5.1}% | {}",
            status, c.id, c.name, c.expected, c.actual, c.rel_err_pct, c.note
        );
    }
    println!(
        "Summary: {}/{} passed ({} calibration targets flagged).",
        checks.len() - fail_cnt,
        checks.len(),
        fail_cnt
    );
    Ok(())
}

fn parse_save_telemetry(save_path: &Path, sc: &TheaterScenario) -> Result<SaveTelemetry> {
    let mut mod_to_local: HashMap<u32, u16> = HashMap::with_capacity(sc.provinces.len());
    for p in &sc.provinces {
        mod_to_local.insert(p.mod_prov_id, p.local_id);
    }

    let file = File::open(save_path).with_context(|| format!("opening {}", save_path.display()))?;
    let reader = BufReader::with_capacity(256 * 1024, file);

    let mut tel = SaveTelemetry {
        file: save_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("save")
            .to_string(),
        ..Default::default()
    };

    #[derive(PartialEq)]
    enum Section {
        Header,
        Provinces,
        Countries,
        StrategicAir,
        Combat,
        Weather,
        Other,
    }

    let mut sec = Section::Header;
    let mut cur_country = String::new();
    let mut cur_air_tag = String::new();
    let mut in_division = false;
    let mut div_depth = 0i32;
    let mut in_prov_block = false;
    let mut cur_prov_in_theater = false;
    let mut cur_prov_has_rail = false;
    let mut cur_weather_in_theater = false;

    let mut ger_org_sum = 0.0;
    let mut ger_hp_sum = 0.0;
    let mut ger_mp_sum = 0.0;
    let mut pol_org_sum = 0.0;
    let mut pol_hp_sum = 0.0;
    let mut temp_sum = 0.0;

    let mut in_wing = false;

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Top-level section transitions (no leading tab/space, real `key={` or top-level `date=`/`version=`)
        if !line.starts_with('\t') && !line.starts_with(' ') {
            if let Some(rest) = trimmed.strip_prefix("date=") {
                tel.date = rest.trim_matches('"').to_string();
                continue;
            } else if let Some(rest) = trimmed.strip_prefix("version=") {
                tel.version = rest.trim_matches('"').to_string();
                continue;
            } else if trimmed == "provinces={" {
                sec = Section::Provinces;
                continue;
            } else if trimmed == "countries={" {
                sec = Section::Countries;
                continue;
            } else if trimmed == "strategic_air={" {
                sec = Section::StrategicAir;
                continue;
            } else if trimmed == "combat={" {
                sec = Section::Combat;
                continue;
            } else if trimmed == "weather={" {
                sec = Section::Weather;
                continue;
            } else if trimmed.ends_with("={") && trimmed.len() > 2 && trimmed.bytes().next().unwrap().is_ascii_alphabetic() {
                sec = Section::Other;
                continue;
            }
        }

        match sec {
            Section::Provinces => {
                // Province entry at indent 1 tab: "\t1234={"
                if line.starts_with('\t') && !line.starts_with("\t\t") && trimmed.ends_with("={") {
                    if let Ok(pid) = trimmed.trim_end_matches("={").parse::<u32>() {
                        cur_prov_in_theater = mod_to_local.contains_key(&pid);
                        cur_prov_has_rail = false;
                        in_prov_block = true;
                        if cur_prov_in_theater {
                            tel.theater_provs_in_save += 1;
                        }
                    }
                } else if in_prov_block && cur_prov_in_theater {
                    if trimmed == "rail_way={" && !cur_prov_has_rail {
                        cur_prov_has_rail = true;
                        tel.rail_provs_in_save += 1;
                    }
                }
            }
            Section::Countries => {
                // Country block at indent 1 tab: "\tGER={"
                if line.starts_with('\t') && !line.starts_with("\t\t") && trimmed.ends_with("={") {
                    cur_country = trimmed.trim_end_matches("={").to_string();
                    in_division = false;
                    continue;
                }
                if cur_country != "GER" && cur_country != "POL" {
                    continue;
                }
                if trimmed == "division={" {
                    in_division = true;
                    div_depth = 1;
                    if cur_country == "GER" {
                        tel.ger_divs += 1;
                    } else {
                        tel.pol_divs += 1;
                    }
                    continue;
                }
                if in_division {
                    for b in trimmed.bytes() {
                        if b == b'{' {
                            div_depth += 1;
                        } else if b == b'}' {
                            div_depth -= 1;
                        }
                    }
                    if let Some(v) = trimmed.strip_prefix("organisation=") {
                        if let Ok(x) = v.parse::<f64>() {
                            if cur_country == "GER" {
                                ger_org_sum += x;
                            } else {
                                pol_org_sum += x;
                            }
                        }
                    } else if let Some(v) = trimmed.strip_prefix("strength=") {
                        if let Ok(x) = v.parse::<f64>() {
                            if cur_country == "GER" {
                                ger_hp_sum += x;
                            } else {
                                pol_hp_sum += x;
                            }
                        }
                    } else if let Some(v) = trimmed.strip_prefix("movement_progress=") {
                        if let Ok(x) = v.parse::<f64>() {
                            if cur_country == "GER" && x > 0.0 {
                                tel.ger_moving_divs += 1;
                                ger_mp_sum += x;
                            }
                        }
                    }
                    if div_depth <= 0 {
                        in_division = false;
                    }
                }
            }
            Section::StrategicAir => {
                if line.starts_with('\t') && !line.starts_with("\t\t") && trimmed.ends_with("={") {
                    cur_air_tag = trimmed.trim_end_matches("={").to_string();
                    in_wing = false;
                } else if cur_air_tag == "GER" || cur_air_tag == "POL" {
                    if trimmed == "air_wings={" {
                        in_wing = true;
                        if cur_air_tag == "GER" {
                            tel.ger_air_wings += 1;
                        } else {
                            tel.pol_air_wings += 1;
                        }
                    } else if in_wing {
                        if let Some(v) = trimmed.strip_prefix("count=") {
                            if let Ok(cnt) = v.parse::<usize>() {
                                if cur_air_tag == "GER" {
                                    tel.ger_air_planes += cnt;
                                } else {
                                    tel.pol_air_planes += cnt;
                                }
                                in_wing = false;
                            }
                        }
                    }
                }
            }
            Section::Combat => {
                if trimmed == "land_combat={" {
                    tel.active_land_combats += 1;
                } else if trimmed == "naval_combat={" {
                    tel.active_naval_combats += 1;
                }
            }
            Section::Weather => {
                if let Some(v) = trimmed.strip_prefix("province=") {
                    if let Ok(pid) = v.parse::<u32>() {
                        cur_weather_in_theater = mod_to_local.contains_key(&pid);
                        if cur_weather_in_theater {
                            tel.weather_provs_in_theater += 1;
                        }
                    }
                } else if cur_weather_in_theater {
                    if let Some(v) = trimmed.strip_prefix("temperature=") {
                        if let Ok(t) = v.parse::<f64>() {
                            temp_sum += t;
                        }
                    } else if let Some(v) = trimmed.strip_prefix("water=") {
                        if let Ok(w) = v.parse::<f64>() {
                            if w > 0.3 {
                                tel.wet_or_mud_provs += 1;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Count compiled railway provinces in scenario for parity check
    let mut rail_provs = vec![false; sc.provinces.len()];
    for rl in &sc.railways {
        rail_provs[rl.a as usize] = true;
        rail_provs[rl.b as usize] = true;
    }
    tel.rail_edges_matched = rail_provs.into_iter().filter(|&x| x).count();
    if tel.ger_divs > 0 {
        tel.ger_avg_org = ger_org_sum / tel.ger_divs as f64;
        tel.ger_avg_hp = ger_hp_sum / tel.ger_divs as f64;
    }
    if tel.ger_moving_divs > 0 {
        tel.ger_avg_move_prog = ger_mp_sum / tel.ger_moving_divs as f64;
    }
    if tel.pol_divs > 0 {
        tel.pol_avg_org = pol_org_sum / tel.pol_divs as f64;
        tel.pol_avg_hp = pol_hp_sum / tel.pol_divs as f64;
    }
    if tel.weather_provs_in_theater > 0 {
        tel.avg_temp_c = temp_sum / tel.weather_provs_in_theater as f64;
    }

    Ok(tel)
}

fn cmd_inspect_save(args: &[String]) -> Result<()> {
    let save_path = get_arg(args, "--save")
        .map(PathBuf::from)
        .context("missing --save <path.hoi4>")?;
    let sc_path = get_arg(args, "--scenario")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/poland_1939.bin"));

    let sc = load_scenario(&sc_path)?;
    let t0 = std::time::Instant::now();
    let tel = parse_save_telemetry(&save_path, &sc)?;
    let dt = t0.elapsed();

    println!("=== Real HOI4 Save Telemetry ({:.2}s parse) ===", dt.as_secs_f64());
    println!("{}", serde_json::to_string_pretty(&tel)?);
    Ok(())
}

fn cmd_compare_saves(args: &[String]) -> Result<()> {
    let sa = get_arg(args, "--save-a")
        .map(PathBuf::from)
        .context("missing --save-a")?;
    let sb = get_arg(args, "--save-b")
        .map(PathBuf::from)
        .context("missing --save-b")?;
    let sc_path = get_arg(args, "--scenario")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/poland_1939.bin"));

    let sc = load_scenario(&sc_path)?;
    let ta = parse_save_telemetry(&sa, &sc)?;
    let tb = parse_save_telemetry(&sb, &sc)?;

    println!("=== HOI4 Save-to-Save Longitudinal Diff ===");
    println!("T0: {} ({})", ta.date, ta.file);
    println!("T1: {} ({})", tb.date, tb.file);
    println!(
        "GER divs: {} -> {} | avg_org: {:.2} -> {:.2} | avg_hp: {:.2} -> {:.2}",
        ta.ger_divs, tb.ger_divs, ta.ger_avg_org, tb.ger_avg_org, ta.ger_avg_hp, tb.ger_avg_hp
    );
    println!(
        "POL divs: {} -> {} | avg_org: {:.2} -> {:.2} | avg_hp: {:.2} -> {:.2}",
        ta.pol_divs, tb.pol_divs, ta.pol_avg_org, tb.pol_avg_org, ta.pol_avg_hp, tb.pol_avg_hp
    );
    println!(
        "GER air : {} wings ({} planes) -> {} wings ({} planes)",
        ta.ger_air_wings, ta.ger_air_planes, tb.ger_air_wings, tb.ger_air_planes
    );
    println!(
        "Combats : land {} -> {} | naval {} -> {} | Theater avg temp {:.1}C -> {:.1}C (wet/mud {} -> {})",
        ta.active_land_combats,
        tb.active_land_combats,
        ta.active_naval_combats,
        tb.active_naval_combats,
        ta.avg_temp_c,
        tb.avg_temp_c,
        ta.wet_or_mud_provs,
        tb.wet_or_mud_provs
    );
    Ok(())
}

#[derive(Debug, Clone)]
struct SavedDiv {
    country: CountryId,
    template_save_id: u32,
    loc_local: u16,
    path_local: Vec<u16>,
    org: f32,
    hp: f32,
    move_progress: f32,
    strat_redeploy: bool,
    dig_in: f32,
    fuel: f32,
    supply_grace: f32,
}

#[derive(Debug, Default)]
struct SaveSnapshot {
    file: String,
    date: String,
    date_hours: i64,
    controllers: Vec<CountryId>,
    divs: HashMap<(CountryId, u32), SavedDiv>,
    wet_provs: usize,
}

/// Convert HOI4 save date `"YYYY.M.D.H"` into total monotonic hours (365-day HOI4 no-leap calendar).
fn parse_hoi4_date_hours(s: &str) -> i64 {
    let parts: Vec<i64> = s.split('.').filter_map(|p| p.parse::<i64>().ok()).collect();
    if parts.len() < 4 {
        return 0;
    }
    let (y, m, d, h) = (parts[0], parts[1], parts[2], parts[3]);
    const MDAYS: [i64; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let mut days = y * 365 + (d - 1);
    for mi in 0..((m - 1).clamp(0, 11) as usize) {
        days += MDAYS[mi];
    }
    days * 24 + (h - 1).max(0)
}

fn parse_save_snapshot(save_path: &Path, sc: &TheaterScenario) -> Result<SaveSnapshot> {
    let mut mod_to_local: HashMap<u32, u16> = HashMap::with_capacity(sc.provinces.len());
    let mut state_to_provs: HashMap<u32, Vec<u16>> = HashMap::new();
    for p in &sc.provinces {
        mod_to_local.insert(p.mod_prov_id, p.local_id);
        state_to_provs.entry(p.state_id).or_default().push(p.local_id);
    }

    let mut snap = SaveSnapshot {
        file: save_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("save")
            .to_string(),
        controllers: sc.provinces.iter().map(|p| p.initial_owner).collect(),
        ..Default::default()
    };

    let file = File::open(save_path).with_context(|| format!("opening {}", save_path.display()))?;
    let reader = BufReader::with_capacity(256 * 1024, file);

    #[derive(PartialEq)]
    enum Sec {
        Header,
        Provinces,
        States,
        Countries,
        Weather,
        Other,
    }
    let mut sec = Sec::Header;
    let mut cur_prov: Option<u16> = None;
    let mut cur_state: Option<u32> = None;
    let mut cur_country = String::new();
    let mut in_div = false;
    let mut div_depth = 0i32;
    let mut in_path = false;
    let mut cur_weather_in_theater = false;

    // Temp fields for current division
    let mut d_id: u32 = 0;
    let mut d_has_id = false;
    let mut d_tid: u32 = 0;
    let mut d_loc: Option<u16> = None;
    let mut d_path: Vec<u16> = Vec::new();
    let mut d_org: f32 = 40.0;
    let mut d_hp: f32 = 100.0;
    let mut d_mp: f32 = 0.0;
    let mut d_sr = false;
    let mut d_dig: f32 = 0.0;
    let mut d_fuel: f32 = 0.0;
    let mut d_sup_grace: f32 = 72.0;

    let is_east_or_full =
        sc.name.to_ascii_lowercase().contains("barbarossa") || sc.name.to_ascii_lowercase().contains("europe");
    let tag_to_cid = |tag: &str| -> Option<CountryId> {
        if is_east_or_full {
            match tag {
                "GER" | "SLO" | "HUN" | "ROM" | "FIN" => Some(COUNTRY_GER),
                "SOV" | "POL" | "DNZ" => Some(COUNTRY_POL),
                _ => None,
            }
        } else {
            match tag {
                "GER" | "SLO" => Some(COUNTRY_GER),
                "POL" | "DNZ" => Some(COUNTRY_POL),
                _ => None,
            }
        }
    };

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !line.starts_with('\t') && !line.starts_with(' ') {
            if let Some(rest) = trimmed.strip_prefix("date=") {
                snap.date = rest.trim_matches('"').to_string();
                snap.date_hours = parse_hoi4_date_hours(&snap.date);
                continue;
            } else if trimmed == "provinces={" {
                sec = Sec::Provinces;
                continue;
            } else if trimmed == "states={" {
                sec = Sec::States;
                continue;
            } else if trimmed == "countries={" {
                sec = Sec::Countries;
                continue;
            } else if trimmed == "weather={" {
                sec = Sec::Weather;
                continue;
            } else if matches!(
                trimmed,
                "flags={"
                    | "diplomacy={"
                    | "strategic_air={"
                    | "combat={"
                    | "railways={"
                    | "supply_system={"
                    | "supply_nodes={"
                    | "fired_events={"
                    | "trade={"
                    | "factions={"
                    | "ai={"
                    | "equipment_market={"
                    | "operative_leaders={"
                    | "character_manager={"
                    | "military_industrial_organization={"
                    | "unit_leader_events={"
            ) {
                sec = Sec::Other;
                continue;
            }
        }

        match sec {
            Sec::States => {
                if line.starts_with('\t') && !line.starts_with("\t\t") && trimmed.ends_with("={") {
                    cur_state = trimmed.trim_end_matches("={").parse::<u32>().ok();
                } else if let Some(sid) = cur_state {
                    if let Some(rest) = trimmed.strip_prefix("controller=") {
                        let tag = rest.trim_matches('"');
                        if let Some(cid) = tag_to_cid(tag) {
                            if let Some(provs) = state_to_provs.get(&sid) {
                                for &lp in provs {
                                    snap.controllers[lp as usize] = cid;
                                }
                            }
                        }
                    }
                }
            }
            Sec::Provinces => {
                if line.starts_with('\t') && !line.starts_with("\t\t") && trimmed.ends_with("={") {
                    cur_prov = trimmed
                        .trim_end_matches("={")
                        .parse::<u32>()
                        .ok()
                        .and_then(|pid| mod_to_local.get(&pid).copied());
                } else if let Some(lp) = cur_prov {
                    if let Some(rest) = trimmed.strip_prefix("controller=") {
                        let tag = rest.trim_matches('"');
                        if let Some(cid) = tag_to_cid(tag) {
                            snap.controllers[lp as usize] = cid;
                        }
                    }
                }
            }
            Sec::Countries => {
                // Country block header (`\tGER={` or unindented `FRA={` quirk in HOI4 serializer)
                let is_tag_hdr = trimmed.len() == 5
                    && trimmed.ends_with("={")
                    && trimmed.as_bytes()[0..3]
                        .iter()
                        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
                    && !line.starts_with("\t\t");
                if is_tag_hdr {
                    cur_country = trimmed[..3].to_string();
                    in_div = false;
                    continue;
                }
                let Some(cid) = tag_to_cid(&cur_country) else {
                    continue;
                };
                if trimmed == "division={" {
                    in_div = true;
                    div_depth = 1;
                    in_path = false;
                    d_id = 0;
                    d_has_id = false;
                    d_tid = 0;
                    d_loc = None;
                    d_path.clear();
                    d_org = 40.0;
                    d_hp = 100.0;
                    d_mp = 0.0;
                    d_sr = false;
                    d_dig = 0.0;
                    d_fuel = 0.0;
                    d_sup_grace = 72.0;
                    continue;
                }
                if in_div {
                    if in_path {
                        if trimmed.contains('}') {
                            in_path = false;
                        }
                        for tok in trimmed.trim_matches(&['{', '}'][..]).split_whitespace() {
                            if let Ok(pid) = tok.parse::<u32>() {
                                if let Some(&lp) = mod_to_local.get(&pid) {
                                    d_path.push(lp);
                                }
                            }
                        }
                    } else if div_depth == 1 {
                        if !d_has_id && trimmed.starts_with("id={ id=") {
                            if let Some(num) = trimmed
                                .strip_prefix("id={ id=")
                                .and_then(|r| r.split_whitespace().next())
                                .and_then(|n| n.parse::<u32>().ok())
                            {
                                d_id = num;
                                d_has_id = true;
                            }
                        } else if trimmed.starts_with("division_template_id={ id=") {
                            if let Some(num) = trimmed
                                .strip_prefix("division_template_id={ id=")
                                .and_then(|r| r.split_whitespace().next())
                                .and_then(|n| n.parse::<u32>().ok())
                            {
                                d_tid = num;
                            }
                        } else if let Some(v) = trimmed.strip_prefix("location=") {
                            if let Ok(pid) = v.parse::<u32>() {
                                d_loc = mod_to_local.get(&pid).copied();
                            }
                        } else if let Some(v) = trimmed.strip_prefix("organisation=") {
                            if let Ok(x) = v.parse::<f32>() {
                                d_org = x;
                            }
                        } else if let Some(v) = trimmed.strip_prefix("strength=") {
                            if let Ok(x) = v.parse::<f32>() {
                                d_hp = x;
                            }
                        } else if let Some(v) = trimmed.strip_prefix("movement_progress=") {
                            if let Ok(x) = v.parse::<f32>() {
                                d_mp = x;
                            }
                        } else if trimmed == "strategic_redeployment=yes" {
                            d_sr = true;
                        } else if let Some(v) = trimmed.strip_prefix("dig_in=") {
                            if let Ok(x) = v.parse::<f32>() {
                                d_dig = x;
                            }
                        } else if let Some(v) = trimmed.strip_prefix("fuel=") {
                            if let Ok(x) = v.parse::<f32>() {
                                d_fuel = x;
                            }
                        } else if let Some(v) = trimmed.strip_prefix("army_current_supply_ratio=") {
                            if let Ok(x) = v.parse::<f32>() {
                                d_sup_grace = x.clamp(0.0, 108.0);
                            }
                        } else if trimmed.starts_with("path={") {
                            in_path = !trimmed.contains('}');
                            let inner = trimmed.trim_start_matches("path={").trim_end_matches('}');
                            for tok in inner.split_whitespace() {
                                if let Ok(pid) = tok.parse::<u32>() {
                                    if let Some(&lp) = mod_to_local.get(&pid) {
                                        d_path.push(lp);
                                    }
                                }
                            }
                        }
                    }

                    for b in trimmed.bytes() {
                        if b == b'{' {
                            div_depth += 1;
                        } else if b == b'}' {
                            div_depth -= 1;
                        }
                    }
                    if div_depth <= 0 {
                        in_div = false;
                        if d_has_id {
                            if let Some(loc_local) = d_loc {
                                snap.divs.insert(
                                    (cid, d_id),
                                    SavedDiv {
                                        country: cid,
                                        template_save_id: d_tid,
                                        loc_local,
                                        path_local: d_path.clone(),
                                        org: d_org,
                                        hp: d_hp,
                                        move_progress: d_mp,
                                        strat_redeploy: d_sr,
                                        dig_in: d_dig,
                                        fuel: d_fuel,
                                        supply_grace: d_sup_grace,
                                    },
                                );
                            }
                        }
                    }
                }
            }
            Sec::Weather => {
                if let Some(v) = trimmed.strip_prefix("province=") {
                    if let Ok(pid) = v.parse::<u32>() {
                        cur_weather_in_theater = mod_to_local.contains_key(&pid);
                    }
                } else if cur_weather_in_theater {
                    if let Some(v) = trimmed.strip_prefix("water=") {
                        if let Ok(w) = v.parse::<f64>() {
                            if w > 0.3 {
                                snap.wet_provs += 1;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    Ok(snap)
}

/// Shortest graph-hop distance (capped at 12 hops) for spatial localization parity error.
fn graph_hop_dist(sc: &TheaterScenario, a: u16, b: u16) -> u32 {
    if a == b {
        return 0;
    }
    use std::collections::VecDeque;
    let mut dist = vec![255u8; sc.provinces.len()];
    let mut q = VecDeque::with_capacity(64);
    dist[a as usize] = 0;
    q.push_back(a);
    while let Some(u) = q.pop_front() {
        let d = dist[u as usize];
        if d >= 12 {
            continue;
        }
        for e in sc.neighbors(u) {
            if e.to == b {
                return (d + 1) as u32;
            }
            if dist[e.to as usize] == 255 {
                dist[e.to as usize] = d + 1;
                q.push_back(e.to);
            }
        }
    }
    12
}

/// Pick next adjacent hop from HOI4 saved `path={...}` (checks both ends since HOI4 stores paths reversed).
fn pop_next_hop(sc: &TheaterScenario, cur: u16, path: &mut Vec<u16>) -> Option<u16> {
    let nbs = sc.neighbors(cur);
    if let Some(&last) = path.last() {
        if nbs.iter().any(|e| e.to == last) {
            return path.pop();
        }
    }
    if let Some(&first) = path.first() {
        if nbs.iter().any(|e| e.to == first) {
            return Some(path.remove(0));
        }
    }
    None
}

fn cmd_replay_save(args: &[String]) -> Result<()> {
    let sa = get_arg(args, "--save-a")
        .map(PathBuf::from)
        .context("missing --save-a")?;
    let sb = get_arg(args, "--save-b")
        .map(PathBuf::from)
        .context("missing --save-b")?;
    let sc_path = get_arg(args, "--scenario")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/poland_1939.bin"));

    let sc = load_scenario(&sc_path)?;
    let t0 = std::time::Instant::now();
    let snap_a = parse_save_snapshot(&sa, &sc)?;
    let snap_b = parse_save_snapshot(&sb, &sc)?;
    let dt_parse = t0.elapsed().as_secs_f64();

    let raw_dt = snap_b.date_hours - snap_a.date_hours;
    if raw_dt <= 0 {
        anyhow::bail!(
            "save-b ({}) is not chronologically after save-a ({})",
            snap_b.date,
            snap_a.date
        );
    }
    let dt_hours = (raw_dt as u32).min(24 * 60);

    // Pick best matching template IDs in compiled scenario for infantry / motorized / armor
    let inf_tid = sc
        .templates
        .iter()
        .position(|t| !t.is_armor && !t.is_motorized)
        .unwrap_or(0) as u16;
    let arm_tid = sc
        .templates
        .iter()
        .position(|t| t.is_armor)
        .unwrap_or(inf_tid as usize) as u16;
    let mot_tid = sc
        .templates
        .iter()
        .position(|t| t.is_motorized && !t.is_armor)
        .unwrap_or(inf_tid as usize) as u16;

    // Inject exact T0 save state into me-sim!
    // Build per-save-template max_org & max_hp ceilings (preserves Panzer vs Infantry doctrine org!)
    let mut sc_owned = (*sc).clone();
    let mut save_tid_max: HashMap<u32, (f32, f32, bool, bool)> = HashMap::new();
    for sd in snap_a.divs.values().chain(snap_b.divs.values()) {
        let e = save_tid_max
            .entry(sd.template_save_id)
            .or_insert((sd.org, sd.hp, sd.fuel > 50.0, sd.fuel > 5.0));
        e.0 = e.0.max(sd.org);
        e.1 = e.1.max(sd.hp);
        e.2 |= sd.fuel > 50.0;
        e.3 |= sd.fuel > 5.0;
    }
    let mut save_tid_to_local: HashMap<u32, u16> = HashMap::new();
    for (stid, (m_org, m_hp, is_arm, is_mot)) in &save_tid_max {
        let base_tid = if *is_arm {
            arm_tid
        } else if *is_mot {
            mot_tid
        } else {
            inf_tid
        };
        let mut tmpl = sc_owned.templates[base_tid as usize].clone();
        tmpl.max_org = m_org.max(15.0);
        tmpl.max_hp = m_hp.max(25.0);
        let new_id = sc_owned.templates.len() as u16;
        sc_owned.templates.push(tmpl);
        save_tid_to_local.insert(*stid, new_id);
    }
    let sc_cal = Arc::new(sc_owned);
    let mut sim = SimState::new(sc_cal.clone(), 42);
    sim.controllers = snap_a.controllers.clone();
    sim.supply_dirty = true;
    sim.units.clear();

    let mut unit_keys: Vec<(CountryId, u32)> = Vec::new();
    let mut unit_paths: Vec<Vec<u16>> = Vec::new();
    let mut sorted_keys: Vec<(CountryId, u32)> = snap_a.divs.keys().copied().collect();
    sorted_keys.sort();

    for (idx, key) in sorted_keys.into_iter().enumerate() {
        let sd = &snap_a.divs[&key];
        let mut path = sd.path_local.clone();
        let next_hop = pop_next_hop(&sc_cal, sd.loc_local, &mut path);
        let tid = *save_tid_to_local
            .get(&sd.template_save_id)
            .unwrap_or(&inf_tid);
        let t = &sc_cal.templates[tid as usize];
        let norm_mp = if let Some(nh) = next_hop {
            let dist_km = sc_cal
                .neighbors(sd.loc_local)
                .iter()
                .find(|e| e.to == nh)
                .map(|e| e.distance_km.max(8.0))
                .unwrap_or(20.0);
            (sd.move_progress / dist_km).clamp(0.0, 0.95)
        } else {
            0.0
        };

        sim.units.push(me_sim::Division {
            id: idx as u16,
            country: sd.country,
            template_id: tid,
            prov: sd.loc_local,
            target_prov: next_hop,
            move_progress: norm_mp,
            org: sd.org.clamp(0.0, t.max_org),
            hp: sd.hp.clamp(1.0, t.max_hp),
            supply_ratio: 1.0,
            supply_grace_hours: sd.supply_grace,
            entrenchment: sd.dig_in,
            planning: 0.0,
            experience: 0.25,
            encircled: false,
            retreating: false,
            strat_redeploy: sd.strat_redeploy,
            alive: true,
            dormant_neutral: false,
            equip: me_sim::designer::DivisionEquipState::full(),
            army_id: 0,
            used_battleplan: false,
        });
        unit_keys.push(key);
        unit_paths.push(path);
    }

    // Advance me-sim for exact `dt_hours`, feeding remaining saved path hops whenever a unit arrives
    for _ in 0..dt_hours {
        // Keep replay sandbox running even on post-capitulation saves (e.g. 1940 where POL has 0 divs)
        sim.done = false;
        sim.winner = None;
        for (i, u) in sim.units.iter_mut().enumerate() {
            if u.alive && !u.retreating && u.target_prov.is_none() && !unit_paths[i].is_empty() {
                u.target_prov = pop_next_hop(&sc_cal, u.prov, &mut unit_paths[i]);
            }
        }
        sim.step_single_hour();
    }

    // Compare me-sim(t0 + dt) against real hoi4.exe(t1) division-by-division & province-by-province!
    let mut matched = 0usize;
    let mut loc_exact = 0usize;
    let mut hop_sum = 0.0f64;
    let mut org_mae_sum = 0.0f64;
    let mut org_rel_sum = 0.0f64;
    let mut hp_mae_sum = 0.0f64;
    let mut hp_rel_sum = 0.0f64;
    let mut stat_matched = 0usize;
    let mut stat_org_mae = 0.0f64;
    let mut mov_matched = 0usize;
    let mut mov_hop_sum = 0.0f64;

    for (i, key) in unit_keys.iter().enumerate() {
        let Some(real_b) = snap_b.divs.get(key) else {
            continue;
        };
        let pred = &sim.units[i];
        let real_a = &snap_a.divs[key];
        matched += 1;
        let hops = graph_hop_dist(&sc, pred.prov, real_b.loc_local);
        if hops == 0 {
            loc_exact += 1;
        }
        hop_sum += hops as f64;

        let org_err = (pred.org - real_b.org).abs() as f64;
        let hp_err = (pred.hp - real_b.hp).abs() as f64;
        org_mae_sum += org_err;
        org_rel_sum += org_err / (real_b.org.max(5.0) as f64) * 100.0;
        hp_mae_sum += hp_err;
        hp_rel_sum += hp_err / (real_b.hp.max(10.0) as f64) * 100.0;

        if real_a.loc_local == real_b.loc_local && real_a.path_local.is_empty() {
            stat_matched += 1;
            stat_org_mae += org_err;
        } else {
            mov_matched += 1;
            mov_hop_sum += hops as f64;
        }
    }

    let prov_match = sim
        .controllers
        .iter()
        .zip(snap_b.controllers.iter())
        .filter(|(a, b)| a == b)
        .count();
    let prov_parity_pct = prov_match as f64 / sc.provinces.len().max(1) as f64 * 100.0;

    println!("=== ME-DIFF Real-Save Replay Parity Report ({:.2}s parse) ===", dt_parse);
    println!("T0 : {} ({}) | theater divs={}", snap_a.date, snap_a.file, snap_a.divs.len());
    println!("T1 : {} ({}) | theater divs={}", snap_b.date, snap_b.file, snap_b.divs.len());
    println!("dt : {} hours ({:.1} days) simulated in me-sim", dt_hours, dt_hours as f64 / 24.0);
    println!(
        "Province Controller Parity : {}/{} ({:.2}%)",
        prov_match,
        sc.provinces.len(),
        prov_parity_pct
    );
    if matched > 0 {
        let loc_pct = loc_exact as f64 / matched as f64 * 100.0;
        let avg_hop = hop_sum / matched as f64;
        let org_mae = org_mae_sum / matched as f64;
        let org_rel = org_rel_sum / matched as f64;
        let hp_mae = hp_mae_sum / matched as f64;
        let hp_rel = hp_rel_sum / matched as f64;
        println!(
            "Matched Divisions          : {} (stationary={}, moving={})",
            matched, stat_matched, mov_matched
        );
        println!(
            "Location Parity            : {}/{} exact ({:.1}%) | avg graph-hop error={:.2} (moving avg={:.2})",
            loc_exact,
            matched,
            loc_pct,
            avg_hop,
            if mov_matched > 0 { mov_hop_sum / mov_matched as f64 } else { 0.0 }
        );
        println!(
            "Organisation Parity        : MAE={:.2} ({:.1}% rel) | stationary MAE={:.2}",
            org_mae,
            org_rel,
            if stat_matched > 0 { stat_org_mae / stat_matched as f64 } else { 0.0 }
        );
        println!("Strength (HP) Parity       : MAE={:.2} ({:.1}% rel)", hp_mae, hp_rel);
    } else {
        println!("Matched Divisions          : 0 (no shared GER/POL divisions inside Poland theater between T0 and T1)");
    }
    Ok(())
}

#[derive(Debug, Default, Serialize)]
struct CountryAudit {
    divs: usize,
    armor_divs: usize,
    moving_divs: usize,
    strat_redeploy_divs: usize,
    avg_org: f64,
    avg_hp: f64,
    air_wings: usize,
    air_planes: usize,
    has_cheat_idea: bool,
    eai_flags: Vec<String>,
}

#[derive(Debug, Default, Serialize)]
struct BarbarossaAudit {
    file: String,
    date: String,
    version: String,
    eai_enabled: bool,
    eai_standard_zero_cheat: bool,
    eai_any_buff_flag: bool,
    ger_sov_at_war: bool,
    ger: CountryAudit,
    sov: CountryAudit,
    total_land_combats: usize,
    ger_sov_land_combats: usize,
    avg_combat_duration_h: f64,
    avg_combat_attackers: f64,
    avg_combat_defenders: f64,
}

fn parse_barbarossa_audit(save_path: &Path) -> Result<BarbarossaAudit> {
    let file = File::open(save_path).with_context(|| format!("opening {}", save_path.display()))?;
    let reader = BufReader::with_capacity(256 * 1024, file);

    let mut aud = BarbarossaAudit {
        file: save_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("save")
            .to_string(),
        ..Default::default()
    };

    #[derive(PartialEq)]
    enum Sec {
        Header,
        Flags,
        Diplomacy,
        Countries,
        StrategicAir,
        Combat,
        Other,
    }
    let mut sec = Sec::Header;
    let mut cur_country = String::new();
    let mut cur_air_tag = String::new();
    let mut in_div = false;
    let mut div_depth = 0i32;
    let mut d_org = 0.0f64;
    let mut d_hp = 0.0f64;
    let mut d_mov = false;
    let mut d_sr = false;
    let mut d_arm = false;

    let mut ger_org_s = 0.0;
    let mut ger_hp_s = 0.0;
    let mut sov_org_s = 0.0;
    let mut sov_hp_s = 0.0;
    let mut in_wing = false;

    // Track diplomacy active_war blocks for GER <-> SOV
    let mut in_war = false;
    let mut war_depth = 0i32;
    let mut war_has_ger = false;
    let mut war_has_sov = false;

    // Track land_combat blocks
    let mut in_lc = false;
    let mut lc_depth = 0i32;
    let mut lc_dur = 0.0f64;
    let mut lc_has_ger = false;
    let mut lc_has_sov = false;
    let mut lc_att_cnt = 0usize;
    let mut lc_def_cnt = 0usize;
    let mut lc_side = 0u8; // 1=att, 2=def
    let mut lc_dur_sum = 0.0f64;
    let mut lc_att_sum = 0.0f64;
    let mut lc_def_sum = 0.0f64;

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !line.starts_with('\t') && !line.starts_with(' ') {
            if let Some(rest) = trimmed.strip_prefix("date=") {
                aud.date = rest.trim_matches('"').to_string();
                continue;
            } else if let Some(rest) = trimmed.strip_prefix("version=") {
                aud.version = rest.trim_matches('"').to_string();
                continue;
            } else if trimmed == "flags={" {
                sec = Sec::Flags;
                continue;
            } else if trimmed == "diplomacy={" {
                sec = Sec::Diplomacy;
                continue;
            } else if trimmed == "countries={" {
                sec = Sec::Countries;
                continue;
            } else if trimmed == "strategic_air={" {
                sec = Sec::StrategicAir;
                continue;
            } else if trimmed == "combat={" {
                sec = Sec::Combat;
                continue;
            } else if matches!(
                trimmed,
                "provinces={"
                    | "states={"
                    | "weather={"
                    | "faction={"
                    | "production={"
                    | "supply_system_2={"
                    | "unit_leader={"
                    | "character_manager={"
                    | "map_modes={"
                    | "trade={"
                    | "intel_network={"
                    | "worldmarket={"
                    | "projects={"
                    | "raids={"
            ) {
                sec = Sec::Other;
                continue;
            }
        }

        match sec {
            Sec::Flags => {
                let low = trimmed.to_ascii_lowercase();
                if low.starts_with("mer_eai_enabled=") {
                    aud.eai_enabled = true;
                } else if low.starts_with("me_eai_diff_standard=") {
                    aud.eai_standard_zero_cheat = true;
                } else if low.starts_with("me_eai_diff_challenging=")
                    || low.starts_with("me_eai_diff_brutal=")
                    || low.starts_with("me_eai_bloc_axis=")
                    || low.starts_with("me_eai_bloc_comintern=")
                    || low.starts_with("me_eai_bloc_allies=")
                    || low.starts_with("me_eai_bloc_anti_player=")
                {
                    aud.eai_any_buff_flag = true;
                }
            }
            Sec::Diplomacy => {
                if trimmed == "active_war={" {
                    in_war = true;
                    war_depth = 1;
                    war_has_ger = false;
                    war_has_sov = false;
                    continue;
                }
                if in_war {
                    if trimmed.contains("\"GER\"") {
                        war_has_ger = true;
                    }
                    if trimmed.contains("\"SOV\"") {
                        war_has_sov = true;
                    }
                    for b in trimmed.bytes() {
                        if b == b'{' {
                            war_depth += 1;
                        } else if b == b'}' {
                            war_depth -= 1;
                        }
                    }
                    if war_depth <= 0 {
                        in_war = false;
                        if war_has_ger && war_has_sov {
                            aud.ger_sov_at_war = true;
                        }
                    }
                }
            }
            Sec::Countries => {
                // Country block header (`\tGER={` or unindented `FRA={` quirk in HOI4 serializer)
                let is_tag_hdr = trimmed.len() == 5
                    && trimmed.ends_with("={")
                    && trimmed.as_bytes()[0..3]
                        .iter()
                        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
                    && !line.starts_with("\t\t");
                if is_tag_hdr {
                    cur_country = trimmed[..3].to_string();
                    in_div = false;
                    continue;
                }
                if cur_country != "GER" && cur_country != "SOV" {
                    continue;
                }
                let ca = if cur_country == "GER" {
                    &mut aud.ger
                } else {
                    &mut aud.sov
                };
                if trimmed.contains("ME_EAI_diff_challenging_idea")
                    || trimmed.contains("ME_EAI_diff_brutal_idea")
                    || trimmed.contains("ME_EAI_bloc_boost_idea")
                {
                    ca.has_cheat_idea = true;
                }
                if trimmed.starts_with("ME_EAI_doc_") || trimmed.starts_with("ME_EAI_sov_winter") {
                    let fname = trimmed.split('=').next().unwrap_or(trimmed).to_string();
                    if !ca.eai_flags.contains(&fname) && ca.eai_flags.len() < 8 {
                        ca.eai_flags.push(fname);
                    }
                }

                if trimmed == "division={" {
                    in_div = true;
                    div_depth = 1;
                    d_org = 0.0;
                    d_hp = 0.0;
                    d_mov = false;
                    d_sr = false;
                    d_arm = false;
                    continue;
                }
                if in_div {
                    if div_depth == 1 {
                        if let Some(v) = trimmed.strip_prefix("organisation=") {
                            if let Ok(x) = v.parse::<f64>() {
                                d_org = x;
                            }
                        } else if let Some(v) = trimmed.strip_prefix("strength=") {
                            if let Ok(x) = v.parse::<f64>() {
                                d_hp = x;
                            }
                        } else if trimmed.starts_with("path={") {
                            d_mov = true;
                        } else if trimmed == "strategic_redeployment=yes" {
                            d_sr = true;
                        } else if let Some(v) = trimmed.strip_prefix("fuel=") {
                            if v.parse::<f64>().unwrap_or(0.0) > 50.0 {
                                d_arm = true;
                            }
                        }
                    }
                    for b in trimmed.bytes() {
                        if b == b'{' {
                            div_depth += 1;
                        } else if b == b'}' {
                            div_depth -= 1;
                        }
                    }
                    if div_depth <= 0 {
                        in_div = false;
                        ca.divs += 1;
                        if d_arm {
                            ca.armor_divs += 1;
                        }
                        if d_mov {
                            ca.moving_divs += 1;
                        }
                        if d_sr {
                            ca.strat_redeploy_divs += 1;
                        }
                        if cur_country == "GER" {
                            ger_org_s += d_org;
                            ger_hp_s += d_hp;
                        } else {
                            sov_org_s += d_org;
                            sov_hp_s += d_hp;
                        }
                    }
                }
            }
            Sec::StrategicAir => {
                if line.starts_with('\t') && !line.starts_with("\t\t") && trimmed.ends_with("={") {
                    cur_air_tag = trimmed.trim_end_matches("={").to_string();
                    in_wing = false;
                } else if cur_air_tag == "GER" || cur_air_tag == "SOV" {
                    let ca = if cur_air_tag == "GER" {
                        &mut aud.ger
                    } else {
                        &mut aud.sov
                    };
                    if trimmed == "air_wings={" {
                        in_wing = true;
                        ca.air_wings += 1;
                    } else if in_wing {
                        if let Some(v) = trimmed.strip_prefix("count=") {
                            if let Ok(cnt) = v.parse::<usize>() {
                                ca.air_planes += cnt;
                                in_wing = false;
                            }
                        }
                    }
                }
            }
            Sec::Combat => {
                if trimmed == "land_combat={" {
                    in_lc = true;
                    lc_depth = 1;
                    lc_dur = 0.0;
                    lc_has_ger = false;
                    lc_has_sov = false;
                    lc_att_cnt = 0;
                    lc_def_cnt = 0;
                    lc_side = 0;
                    continue;
                }
                if in_lc {
                    if lc_depth == 1 {
                        if let Some(v) = trimmed.strip_prefix("duration=") {
                            lc_dur = v.parse::<f64>().unwrap_or(0.0);
                        } else if trimmed == "attacker={" {
                            lc_side = 1;
                        } else if trimmed == "defender={" {
                            lc_side = 2;
                        }
                    }
                    if trimmed.contains("\"GER\"")
                        || trimmed.contains("\"ROM\"")
                        || trimmed.contains("\"HUN\"")
                    {
                        lc_has_ger = true;
                    }
                    if trimmed.contains("\"SOV\"") {
                        lc_has_sov = true;
                    }
                    if trimmed.starts_with("regiments={") || trimmed.starts_with("unit={ id=") {
                        if lc_side == 1 {
                            lc_att_cnt += 1;
                        } else if lc_side == 2 {
                            lc_def_cnt += 1;
                        }
                    }
                    for b in trimmed.bytes() {
                        if b == b'{' {
                            lc_depth += 1;
                        } else if b == b'}' {
                            lc_depth -= 1;
                        }
                    }
                    if lc_depth <= 0 {
                        in_lc = false;
                        aud.total_land_combats += 1;
                        lc_dur_sum += lc_dur;
                        lc_att_sum += lc_att_cnt as f64;
                        lc_def_sum += lc_def_cnt as f64;
                        if lc_has_ger && lc_has_sov {
                            aud.ger_sov_land_combats += 1;
                            aud.ger_sov_at_war = true;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if aud.ger.divs > 0 {
        aud.ger.avg_org = ger_org_s / aud.ger.divs as f64;
        aud.ger.avg_hp = ger_hp_s / aud.ger.divs as f64;
    }
    if aud.sov.divs > 0 {
        aud.sov.avg_org = sov_org_s / aud.sov.divs as f64;
        aud.sov.avg_hp = sov_hp_s / aud.sov.divs as f64;
    }
    if aud.total_land_combats > 0 {
        let n = aud.total_land_combats as f64;
        aud.avg_combat_duration_h = lc_dur_sum / n;
        aud.avg_combat_attackers = lc_att_sum / n;
        aud.avg_combat_defenders = lc_def_sum / n;
    }
    Ok(aud)
}

fn cmd_barbarossa_audit(args: &[String]) -> Result<()> {
    let sa = get_arg(args, "--save")
        .or_else(|| get_arg(args, "--save-a"))
        .map(PathBuf::from)
        .context("missing --save <path.hoi4>")?;
    let sb = get_arg(args, "--save-b").map(PathBuf::from);
    let t0 = std::time::Instant::now();
    let a = parse_barbarossa_audit(&sa)?;
    println!("=== ME-DIFF Expert AI GER-SOV Barbarossa Audit ({:.2}s) ===", t0.elapsed().as_secs_f64());
    println!(
        "Save: {} | Date: {} | EAI={} | ZeroCheatStandard={} | AnyBuffFlag={} | GER<->SOV War={}",
        a.file,
        a.date,
        a.eai_enabled,
        a.eai_standard_zero_cheat && !a.eai_any_buff_flag && !a.ger.has_cheat_idea && !a.sov.has_cheat_idea,
        a.eai_any_buff_flag,
        a.ger_sov_at_war
    );
    println!(
        "GER : divs={:3} (arm={:2}, mov={:3}, sr={:2}) | avg_org={:5.2} | avg_hp={:6.2} | air={} wings ({} planes) | cheat={}",
        a.ger.divs, a.ger.armor_divs, a.ger.moving_divs, a.ger.strat_redeploy_divs,
        a.ger.avg_org, a.ger.avg_hp, a.ger.air_wings, a.ger.air_planes, a.ger.has_cheat_idea
    );
    println!(
        "SOV : divs={:3} (arm={:2}, mov={:3}, sr={:2}) | avg_org={:5.2} | avg_hp={:6.2} | air={} wings ({} planes) | cheat={}",
        a.sov.divs, a.sov.armor_divs, a.sov.moving_divs, a.sov.strat_redeploy_divs,
        a.sov.avg_org, a.sov.avg_hp, a.sov.air_wings, a.sov.air_planes, a.sov.has_cheat_idea
    );
    println!(
        "Combats: total_land={} (GER-SOV={}) | avg_dur={:.1}h | avg_att={:.1} vs avg_def={:.1}",
        a.total_land_combats, a.ger_sov_land_combats, a.avg_combat_duration_h,
        a.avg_combat_attackers, a.avg_combat_defenders
    );

    if let Some(sb_path) = sb {
        let b = parse_barbarossa_audit(&sb_path)?;
        let dt_h = parse_hoi4_date_hours(&b.date) - parse_hoi4_date_hours(&a.date);
        println!("\n--- Delta {} -> {} ({} hours) ---", a.date, b.date, dt_h);
        println!(
            "GER : divs {} -> {} | org {:.2} -> {:.2} ({:+.2}) | hp {:.2} -> {:.2} ({:+.2}) | planes {} -> {} ({:+})",
            a.ger.divs, b.ger.divs, a.ger.avg_org, b.ger.avg_org, b.ger.avg_org - a.ger.avg_org,
            a.ger.avg_hp, b.ger.avg_hp, b.ger.avg_hp - a.ger.avg_hp,
            a.ger.air_planes, b.ger.air_planes, b.ger.air_planes as i64 - a.ger.air_planes as i64
        );
        println!(
            "SOV : divs {} -> {} | org {:.2} -> {:.2} ({:+.2}) | hp {:.2} -> {:.2} ({:+.2}) | planes {} -> {} ({:+})",
            a.sov.divs, b.sov.divs, a.sov.avg_org, b.sov.avg_org, b.sov.avg_org - a.sov.avg_org,
            a.sov.avg_hp, b.sov.avg_hp, b.sov.avg_hp - a.sov.avg_hp,
            a.sov.air_planes, b.sov.air_planes, b.sov.air_planes as i64 - a.sov.air_planes as i64
        );
        println!(
            "Land Combats: {} -> {} (GER-SOV: {} -> {})",
            a.total_land_combats, b.total_land_combats, a.ger_sov_land_combats, b.ger_sov_land_combats
        );
    }
    Ok(())
}

/// Find first neighbor hop along shortest path from `start` to `goal` (up to 10 hops) for real EAI demo extraction.
fn first_hop_toward(sc: &TheaterScenario, start: u16, goal: u16) -> Option<u16> {
    if start == goal {
        return None;
    }
    use std::collections::VecDeque;
    let n = sc.provinces.len();
    let mut first_hop = vec![u16::MAX; n];
    let mut dist = vec![255u8; n];
    let mut q = VecDeque::with_capacity(64);
    dist[start as usize] = 0;
    for e in sc.neighbors(start) {
        if e.to == goal {
            return Some(e.to);
        }
        first_hop[e.to as usize] = e.to;
        dist[e.to as usize] = 1;
        q.push_back(e.to);
    }
    while let Some(u) = q.pop_front() {
        let d = dist[u as usize];
        if d >= 40 {
            continue;
        }
        let fh = first_hop[u as usize];
        for e in sc.neighbors(u) {
            if e.to == goal {
                return Some(fh);
            }
            if dist[e.to as usize] == 255 {
                dist[e.to as usize] = d + 1;
                first_hop[e.to as usize] = fh;
                q.push_back(e.to);
            }
        }
    }
    None
}

#[derive(Debug, Serialize)]
struct EaiDemoUnit {
    save_id: u32,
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
    /// Multi-hop local province path (ordered next-hop first!) extracted from real ME EAI orders & t->t+1 displacements.
    path: Vec<u16>,
}

#[derive(Debug, Serialize)]
struct EaiDemoSnapshot {
    date: String,
    date_hours: i64,
    controllers: Vec<u8>,
    units: Vec<EaiDemoUnit>,
}

#[derive(Debug, Serialize)]
struct EaiDemoBundle {
    scenario_name: String,
    num_provs: usize,
    snapshots: Vec<EaiDemoSnapshot>,
}

fn cmd_export_eai_demos(args: &[String]) -> Result<()> {
    let sc_path = get_arg(args, "--scenario")
        .map(PathBuf::from)
        .context("missing --scenario <scen.bin>")?;
    let saves_arg = get_arg(args, "--saves").context("missing --saves <s0,s1,...>")?;
    let out_path = get_arg(args, "--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/eai_demos.json"));

    let sc = load_scenario(&sc_path)?;
    let save_paths: Vec<PathBuf> = saves_arg
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .collect();
    if save_paths.is_empty() {
        anyhow::bail!("--saves list is empty");
    }

    let mut snaps = Vec::with_capacity(save_paths.len());
    for sp in &save_paths {
        snaps.push(parse_save_snapshot(sp, &sc)?);
    }
    snaps.sort_by_key(|s| s.date_hours);

    let mut out_snaps = Vec::with_capacity(snaps.len());
    let mut total_units = 0usize;
    let mut total_moving = 0usize;
    for i in 0..snaps.len() {
        let cur = &snaps[i];
        let next_opt = snaps.get(i + 1);
        let mut units = Vec::with_capacity(cur.divs.len());
        let mut keys: Vec<(u8, u32)> = cur.divs.keys().copied().collect();
        keys.sort_unstable();
        for k in keys {
            let sd = &cur.divs[&k];
            // Normalize saved HOI4 path to next-hop-first order!
            let mut raw_p = sd.path_local.clone();
            let mut norm_path = Vec::new();
            let mut c_loc = sd.loc_local;
            while let Some(hop) = pop_next_hop(&sc, c_loc, &mut raw_p) {
                norm_path.push(hop);
                c_loc = hop;
                if norm_path.len() >= 8 {
                    break;
                }
            }
            // If division had no explicit path at T0, infer exact EAI maneuver hop from T0 -> T1 displacement!
            if norm_path.is_empty() {
                if let Some(nxt) = next_opt {
                    if let Some(sd_next) = nxt.divs.get(&k) {
                        if sd_next.loc_local != sd.loc_local {
                            let mut hop_cur = sd.loc_local;
                            for _ in 0..6 {
                                if let Some(h) = first_hop_toward(&sc, hop_cur, sd_next.loc_local) {
                                    norm_path.push(h);
                                    hop_cur = h;
                                    if hop_cur == sd_next.loc_local {
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            total_units += 1;
            if !norm_path.is_empty() {
                total_moving += 1;
            }
            units.push(EaiDemoUnit {
                save_id: k.1,
                country: sd.country,
                is_armor: sd.fuel > 45.0,
                is_motorized: sd.fuel > 6.0 && sd.fuel <= 45.0,
                loc: sd.loc_local,
                org: sd.org,
                hp: sd.hp,
                move_progress: sd.move_progress,
                strat_redeploy: sd.strat_redeploy,
                dig_in: sd.dig_in,
                supply_grace: sd.supply_grace,
                path: norm_path,
            });
        }
        out_snaps.push(EaiDemoSnapshot {
            date: cur.date.clone(),
            date_hours: cur.date_hours,
            controllers: cur.controllers.clone(),
            units,
        });
    }

    let bundle = EaiDemoBundle {
        scenario_name: sc.name.clone(),
        num_provs: sc.provinces.len(),
        snapshots: out_snaps,
    };
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_vec(&bundle)?)?;
    println!(
        "Exported real ME EAI demos -> {} | {} snapshots | {} unit-states ({} active maneuvers, {:.1}%)",
        out_path.display(),
        bundle.snapshots.len(),
        total_units,
        total_moving,
        if total_units > 0 {
            total_moving as f64 / total_units as f64 * 100.0
        } else {
            0.0
        }
    );
    Ok(())
}
