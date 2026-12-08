use anyhow::{Context, Result};
use me_core::*;
use regex::Regex;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
struct RawProvDef {
    id: u32,
    r: u8,
    g: u8,
    b: u8,
    is_land: bool,
    is_coastal: bool,
    terrain: TerrainType,
}

#[derive(Debug, Clone)]
struct RawState {
    id: u32,
    name: String,
    owner: String,
    is_core_ger: bool,
    is_core_pol: bool,
    core_tags: Vec<String>,
    manpower: u32,
    infra: u8,
    civ: u8,
    mil: u8,
    dockyard: u8,
    max_slots: u8,
    resources: [f32; 7],
    air_base: u8,
    radar: u8,
    anti_air: u8,
    provinces: Vec<u32>,
    vps: HashMap<u32, u16>,
    forts: HashMap<u32, u8>,
    naval_bases: HashMap<u32, u8>,
    coastal_bunkers: HashMap<u32, u8>,
}

#[derive(Debug, Clone)]
struct RawRegion {
    id: u32,
    name: String,
    provinces: Vec<u32>,
    rain_light: f32,
    rain_heavy: f32,
    mud: f32,
}

#[derive(Debug, Clone)]
struct RawTemplate {
    name: String,
    country: CountryId,
    regiments: HashMap<String, u16>,
    supports: HashSet<String>,
}

#[derive(Debug, Clone)]
struct RawUnit {
    name: String,
    country: CountryId,
    template_name: String,
    mod_prov_id: u32,
    experience: f32,
    strength_factor: f32,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mod_dir = args
        .iter()
        .position(|a| a == "--mod-dir")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let p1 = PathBuf::from("../mods/Magna-Europa");
            if p1.exists() {
                p1
            } else {
                PathBuf::from("mods/Magna-Europa")
            }
        });

    let theater = args
        .iter()
        .position(|a| a == "--theater")
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
        .unwrap_or("poland_1939")
        .to_string();

    let from_save = args
        .iter()
        .position(|a| a == "--from-save")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from);

    let max_days_override: Option<u16> = args
        .iter()
        .position(|a| a == "--max-days")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok());

    let reserve_slots_per_side: usize = args
        .iter()
        .position(|a| a == "--reserve-slots")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let out_path = args
        .iter()
        .position(|a| a == "--out")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let fname = format!("{}.bin", theater);
            if Path::new("data").exists() || Path::new("Cargo.toml").exists() {
                PathBuf::from("data").join(fname)
            } else {
                PathBuf::from("engine/data").join(fname)
            }
        });

    if args.iter().any(|a| a == "--compile-m3-world") {
        let cat_out = args
            .iter()
            .position(|a| a == "--out")
            .and_then(|i| args.get(i + 1))
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                if Path::new("data").exists() || Path::new("Cargo.toml").exists() {
                    PathBuf::from("data/m3_world_catalog.bin")
                } else {
                    PathBuf::from("engine/data/m3_world_catalog.bin")
                }
            });
        compile_m3_world_catalog(&mod_dir, &cat_out)?;
        return Ok(());
    }

    if args.iter().any(|a| a == "--compile-m2-catalog") {
        let cat_out = args
            .iter()
            .position(|a| a == "--out")
            .and_then(|i| args.get(i + 1))
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                if Path::new("data").exists() || Path::new("Cargo.toml").exists() {
                    PathBuf::from("data/m2_catalog.bin")
                } else {
                    PathBuf::from("engine/data/m2_catalog.bin")
                }
            });
        compile_m2_catalog(&mod_dir, &cat_out)?;
        return Ok(());
    }

    println!("=== Magna Europa Offline Compiler ===");
    println!("Theater : {}", theater);
    println!("Mod dir : {}", mod_dir.display());
    if let Some(ref sp) = from_save {
        println!("FromSave: {}", sp.display());
    }
    println!("Out file: {}", out_path.display());

    // 1. Defines & Terrain
    let defines = parse_defines(&mod_dir.join("common/defines/EDO_defines.lua"))?;
    let terrains = parse_terrains(&mod_dir.join("common/terrain/00_terrain.txt"))?;
    println!(
        "Loaded defines (pixel_to_km={}, land_speed={}, hub_flow={}) and {} terrain types.",
        defines.map_scale_pixel_to_km,
        defines.land_speed_modifier,
        defines.node_initial_supply_flow,
        terrains.len()
    );

    // 2. definition.csv
    let (prov_defs, rgb_to_prov) = parse_definition_csv(&mod_dir.join("map/definition.csv"))?;
    println!("Loaded {} province definitions.", prov_defs.len());

    // 3. provinces.bmp + rivers.bmp -> pixels, centroids, 4-neighbor adjacency, river crossings
    let (bmp_w, bmp_h, prov_pixels) =
        parse_provinces_bmp(&mod_dir.join("map/provinces.bmp"), &rgb_to_prov)?;
    let (rw, rh, river_pixels) = parse_rivers_bmp(&mod_dir.join("map/rivers.bmp"))?;
    anyhow::ensure!(
        bmp_w == rw && bmp_h == rh,
        "provinces.bmp ({}x{}) and rivers.bmp ({}x{}) size mismatch",
        bmp_w,
        bmp_h,
        rw,
        rh
    );
    println!("Parsed provinces.bmp & rivers.bmp ({}x{}).", bmp_w, bmp_h);

    let max_mod_id = prov_defs.keys().copied().max().unwrap_or(0) as usize;
    let mut sum_x = vec![0f64; max_mod_id + 1];
    let mut sum_y = vec![0f64; max_mod_id + 1];
    let mut pix_cnt = vec![0u32; max_mod_id + 1];

    // Adjacency map: (min_p, max_p) -> (border_pixels, max_river_severity)
    let mut raw_adj: HashMap<(u32, u32), (u32, u8)> = HashMap::with_capacity(120_000);

    let is_land_arr: Vec<bool> = {
        let mut v = vec![false; max_mod_id + 1];
        for (&id, def) in &prov_defs {
            v[id as usize] = def.is_land;
        }
        v
    };

    // Exact HOI4 00_defines.lua: RIVER_SMALL_START_INDEX = 0, STOP = 6; RIVER_LARGE_STOP_INDEX = 11
    let river_sev = |idx: u8| -> u8 {
        if idx <= 6 {
            1 // Small river (incl. source/merge markers 0..=2 and narrow rivers 3..=6)
        } else if idx <= 11 {
            2 // Large river (7..=11)
        } else {
            0
        }
    };

    for y in 0..bmp_h {
        let row_off = y * bmp_w;
        for x in 0..bmp_w {
            let i = row_off + x;
            let p = prov_pixels[i];
            if p == 0 {
                continue;
            }
            let pu = p as usize;
            sum_x[pu] += x as f64;
            sum_y[pu] += y as f64;
            pix_cnt[pu] += 1;

            if !is_land_arr[pu] {
                continue;
            }
            let rp = river_sev(river_pixels[i]);

            // Right neighbor
            if x + 1 < bmp_w {
                let q = prov_pixels[i + 1];
                if q != p && q != 0 && is_land_arr[q as usize] {
                    let rq = river_sev(river_pixels[i + 1]);
                    let r = rp.max(rq);
                    let key = if p < q { (p, q) } else { (q, p) };
                    let e = raw_adj.entry(key).or_insert((0, 0));
                    e.0 += 1;
                    if r > e.1 {
                        e.1 = r;
                    }
                }
            }
            // Down neighbor
            if y + 1 < bmp_h {
                let q = prov_pixels[i + bmp_w];
                if q != p && q != 0 && is_land_arr[q as usize] {
                    let rq = river_sev(river_pixels[i + bmp_w]);
                    let r = rp.max(rq);
                    let key = if p < q { (p, q) } else { (q, p) };
                    let e = raw_adj.entry(key).or_insert((0, 0));
                    e.0 += 1;
                    if r > e.1 {
                        e.1 = r;
                    }
                }
            }
        }
    }

    // 4. adjacencies.csv (straits & impassables)
    let mut straits: HashSet<(u32, u32)> = HashSet::new();
    let mut impassables: HashSet<(u32, u32)> = HashSet::new();
    parse_adjacencies_csv(
        &mod_dir.join("map/adjacencies.csv"),
        &is_land_arr,
        &mut straits,
        &mut impassables,
    )?;
    for key in &impassables {
        raw_adj.remove(key);
    }
    for &key in &straits {
        raw_adj.entry(key).or_insert((1, 0));
    }
    println!(
        "Built global land adjacency: {} edges ({} straits, {} impassables removed).",
        raw_adj.len(),
        straits.len(),
        impassables.len()
    );

    // 5. supply_nodes.txt & railways.txt
    let supply_nodes = parse_supply_nodes(&mod_dir.join("map/supply_nodes.txt"))?;
    let railway_edges = parse_railways(&mod_dir.join("map/railways.txt"))?;
    println!(
        "Loaded {} supply nodes and {} railway edge pairs.",
        supply_nodes.len(),
        railway_edges.len()
    );

    // Optional real-save import FIRST so we know exact start date cutoff for history/states/*.txt!
    let mut save_data = if let Some(ref sp) = from_save {
        Some(parse_save_for_compile(sp, &theater)?)
    } else {
        None
    };

    let cutoff_date: (u32, u32, u32) = save_data
        .as_ref()
        .and_then(|sd| parse_date_tuple(&sd.start_date))
        .unwrap_or_else(|| match theater.as_str() {
            "barbarossa_1941" => (1941, 6, 22),
            "europe_8nation" | "europe_3faction" => (1936, 1, 1),
            _ => (1939, 9, 1),
        });

    // 6. history/states/*.txt as of exact scenario cutoff_date & map/strategicregions/*.txt
    let states = parse_states(&mod_dir.join("history/states"), cutoff_date)?;
    let mut prov_to_state: HashMap<u32, usize> = HashMap::with_capacity(22_000);
    for (si, st) in states.iter().enumerate() {
        for &pid in &st.provinces {
            prov_to_state.insert(pid, si);
        }
    }
    let raw_regions = parse_strategic_regions(&mod_dir.join("map/strategicregions"))?;
    let mut prov_to_region: HashMap<u32, usize> = HashMap::with_capacity(22_000);
    for (ri, rg) in raw_regions.iter().enumerate() {
        for &pid in &rg.provinces {
            prov_to_region.insert(pid, ri);
        }
    }
    println!(
        "Loaded {} states (dated strictly to {:04}-{:02}-{:02}) and {} strategic regions.",
        states.len(),
        cutoff_date.0,
        cutoff_date.1,
        cutoff_date.2,
        raw_regions.len()
    );

    // Locate key European capitals
    let berlin_mod: u32 = 6184;
    let warsaw_mod: u32 = 11800;
    let konigsberg_mod: u32 = 19906;
    let moscow_mod: u32 = 18646;
    let london_mod: u32 = 12038;
    let paris_mod: u32 = 19865;
    let rome_mod: u32 = 20009;
    let berlin_x = (sum_x[berlin_mod as usize] / pix_cnt[berlin_mod as usize].max(1) as f64) as f32;
    let berlin_y = (sum_y[berlin_mod as usize] / pix_cnt[berlin_mod as usize].max(1) as f64) as f32;
    let warsaw_x = (sum_x[warsaw_mod as usize] / pix_cnt[warsaw_mod as usize].max(1) as f64) as f32;
    let warsaw_y = (sum_y[warsaw_mod as usize] / pix_cnt[warsaw_mod as usize].max(1) as f64) as f32;
    println!(
        "Berlin ({}) @ ({:.1}, {:.1}), Warsaw ({}) @ ({:.1}, {:.1}), Moscow ({})",
        berlin_mod, berlin_x, berlin_y, warsaw_mod, warsaw_x, warsaw_y, moscow_mod
    );

    // Map country tag -> nation/faction ID (2-side, 3-faction, or V5 8-nation).
    // In 1936 8-nation starts (`cutoff_date.0 < 1938`), AUS and CZE begin neutral and flip via historical Anschluss / Fate of Czechoslovakia!
    let pre_anschluss = cutoff_date < (1938, 3, 1);
    let pre_czech = cutoff_date < (1939, 3, 1);
    let map_tag_for_theater = |tag: &str, cx: f32, cy: f32| -> Option<CountryId> {
        match theater.as_str() {
            "barbarossa_1941" => match tag {
                "GER" | "SLO" | "HUN" | "ROM" | "FIN" | "BUL" | "RKO" | "RKU" | "RKN" | "RKB" | "RKH" => {
                    if cx >= berlin_x - 260.0 {
                        Some(COUNTRY_GER)
                    } else {
                        None
                    }
                }
                "SOV" | "SOU" | "POL" | "DNZ" | "LIT" | "LAT" | "EST" => Some(COUNTRY_POL),
                _ => None,
            },
            "europe_8nation" => match tag {
                "GER" | "RKO" | "RKU" | "RKN" | "RKB" | "RKH" => Some(NATION_GER),
                "AUS" => Some(if pre_anschluss { COUNTRY_NEUTRAL } else { NATION_GER }),
                "CZE" => Some(if pre_czech { COUNTRY_NEUTRAL } else { NATION_ALM }),
                "ITA" | "LBA" => Some(NATION_ITA),
                "ROM" | "HUN" | "BUL" | "FIN" | "SLO" => Some(NATION_AXM),
                "ENG" | "CAN" | "EGY" | "GIB" | "MLT" | "CYP" | "IRQ" | "KUW" | "SUD"
                | "PAL" | "JOR" | "ICE" => Some(NATION_ENG),
                "FRA" | "TUN" | "ALG" | "MOR" | "SYR" | "LEB" => Some(NATION_FRA),
                "POL" | "DNZ" | "HOL" | "BEL" | "LUX" | "NOR" | "DEN" | "YUG"
                | "GRE" | "ALB" => Some(NATION_ALM),
                "USA" => Some(NATION_USA),
                "SOV" | "SOU" | "LIT" | "LAT" | "EST" | "TAN" | "MON" => Some(NATION_SOV),
                _ => Some(COUNTRY_NEUTRAL),
            },
            "europe_3faction" => match tag {
                "GER" | "ITA" | "SLO" | "HUN" | "ROM" | "FIN" | "BUL" | "RKO" | "RKU" | "RKN" | "RKB" | "RKH" => {
                    Some(COUNTRY_GER)
                }
                "ENG" | "FRA" | "POL" | "DNZ" | "NOR" | "HOL" | "BEL" | "LUX"
                | "YUG" | "GRE" | "EGY" | "CAN" | "USA" | "DEN" | "CZE" | "ALB" => Some(COUNTRY_POL),
                "SOV" | "SOU" | "LIT" | "LAT" | "EST" => Some(COUNTRY_COMINTERN),
                _ => Some(COUNTRY_NEUTRAL),
            },
            "europe_full" => match tag {
                "GER" | "ITA" | "SLO" | "HUN" | "ROM" | "FIN" | "BUL" | "RKO" | "RKU" | "RKN" | "RKB" | "RKH" => {
                    Some(COUNTRY_GER)
                }
                "SOV" | "SOU" | "ENG" | "FRA" | "POL" | "DNZ" | "NOR" | "HOL" | "BEL" | "LUX"
                | "YUG" | "GRE" | "LIT" | "LAT" | "EST" | "EGY" | "CAN" | "USA" | "DEN" | "CZE"
                | "ALB" => Some(COUNTRY_POL),
                _ => Some(COUNTRY_NEUTRAL),
            },
            _ => {
                // Default: 1939 Poland Campaign (Fall Weiss)
                let ger_min_x = berlin_x - 105.0;
                match tag {
                    "POL" | "DNZ" => Some(COUNTRY_POL),
                    "SLO" => Some(COUNTRY_GER),
                    "GER" if cx >= ger_min_x && cy <= warsaw_y + 380.0 => Some(COUNTRY_GER),
                    _ => None,
                }
            }
        }
    };

    let mut theater_mod_provs: Vec<u32> = Vec::new();
    let mut prov_country_raw: HashMap<u32, CountryId> = HashMap::new();

    for (&pid, def) in &prov_defs {
        if !def.is_land || pix_cnt[pid as usize] == 0 {
            continue;
        }
        let Some(&si) = prov_to_state.get(&pid) else {
            continue;
        };
        let st = &states[si];
        let cx = (sum_x[pid as usize] / pix_cnt[pid as usize] as f64) as f32;
        let cy = (sum_y[pid as usize] / pix_cnt[pid as usize] as f64) as f32;

        // If importing a real save, use exact save controller tag (province override -> state controller -> history owner)
        let eff_tag: &str = if let Some(ref sd) = save_data {
            sd.prov_controllers
                .get(&pid)
                .or_else(|| sd.state_controllers.get(&st.id))
                .map(|s| s.as_str())
                .unwrap_or(st.owner.as_str())
        } else {
            st.owner.as_str()
        };

        if let Some(c) = map_tag_for_theater(eff_tag, cx, cy) {
            theater_mod_provs.push(pid);
            prov_country_raw.insert(pid, c);
        }
    }

    // Keep connected component reachable from theater capital seeds
    let theater_set: HashSet<u32> = theater_mod_provs.iter().copied().collect();
    let mut temp_adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for &(a, b) in raw_adj.keys() {
        if theater_set.contains(&a) && theater_set.contains(&b) {
            temp_adj.entry(a).or_default().push(b);
            temp_adj.entry(b).or_default().push(a);
        }
    }
    let mut visited: HashSet<u32> = HashSet::new();
    let mut q = VecDeque::new();
    let seeds: Vec<u32> = match theater.as_str() {
        "barbarossa_1941" => vec![berlin_mod, warsaw_mod, konigsberg_mod, moscow_mod],
        "europe_full" | "europe_3faction" | "europe_8nation" => {
            vec![berlin_mod, warsaw_mod, moscow_mod, paris_mod, london_mod, rome_mod]
        }
        _ => vec![warsaw_mod, berlin_mod, konigsberg_mod],
    };
    for seed in seeds {
        if theater_set.contains(&seed) && visited.insert(seed) {
            q.push_back(seed);
        }
    }
    while let Some(u) = q.pop_front() {
        if let Some(nbs) = temp_adj.get(&u) {
            for &v in nbs {
                if visited.insert(v) {
                    q.push_back(v);
                }
            }
        }
    }
    theater_mod_provs.retain(|p| visited.contains(p));
    theater_mod_provs.sort_unstable();

    let mut mod_to_local: HashMap<u32, u16> = HashMap::with_capacity(theater_mod_provs.len());
    for (idx, &pid) in theater_mod_provs.iter().enumerate() {
        mod_to_local.insert(pid, idx as u16);
    }

    let ger_cnt = theater_mod_provs
        .iter()
        .filter(|p| prov_country_raw[p] == COUNTRY_GER)
        .count();
    let pol_cnt = theater_mod_provs
        .iter()
        .filter(|p| prov_country_raw[p] == COUNTRY_POL)
        .count();
    let neu_cnt = theater_mod_provs
        .iter()
        .filter(|p| prov_country_raw[p] == COUNTRY_NEUTRAL)
        .count();
    println!(
        "Theater '{}' slice: {} land provinces (Side0={}, Side1={}, Neutral={}).",
        theater,
        theater_mod_provs.len(),
        ger_cnt,
        pol_cnt,
        neu_cnt
    );

    // 8. Build local states + exact V5MapMeta ground truth (resources, dockyards, slots, cores, owner tags)
    let mut state_map: HashMap<u32, u16> = HashMap::new();
    let mut local_states: Vec<StateData> = Vec::new();
    let mut state_acc: Vec<(f64, f64, u32, u16)> = Vec::new();
    let mut v5_state_resources: Vec<[f32; 7]> = Vec::new();
    let mut v5_state_dockyards: Vec<u8> = Vec::new();
    let mut v5_state_max_slots: Vec<u8> = Vec::new();
    let mut v5_state_core_mask: Vec<u8> = Vec::new();
    let mut v5_state_owner_tag: Vec<[u8; 3]> = Vec::new();
    let is_8n_theater = theater == "europe_8nation";

    for &pid in &theater_mod_provs {
        let si = prov_to_state[&pid];
        let st = &states[si];
        let local_sid = *state_map.entry(st.id).or_insert_with(|| {
            let id = local_states.len() as u16;
            let eff_st_tag: &str = save_data
                .as_ref()
                .and_then(|sd| sd.state_controllers.get(&st.id).map(|s| s.as_str()))
                .unwrap_or(st.owner.as_str());
            let owner = if is_8n_theater || theater == "europe_3faction" || theater == "europe_full" || theater == "barbarossa_1941" {
                let p_cx = (sum_x[pid as usize] / pix_cnt[pid as usize].max(1) as f64) as f32;
                let p_cy = (sum_y[pid as usize] / pix_cnt[pid as usize].max(1) as f64) as f32;
                map_tag_for_theater(eff_st_tag, p_cx, p_cy)
                    .unwrap_or_else(|| prov_country_raw.get(&pid).copied().unwrap_or(COUNTRY_NEUTRAL))
            } else if st.owner == "POL" || st.owner == "DNZ" {
                COUNTRY_POL
            } else {
                COUNTRY_GER
            };
            local_states.push(StateData {
                local_id: id,
                mod_state_id: st.id,
                name: st.name.clone(),
                initial_owner: owner,
                manpower: st.manpower,
                infra: st.infra,
                civ_factories: st.civ,
                mil_factories: st.mil,
                air_base_level: st.air_base,
                radar_level: st.radar,
                anti_air_level: st.anti_air,
                total_vp: 0,
                centroid_x: 0.0,
                centroid_y: 0.0,
            });
            state_acc.push((0.0, 0.0, 0, 0));
            v5_state_resources.push(st.resources);
            v5_state_dockyards.push(st.dockyard);
            v5_state_max_slots.push(st.max_slots);
            // Exact 8-nation metropolitan core bitmask from `add_core_of = TAG` (colonial territories stay non-core!)
            let mut cmask = 0u8;
            for ct in &st.core_tags {
                let core_nat = match ct.as_str() {
                    "GER" => Some(NATION_GER),
                    "AUS" if !pre_anschluss => Some(NATION_GER),
                    "ITA" => Some(NATION_ITA),
                    "ROM" | "HUN" | "BUL" | "FIN" | "SLO" => Some(NATION_AXM),
                    "ENG" => Some(NATION_ENG),
                    "FRA" => Some(NATION_FRA),
                    "POL" | "DNZ" | "HOL" | "BEL" | "LUX" | "NOR" | "DEN" | "YUG" | "GRE" | "ALB" => Some(NATION_ALM),
                    "CZE" if !pre_czech => Some(NATION_ALM),
                    "USA" => Some(NATION_USA),
                    "SOV" | "SOU" | "LIT" | "LAT" | "EST" | "TAN" | "MON" => Some(NATION_SOV),
                    _ => None,
                };
                if let Some(cn) = core_nat {
                    cmask |= 1u8 << cn;
                }
            }
            v5_state_core_mask.push(cmask);
            let tb = st.owner.as_bytes();
            let tag3 = [
                tb.first().copied().unwrap_or(b' '),
                tb.get(1).copied().unwrap_or(b' '),
                tb.get(2).copied().unwrap_or(b' '),
            ];
            v5_state_owner_tag.push(tag3);
            id
        });
        let cx = sum_x[pid as usize] / pix_cnt[pid as usize].max(1) as f64;
        let cy = sum_y[pid as usize] / pix_cnt[pid as usize].max(1) as f64;
        let vp = st.vps.get(&pid).copied().unwrap_or(0);
        let acc = &mut state_acc[local_sid as usize];
        acc.0 += cx;
        acc.1 += cy;
        acc.2 += 1;
        acc.3 = acc.3.saturating_add(vp);
    }
    for (i, acc) in state_acc.iter().enumerate() {
        let n = acc.2.max(1) as f64;
        local_states[i].centroid_x = (acc.0 / n) as f32;
        local_states[i].centroid_y = (acc.1 / n) as f32;
        local_states[i].total_vp = acc.3;
    }

    // 8b. Build local strategic regions inside the theater
    let mut region_map: HashMap<u32, u16> = HashMap::new();
    let mut local_regions: Vec<StrategicRegionData> = Vec::new();
    let mut reg_acc: Vec<(f64, f64, u32, u32)> = Vec::new(); // (sum_x, sum_y, prov_cnt, pixel_area)

    for &pid in &theater_mod_provs {
        let (rid, rname, rl, rh, mud) = if let Some(&ri) = prov_to_region.get(&pid) {
            let r = &raw_regions[ri];
            (r.id, r.name.clone(), r.rain_light, r.rain_heavy, r.mud)
        } else {
            (0, "REGION_0".to_string(), 0.25, 0.05, 0.2)
        };
        let local_rid = *region_map.entry(rid).or_insert_with(|| {
            let id = local_regions.len() as u16;
            local_regions.push(StrategicRegionData {
                local_id: id,
                mod_region_id: rid,
                name: rname,
                pixel_area: 0,
                centroid_x: 0.0,
                centroid_y: 0.0,
                rain_light_prob: rl,
                rain_heavy_prob: rh,
                mud_factor: mud,
            });
            reg_acc.push((0.0, 0.0, 0, 0));
            id
        });
        let cx = sum_x[pid as usize] / pix_cnt[pid as usize].max(1) as f64;
        let cy = sum_y[pid as usize] / pix_cnt[pid as usize].max(1) as f64;
        let acc = &mut reg_acc[local_rid as usize];
        acc.0 += cx;
        acc.1 += cy;
        acc.2 += 1;
        acc.3 = acc.3.saturating_add(pix_cnt[pid as usize]);
    }
    for (i, acc) in reg_acc.iter().enumerate() {
        let n = acc.2.max(1) as f64;
        local_regions[i].centroid_x = (acc.0 / n) as f32;
        local_regions[i].centroid_y = (acc.1 / n) as f32;
        local_regions[i].pixel_area = acc.3.max(500);
    }
    println!(
        "Built {} local states and {} strategic air regions.",
        local_states.len(),
        local_regions.len()
    );

    // 9. Build local provinces + CSR edges + supply hubs + railways
    let mut adj_lists: Vec<Vec<ProvinceEdge>> = vec![Vec::new(); theater_mod_provs.len()];
    let mut local_railways: Vec<RailwayLink> = Vec::new();

    for (&(a, b), &(bpix, rsev)) in &raw_adj {
        let (Some(&la), Some(&lb)) = (mod_to_local.get(&a), mod_to_local.get(&b)) else {
            continue;
        };
        let ax = (sum_x[a as usize] / pix_cnt[a as usize].max(1) as f64) as f32;
        let ay = (sum_y[a as usize] / pix_cnt[a as usize].max(1) as f64) as f32;
        let bx = (sum_x[b as usize] / pix_cnt[b as usize].max(1) as f64) as f32;
        let by = (sum_y[b as usize] / pix_cnt[b as usize].max(1) as f64) as f32;
        let dist_km = ((ax - bx).hypot(ay - by) * defines.map_scale_pixel_to_km).max(8.0);
        let key = if a < b { (a, b) } else { (b, a) };
        let rail_lvl = railway_edges.get(&key).copied().unwrap_or(0);
        let is_strait = straits.contains(&key);
        let river = match rsev {
            1 => RiverCrossing::Small,
            2 => RiverCrossing::Large,
            _ => RiverCrossing::None,
        };
        if rail_lvl > 0 {
            local_railways.push(RailwayLink {
                a: la,
                b: lb,
                level: rail_lvl,
            });
        }
        adj_lists[la as usize].push(ProvinceEdge {
            to: lb,
            distance_km: dist_km,
            river,
            railway_level: rail_lvl,
            is_strait,
            border_pixels: bpix.min(u16::MAX as u32) as u16,
        });
        adj_lists[lb as usize].push(ProvinceEdge {
            to: la,
            distance_km: dist_km,
            river,
            railway_level: rail_lvl,
            is_strait,
            border_pixels: bpix.min(u16::MAX as u32) as u16,
        });
    }

    let mut edges: Vec<ProvinceEdge> = Vec::new();
    let mut provinces: Vec<ProvinceData> = Vec::with_capacity(theater_mod_provs.len());
    let mut supply_hubs: Vec<SupplyHubData> = Vec::new();
    let mut max_degree: u8 = 0;

    let mut v5_prov_naval_base: Vec<u8> = Vec::with_capacity(theater_mod_provs.len());
    let mut v5_prov_coastal_bunker: Vec<u8> = Vec::with_capacity(theater_mod_provs.len());

    for (local_id, &pid) in theater_mod_provs.iter().enumerate() {
        let local_u16 = local_id as u16;
        let def = &prov_defs[&pid];
        let st = &states[prov_to_state[&pid]];
        let local_sid = state_map[&st.id];
        let owner = prov_country_raw[&pid];
        let vp = st.vps.get(&pid).copied().unwrap_or(0);
        let fort = st.forts.get(&pid).copied().unwrap_or(0);
        let is_cap_ger = match theater.as_str() {
            "barbarossa_1941" => pid == berlin_mod || pid == konigsberg_mod,
            "europe_full" | "europe_3faction" | "europe_8nation" => {
                pid == berlin_mod || pid == konigsberg_mod || pid == rome_mod
            }
            _ => pid == berlin_mod || pid == konigsberg_mod,
        };
        let is_cap_pol = match theater.as_str() {
            "barbarossa_1941" => pid == moscow_mod,
            "europe_full" | "europe_3faction" | "europe_8nation" => {
                pid == moscow_mod || pid == london_mod || pid == paris_mod || pid == warsaw_mod
            }
            _ => pid == warsaw_mod,
        };
        let is_hub = supply_nodes.contains(&pid) || is_cap_ger || is_cap_pol;

        if is_hub {
            let hub_id = supply_hubs.len() as u16;
            supply_hubs.push(SupplyHubData {
                hub_id,
                prov: local_u16,
                is_capital: is_cap_ger || is_cap_pol,
                initial_owner: owner,
            });
        }

        let nbs = &mut adj_lists[local_id];
        nbs.sort_by_key(|e| e.to);
        let edge_start = edges.len() as u32;
        let edge_len = nbs.len().min(255) as u8;
        if edge_len > max_degree {
            max_degree = edge_len;
        }
        edges.extend_from_slice(&nbs[..edge_len as usize]);

        let local_rid = prov_to_region
            .get(&pid)
            .and_then(|&ri| region_map.get(&raw_regions[ri].id))
            .copied()
            .unwrap_or(0);
        provinces.push(ProvinceData {
            local_id: local_u16,
            mod_prov_id: pid,
            state_id: st.id,
            state_local_id: local_sid,
            region_local_id: local_rid,
            initial_owner: owner,
            is_core_ger: st.is_core_ger,
            is_core_pol: st.is_core_pol,
            terrain: def.terrain,
            vp,
            infra: st.infra,
            fort_level: fort,
            is_supply_hub: is_hub,
            is_capital_ger: is_cap_ger,
            is_capital_pol: is_cap_pol,
            is_coastal: def.is_coastal,
            centroid_x: (sum_x[pid as usize] / pix_cnt[pid as usize].max(1) as f64) as f32,
            centroid_y: (sum_y[pid as usize] / pix_cnt[pid as usize].max(1) as f64) as f32,
            pixel_count: pix_cnt[pid as usize],
            edge_start,
            edge_len,
        });
        v5_prov_naval_base.push(st.naval_bases.get(&pid).copied().unwrap_or(0));
        v5_prov_coastal_bunker.push(st.coastal_bunkers.get(&pid).copied().unwrap_or(0));
    }

    let river_edges = edges
        .iter()
        .filter(|e| e.river != RiverCrossing::None)
        .count()
        / 2;
    println!(
        "Graph built: {} edges (directed), max_degree={}, {} supply hubs, {} railway links, {} river crossings.",
        edges.len(),
        max_degree,
        supply_hubs.len(),
        local_railways.len(),
        river_edges
    );

    // 10. Build Templates, Divisions, and Air Wings (either from real ME/EAI `.hoi4` save or history OOBs!)
    let mut templates: Vec<DivisionTemplate> = Vec::new();
    let mut initial_units: Vec<UnitSpawn> = Vec::new();
    let mut initial_air_wings: Vec<AirWingSpawn> = Vec::new();
    let mut start_date = match theater.as_str() {
        "barbarossa_1941" => "1941-06-22".to_string(),
        "europe_full" => "1939-09-01".to_string(),
        _ => "1939-09-01".to_string(),
    };

    if let Some(sd) = save_data.take() {
        if !sd.start_date.is_empty() {
            start_date = sd.start_date;
        }
        // Build realistic templates per (country, save_template_id) directly from real EAI divisions
        let mut tmpl_stats: HashMap<(CountryId, u32), (f32, f32, f32, usize)> = HashMap::new();
        for u in &sd.divs {
            if !mod_to_local.contains_key(&u.mod_prov_id) {
                continue;
            }
            let e = tmpl_stats
                .entry((u.country, u.save_tid))
                .or_insert((u.org, u.hp, u.fuel, 0));
            e.0 = e.0.max(u.org);
            e.1 = e.1.max(u.hp);
            e.2 = e.2.max(u.fuel);
            e.3 += 1;
        }
        let mut tid_map: HashMap<(CountryId, u32), u16> = HashMap::new();
        for ((cid, stid), (m_org, m_hp, m_fuel, _cnt)) in tmpl_stats {
            let id = templates.len() as u16;
            let is_armor = m_fuel > 45.0;
            let is_mot = !is_armor && m_fuel > 6.0;
            let cw = if is_armor { 30.0 } else if is_mot { 24.0 } else { 20.0 };
            let (sa, ha, def, brk, arm, prc, hard, spd, sup, name) = if is_armor {
                (
                    260.0, 145.0, 220.0, 380.0, 52.0, 62.0, 0.55, 8.4, 1.8,
                    format!("EAI-Armor-T{}", stid),
                )
            } else if is_mot {
                (
                    175.0, 48.0, 290.0, 115.0, 6.0, 28.0, 0.12, 9.6, 1.35,
                    format!("EAI-Mot-T{}", stid),
                )
            } else {
                (
                    155.0, 32.0, 340.0, 52.0, 0.0, 24.0, 0.0, 4.0, 0.95,
                    format!("EAI-Inf-T{}", stid),
                )
            };
            templates.push(DivisionTemplate {
                id,
                country: cid,
                name,
                is_armor,
                is_motorized: is_mot || is_armor,
                combat_width: cw,
                max_org: m_org.clamp(32.0, 82.0),
                max_hp: m_hp.clamp(120.0, 340.0),
                soft_attack: sa,
                hard_attack: ha,
                defense: def,
                breakthrough: brk,
                armor: arm,
                piercing: prc,
                hardness: hard,
                speed_kmh: spd,
                // Exact Magna Europa halved battalion scale (inf=500/bat, tank=250/bat, art=250/bat -> 0.5x vanilla)
                supply_use: if is_armor {
                    1.25
                } else if is_mot {
                    0.90
                } else {
                    0.55
                },
                recon: if is_armor || is_mot { 2.5 } else { 1.2 },
                max_entrenchment: if is_armor { 5.0 } else { 8.5 },
                river_attack_bonus: 0.15,
                recovery_rate: 0.30,
                manpower: if is_armor {
                    6_250
                } else if is_mot {
                    5_500
                } else {
                    5_000
                },
                ic_cost: if is_armor {
                    2_700.0
                } else if is_mot {
                    950.0
                } else {
                    360.0
                },
            });
            tid_map.insert((cid, stid), id);
        }
        let mut snapped = 0usize;
        for (idx, u) in sd.divs.into_iter().enumerate() {
            let Some(&lp) = mod_to_local.get(&u.mod_prov_id) else {
                continue;
            };
            let Some(&tid) = tid_map.get(&(u.country, u.save_tid)) else {
                continue;
            };
            let target_p = if provinces[lp as usize].initial_owner == u.country {
                lp
            } else {
                snapped += 1;
                find_nearest_friendly(&provinces, &edges, lp, u.country).unwrap_or(lp)
            };
            let max_hp = templates[tid as usize].max_hp.max(1.0);
            initial_units.push(UnitSpawn {
                name: format!("Div-{}", idx + 1),
                country: u.country,
                template_id: tid,
                prov: target_p,
                experience: (u.exp / 2000.0).clamp(0.15, 0.75),
                strength_factor: (u.hp / max_hp).clamp(0.35, 1.0),
            });
        }
        // Build representative air wings per country from real save air counts
        let front_reg = local_regions
            .iter()
            .find(|r| {
                provinces
                    .iter()
                    .any(|p| p.region_local_id == r.local_id && p.initial_owner == COUNTRY_POL)
            })
            .map(|r| r.local_id)
            .unwrap_or(0);
        let is_8n = theater == "europe_8nation";
        let air_slots: Vec<(CountryId, u32)> = if is_8n {
            let mut v = Vec::with_capacity(MAX_NATIONS);
            for cid in 0..MAX_NATIONS as u8 {
                let mut planes = sd.air_planes[cid as usize];
                if cid == NATION_USA && planes < 400 {
                    planes = 400; // USAAF pre-war cadre (operates from Allied airbases post-1941.12!)
                }
                v.push((cid, planes));
            }
            v
        } else {
            vec![
                (COUNTRY_GER, sd.air_planes[0]),
                (COUNTRY_POL, sd.air_planes[1]),
                (COUNTRY_COMINTERN, sd.air_planes[2]),
            ]
        };
        for (cid, total_planes) in air_slots {
            if total_planes < 50 {
                continue;
            }
            let mut rem = total_planes.min(6000);
            let mut w_idx = 0usize;
            let max_wings = if is_8n { 28 } else { 48 };
            // Gather each nation's real owned airbase states (sorted by air_base_level desc, then VP desc)
            let mut own_bases: Vec<(u16, u16)> = local_states
                .iter()
                .filter(|s| {
                    if cid == NATION_USA && is_8n {
                        s.initial_owner == NATION_ENG && s.air_base_level > 0
                    } else {
                        s.initial_owner == cid && s.air_base_level > 0
                    }
                })
                .map(|s| {
                    let reg = provinces
                        .iter()
                        .find(|p| p.state_local_id == s.local_id)
                        .map(|p| p.region_local_id)
                        .unwrap_or(0);
                    (s.local_id, reg)
                })
                .collect();
            own_bases.sort_by(|a, b| {
                let sa = &local_states[a.0 as usize];
                let sb = &local_states[b.0 as usize];
                sb.air_base_level
                    .cmp(&sa.air_base_level)
                    .then_with(|| sb.total_vp.cmp(&sa.total_vp))
            });
            if own_bases.is_empty() {
                let fallback_s = local_states
                    .iter()
                    .position(|s| s.initial_owner == cid)
                    .unwrap_or(0) as u16;
                let fallback_r = provinces
                    .iter()
                    .find(|p| p.state_local_id == fallback_s)
                    .map(|p| p.region_local_id)
                    .unwrap_or(front_reg);
                own_bases.push((fallback_s, fallback_r));
            }
            while rem >= 50 && w_idx < max_wings {
                let cnt = rem.min(100) as u16;
                rem -= cnt as u32;
                let is_cas = w_idx % 3 == 2;
                let (home_state, reg_id) = own_bases[w_idx % own_bases.len()];
                initial_air_wings.push(AirWingSpawn {
                    country: cid,
                    name: format!("EAI-Wing-{}-{}", cid, w_idx + 1),
                    role: if is_cas { AirRole::Cas } else { AirRole::Fighter },
                    default_mission: if is_cas {
                        AirMission::CloseAirSupport
                    } else {
                        AirMission::AirSuperiority
                    },
                    home_state_local: home_state,
                    initial_region_local: reg_id,
                    count: cnt,
                    air_attack: if is_cas { 7.0 } else { 30.0 },
                    air_defense: if is_cas { 14.0 } else { 18.0 },
                    agility: if is_cas { 38.0 } else { 62.0 },
                    speed: if is_cas { 410.0 } else { 580.0 },
                    ground_attack: if is_cas { 20.0 } else { 0.0 },
                    range_px: if cid == NATION_USA { 1800.0 } else { 1400.0 },
                });
                w_idx += 1;
            }
        }
        // Guarantee USA (offshore) has real Inf/Mot/Armor templates even with 0 initial on-map units!
        if is_8n && !templates.iter().any(|t| t.country == NATION_USA) {
            for (kind, name, is_arm, is_mot, cw, sa, ha, def, brk, arm, prc, hard, spd, sup, mp, ic) in [
                (0u8, "USA-Inf-Div", false, false, 20.0, 165.0, 36.0, 355.0, 58.0, 0.0, 26.0, 0.0, 4.0, 0.95, 10_000, 740.0),
                (1u8, "USA-Mot-Div", false, true, 24.0, 185.0, 52.0, 305.0, 125.0, 8.0, 32.0, 0.14, 9.8, 1.35, 11_000, 1_950.0),
                (2u8, "USA-Armor-Div", true, true, 30.0, 275.0, 155.0, 235.0, 405.0, 56.0, 66.0, 0.58, 8.6, 1.80, 12_500, 5_600.0),
            ] {
                let id = templates.len() as u16;
                templates.push(DivisionTemplate {
                    id,
                    country: NATION_USA,
                    name: name.to_string(),
                    is_armor: is_arm,
                    is_motorized: is_mot,
                    combat_width: cw,
                    max_org: if kind == 0 { 64.0 } else { 56.0 },
                    max_hp: if kind == 0 { 240.0 } else { 260.0 },
                    soft_attack: sa,
                    hard_attack: ha,
                    defense: def,
                    breakthrough: brk,
                    armor: arm,
                    piercing: prc,
                    hardness: hard,
                    speed_kmh: spd,
                    supply_use: sup,
                    recon: if is_mot { 2.8 } else { 1.4 },
                    max_entrenchment: if is_arm { 5.0 } else { 8.5 },
                    river_attack_bonus: 0.20,
                    recovery_rate: 0.32,
                    manpower: mp,
                    ic_cost: ic,
                });
            }
        }
        if is_8n {
            let mut n_u = [0usize; MAX_NATIONS];
            for u in &initial_units {
                if (u.country as usize) < MAX_NATIONS {
                    n_u[u.country as usize] += 1;
                }
            }
            println!(
                "Imported 8-Nation save ({}): {} templates, {} divisions (GER={}, ITA={}, AXM={}, ENG={}, FRA={}, ALM={}, USA={}, SOV={}, snapped={}), {} air wings.",
                start_date,
                templates.len(),
                initial_units.len(),
                n_u[0], n_u[1], n_u[2], n_u[3], n_u[4], n_u[5], n_u[6], n_u[7],
                snapped,
                initial_air_wings.len(),
            );
        } else {
            let s0_u = initial_units.iter().filter(|u| u.country == COUNTRY_GER).count();
            let s1_u = initial_units.iter().filter(|u| u.country == COUNTRY_POL).count();
            let s2_u = initial_units.iter().filter(|u| u.country == COUNTRY_COMINTERN).count();
            println!(
                "Imported from real save ({}): {} templates, {} divisions (Axis={}, Allies={}, Comintern={}, snapped={}), {} air wings (Axis={} / Allies={} / Comintern={} planes).",
                start_date,
                templates.len(),
                initial_units.len(),
                s0_u,
                s1_u,
                s2_u,
                snapped,
                initial_air_wings.len(),
                sd.air_planes[0],
                sd.air_planes[1],
                sd.air_planes[2]
            );
        }
    } else {
        // Compile directly from mod history OOB files
        let oob_pairs: Vec<(&str, CountryId)> = match theater.as_str() {
            "barbarossa_1941" => vec![
                ("history/units/GER_1939_nsb.txt", COUNTRY_GER),
                ("history/units/SOV_1939_nsb.txt", COUNTRY_POL),
            ],
            "europe_full" => vec![
                ("history/units/GER_1939_nsb.txt", COUNTRY_GER),
                ("history/units/ITA_1939_nsb.txt", COUNTRY_GER),
                ("history/units/POL_1939_nsb.txt", COUNTRY_POL),
                ("history/units/FRA_1939_nsb.txt", COUNTRY_POL),
                ("history/units/ENG_1939_nsb.txt", COUNTRY_POL),
                ("history/units/SOV_1939_nsb.txt", COUNTRY_POL),
            ],
            _ => vec![
                ("history/units/GER_1939_nsb.txt", COUNTRY_GER),
                ("history/units/POL_1939_nsb.txt", COUNTRY_POL),
            ],
        };
        let mut tmpl_lookup: HashMap<(CountryId, String), u16> = HashMap::new();
        let mut all_units = Vec::new();
        for (rel_path, cid) in oob_pairs {
            let full = mod_dir.join(rel_path);
            if !full.exists() {
                continue;
            }
            let (tmpls, units) = parse_oob(&full, cid)?;
            for rt in tmpls {
                let key = (rt.country, rt.name.clone());
                if !tmpl_lookup.contains_key(&key) {
                    let id = templates.len() as u16;
                    tmpl_lookup.insert(key, id);
                    templates.push(compile_template(id, &rt, theater == "europe_8nation"));
                }
            }
            all_units.extend(units);
        }

        let mut snapped_count = 0usize;
        let mut skipped_out = 0usize;
        for ru in all_units {
            let Some(&tid) = tmpl_lookup.get(&(ru.country, ru.template_name.clone())) else {
                continue;
            };
            let Some(&local_p) = mod_to_local.get(&ru.mod_prov_id) else {
                skipped_out += 1;
                continue;
            };
            let target_p = if provinces[local_p as usize].initial_owner == ru.country {
                local_p
            } else {
                snapped_count += 1;
                find_nearest_friendly(&provinces, &edges, local_p, ru.country).unwrap_or(local_p)
            };
            initial_units.push(UnitSpawn {
                name: ru.name,
                country: ru.country,
                template_id: tid,
                prov: target_p,
                experience: ru.experience,
                strength_factor: ru.strength_factor.clamp(0.3, 1.0),
            });
        }
        let s0_u = initial_units.iter().filter(|u| u.country == COUNTRY_GER).count();
        let s1_u = initial_units.iter().filter(|u| u.country == COUNTRY_POL).count();
        println!(
            "Compiled {} templates, {} active theater divisions (Side0={}, Side1={}; skipped={}, snapped={}).",
            templates.len(),
            initial_units.len(),
            s0_u,
            s1_u,
            skipped_out,
            snapped_count
        );

        let air_pairs: Vec<(&str, CountryId)> = match theater.as_str() {
            "barbarossa_1941" => vec![
                ("history/units/GER_1939_air_bba.txt", COUNTRY_GER),
                ("history/units/SOV_1939_air_bba.txt", COUNTRY_POL),
            ],
            "europe_full" => vec![
                ("history/units/GER_1939_air_bba.txt", COUNTRY_GER),
                ("history/units/ITA_1939_air_bba.txt", COUNTRY_GER),
                ("history/units/POL_1939_air_bba.txt", COUNTRY_POL),
                ("history/units/FRA_1939_air_bba.txt", COUNTRY_POL),
                ("history/units/ENG_1939_air_bba.txt", COUNTRY_POL),
                ("history/units/SOV_1939_air_bba.txt", COUNTRY_POL),
            ],
            _ => vec![
                ("history/units/GER_1939_air_bba.txt", COUNTRY_GER),
                ("history/units/POL_1939_air_bba.txt", COUNTRY_POL),
            ],
        };
        for (rel_path, cid) in air_pairs {
            let full = mod_dir.join(rel_path);
            if full.exists() {
                let wings = parse_air_oob(
                    &full,
                    cid,
                    &state_map,
                    &local_states,
                    &provinces,
                    &local_regions,
                )?;
                initial_air_wings.extend(wings);
            }
        }
        let s0_p: u32 = initial_air_wings.iter().filter(|w| w.country == COUNTRY_GER).map(|w| w.count as u32).sum();
        let s1_p: u32 = initial_air_wings.iter().filter(|w| w.country == COUNTRY_POL).map(|w| w.count as u32).sum();
        println!(
            "Compiled Air OOB: {} wings (Side0={} planes | Side1={} planes).",
            initial_air_wings.len(),
            s0_p,
            s1_p
        );
    }

    // 11. Build compact pixel-exact raster crop for Web 2D client
    let raster = build_raster_crop(
        bmp_w,
        bmp_h,
        &prov_pixels,
        &river_pixels,
        &is_land_arr,
        &mod_to_local,
    );
    println!(
        "Built Web map raster: {}x{} (crop @ ({}, {}), scale_div={}).",
        raster.width, raster.height, raster.crop_x0, raster.crop_y0, raster.scale_div
    );

    let (scen_name, default_max_days, cap0_mod, cap1_mod) = match theater.as_str() {
        "barbarossa_1941" => (
            "Magna Europa — 1941 Operation Barbarossa (GER vs SOV)".to_string(),
            180u16,
            berlin_mod,
            moscow_mod,
        ),
        "europe_8nation" => (
            "Magna Europa — MEGA v5 10-Year 8-Nation 3-Faction Full Europe (GER/ITA/AXM vs ENG/FRA/ALM/USA vs SOV)".to_string(),
            3650u16,
            berlin_mod,
            london_mod,
        ),
        "europe_3faction" => (
            "Magna Europa — M3 10-Year 3-Faction Full Europe (Axis vs Allies vs Comintern)".to_string(),
            3650u16,
            berlin_mod,
            london_mod,
        ),
        "europe_full" => (
            "Magna Europa — Full Europe Theater (All 20k+ Provinces)".to_string(),
            365u16,
            berlin_mod,
            moscow_mod,
        ),
        _ => (
            "Magna Europa — 1939 Fall Weiss (Poland)".to_string(),
            60u16,
            berlin_mod,
            warsaw_mod,
        ),
    };
    let max_days = max_days_override.unwrap_or(default_max_days);
    let cap0 = mod_to_local.get(&cap0_mod).copied().unwrap_or(0);
    let cap1 = mod_to_local.get(&cap1_mod).copied().unwrap_or(0);

    // Optional dormant reserve slots (`strength_factor = 0.0` -> `alive = false` initially)
    // so Layer 3 Grand Strategy can dynamically recruit & expand armies without changing tensor shapes!
    if reserve_slots_per_side > 0 {
        if theater == "europe_8nation" {
            let cap_ger = mod_to_local.get(&berlin_mod).copied().unwrap_or(cap0);
            let cap_ita = mod_to_local.get(&rome_mod).copied().unwrap_or(cap0);
            let cap_eng = mod_to_local.get(&london_mod).copied().unwrap_or(cap1);
            let cap_fra = mod_to_local.get(&paris_mod).copied().unwrap_or(cap1);
            let cap_alm = mod_to_local.get(&warsaw_mod).copied().unwrap_or(cap1);
            let cap_sov = mod_to_local.get(&moscow_mod).copied().unwrap_or(cap1);
            let cap_axm = provinces
                .iter()
                .filter(|p| p.initial_owner == NATION_AXM)
                .max_by_key(|p| p.vp)
                .map(|p| p.local_id)
                .unwrap_or(cap_ger);
            let scale = (reserve_slots_per_side as f32 / 180.0).clamp(0.25, 2.0);
            let nation_slots: [(CountryId, u16, usize); MAX_NATIONS] = [
                (NATION_GER, cap_ger, (140.0 * scale).round() as usize),
                (NATION_ITA, cap_ita, (64.0 * scale).round() as usize),
                (NATION_AXM, cap_axm, (56.0 * scale).round() as usize),
                (NATION_ENG, cap_eng, (84.0 * scale).round() as usize),
                (NATION_FRA, cap_fra, (72.0 * scale).round() as usize),
                (NATION_ALM, cap_alm, (48.0 * scale).round() as usize),
                (NATION_USA, cap_eng, (84.0 * scale).round() as usize),
                (NATION_SOV, cap_sov, (180.0 * scale).round() as usize),
            ];
            for (cid, cap_p, slots) in nation_slots {
                let tid = templates
                    .iter()
                    .position(|t| t.country == cid && !t.is_armor)
                    .or_else(|| templates.iter().position(|t| t.country == cid))
                    .unwrap_or(0) as u16;
                for r_i in 0..slots {
                    initial_units.push(UnitSpawn {
                        name: format!("Reserve-{}-{}", NATION_TAGS_8[cid as usize], r_i + 1),
                        country: cid,
                        template_id: tid,
                        prov: cap_p,
                        experience: 0.15,
                        strength_factor: 0.0,
                    });
                }
            }
            println!(
                "Added proportional 8-nation dormant reserve slots (total unit tensor slots={}).",
                initial_units.len()
            );
        } else {
            let cap2 = mod_to_local.get(&moscow_mod).copied().unwrap_or(cap1);
            let mut sides = vec![(COUNTRY_GER, cap0), (COUNTRY_POL, cap1)];
            if theater == "europe_3faction" {
                sides.push((COUNTRY_COMINTERN, cap2));
            }
            for (cid, cap_p) in sides {
                let tid = templates
                    .iter()
                    .position(|t| t.country == cid && !t.is_armor)
                    .or_else(|| templates.iter().position(|t| t.country == cid))
                    .unwrap_or(0) as u16;
                for r_i in 0..reserve_slots_per_side {
                    initial_units.push(UnitSpawn {
                        name: format!("Reserve-{}-{}", cid, r_i + 1),
                        country: cid,
                        template_id: tid,
                        prov: cap_p,
                        experience: 0.15,
                        strength_factor: 0.0,
                    });
                }
            }
            println!(
                "Added {} dormant recruitment reserve slots per faction (total unit tensor slots={}).",
                reserve_slots_per_side,
                initial_units.len()
            );
        }
    }

    let v5_meta = if is_8n_theater {
        Some(V5MapMeta {
            state_resources: v5_state_resources,
            state_dockyards: v5_state_dockyards,
            state_max_slots: v5_state_max_slots,
            state_core_mask: v5_state_core_mask,
            state_owner_tag: v5_state_owner_tag,
            prov_naval_base: v5_prov_naval_base,
            prov_coastal_bunker: v5_prov_coastal_bunker,
        })
    } else {
        None
    };

    let scenario = TheaterScenario {
        name: scen_name,
        start_date,
        max_days,
        defines,
        terrains,
        provinces,
        edges,
        max_degree,
        states: local_states,
        regions: local_regions,
        supply_hubs,
        railways: local_railways,
        templates,
        initial_units,
        initial_air_wings,
        ger_capital_prov: cap0,
        pol_capital_prov: cap1,
        raster,
        v5_meta,
    };

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let bytes = scenario.to_bytes()?;
    fs::write(&out_path, &bytes)?;
    println!(
        "Saved {} ({:.2} MB) successfully!",
        out_path.display(),
        bytes.len() as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn find_nearest_friendly(
    provinces: &[ProvinceData],
    edges: &[ProvinceEdge],
    start: u16,
    country: CountryId,
) -> Option<u16> {
    let mut visited = vec![false; provinces.len()];
    let mut q = VecDeque::new();
    visited[start as usize] = true;
    q.push_back(start);
    while let Some(u) = q.pop_front() {
        let p = &provinces[u as usize];
        if p.initial_owner == country {
            return Some(u);
        }
        let s = p.edge_start as usize;
        let e = s + p.edge_len as usize;
        for edge in &edges[s..e] {
            if !visited[edge.to as usize] {
                visited[edge.to as usize] = true;
                q.push_back(edge.to);
            }
        }
    }
    None
}

fn build_raster_crop(
    bmp_w: usize,
    bmp_h: usize,
    prov_pixels: &[u32],
    river_pixels: &[u8],
    is_land_arr: &[bool],
    mod_to_local: &HashMap<u32, u16>,
) -> MapRaster {
    let mut min_x = bmp_w;
    let mut max_x = 0usize;
    let mut min_y = bmp_h;
    let mut max_y = 0usize;

    for y in 0..bmp_h {
        let row = y * bmp_w;
        for x in 0..bmp_w {
            let pid = prov_pixels[row + x];
            if mod_to_local.contains_key(&pid) {
                if x < min_x {
                    min_x = x;
                }
                if x > max_x {
                    max_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if y > max_y {
                    max_y = y;
                }
            }
        }
    }

    let pad = 16usize;
    let x0 = min_x.saturating_sub(pad);
    let y0 = min_y.saturating_sub(pad);
    let x1 = (max_x + pad).min(bmp_w - 1);
    let y1 = (max_y + pad).min(bmp_h - 1);
    let raw_w = x1 - x0 + 1;
    let raw_h = y1 - y0 + 1;

    // Keep raster crisp & compact (~<= 1365px wide even for 4096x3072 Full Europe!)
    let scale_div: usize = if raw_w > 2400 || raw_h > 2000 {
        3
    } else if raw_w > 1100 || raw_h > 900 {
        2
    } else {
        1
    };
    let w = (raw_w + scale_div - 1) / scale_div;
    let h = (raw_h + scale_div - 1) / scale_div;

    let mut prov_grid = vec![u16::MAX; w * h];
    let mut overlay_flags = vec![0u8; w * h];

    for gy in 0..h {
        let sy = (y0 + gy * scale_div).min(bmp_h - 1);
        for gx in 0..w {
            let sx = (x0 + gx * scale_div).min(bmp_w - 1);
            let idx = sy * bmp_w + sx;
            let pid = prov_pixels[idx];
            let dst = gy * w + gx;
            if let Some(&loc) = mod_to_local.get(&pid) {
                prov_grid[dst] = loc;
            }
            let mut flags = 0u8;
            if pid == 0 || !is_land_arr.get(pid as usize).copied().unwrap_or(false) {
                flags |= 8; // water
            }
            // Check river across the scale_div block so thin rivers don't vanish
            let mut max_r = 0u8;
            for dy in 0..scale_div {
                for dx in 0..scale_div {
                    let rx = (sx + dx).min(bmp_w - 1);
                    let ry = (sy + dy).min(bmp_h - 1);
                    let r = river_pixels[ry * bmp_w + rx];
                    if (7..=11).contains(&r) {
                        max_r = 2;
                    } else if r <= 6 && max_r < 1 {
                        max_r = 1;
                    }
                }
            }
            if max_r == 1 {
                flags |= 2;
            } else if max_r == 2 {
                flags |= 4;
            }
            overlay_flags[dst] = flags;
        }
    }

    // Mark borders
    for gy in 0..h {
        for gx in 0..w {
            let dst = gy * w + gx;
            let cur = prov_grid[dst];
            if cur == u16::MAX {
                continue;
            }
            let right = if gx + 1 < w { prov_grid[dst + 1] } else { cur };
            let down = if gy + 1 < h { prov_grid[dst + w] } else { cur };
            if right != cur || down != cur {
                overlay_flags[dst] |= 1;
            }
        }
    }

    MapRaster {
        width: w as u16,
        height: h as u16,
        crop_x0: x0 as u16,
        crop_y0: y0 as u16,
        scale_div: scale_div as u8,
        prov_grid,
        overlay_flags,
    }
}

fn parse_defines(path: &Path) -> Result<SimDefines> {
    let mut d = SimDefines::default();
    let txt = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let re = Regex::new(r"NDefines\.(\w+)\.(\w+)\s*=\s*([0-9eE.+\-]+)")?;
    for cap in re.captures_iter(&txt) {
        let key = format!("{}.{}", &cap[1], &cap[2]);
        let Ok(val) = cap[3].parse::<f32>() else {
            continue;
        };
        match key.as_str() {
            "NGame.MAP_SCALE_PIXEL_TO_KM" => d.map_scale_pixel_to_km = val,
            "NMilitary.LAND_SPEED_MODIFIER" => d.land_speed_modifier = val,
            "NMilitary.MIN_SUPPLY_CONSUMPTION" => d.min_supply_consumption = val,
            "NSupply.CAPITAL_SUPPLY_BASE" => d.capital_supply_base = val,
            "NSupply.CAPITAL_INITIAL_SUPPLY_FLOW" => d.capital_initial_supply_flow = val,
            "NSupply.CAPITAL_STARTING_PENALTY_PER_PROVINCE" => {
                d.capital_starting_penalty_per_prov = val
            }
            "NSupply.CAPITAL_ADDED_PENALTY_PER_PROVINCE" => d.capital_added_penalty_per_prov = val,
            "NSupply.NODE_INITIAL_SUPPLY_FLOW" => d.node_initial_supply_flow = val,
            "NSupply.NODE_STARTING_PENALTY_PER_PROVINCE" => d.node_starting_penalty_per_prov = val,
            "NSupply.NODE_ADDED_PENALTY_PER_PROVINCE" => d.node_added_penalty_per_prov = val,
            "NSupply.INFRA_TO_SUPPLY" => d.infra_to_supply = val,
            "NSupply.VP_TO_SUPPLY_BONUS_CONVERSION" => d.vp_to_supply_bonus = val,
            "NSupply.NAVAL_BASE_INITIAL_SUPPLY_FLOW" => d.naval_base_initial_supply_flow = val,
            "NSupply.NUM_RAILWAYS_TRAIN_FACTOR" => d.num_railways_train_factor = val,
            "NSupply.TRUCK_ATTRITION" => d.truck_attrition = val,
            "NMilitary.CORPS_COMMANDER_DIVISIONS_CAP" => d.corps_commander_cap = val as u16,
            "NMilitary.FIELD_MARSHAL_DIVISIONS_CAP" => d.field_marshal_cap = val as u16,
            "NBuildings.RADAR_RANGE_BASE" => d.radar_range_base = val,
            "NBuildings.RADAR_RANGE_MIN" => d.radar_range_min = val,
            "NBuildings.RADAR_RANGE_MAX" => d.radar_range_max = val,
            "NAir.AIR_REGION_SUPERIORITY_PIXEL_SCALE" => d.air_region_superiority_pixel_scale = val,
            _ => {}
        }
    }
    Ok(d)
}

fn parse_terrains(path: &Path) -> Result<Vec<TerrainParams>> {
    let mut out = vec![TerrainParams::default(); 10];
    let txt = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    // Strip comments
    let clean: String = txt
        .lines()
        .map(|l| l.split('#').next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");

    let cat_names = [
        ("plains", TerrainType::Plains),
        ("forest", TerrainType::Forest),
        ("hills", TerrainType::Hills),
        ("mountain", TerrainType::Mountain),
        ("urban", TerrainType::Urban),
        ("marsh", TerrainType::Marsh),
        ("desert", TerrainType::Desert),
        ("jungle", TerrainType::Jungle),
    ];

    // Find categories = { ... } section
    let cat_pos = clean.find("categories").unwrap_or(0);
    let section = &clean[cat_pos..];

    let re_f = |name: &str| Regex::new(&format!(r"\b{}\s*=\s*([0-9.+\-]+)", name)).unwrap();
    let re_move = re_f("movement_cost");
    let re_cw = re_f("combat_width");
    let re_csw = re_f("combat_support_width");
    let re_att = re_f("attack");
    let re_attr = re_f("attrition");
    let re_sup = re_f("supply_flow_penalty_factor");

    for (name, tt) in cat_names {
        let pat = Regex::new(&format!(r"\b{}\s*=\s*\{{", name))?;
        if let Some(m) = pat.find(section) {
            if let Some(body) = extract_braced_body(&section[m.end() - 1..]) {
                let mut p = TerrainParams::default();
                if let Some(c) = re_move.captures(body) {
                    p.movement_cost = c[1].parse().unwrap_or(1.0);
                }
                if let Some(c) = re_cw.captures(body) {
                    p.combat_width = c[1].parse().unwrap_or(70.0);
                }
                if let Some(c) = re_csw.captures(body) {
                    p.combat_support_width = c[1].parse().unwrap_or(35.0);
                }
                if let Some(c) = re_att.captures(body) {
                    p.attack_modifier = c[1].parse().unwrap_or(0.0);
                }
                if let Some(c) = re_attr.captures(body) {
                    p.attrition = c[1].parse().unwrap_or(0.0);
                }
                if let Some(c) = re_sup.captures(body) {
                    p.supply_flow_penalty = c[1].parse().unwrap_or(0.0);
                }
                out[tt as usize] = p;
            }
        }
    }
    Ok(out)
}

fn extract_braced_body(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'{') {
        return None;
    }
    let mut depth = 0i32;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'{' {
            depth += 1;
        } else if b == b'}' {
            depth -= 1;
            if depth == 0 {
                return Some(&s[1..i]);
            }
        }
    }
    None
}

fn parse_definition_csv(
    path: &Path,
) -> Result<(HashMap<u32, RawProvDef>, HashMap<(u8, u8, u8), u32>)> {
    let txt = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut defs = HashMap::with_capacity(45_000);
    let mut rgb_map = HashMap::with_capacity(45_000);
    for line in txt.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(';').collect();
        if parts.len() < 7 {
            continue;
        }
        let Ok(id) = parts[0].parse::<u32>() else {
            continue;
        };
        let r: u8 = parts[1].parse().unwrap_or(0);
        let g: u8 = parts[2].parse().unwrap_or(0);
        let b: u8 = parts[3].parse().unwrap_or(0);
        let is_land = parts[4].eq_ignore_ascii_case("land");
        let is_coastal = parts[5].eq_ignore_ascii_case("true");
        let terrain = TerrainType::from_name(parts[6]);
        defs.insert(
            id,
            RawProvDef {
                id,
                r,
                g,
                b,
                is_land,
                is_coastal,
                terrain,
            },
        );
        rgb_map.insert((r, g, b), id);
    }
    Ok((defs, rgb_map))
}

fn parse_provinces_bmp(
    path: &Path,
    rgb_map: &HashMap<(u8, u8, u8), u32>,
) -> Result<(usize, usize, Vec<u32>)> {
    let data = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    anyhow::ensure!(data.len() >= 54 && &data[0..2] == b"BM", "invalid BMP");
    let offset = u32::from_le_bytes(data[10..14].try_into()?) as usize;
    let w = i32::from_le_bytes(data[18..22].try_into()?) as usize;
    let h_raw = i32::from_le_bytes(data[22..26].try_into()?);
    let bottom_up = h_raw > 0;
    let h = h_raw.unsigned_abs() as usize;
    let bpp = u16::from_le_bytes(data[28..30].try_into()?);
    anyhow::ensure!(bpp == 24, "expected 24-bit provinces.bmp, got {}", bpp);

    let row_stride = ((w * 3 + 3) / 4) * 4;
    let mut out = vec![0u32; w * h];
    for bmp_row in 0..h {
        let y = if bottom_up { h - 1 - bmp_row } else { bmp_row };
        let src_row = offset + bmp_row * row_stride;
        let dst_row = y * w;
        for x in 0..w {
            let p = src_row + x * 3;
            let b = data[p];
            let g = data[p + 1];
            let r = data[p + 2];
            if let Some(&pid) = rgb_map.get(&(r, g, b)) {
                out[dst_row + x] = pid;
            }
        }
    }
    Ok((w, h, out))
}

fn parse_rivers_bmp(path: &Path) -> Result<(usize, usize, Vec<u8>)> {
    let data = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    anyhow::ensure!(data.len() >= 54 && &data[0..2] == b"BM", "invalid rivers BMP");
    let offset = u32::from_le_bytes(data[10..14].try_into()?) as usize;
    let w = i32::from_le_bytes(data[18..22].try_into()?) as usize;
    let h_raw = i32::from_le_bytes(data[22..26].try_into()?);
    let bottom_up = h_raw > 0;
    let h = h_raw.unsigned_abs() as usize;
    let bpp = u16::from_le_bytes(data[28..30].try_into()?);
    anyhow::ensure!(bpp == 8, "expected 8-bit rivers.bmp, got {}", bpp);

    let row_stride = ((w + 3) / 4) * 4;
    let mut out = vec![255u8; w * h];
    for bmp_row in 0..h {
        let y = if bottom_up { h - 1 - bmp_row } else { bmp_row };
        let src_row = offset + bmp_row * row_stride;
        let dst_row = y * w;
        out[dst_row..dst_row + w].copy_from_slice(&data[src_row..src_row + w]);
    }
    Ok((w, h, out))
}

fn parse_adjacencies_csv(
    path: &Path,
    is_land: &[bool],
    straits: &mut HashSet<(u32, u32)>,
    impassables: &mut HashSet<(u32, u32)>,
) -> Result<()> {
    let txt = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    for line in txt.lines().skip(1) {
        let parts: Vec<&str> = line.split(';').collect();
        if parts.len() < 3 {
            continue;
        }
        let (Ok(a), Ok(b)) = (parts[0].trim().parse::<u32>(), parts[1].trim().parse::<u32>()) else {
            continue;
        };
        let ty = parts[2].trim().to_ascii_lowercase();
        let key = if a < b { (a, b) } else { (b, a) };
        if ty == "impassable" {
            impassables.insert(key);
        } else if ty == "sea" {
            if is_land.get(a as usize).copied().unwrap_or(false)
                && is_land.get(b as usize).copied().unwrap_or(false)
            {
                straits.insert(key);
            }
        }
    }
    Ok(())
}

fn parse_supply_nodes(path: &Path) -> Result<HashSet<u32>> {
    let txt = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut set = HashSet::new();
    for line in txt.lines() {
        let nums: Vec<u32> = line
            .split('#')
            .next()
            .unwrap_or("")
            .split_whitespace()
            .filter_map(|t| t.parse::<u32>().ok())
            .collect();
        if nums.len() >= 2 {
            set.insert(nums[1]);
        }
    }
    Ok(set)
}

fn parse_railways(path: &Path) -> Result<HashMap<(u32, u32), u8>> {
    let txt = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut map: HashMap<(u32, u32), u8> = HashMap::new();
    for line in txt.lines() {
        let nums: Vec<u32> = line
            .split('#')
            .next()
            .unwrap_or("")
            .split_whitespace()
            .filter_map(|t| t.parse::<u32>().ok())
            .collect();
        if nums.len() >= 4 {
            let level = nums[0].min(5) as u8;
            let chain = &nums[2..];
            for w in chain.windows(2) {
                let key = if w[0] < w[1] {
                    (w[0], w[1])
                } else {
                    (w[1], w[0])
                };
                let entry = map.entry(key).or_insert(0);
                if level > *entry {
                    *entry = level;
                }
            }
        }
    }
    Ok(map)
}

fn parse_date_tuple(s: &str) -> Option<(u32, u32, u32)> {
    let parts: Vec<u32> = s
        .split(|c: char| !c.is_ascii_digit())
        .filter(|p| !p.is_empty())
        .filter_map(|p| p.parse::<u32>().ok())
        .collect();
    if parts.len() >= 3 && parts[0] >= 1900 {
        Some((parts[0], parts[1], parts[2]))
    } else {
        None
    }
}

/// Remove all `YYYY.M.D = { ... }` dated sub-blocks from a state `history` body so base 1936 regexes
/// never accidentally match 1939/1941 buildings, VPs, or forts!
fn strip_dated_blocks(hist_body: &str, re_date: &Regex) -> String {
    let mut out = String::with_capacity(hist_body.len());
    let bytes = hist_body.as_bytes();
    let mut cursor = 0usize;
    for m in re_date.find_iter(hist_body) {
        if m.start() < cursor {
            continue;
        }
        out.push_str(&hist_body[cursor..m.start()]);
        // Find matching closing brace starting from the `{` at `m.end() - 1`
        let open_pos = m.end() - 1;
        let mut depth = 0i32;
        let mut end_pos = hist_body.len();
        for (i, &b) in bytes[open_pos..].iter().enumerate() {
            if b == b'{' {
                depth += 1;
            } else if b == b'}' {
                depth -= 1;
                if depth == 0 {
                    end_pos = open_pos + i + 1;
                    break;
                }
            }
        }
        cursor = end_pos;
    }
    if cursor < hist_body.len() {
        out.push_str(&hist_body[cursor..]);
    }
    out
}

fn state_category_slots(cat: &str) -> u8 {
    match cat {
        "wasteland" | "enclave" | "tiny_island" => 0,
        "pastoral" | "small_island" => 1,
        "rural" => 2,
        "town" => 4,
        "large_town" => 5,
        "city" => 6,
        "large_city" => 8,
        "metropolis" => 10,
        "megalopolis" => 12,
        _ => 4,
    }
}

fn parse_states(dir: &Path, cutoff_date: (u32, u32, u32)) -> Result<Vec<RawState>> {
    let re_id = Regex::new(r"\bid\s*=\s*(\d+)")?;
    let re_manpower = Regex::new(r"\bmanpower\s*=\s*(\d+)")?;
    let re_state_cat = Regex::new(r"\bstate_category\s*=\s*([a-z_]+)")?;
    let re_res_block = Regex::new(r"\bresources\s*=\s*\{")?;
    let re_res_entry = Regex::new(r"\b(oil|steel|aluminium|tungsten|chromium|rubber|coal)\s*=\s*([0-9.]+)")?;
    let re_owner = Regex::new(r"\bowner\s*=\s*([A-Z0-9]{3})")?;
    let re_core_any = Regex::new(r"\badd_core_of\s*=\s*([A-Z0-9]{3})")?;
    let re_core_ger = Regex::new(r"\badd_core_of\s*=\s*GER\b")?;
    let re_core_pol = Regex::new(r"\badd_core_of\s*=\s*POL\b")?;
    let re_infra = Regex::new(r"\binfrastructure\s*=\s*(\d+)")?;
    let re_civ = Regex::new(r"\bindustrial_complex\s*=\s*(\d+)")?;
    let re_mil = Regex::new(r"\barms_factory\s*=\s*(\d+)")?;
    let re_dockyard = Regex::new(r"\bdockyard\s*=\s*(\d+)")?;
    let re_airbase = Regex::new(r"\bair_base\s*=\s*(\d+)")?;
    let re_radar = Regex::new(r"\bradar_station\s*=\s*(\d+)")?;
    let re_aa = Regex::new(r"\banti_air_building\s*=\s*(\d+)")?;
    let re_vp = Regex::new(r"victory_points\s*=\s*\{([^}]+)\}")?;
    let re_provs = Regex::new(r"provinces\s*=\s*\{([^}]+)\}")?;
    let re_date = Regex::new(r"(\d{4})\.(\d{1,2})\.(\d{1,2})\s*=\s*\{")?;
    let re_bunker = Regex::new(r"(\d+)\s*=\s*\{[^}]*\bbunker\s*=\s*(\d+)")?;
    let re_naval_base = Regex::new(r"(\d+)\s*=\s*\{[^}]*\bnaval_base\s*=\s*(\d+)")?;
    let re_cbunker = Regex::new(r"(\d+)\s*=\s*\{[^}]*\bcoastal_bunker\s*=\s*(\d+)")?;

    let mut out = Vec::with_capacity(3100);
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("txt") {
            continue;
        }
        let raw_bytes = fs::read(&path)?;
        let txt = String::from_utf8_lossy(&raw_bytes);
        let clean: String = txt
            .lines()
            .map(|l| l.split('#').next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n");

        let Some(id_cap) = re_id.captures(&clean) else {
            continue;
        };
        let id: u32 = id_cap[1].parse().unwrap_or(0);
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("state")
            .to_string();

        let provinces: Vec<u32> = re_provs
            .captures(&clean)
            .map(|c| {
                c[1].split_whitespace()
                    .filter_map(|t| t.parse::<u32>().ok())
                    .collect()
            })
            .unwrap_or_default();

        // Parse exact state resources `[oil, steel, aluminium, tungsten, chromium, rubber, coal]`
        let mut resources = [0.0f32; 7];
        if let Some(rm) = re_res_block.find(&clean) {
            if let Some(rb) = extract_braced_body(&clean[rm.end() - 1..]) {
                for cap in re_res_entry.captures_iter(rb) {
                    let val: f32 = cap[2].parse().unwrap_or(0.0);
                    let idx = match &cap[1] {
                        "oil" => 0,
                        "steel" => 1,
                        "aluminium" => 2,
                        "tungsten" => 3,
                        "chromium" => 4,
                        "rubber" => 5,
                        "coal" => 6,
                        _ => continue,
                    };
                    resources[idx] += val;
                }
            }
        }
        let max_slots = re_state_cat
            .captures(&clean)
            .map(|c| state_category_slots(&c[1]))
            .unwrap_or(4);

        // Extract history block and STRIP all dated blocks before reading base 1936 state!
        let hist_body = clean
            .find("history")
            .and_then(|pos| clean[pos..].find('{').map(|o| &clean[pos + o..]))
            .and_then(extract_braced_body)
            .unwrap_or(&clean);
        let base_hist = strip_dated_blocks(hist_body, &re_date);

        let mut owner = re_owner
            .captures(&base_hist)
            .map(|c| c[1].to_string())
            .unwrap_or_else(|| "UNK".to_string());
        let mut infra: u8 = re_infra.captures(&base_hist).and_then(|c| c[1].parse().ok()).unwrap_or(2);
        let mut civ: u8 = re_civ.captures(&base_hist).and_then(|c| c[1].parse().ok()).unwrap_or(0);
        let mut mil: u8 = re_mil.captures(&base_hist).and_then(|c| c[1].parse().ok()).unwrap_or(0);
        let mut dockyard: u8 = re_dockyard.captures(&base_hist).and_then(|c| c[1].parse().ok()).unwrap_or(0);
        let mut air_base: u8 = re_airbase.captures(&base_hist).and_then(|c| c[1].parse().ok()).unwrap_or(0);
        let mut radar: u8 = re_radar.captures(&base_hist).and_then(|c| c[1].parse().ok()).unwrap_or(0);
        let mut anti_air: u8 = re_aa.captures(&base_hist).and_then(|c| c[1].parse().ok()).unwrap_or(0);

        let mut core_tags: Vec<String> = re_core_any
            .captures_iter(&base_hist)
            .map(|c| c[1].to_string())
            .collect();
        let mut vps = HashMap::new();
        for cap in re_vp.captures_iter(&base_hist) {
            let nums: Vec<u32> = cap[1]
                .split_whitespace()
                .filter_map(|t| t.parse::<u32>().ok())
                .collect();
            for chunk in nums.chunks_exact(2) {
                vps.insert(chunk[0], chunk[1].min(u16::MAX as u32) as u16);
            }
        }
        let mut forts = HashMap::new();
        for cap in re_bunker.captures_iter(&base_hist) {
            if let (Ok(pid), Ok(lvl)) = (cap[1].parse::<u32>(), cap[2].parse::<u8>()) {
                forts.insert(pid, lvl);
            }
        }
        let mut naval_bases = HashMap::new();
        for cap in re_naval_base.captures_iter(&base_hist) {
            if let (Ok(pid), Ok(lvl)) = (cap[1].parse::<u32>(), cap[2].parse::<u8>()) {
                naval_bases.insert(pid, lvl);
            }
        }
        let mut coastal_bunkers = HashMap::new();
        for cap in re_cbunker.captures_iter(&base_hist) {
            if let (Ok(pid), Ok(lvl)) = (cap[1].parse::<u32>(), cap[2].parse::<u8>()) {
                coastal_bunkers.insert(pid, lvl);
            }
        }

        // Apply ONLY dated blocks with date <= cutoff_date in chronological order!
        let mut dated_blocks: Vec<((u32, u32, u32), &str)> = Vec::new();
        for cap in re_date.captures_iter(hist_body) {
            let y: u32 = cap[1].parse().unwrap_or(9999);
            let m: u32 = cap[2].parse().unwrap_or(1);
            let d: u32 = cap[3].parse().unwrap_or(1);
            if (y, m, d) <= cutoff_date {
                let m0 = cap.get(0).unwrap();
                if let Some(body) = extract_braced_body(&hist_body[m0.end() - 1..]) {
                    dated_blocks.push(((y, m, d), body));
                }
            }
        }
        dated_blocks.sort_by_key(|k| k.0);
        for (_, body) in dated_blocks {
            if let Some(c) = re_owner.captures(body) { owner = c[1].to_string(); }
            if let Some(c) = re_infra.captures(body) { infra = c[1].parse().unwrap_or(infra); }
            if let Some(c) = re_civ.captures(body) { civ = c[1].parse().unwrap_or(civ); }
            if let Some(c) = re_mil.captures(body) { mil = c[1].parse().unwrap_or(mil); }
            if let Some(c) = re_dockyard.captures(body) { dockyard = c[1].parse().unwrap_or(dockyard); }
            if let Some(c) = re_airbase.captures(body) { air_base = c[1].parse().unwrap_or(air_base); }
            if let Some(c) = re_radar.captures(body) { radar = c[1].parse().unwrap_or(radar); }
            if let Some(c) = re_aa.captures(body) { anti_air = c[1].parse().unwrap_or(anti_air); }
            for c in re_core_any.captures_iter(body) {
                let tag = c[1].to_string();
                if !core_tags.contains(&tag) { core_tags.push(tag); }
            }
            for cap in re_vp.captures_iter(body) {
                let nums: Vec<u32> = cap[1].split_whitespace().filter_map(|t| t.parse::<u32>().ok()).collect();
                for chunk in nums.chunks_exact(2) {
                    vps.insert(chunk[0], chunk[1].min(u16::MAX as u32) as u16);
                }
            }
            for cap in re_bunker.captures_iter(body) {
                if let (Ok(pid), Ok(lvl)) = (cap[1].parse::<u32>(), cap[2].parse::<u8>()) {
                    forts.insert(pid, lvl);
                }
            }
            for cap in re_naval_base.captures_iter(body) {
                if let (Ok(pid), Ok(lvl)) = (cap[1].parse::<u32>(), cap[2].parse::<u8>()) {
                    naval_bases.insert(pid, lvl);
                }
            }
            for cap in re_cbunker.captures_iter(body) {
                if let (Ok(pid), Ok(lvl)) = (cap[1].parse::<u32>(), cap[2].parse::<u8>()) {
                    coastal_bunkers.insert(pid, lvl);
                }
            }
        }

        let manpower: u32 = re_manpower
            .captures(&clean)
            .and_then(|c| c[1].parse().ok())
            .unwrap_or(0);

        out.push(RawState {
            id,
            name,
            owner,
            is_core_ger: core_tags.iter().any(|t| t == "GER") || re_core_ger.is_match(&base_hist),
            is_core_pol: core_tags.iter().any(|t| t == "POL") || re_core_pol.is_match(&base_hist),
            core_tags,
            manpower,
            infra,
            civ,
            mil,
            dockyard,
            max_slots,
            resources,
            air_base,
            radar,
            anti_air,
            provinces,
            vps,
            forts,
            naval_bases,
            coastal_bunkers,
        });
    }
    Ok(out)
}

fn parse_oob(path: &Path, country: CountryId) -> Result<(Vec<RawTemplate>, Vec<RawUnit>)> {
    let raw = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let txt = String::from_utf8_lossy(&raw);
    let clean: String = txt
        .lines()
        .map(|l| l.split('#').next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");

    let re_tmpl = Regex::new(r"division_template\s*=\s*\{")?;
    let re_name = Regex::new(r#"name\s*=\s*"([^"]+)""#)?;
    let re_reg_block = Regex::new(r"regiments\s*=\s*\{")?;
    let re_sup_block = Regex::new(r"support\s*=\s*\{")?;
    let re_unit_entry = Regex::new(r"([a-zA-Z0-9_]+)\s*=\s*\{\s*x\s*=")?;

    let mut templates = Vec::new();
    for m in re_tmpl.find_iter(&clean) {
        let Some(body) = extract_braced_body(&clean[m.end() - 1..]) else {
            continue;
        };
        let Some(nc) = re_name.captures(body) else {
            continue;
        };
        let name = nc[1].to_string();
        let mut regiments = HashMap::new();
        if let Some(rm) = re_reg_block.find(body) {
            if let Some(rb) = extract_braced_body(&body[rm.end() - 1..]) {
                for cap in re_unit_entry.captures_iter(rb) {
                    *regiments.entry(cap[1].to_string()).or_insert(0) += 1;
                }
            }
        }
        let mut supports = HashSet::new();
        if let Some(sm) = re_sup_block.find(body) {
            if let Some(sb) = extract_braced_body(&body[sm.end() - 1..]) {
                for cap in re_unit_entry.captures_iter(sb) {
                    supports.insert(cap[1].to_string());
                }
            }
        }
        templates.push(RawTemplate {
            name,
            country,
            regiments,
            supports,
        });
    }

    let re_div = Regex::new(r"\bdivision\s*=\s*\{")?;
    let re_loc = Regex::new(r"\blocation\s*=\s*(\d+)")?;
    let re_dt = Regex::new(r#"division_template\s*=\s*"([^"]+)""#)?;
    let re_exp = Regex::new(r"\bstart_experience_factor\s*=\s*([0-9.]+)")?;
    let re_eq = Regex::new(r"\bstart_equipment_factor\s*=\s*([0-9.]+)")?;

    let mut units = Vec::new();
    let mut seq = 1u32;
    for m in re_div.find_iter(&clean) {
        let Some(body) = extract_braced_body(&clean[m.end() - 1..]) else {
            continue;
        };
        let Some(lc) = re_loc.captures(body) else {
            continue;
        };
        let Some(tc) = re_dt.captures(body) else {
            continue;
        };
        let prov: u32 = lc[1].parse().unwrap_or(0);
        let template_name = tc[1].to_string();
        let name = re_name
            .captures(body)
            .map(|c| c[1].to_string())
            .unwrap_or_else(|| format!("{} #{}", template_name, seq));
        seq += 1;
        let experience = re_exp
            .captures(body)
            .and_then(|c| c[1].parse().ok())
            .unwrap_or(0.25);
        let strength_factor = re_eq
            .captures(body)
            .and_then(|c| c[1].parse().ok())
            .unwrap_or(1.0);
        units.push(RawUnit {
            name,
            country,
            template_name,
            mod_prov_id: prov,
            experience,
            strength_factor,
        });
    }

    Ok((templates, units))
}

/// Compile HOI4 1939-era battalion/support stats (with Magna Europa halved battalion manpower/supply).
fn compile_template(id: u16, rt: &RawTemplate, is_8nation: bool) -> DivisionTemplate {
    struct BatStat {
        width: f32,
        org: f32,
        hp: f32,
        speed: f32,
        soft: f32,
        hard: f32,
        def: f32,
        brk: f32,
        hardness: f32,
        armor: f32,
        pierce: f32,
        supply: f32,
        manpower: u32,
        ic: f32,
    }

    let bat = |name: &str| -> BatStat {
        match name {
            "infantry" | "paratrooper" | "marine" => BatStat {
                width: 2.0,
                org: 60.0,
                hp: 25.0,
                speed: 4.0,
                soft: 9.0,
                hard: 1.5,
                def: 28.0,
                brk: 4.0,
                hardness: 0.0,
                armor: 0.0,
                pierce: 4.0,
                supply: 0.054,
                manpower: 500,
                ic: 25.0,
            },
            "mountaineers" => BatStat {
                width: 2.0,
                org: 70.0,
                hp: 20.0,
                speed: 4.0,
                soft: 9.5,
                hard: 1.5,
                def: 31.0,
                brk: 5.5,
                hardness: 0.0,
                armor: 0.0,
                pierce: 4.0,
                supply: 0.054,
                manpower: 500,
                ic: 30.0,
            },
            "cavalry" => BatStat {
                width: 2.0,
                org: 70.0,
                hp: 25.0,
                speed: 6.4,
                soft: 8.5,
                hard: 1.2,
                def: 24.0,
                brk: 4.5,
                hardness: 0.0,
                armor: 0.0,
                pierce: 3.5,
                supply: 0.09,
                manpower: 500,
                ic: 28.0,
            },
            "motorized" => BatStat {
                width: 2.0,
                org: 60.0,
                hp: 25.0,
                speed: 12.0,
                soft: 9.5,
                hard: 1.5,
                def: 28.0,
                brk: 5.5,
                hardness: 0.10,
                armor: 0.0,
                pierce: 4.0,
                supply: 0.11,
                manpower: 600,
                ic: 65.0,
            },
            "light_armor" => BatStat {
                width: 2.0,
                org: 10.0,
                hp: 2.0,
                speed: 10.0,
                soft: 16.0,
                hard: 7.0,
                def: 5.0,
                brk: 30.0,
                hardness: 0.80,
                armor: 15.0,
                pierce: 20.0,
                supply: 0.198,
                manpower: 250,
                ic: 210.0,
            },
            "medium_armor" => BatStat {
                width: 2.0,
                org: 10.0,
                hp: 2.0,
                speed: 8.0,
                soft: 22.0,
                hard: 14.0,
                def: 6.0,
                brk: 42.0,
                hardness: 0.85,
                armor: 38.0,
                pierce: 42.0,
                supply: 0.22,
                manpower: 250,
                ic: 320.0,
            },
            "artillery_brigade" => BatStat {
                width: 3.0,
                org: 0.0,
                hp: 0.6,
                speed: 4.0,
                soft: 25.0,
                hard: 2.0,
                def: 10.0,
                brk: 6.0,
                hardness: 0.0,
                armor: 0.0,
                pierce: 5.0,
                supply: 0.14,
                manpower: 250,
                ic: 80.0,
            },
            _ => BatStat {
                width: 2.0,
                org: 50.0,
                hp: 20.0,
                speed: 4.0,
                soft: 7.0,
                hard: 1.0,
                def: 20.0,
                brk: 3.5,
                hardness: 0.0,
                armor: 0.0,
                pierce: 3.5,
                supply: 0.06,
                manpower: 450,
                ic: 25.0,
            },
        }
    };

    let mut total_bats = 0.0f32;
    let mut width = 0.0f32;
    let mut org_sum = 0.0f32;
    let mut hp = 0.0f32;
    let mut min_speed = 99.0f32;
    let mut soft = 0.0f32;
    let mut hard = 0.0f32;
    let mut def = 0.0f32;
    let mut brk = 0.0f32;
    let mut hardness_sum = 0.0f32;
    let mut max_armor = 0.0f32;
    let mut armor_sum = 0.0f32;
    let mut max_pierce = 0.0f32;
    let mut pierce_sum = 0.0f32;
    let mut supply = 0.0f32;
    let mut manpower = 0u32;
    let mut ic = 0.0f32;
    let mut armor_bats = 0u16;
    let mut mot_bats = 0u16;

    for (bname, &cnt) in &rt.regiments {
        let s = bat(bname);
        let c = cnt as f32;
        total_bats += c;
        width += s.width * c;
        org_sum += s.org * c;
        hp += s.hp * c;
        if s.speed < min_speed {
            min_speed = s.speed;
        }
        soft += s.soft * c;
        hard += s.hard * c;
        def += s.def * c;
        brk += s.brk * c;
        hardness_sum += s.hardness * c;
        armor_sum += s.armor * c;
        if s.armor > max_armor {
            max_armor = s.armor;
        }
        pierce_sum += s.pierce * c;
        if s.pierce > max_pierce {
            max_pierce = s.pierce;
        }
        supply += s.supply * c;
        manpower += s.manpower * cnt as u32;
        ic += s.ic * c;
        if bname.contains("armor") {
            armor_bats += cnt;
        }
        if bname == "motorized" || bname.contains("armor") {
            mot_bats += cnt;
        }
    }

    let mut max_entrenchment = 5.0f32;
    let mut river_attack_bonus = 0.0f32;
    let mut recon = 0.0f32;

    for sup in &rt.supports {
        total_bats += 1.0;
        match sup.as_str() {
            "engineer" => {
                org_sum += 20.0;
                hp += 2.0;
                def += 6.0;
                max_entrenchment += 5.0;
                river_attack_bonus += 0.25;
                supply += 0.02;
                manpower += 150;
                ic += 40.0;
            }
            "artillery" => {
                org_sum += 0.0;
                hp += 0.6;
                soft += 15.0;
                hard += 1.2;
                def += 6.0;
                brk += 3.6;
                supply += 0.08;
                manpower += 150;
                ic += 48.0;
            }
            "recon" | "mot_recon" => {
                org_sum += 20.0;
                hp += 2.0;
                recon += 1.0;
                soft += 1.5;
                def += 3.0;
                supply += 0.02;
                manpower += 150;
                ic += 30.0;
            }
            "anti_tank" => {
                org_sum += 0.0;
                hard += 12.0;
                pierce_sum += 40.0;
                if 40.0 > max_pierce {
                    max_pierce = 40.0;
                }
                supply += 0.05;
                manpower += 150;
                ic += 45.0;
            }
            _ => {
                org_sum += 10.0;
                hp += 1.0;
                supply += 0.02;
                manpower += 100;
                ic += 25.0;
            }
        }
    }

    // HOI4 division averages: org = avg, armor = 0.4*max + 0.6*avg, piercing = 0.4*max + 0.6*avg
    let n = total_bats.max(1.0);
    let max_org = (org_sum / n).max(15.0);
    let avg_armor = armor_sum / n;
    let avg_pierce = pierce_sum / n;
    let armor = 0.4 * max_armor + 0.6 * avg_armor;
    let piercing = 0.4 * max_pierce + 0.6 * avg_pierce;
    let hardness = (hardness_sum / n).clamp(0.0, 0.95);

    // Legacy 1939 calibration bonus (disabled in 8-nation mode for strict 1:1 vanilla parity!)
    let (org_bonus, brk_mult) = if !is_8nation && rt.country == COUNTRY_GER {
        (4.0, 1.10)
    } else {
        (0.0, 1.0)
    };

    DivisionTemplate {
        id,
        name: rt.name.clone(),
        country: rt.country,
        is_armor: armor_bats > 0,
        is_motorized: mot_bats > 0 && min_speed >= 8.0,
        combat_width: width.max(2.0),
        max_org: max_org + org_bonus,
        max_hp: hp.max(10.0),
        recovery_rate: 0.30,
        speed_kmh: if min_speed > 50.0 { 4.0 } else { min_speed },
        soft_attack: soft,
        hard_attack: hard,
        defense: def,
        breakthrough: brk * brk_mult,
        hardness,
        armor,
        piercing,
        supply_use: supply.max(0.05),
        max_entrenchment,
        river_attack_bonus,
        recon,
        manpower,
        ic_cost: ic,
    }
}

fn parse_strategic_regions(dir: &Path) -> Result<Vec<RawRegion>> {
    let re_id = Regex::new(r"\bid\s*=\s*(\d+)")?;
    let re_provs = Regex::new(r"provinces\s*=\s*\{([^}]+)\}")?;
    let re_rl = Regex::new(r"\brain_light\s*=\s*([0-9.]+)")?;
    let re_rh = Regex::new(r"\brain_heavy\s*=\s*([0-9.]+)")?;
    let re_mud = Regex::new(r"\bmud\s*=\s*([0-9.]+)")?;
    let re_period = Regex::new(r"period\s*=\s*\{")?;

    let mut out = Vec::with_capacity(260);
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().and_then(|s| s.to_str()) != Some("txt") {
            continue;
        }
        let raw = fs::read(&path)?;
        let txt = String::from_utf8_lossy(&raw);
        let clean: String = txt
            .lines()
            .map(|l| l.split('#').next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n");
        let Some(idc) = re_id.captures(&clean) else {
            continue;
        };
        let id: u32 = idc[1].parse().unwrap_or(0);
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("region")
            .to_string();
        let provinces: Vec<u32> = re_provs
            .captures(&clean)
            .map(|c| {
                c[1].split_whitespace()
                    .filter_map(|t| t.parse::<u32>().ok())
                    .collect()
            })
            .unwrap_or_default();

        // Pick period #8 (September, 0-indexed month 8) if present, else average/first
        let mut periods: Vec<&str> = Vec::new();
        for m in re_period.find_iter(&clean) {
            if let Some(b) = extract_braced_body(&clean[m.end() - 1..]) {
                periods.push(b);
            }
        }
        let sept = periods.get(8).or_else(|| periods.first()).copied().unwrap_or("");
        let rain_light = re_rl
            .captures(sept)
            .and_then(|c| c[1].parse::<f32>().ok())
            .unwrap_or(0.20)
            .clamp(0.0, 1.0);
        let rain_heavy = re_rh
            .captures(sept)
            .and_then(|c| c[1].parse::<f32>().ok())
            .unwrap_or(0.05)
            .clamp(0.0, 1.0);
        let mud = re_mud
            .captures(sept)
            .and_then(|c| c[1].parse::<f32>().ok())
            .unwrap_or(0.30)
            .clamp(0.0, 2.0);

        out.push(RawRegion {
            id,
            name,
            provinces,
            rain_light,
            rain_heavy,
            mud,
        });
    }
    Ok(out)
}

fn parse_air_oob(
    path: &Path,
    country: CountryId,
    state_map: &HashMap<u32, u16>,
    local_states: &[StateData],
    provinces: &[ProvinceData],
    local_regions: &[StrategicRegionData],
) -> Result<Vec<AirWingSpawn>> {
    let raw = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let txt = String::from_utf8_lossy(&raw);
    let clean: String = txt
        .lines()
        .map(|l| l.split('#').next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");

    let aw_pos = clean.find("air_wings").unwrap_or(0);
    let aw_body = clean[aw_pos..]
        .find('{')
        .and_then(|o| extract_braced_body(&clean[aw_pos + o..]))
        .unwrap_or("");

    let re_state_blk = Regex::new(r"\b(\d+)\s*=\s*\{")?;
    let re_wing = Regex::new(r"([a-zA-Z0-9_]+_airframe_\d+)\s*=\s*\{([^}]+)\}")?;
    let re_amt = Regex::new(r"\bamount\s*=\s*(\d+)")?;
    let re_ver = Regex::new(r#"version_name\s*=\s*"([^"]+)""#)?;

    // Pick default Polish frontline strategic region for offensive air assignment
    let pol_front_reg = provinces
        .iter()
        .find(|p| p.initial_owner == COUNTRY_POL && p.vp >= 50)
        .map(|p| p.region_local_id)
        .unwrap_or(0);

    let mut wings = Vec::new();
    let mut cursor = 0usize;
    while let Some(m) = re_state_blk.find_at(aw_body, cursor) {
        let cap = re_state_blk.captures(&aw_body[m.start()..m.end()]).unwrap();
        let mod_sid: u32 = cap[1].parse().unwrap_or(0);
        let brace_pos = m.end() - 1;
        let Some(body) = extract_braced_body(&aw_body[brace_pos..]) else {
            cursor = m.end();
            continue;
        };
        cursor = brace_pos + body.len() + 2;

        // Only keep airbases inside our compiled Eastern/Polish theater!
        let Some(&local_sid) = state_map.get(&mod_sid) else {
            continue;
        };
        let st = &local_states[local_sid as usize];
        // Find home region (or closest Polish region for GER)
        let home_reg = provinces
            .iter()
            .find(|p| p.state_local_id == local_sid)
            .map(|p| p.region_local_id)
            .unwrap_or(0);

        // Closest Polish strategic region to this airbase for initial Luftwaffe assignment
        let target_reg = if country == COUNTRY_GER {
            local_regions
                .iter()
                .filter(|r| {
                    provinces
                        .iter()
                        .any(|p| p.region_local_id == r.local_id && p.initial_owner == COUNTRY_POL)
                })
                .min_by(|a, b| {
                    let da = (a.centroid_x - st.centroid_x).hypot(a.centroid_y - st.centroid_y);
                    let db = (b.centroid_x - st.centroid_x).hypot(b.centroid_y - st.centroid_y);
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|r| r.local_id)
                .unwrap_or(pol_front_reg)
        } else {
            home_reg
        };

        for wcap in re_wing.captures_iter(body) {
            let eq = &wcap[1];
            let wbody = &wcap[2];
            if eq.contains("naval_bomber") || eq.contains("transport") {
                continue;
            }
            let count: u16 = re_amt
                .captures(wbody)
                .and_then(|c| c[1].parse().ok())
                .unwrap_or(0);
            if count == 0 {
                continue;
            }
            let ver = re_ver
                .captures(wbody)
                .map(|c| c[1].to_string())
                .unwrap_or_else(|| eq.to_string());

            // 1939 BBA realistic stats per aircraft role & tier
            let (role, mission, att, def, agi, spd, gnd, rng_px) = if eq.contains("_cas_") {
                let tier1 = eq.ends_with("_1") || eq.ends_with("_2");
                (
                    AirRole::Cas,
                    AirMission::CloseAirSupport,
                    if tier1 { 6.0 } else { 4.0 },
                    if tier1 { 12.0 } else { 9.0 },
                    if tier1 { 36.0 } else { 30.0 },
                    if tier1 { 380.0 } else { 310.0 },
                    if tier1 { 15.0 } else { 10.0 },
                    380.0,
                )
            } else if eq.contains("medium_plane") {
                (
                    AirRole::TacBomber,
                    AirMission::LogisticsStrike,
                    8.0,
                    18.0,
                    22.0,
                    410.0,
                    12.0,
                    650.0,
                )
            } else {
                // Fighter (Bf 109 E / Bf 110 C / PZL P.11)
                let modern = eq.ends_with("_1") || ver.contains("109") || ver.contains("110");
                (
                    AirRole::Fighter,
                    AirMission::AirSuperiority,
                    if modern { 24.0 } else { 14.0 },
                    if modern { 14.0 } else { 9.0 },
                    if modern { 55.0 } else { 42.0 },
                    if modern { 530.0 } else { 370.0 },
                    0.0,
                    420.0,
                )
            };

            wings.push(AirWingSpawn {
                country,
                name: ver,
                role,
                default_mission: mission,
                home_state_local: local_sid,
                initial_region_local: target_reg,
                count,
                air_attack: att,
                air_defense: def,
                agility: agi,
                speed: spd,
                ground_attack: gnd,
                range_px: rng_px,
            });
        }
    }
    Ok(wings)
}

struct SaveImportedDiv {
    country: CountryId,
    save_tid: u32,
    mod_prov_id: u32,
    org: f32,
    hp: f32,
    fuel: f32,
    exp: f32,
}

#[derive(Default)]
struct SaveCompileData {
    start_date: String,
    state_controllers: HashMap<u32, String>,
    prov_controllers: HashMap<u32, String>,
    divs: Vec<SaveImportedDiv>,
    air_planes: [u32; MAX_NATIONS],
}

fn parse_save_for_compile(save_path: &Path, theater: &str) -> Result<SaveCompileData> {
    use std::io::{BufRead, BufReader};

    let file = fs::File::open(save_path).with_context(|| format!("opening {}", save_path.display()))?;
    let reader = BufReader::with_capacity(256 * 1024, file);
    let mut out = SaveCompileData::default();

    let tag_to_side = |tag: &str| -> Option<CountryId> {
        match theater {
            "barbarossa_1941" => match tag {
                "GER" | "SLO" | "HUN" | "ROM" | "FIN" | "BUL" | "RKO" | "RKU" | "RKN" | "RKB" | "RKH" => {
                    Some(COUNTRY_GER)
                }
                "SOV" | "SOU" => Some(COUNTRY_POL),
                _ => None,
            },
            "europe_8nation" => match tag {
                "GER" | "RKO" | "RKU" | "RKN" | "RKB" | "RKH" => Some(NATION_GER),
                "ITA" | "LBA" => Some(NATION_ITA),
                "ROM" | "HUN" | "BUL" | "FIN" | "SLO" => Some(NATION_AXM),
                "ENG" | "CAN" | "EGY" | "GIB" | "MLT" | "CYP" | "IRQ" | "KUW" | "SUD"
                | "PAL" | "JOR" | "ICE" => Some(NATION_ENG),
                "FRA" | "TUN" | "ALG" | "MOR" | "SYR" | "LEB" => Some(NATION_FRA),
                "POL" | "DNZ" | "HOL" | "BEL" | "LUX" | "NOR" | "DEN" | "YUG"
                | "GRE" | "ALB" => Some(NATION_ALM),
                "USA" => Some(NATION_USA),
                "SOV" | "SOU" | "LIT" | "LAT" | "EST" | "TAN" | "MON" => Some(NATION_SOV),
                _ => None,
            },
            "europe_3faction" => match tag {
                "GER" | "ITA" | "SLO" | "HUN" | "ROM" | "FIN" | "BUL" | "RKO" | "RKU" | "RKN" | "RKB" | "RKH" => {
                    Some(COUNTRY_GER)
                }
                "ENG" | "FRA" | "POL" | "DNZ" | "NOR" | "HOL" | "BEL" | "LUX"
                | "YUG" | "GRE" | "EGY" | "CAN" | "USA" | "DEN" | "CZE" | "ALB" => Some(COUNTRY_POL),
                "SOV" | "SOU" | "LIT" | "LAT" | "EST" => Some(COUNTRY_COMINTERN),
                _ => None,
            },
            "europe_full" => match tag {
                "GER" | "ITA" | "SLO" | "HUN" | "ROM" | "FIN" | "BUL" | "RKO" | "RKU" | "RKN" | "RKB" | "RKH" => {
                    Some(COUNTRY_GER)
                }
                "SOV" | "SOU" | "ENG" | "FRA" | "POL" | "DNZ" | "NOR" | "HOL" | "BEL" | "LUX"
                | "YUG" | "GRE" | "LIT" | "LAT" | "EST" | "EGY" | "CAN" | "USA" | "DEN" | "CZE" => {
                    Some(COUNTRY_POL)
                }
                _ => None,
            },
            _ => match tag {
                "GER" | "SLO" => Some(COUNTRY_GER),
                "POL" | "DNZ" => Some(COUNTRY_POL),
                _ => None,
            },
        }
    };

    #[derive(PartialEq)]
    enum Sec {
        Header,
        Provinces,
        States,
        Countries,
        StrategicAir,
        Other,
    }
    let mut sec = Sec::Header;
    let mut cur_prov: Option<u32> = None;
    let mut cur_state: Option<u32> = None;
    let mut cur_country = String::new();
    let mut cur_air_tag = String::new();
    let mut in_wing = false;
    let mut in_div = false;
    let mut div_depth = 0i32;

    let mut d_tid = 0u32;
    let mut d_loc = 0u32;
    let mut d_org = 45.0f32;
    let mut d_hp = 180.0f32;
    let mut d_fuel = 0.0f32;
    let mut d_exp = 400.0f32;

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !line.starts_with('\t') && !line.starts_with(' ') {
            if let Some(rest) = trimmed.strip_prefix("date=") {
                let raw_d = rest.trim_matches('"');
                let parts: Vec<&str> = raw_d.split('.').collect();
                if parts.len() >= 3 {
                    let m: u32 = parts[1].parse().unwrap_or(1);
                    let d: u32 = parts[2].parse().unwrap_or(1);
                    out.start_date = format!("{}-{:02}-{:02}", parts[0], m, d);
                }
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
            } else if trimmed == "strategic_air={" {
                sec = Sec::StrategicAir;
                continue;
            } else if matches!(
                trimmed,
                "flags={"
                    | "diplomacy={"
                    | "combat={"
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
            Sec::States => {
                if line.starts_with('\t') && !line.starts_with("\t\t") && trimmed.ends_with("={") {
                    cur_state = trimmed.trim_end_matches("={").parse::<u32>().ok();
                } else if let Some(sid) = cur_state {
                    if let Some(rest) = trimmed.strip_prefix("controller=") {
                        out.state_controllers
                            .insert(sid, rest.trim_matches('"').to_string());
                    }
                }
            }
            Sec::Provinces => {
                if line.starts_with('\t') && !line.starts_with("\t\t") && trimmed.ends_with("={") {
                    cur_prov = trimmed.trim_end_matches("={").parse::<u32>().ok();
                } else if let Some(pid) = cur_prov {
                    if let Some(rest) = trimmed.strip_prefix("controller=") {
                        out.prov_controllers
                            .insert(pid, rest.trim_matches('"').to_string());
                    }
                }
            }
            Sec::Countries => {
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
                let Some(cid) = tag_to_side(&cur_country) else {
                    continue;
                };
                if trimmed == "division={" {
                    in_div = true;
                    div_depth = 1;
                    d_tid = 0;
                    d_loc = 0;
                    d_org = 45.0;
                    d_hp = 180.0;
                    d_fuel = 0.0;
                    d_exp = 400.0;
                    continue;
                }
                if in_div {
                    if div_depth == 1 {
                        if trimmed.starts_with("division_template_id={ id=") {
                            if let Some(num) = trimmed
                                .strip_prefix("division_template_id={ id=")
                                .and_then(|r| r.split_whitespace().next())
                                .and_then(|n| n.parse::<u32>().ok())
                            {
                                d_tid = num;
                            }
                        } else if let Some(v) = trimmed.strip_prefix("location=") {
                            d_loc = v.parse::<u32>().unwrap_or(0);
                        } else if let Some(v) = trimmed.strip_prefix("organisation=") {
                            d_org = v.parse::<f32>().unwrap_or(45.0);
                        } else if let Some(v) = trimmed.strip_prefix("strength=") {
                            d_hp = v.parse::<f32>().unwrap_or(180.0);
                        } else if let Some(v) = trimmed.strip_prefix("fuel=") {
                            d_fuel = v.parse::<f32>().unwrap_or(0.0);
                        } else if let Some(v) = trimmed.strip_prefix("experience=") {
                            d_exp = v.parse::<f32>().unwrap_or(400.0);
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
                        if d_loc > 0 {
                            out.divs.push(SaveImportedDiv {
                                country: cid,
                                save_tid: d_tid,
                                mod_prov_id: d_loc,
                                org: d_org,
                                hp: d_hp,
                                fuel: d_fuel,
                                exp: d_exp,
                            });
                        }
                    }
                }
            }
            Sec::StrategicAir => {
                if line.starts_with('\t') && !line.starts_with("\t\t") && trimmed.ends_with("={") {
                    cur_air_tag = trimmed.trim_end_matches("={").to_string();
                    in_wing = false;
                } else if let Some(cid) = tag_to_side(&cur_air_tag) {
                    if trimmed == "air_wings={" {
                        in_wing = true;
                    } else if in_wing {
                        if let Some(v) = trimmed.strip_prefix("count=") {
                            if let Ok(cnt) = v.parse::<u32>() {
                                out.air_planes[cid as usize] += cnt;
                                in_wing = false;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

/// Compile real Magna Europa M2 data catalog (`41 MIO files`, `00_tank_modules.txt`,
/// `00_plane_modules.txt`, `occupation_laws.txt`, `EDO_defines.lua`) into `m2_catalog.bin`.
fn compile_m2_catalog(mod_dir: &Path, out_path: &Path) -> Result<()> {
    println!("=== Magna Europa M2 Data Catalog Compiler ===");
    println!("Mod dir : {}", mod_dir.display());
    println!("Out file: {}", out_path.display());

    let mut cat = M2Catalog {
        suppression_per_resistance_point: 0.6,
        ..Default::default()
    };

    // 0. Parse `SUPPRESSION_NEEDED_BY_RESISTANCE_POINT` from `EDO_defines.lua`
    if let Ok(def_txt) = fs::read_to_string(mod_dir.join("common/defines/EDO_defines.lua")) {
        for line in def_txt.lines() {
            if line.contains("SUPPRESSION_NEEDED_BY_RESISTANCE_POINT") {
                if let Some(rhs) = line.split('=').nth(1) {
                    let num = rhs.split("--").next().unwrap_or("").trim();
                    if let Ok(v) = num.parse::<f32>() {
                        cat.suppression_per_resistance_point = v;
                    }
                }
            }
        }
    }

    // 1. Parse all 41 MIO files under `common/military_industrial_organization/organizations/*.txt`
    let mio_dir = mod_dir.join("common/military_industrial_organization/organizations");
    let mut mio_files: Vec<PathBuf> = fs::read_dir(&mio_dir)
        .with_context(|| format!("Reading MIO dir {}", mio_dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("txt"))
        .collect();
    mio_files.sort();
    cat.mio_file_count = mio_files.len() as u16;

    let re_org = Regex::new(r"^([A-Za-z0-9_]+_organization)\s*=\s*\{").unwrap();
    let re_tag = Regex::new(r"original_tag\s*=\s*([A-Z0-9]{3})").unwrap();
    let re_inc = Regex::new(r"include\s*=\s*([A-Za-z0-9_]+)").unwrap();
    for mf in &mio_files {
        let fname = mf.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
        let txt = fs::read_to_string(mf).unwrap_or_default();
        let mut depth: i32 = 0;
        let mut cur: Option<MioCatalogEntry> = None;
        for raw_line in txt.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if depth == 0 {
                if let Some(caps) = re_org.captures(line) {
                    let id = caps[1].to_string();
                    let guess_tag = if id.len() >= 4 && id.as_bytes()[3] == b'_' && id[..3].chars().all(|c| c.is_ascii_uppercase()) {
                        id[..3].to_string()
                    } else {
                        "GEN".to_string()
                    };
                    cur = Some(MioCatalogEntry {
                        id,
                        source_file: fname.clone(),
                        owner_tag: guess_tag,
                        include_archetype: String::new(),
                        trait_count: 0,
                    });
                }
            } else if let Some(ref mut e) = cur {
                if e.include_archetype.is_empty() {
                    if let Some(c) = re_inc.captures(line) {
                        e.include_archetype = c[1].to_string();
                    }
                }
                if e.owner_tag == "GEN" {
                    if let Some(c) = re_tag.captures(line) {
                        e.owner_tag = c[1].to_string();
                    }
                }
                if line.starts_with("trait") || line.starts_with("add_trait") || line.starts_with("override_trait") {
                    if line.contains('=') && line.contains('{') {
                        e.trait_count = e.trait_count.saturating_add(1);
                    }
                }
            }
            for b in line.bytes() {
                if b == b'{' {
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                }
            }
            if depth <= 0 {
                depth = 0;
                if let Some(e) = cur.take() {
                    cat.mios.push(e);
                }
            }
        }
    }

    // 2. Parse `00_tank_modules.txt`
    let re_mod_hdr = Regex::new(r"^([a-z0-9_]+)\s*=\s*\{").unwrap();
    let re_kv = Regex::new(r"([a-z0-9_]+)\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)").unwrap();
    if let Ok(txt) = fs::read_to_string(mod_dir.join("common/units/equipment/modules/00_tank_modules.txt")) {
        let mut depth: i32 = 0;
        let mut in_add = false;
        let mut add_depth = 0;
        let mut cur: Option<TankModuleSpec> = None;
        for raw_line in txt.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if depth == 1 {
                if let Some(caps) = re_mod_hdr.captures(line) {
                    let id = caps[1].to_string();
                    if id != "limit" {
                        cur = Some(TankModuleSpec {
                            id,
                            category: String::new(),
                            build_cost_ic: 0.0,
                            soft_attack: 0.0,
                            hard_attack: 0.0,
                            ap_attack: 0.0,
                            armor_value: 0.0,
                            breakthrough: 0.0,
                            defense: 0.0,
                            maximum_speed: 0.0,
                            reliability: 0.0,
                            fuel_consumption: 0.0,
                        });
                    }
                }
            } else if let Some(ref mut m) = cur {
                if depth == 2 {
                    if let Some(rest) = line.strip_prefix("category") {
                        if let Some(v) = rest.split('=').nth(1) {
                            m.category = v.trim().to_string();
                        }
                    }
                    if line.starts_with("add_stats") && line.contains('{') {
                        in_add = true;
                        add_depth = depth + 1;
                    }
                }
                if in_add {
                    for caps in re_kv.captures_iter(line) {
                        let k = &caps[1];
                        let v: f32 = caps[2].parse().unwrap_or(0.0);
                        match k {
                            "build_cost_ic" => m.build_cost_ic = v,
                            "soft_attack" => m.soft_attack = v,
                            "hard_attack" => m.hard_attack = v,
                            "ap_attack" => m.ap_attack = v,
                            "armor_value" => m.armor_value = v,
                            "breakthrough" => m.breakthrough = v,
                            "defense" => m.defense = v,
                            "maximum_speed" => m.maximum_speed = v,
                            "reliability" => m.reliability = v,
                            "fuel_consumption" => m.fuel_consumption = v,
                            _ => {}
                        }
                    }
                }
            }
            for b in line.bytes() {
                if b == b'{' {
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                }
            }
            if in_add && depth < add_depth {
                in_add = false;
            }
            if depth <= 1 {
                if let Some(m) = cur.take() {
                    if !m.category.is_empty() {
                        cat.tank_modules.push(m);
                    }
                }
            }
        }
    }

    // 3. Parse `00_plane_modules.txt`
    if let Ok(txt) = fs::read_to_string(mod_dir.join("common/units/equipment/modules/00_plane_modules.txt")) {
        let mut depth: i32 = 0;
        let mut in_add = false;
        let mut add_depth = 0;
        let mut cur: Option<PlaneModuleSpec> = None;
        for raw_line in txt.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if depth == 1 {
                if let Some(caps) = re_mod_hdr.captures(line) {
                    let id = caps[1].to_string();
                    if id != "limit" {
                        cur = Some(PlaneModuleSpec {
                            id,
                            category: String::new(),
                            build_cost_ic: 0.0,
                            air_attack: 0.0,
                            air_defense: 0.0,
                            air_agility: 0.0,
                            air_ground_attack: 0.0,
                            air_bombing: 0.0,
                            air_range: 0.0,
                            thrust: 0.0,
                            weight: 0.0,
                            fuel_consumption: 0.0,
                        });
                    }
                }
            } else if let Some(ref mut m) = cur {
                if depth == 2 {
                    if let Some(rest) = line.strip_prefix("category") {
                        if let Some(v) = rest.split('=').nth(1) {
                            m.category = v.trim().to_string();
                        }
                    }
                    if line.starts_with("add_stats") && line.contains('{') {
                        in_add = true;
                        add_depth = depth + 1;
                    }
                }
                if in_add {
                    for caps in re_kv.captures_iter(line) {
                        let k = &caps[1];
                        let v: f32 = caps[2].parse().unwrap_or(0.0);
                        match k {
                            "build_cost_ic" => m.build_cost_ic = v,
                            "air_attack" => m.air_attack = v,
                            "air_defense" => m.air_defense = v,
                            "air_agility" => m.air_agility = v,
                            "air_ground_attack" => m.air_ground_attack = v,
                            "air_bombing" => m.air_bombing = v,
                            "air_range" => m.air_range = v,
                            "thrust" => m.thrust = v,
                            "weight" => m.weight = v,
                            "fuel_consumption" => m.fuel_consumption = v,
                            _ => {}
                        }
                    }
                }
            }
            for b in line.bytes() {
                if b == b'{' {
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                }
            }
            if in_add && depth < add_depth {
                in_add = false;
            }
            if depth <= 1 {
                if let Some(m) = cur.take() {
                    if !m.category.is_empty() {
                        cat.plane_modules.push(m);
                    }
                }
            }
        }
    }

    // 4. Parse `occupation_laws.txt`
    if let Ok(txt) = fs::read_to_string(mod_dir.join("common/occupation_laws/occupation_laws.txt")) {
        let mut depth: i32 = 0;
        let mut in_sm = false;
        let mut sm_depth = 0;
        let mut cur: Option<OccupationLawSpec> = None;
        for raw_line in txt.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if depth == 0 {
                if let Some(caps) = re_mod_hdr.captures(line) {
                    cur = Some(OccupationLawSpec {
                        id: caps[1].to_string(),
                        resistance_target: 0.0,
                        compliance_gain: 0.0,
                        required_garrison_factor: 0.0,
                        resistance_damage_to_garrison: 0.0,
                        local_factories: 0.0,
                        local_resources: 0.0,
                    });
                }
            } else if let Some(ref mut l) = cur {
                if depth == 1 && line.starts_with("state_modifier") && line.contains('{') {
                    in_sm = true;
                    sm_depth = depth + 1;
                }
                if in_sm {
                    for caps in re_kv.captures_iter(line) {
                        let k = &caps[1];
                        let v: f32 = caps[2].parse().unwrap_or(0.0);
                        match k {
                            "resistance_target" => l.resistance_target = v,
                            "compliance_gain" => l.compliance_gain = v,
                            "required_garrison_factor" => l.required_garrison_factor = v,
                            "resistance_damage_to_garrison" => l.resistance_damage_to_garrison = v,
                            "local_factories" => l.local_factories = v,
                            "local_resources" => l.local_resources = v,
                            _ => {}
                        }
                    }
                }
            }
            for b in line.bytes() {
                if b == b'{' {
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                }
            }
            if in_sm && depth < sm_depth {
                in_sm = false;
            }
            if depth <= 0 {
                depth = 0;
                if let Some(l) = cur.take() {
                    cat.occupation_laws.push(l);
                }
            }
        }
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let bytes = bincode::serialize(&cat)?;
    fs::write(out_path, &bytes)?;
    println!(
        "Compiled M2 Catalog -> {} ({:.1} KB): {} MIO files ({} orgs), {} tank modules, {} plane modules, {} occupation laws, ME suppression/res={:.2}",
        out_path.display(),
        bytes.len() as f64 / 1024.0,
        cat.mio_file_count,
        cat.mios.len(),
        cat.tank_modules.len(),
        cat.plane_modules.len(),
        cat.occupation_laws.len(),
        cat.suppression_per_resistance_point,
    );
    Ok(())
}

/// Compile real Magna Europa M3 World Catalog (`60+ active 1936 nations`, `46 focus trees`,
/// `33+ sea regions` incl. all 16 Mediterranean SRs, and `00_ship_modules.txt` MtG Ship Designer!).
fn compile_m3_world_catalog(mod_dir: &Path, out_path: &Path) -> Result<()> {
    println!("=== Magna Europa M3 World Catalog Compiler ===");
    println!("Mod dir : {}", mod_dir.display());
    println!("Out file: {}", out_path.display());

    let mut cat = M3WorldCatalog {
        med_sr_ids: vec![75, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208],
        ..Default::default()
    };

    if let Ok(rd) = fs::read_dir(mod_dir.join("history/countries")) {
        cat.country_history_files = rd
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("txt"))
            .count() as u16;
    }
    let mut country_map: HashMap<String, CountryHistoryEntry> = HashMap::new();
    let re_owner = Regex::new(r"owner\s*=\s*([A-Z0-9]{3})").unwrap();
    let re_mp = Regex::new(r"manpower\s*=\s*([0-9]+)").unwrap();
    let re_civ = Regex::new(r"industrial_complex\s*=\s*([0-9]+)").unwrap();
    let re_mil = Regex::new(r"arms_factory\s*=\s*([0-9]+)").unwrap();
    let re_dock = Regex::new(r"dockyard\s*=\s*([0-9]+)").unwrap();
    if let Ok(rd) = fs::read_dir(mod_dir.join("history/states")) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) != Some("txt") {
                continue;
            }
            let txt = fs::read_to_string(&p).unwrap_or_default();
            let Some(oc) = re_owner.captures(&txt) else {
                continue;
            };
            let tag = oc[1].to_string();
            if tag == "MAP" {
                continue;
            }
            let mp: u64 = re_mp.captures(&txt).and_then(|c| c[1].parse().ok()).unwrap_or(0);
            let civ: u16 = re_civ.captures(&txt).and_then(|c| c[1].parse().ok()).unwrap_or(0);
            let mil: u16 = re_mil.captures(&txt).and_then(|c| c[1].parse().ok()).unwrap_or(0);
            let dock: u16 = re_dock.captures(&txt).and_then(|c| c[1].parse().ok()).unwrap_or(0);
            let faction: u8 = match tag.as_str() {
                "GER" | "ITA" | "SLO" | "HUN" | "ROM" | "FIN" | "BUL" | "AUS" => COUNTRY_GER,
                "ENG" | "FRA" | "POL" | "DNZ" | "NOR" | "HOL" | "BEL" | "LUX" | "YUG"
                | "GRE" | "EGY" | "CAN" | "USA" | "DEN" | "CZE" | "ALB" | "PAL" | "SYR" | "LEB" | "JOR" | "IRQ" => COUNTRY_POL,
                "SOV" | "SOU" | "LIT" | "LAT" | "EST" => COUNTRY_COMINTERN,
                _ => COUNTRY_NEUTRAL,
            };
            let e = country_map.entry(tag.clone()).or_insert_with(|| CountryHistoryEntry {
                tag,
                faction,
                states: 0,
                civ_factories: 0,
                mil_factories: 0,
                dockyards: 0,
                manpower: 0,
            });
            e.states = e.states.saturating_add(1);
            e.civ_factories = e.civ_factories.saturating_add(civ);
            e.mil_factories = e.mil_factories.saturating_add(mil);
            e.dockyards = e.dockyards.saturating_add(dock);
            e.manpower = e.manpower.saturating_add(mp);
        }
    }
    cat.active_countries = country_map.into_values().collect();
    cat.active_countries.sort_by(|a, b| (b.civ_factories + b.mil_factories).cmp(&(a.civ_factories + a.mil_factories)));

    let re_tree_id = Regex::new(r"^\s*id\s*=\s*([A-Za-z0-9_]+)").unwrap();
    if let Ok(rd) = fs::read_dir(mod_dir.join("common/national_focus")) {
        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().and_then(|s| s.to_str()) == Some("txt")).collect();
        files.sort();
        for f in files {
            let fname = f.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
            let txt = fs::read_to_string(&f).unwrap_or_default();
            let mut tid = fname.trim_end_matches(".txt").to_string();
            let mut f_cnt = 0u16;
            for line in txt.lines() {
                let l = line.split('#').next().unwrap_or("").trim();
                if tid == fname.trim_end_matches(".txt") {
                    if let Some(c) = re_tree_id.captures(l) {
                        tid = c[1].to_string();
                    }
                }
                if l.starts_with("focus") && l.contains('=') && l.contains('{') {
                    f_cnt = f_cnt.saturating_add(1);
                }
            }
            cat.focus_trees.push(FocusTreeEntry {
                file_name: fname,
                tree_id: tid,
                focus_count: f_cnt,
            });
        }
    }

    let re_sr_id = Regex::new(r"id\s*=\s*([0-9]+)").unwrap();
    let re_nt = Regex::new(r"naval_terrain\s*=\s*([a-z0-9_]+)").unwrap();
    let re_name = Regex::new(r#"name\s*=\s*"([^"]+)""#).unwrap();
    let med_set: HashSet<u32> = cat.med_sr_ids.iter().copied().collect();
    if let Ok(rd) = fs::read_dir(mod_dir.join("map/strategicregions")) {
        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().and_then(|s| s.to_str()) == Some("txt")).collect();
        files.sort();
        for f in files {
            let txt = fs::read_to_string(&f).unwrap_or_default();
            let sr_id: u32 = re_sr_id.captures(&txt).and_then(|c| c[1].parse().ok()).unwrap_or(0);
            let nt_opt = re_nt.captures(&txt).map(|c| c[1].to_string());
            let is_med = med_set.contains(&sr_id);
            if nt_opt.is_none() && !is_med {
                continue;
            }
            let rname = re_name
                .captures(&txt)
                .map(|c| c[1].to_string())
                .unwrap_or_else(|| f.file_name().and_then(|s| s.to_str()).unwrap_or("sea").to_string());
            let prov_cnt = txt
                .split("provinces")
                .nth(1)
                .and_then(|r| r.split('{').nth(1))
                .and_then(|r| r.split('}').next())
                .map(|s| s.split_whitespace().count() as u16)
                .unwrap_or(0);
            cat.sea_regions.push(SeaRegionEntry {
                mod_region_id: sr_id,
                name: rname,
                naval_terrain: nt_opt.unwrap_or_else(|| "water_mediterranean".to_string()),
                is_mediterranean: is_med,
                prov_count: prov_cnt,
            });
        }
    }

    let re_mod_hdr = Regex::new(r"^([a-z0-9_]+)\s*=\s*\{").unwrap();
    let re_kv = Regex::new(r"([a-z0-9_]+)\s*=\s*([+-]?[0-9]+(?:\.[0-9]+)?)").unwrap();
    if let Ok(txt) = fs::read_to_string(mod_dir.join("common/units/equipment/modules/00_ship_modules.txt")) {
        let mut depth: i32 = 0;
        let mut in_add = false;
        let mut add_depth = 0;
        let mut cur: Option<ShipModuleSpec> = None;
        for raw_line in txt.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if depth == 1 {
                if let Some(caps) = re_mod_hdr.captures(line) {
                    let id = caps[1].to_string();
                    if id != "limit" {
                        cur = Some(ShipModuleSpec {
                            id,
                            category: String::new(),
                            build_cost_ic: 0.0,
                            lg_attack: 0.0,
                            hg_attack: 0.0,
                            torpedo_attack: 0.0,
                            sub_attack: 0.0,
                            anti_air_attack: 0.0,
                            armor_value: 0.0,
                            max_strength: 0.0,
                            naval_speed: 0.0,
                            sub_detection: 0.0,
                            surface_detection: 0.0,
                            fuel_consumption: 0.0,
                        });
                    }
                }
            } else if let Some(ref mut m) = cur {
                if depth == 2 {
                    if let Some(rest) = line.strip_prefix("category") {
                        if let Some(v) = rest.split('=').nth(1) {
                            m.category = v.trim().to_string();
                        }
                    }
                    if line.starts_with("add_stats") && line.contains('{') {
                        in_add = true;
                        add_depth = depth + 1;
                    }
                }
                if in_add {
                    for caps in re_kv.captures_iter(line) {
                        let k = &caps[1];
                        let v: f32 = caps[2].parse().unwrap_or(0.0);
                        match k {
                            "build_cost_ic" => m.build_cost_ic = v,
                            "lg_attack" => m.lg_attack = v,
                            "hg_attack" => m.hg_attack = v,
                            "torpedo_attack" => m.torpedo_attack = v,
                            "sub_attack" => m.sub_attack = v,
                            "anti_air_attack" => m.anti_air_attack = v,
                            "armor_value" => m.armor_value = v,
                            "max_strength" => m.max_strength = v,
                            "naval_speed" => m.naval_speed = v,
                            "sub_detection" => m.sub_detection = v,
                            "surface_detection" => m.surface_detection = v,
                            "fuel_consumption" => m.fuel_consumption = v,
                            _ => {}
                        }
                    }
                }
            }
            for b in line.bytes() {
                if b == b'{' {
                    depth += 1;
                } else if b == b'}' {
                    depth -= 1;
                }
            }
            if in_add && depth < add_depth {
                in_add = false;
            }
            if depth <= 1 {
                if let Some(m) = cur.take() {
                    if !m.category.is_empty() {
                        cat.ship_modules.push(m);
                    }
                }
            }
        }
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let bytes = bincode::serialize(&cat)?;
    fs::write(out_path, &bytes)?;
    let med_cnt = cat.sea_regions.iter().filter(|r| r.is_mediterranean).count();
    let total_focuses: u32 = cat.focus_trees.iter().map(|t| t.focus_count as u32).sum();
    println!(
        "Compiled M3 World Catalog -> {} ({:.1} KB): {} active 1936 nations ({} hist files), {} focus trees ({} focuses), {} sea SRs ({} Med), {} MtG ship modules.",
        out_path.display(),
        bytes.len() as f64 / 1024.0,
        cat.active_countries.len(),
        cat.country_history_files,
        cat.focus_trees.len(),
        total_focuses,
        cat.sea_regions.len(),
        med_cnt,
        cat.ship_modules.len(),
    );
    Ok(())
}
