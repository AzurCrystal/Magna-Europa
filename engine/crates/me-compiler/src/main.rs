//! `me-compiler` — Native Single-Track `TagId(u16)` Magna Europa 1936.1.1 Offline Compiler.
//!
//! Compiles 100% natively from `mods/Magna-Europa/` + HOI4 v1.20.1:
//! 1. `data/magna_europa_scripts.bin` (`me_script::CompiledScriptDb` — all 6,319 focuses, 4,899 events, 2,558 decisions, 8,286 ideas, etc.)
//! 2. `data/europe_1936_native.bin` (`me_core::TheaterScenario` — 1-to-1 aligned `TagId` & `StateIdx` with `CompiledScriptDb`,
//!    real 4-neighbor province graph + straits + rivers + railways + supply hubs + `state_neighbors`,
//!    ALL real `map/strategicregions/` sea zones, ALL 19 `*_1936_naval_mtg.txt`, ALL 29 `*_1936_air_bba.txt`,
//!    and ALL 63 on-map countries' 1936 land OOBs — ZERO `NATION_ALM`/`NATION_AXM` bundling!).

use anyhow::{Context, Result};
use me_core::*;
use me_script::ir::CompiledScriptDb;
use me_script::{compile_script_db, save_compiled_db, LoadedCorpus};
use regex::Regex;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
struct RawProvDef {
    id: u32,
    is_land: bool,
    is_coastal: bool,
    terrain: TerrainType,
}

#[derive(Debug, Clone)]
struct RawRegion {
    id: u32,
    name: String,
    naval_terrain: String,
    provinces: Vec<u32>,
    rain_light: f32,
    rain_heavy: f32,
    mud: f32,
}

#[derive(Debug, Clone)]
struct RawTemplate {
    name: String,
    country: TagId,
    regiments: HashMap<String, u16>,
    supports: HashSet<String>,
}

#[derive(Debug, Clone)]
struct RawUnit {
    name: String,
    country: TagId,
    template_name: String,
    mod_prov_id: u32,
    experience: f32,
    strength_factor: f32,
}

fn main() -> Result<()> {
    let t_start = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| -> Option<String> {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };

    let mod_dir = get("--mod-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let p1 = PathBuf::from("../mods/Magna-Europa");
            if p1.exists() { p1 } else { PathBuf::from("mods/Magna-Europa") }
        });
    let vanilla_dir = get("--vanilla-dir")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let p_wsl = PathBuf::from("/mnt/c/Program Files (x86)/Steam/steamapps/common/Hearts of Iron IV");
            if p_wsl.exists() {
                p_wsl
            } else {
                PathBuf::from(r"C:\Program Files (x86)\Steam\steamapps\common\Hearts of Iron IV")
            }
        });
    let out_path = get("--out")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if Path::new("data").exists() || Path::new("Cargo.toml").exists() {
                PathBuf::from("data/europe_1936_native.bin")
            } else {
                PathBuf::from("engine/data/europe_1936_native.bin")
            }
        });
    let scripts_out = get("--scripts-out")
        .map(PathBuf::from)
        .unwrap_or_else(|| out_path.with_file_name("magna_europa_scripts.bin"));
    let max_days: u16 = get("--max-days")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3650); // 10 years: 1936-01-01 -> 1946-01-01

    println!("=== Magna Europa Native Single-Track TagId(u16) Compiler ===");
    println!("Mod dir    : {}", mod_dir.display());
    println!("Vanilla dir: {}", vanilla_dir.display());
    println!("Out map    : {}", out_path.display());
    println!("Out scripts: {}", scripts_out.display());

    // 1. Parse & Compile 100% of Clausewitz Scripts via `me-script` FIRST so TagId & StateIdx align 1-to-1!
    let corpus = LoadedCorpus::load_all(&mod_dir, &vanilla_dir)?;
    let report = corpus.run_coverage_audit();
    anyhow::ensure!(
        report.total_parse_errors == 0,
        "Script corpus had {} parse errors!",
        report.total_parse_errors
    );
    let db: CompiledScriptDb = compile_script_db(&corpus)?;
    save_compiled_db(&db, &scripts_out)?;
    if let Some(parent) = scripts_out.parent() {
        let _ = fs::write(
            parent.join("script_coverage_report.json"),
            serde_json::to_string_pretty(&report)?,
        );
        let _ = fs::write(parent.join("script_coverage_report.md"), report.to_markdown());
    }
    println!(
        "Compiled scripts ({:.2}s): tags={} states={} focuses={} events={} decisions={} ideas={} oobs={} techs={} doctrines={} mios={} sps={}",
        t_start.elapsed().as_secs_f32(),
        db.tags.len(),
        db.states.len(),
        db.focuses.len(),
        db.events.len(),
        db.decisions.len(),
        db.ideas.len(),
        db.oobs.len(),
        db.techs.len(),
        db.doctrines.len(),
        db.mios.len(),
        db.special_projects.len(),
    );

    // 2. Defines & Terrain
    let defines = parse_defines(&mod_dir.join("common/defines/EDO_defines.lua"))?;
    let terrains = parse_terrains(&mod_dir.join("common/terrain/00_terrain.txt"))?;

    // 3. definition.csv + provinces.bmp + rivers.bmp
    let (prov_defs, rgb_to_prov) = parse_definition_csv(&mod_dir.join("map/definition.csv"))?;
    let (bmp_w, bmp_h, prov_pixels) =
        parse_provinces_bmp(&mod_dir.join("map/provinces.bmp"), &rgb_to_prov)?;
    let (rw, rh, river_pixels) = parse_rivers_bmp(&mod_dir.join("map/rivers.bmp"))?;
    anyhow::ensure!(bmp_w == rw && bmp_h == rh, "provinces.bmp/rivers.bmp size mismatch");

    let max_mod_id = prov_defs.keys().copied().max().unwrap_or(0) as usize;
    let mut sum_x = vec![0f64; max_mod_id + 1];
    let mut sum_y = vec![0f64; max_mod_id + 1];
    let mut pix_cnt = vec![0u32; max_mod_id + 1];
    let mut is_land_arr = vec![false; max_mod_id + 1];
    for (&id, def) in &prov_defs {
        is_land_arr[id as usize] = def.is_land;
    }

    // Track BOTH land↔land adjacency AND land↔sea / sea↔sea contacts!
    let mut raw_land_adj: HashMap<(u32, u32), (u32, u8)> = HashMap::with_capacity(120_000);
    let mut land_to_water: HashMap<u32, u32> = HashMap::with_capacity(6_000);
    let mut water_adj: HashSet<(u32, u32)> = HashSet::with_capacity(16_000);

    let river_sev = |idx: u8| -> u8 {
        if idx <= 6 { 1 } else if idx <= 11 { 2 } else { 0 }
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

            let p_land = is_land_arr[pu];
            let rp = if p_land { river_sev(river_pixels[i]) } else { 0 };

            for &(nx, ny) in &[(x + 1, y), (x, y + 1)] {
                if nx >= bmp_w || ny >= bmp_h {
                    continue;
                }
                let j = ny * bmp_w + nx;
                let q = prov_pixels[j];
                if q == 0 || q == p {
                    continue;
                }
                let q_land = is_land_arr[q as usize];
                if p_land && q_land {
                    let r = rp.max(river_sev(river_pixels[j]));
                    let key = if p < q { (p, q) } else { (q, p) };
                    let e = raw_land_adj.entry(key).or_insert((0, 0));
                    e.0 += 1;
                    if r > e.1 { e.1 = r; }
                } else if p_land && !q_land {
                    land_to_water.entry(p).or_insert(q);
                } else if !p_land && q_land {
                    land_to_water.entry(q).or_insert(p);
                } else {
                    let key = if p < q { (p, q) } else { (q, p) };
                    water_adj.insert(key);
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
        raw_land_adj.remove(key);
    }
    for &key in &straits {
        raw_land_adj.entry(key).or_insert((1, 0));
    }

    // 5. supply_nodes.txt & railways.txt
    let supply_nodes = parse_supply_nodes(&mod_dir.join("map/supply_nodes.txt"))?;
    let railway_edges = parse_railways(&mod_dir.join("map/railways.txt"))?;

    // 6. Strategic Regions (`map/strategicregions/*.txt`) — split cleanly into Land Air Regions AND Real Naval Sea Zones!
    let raw_regions = parse_strategic_regions(&mod_dir.join("map/strategicregions"))?;
    let mut prov_to_land_reg: HashMap<u32, u16> = HashMap::with_capacity(24_000);
    let mut prov_to_sea_zone: HashMap<u32, u16> = HashMap::with_capacity(8_000);
    let mut local_regions: Vec<StrategicRegionData> = Vec::new();
    let mut sea_zones: Vec<SeaZoneData> = Vec::new();

    for rg in &raw_regions {
        let land_cnt = rg.provinces.iter().filter(|&&p| is_land_arr.get(p as usize).copied().unwrap_or(false)).count();
        let water_cnt = rg.provinces.len().saturating_sub(land_cnt);
        let is_sea = !rg.naval_terrain.is_empty() || (water_cnt > land_cnt && water_cnt > 0);

        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut pc = 0u32;
        for &p in &rg.provinces {
            if (p as usize) < pix_cnt.len() {
                sx += sum_x[p as usize];
                sy += sum_y[p as usize];
                pc += pix_cnt[p as usize];
            }
        }
        let cx = if pc > 0 { (sx / pc as f64) as f32 } else { 0.0 };
        let cy = if pc > 0 { (sy / pc as f64) as f32 } else { 0.0 };

        if is_sea {
            let sz_id = sea_zones.len() as u16;
            for &p in &rg.provinces {
                prov_to_sea_zone.insert(p, sz_id);
            }
            let nl = rg.name.to_ascii_lowercase();
            let is_med = nl.contains("mediterranean")
                || nl.contains("adriatic")
                || nl.contains("aegean")
                || nl.contains("tyrrhenian")
                || nl.contains("ionian")
                || nl.contains("levant")
                || nl.contains("balearic")
                || nl.contains("alboran")
                || nl.contains("ligurian")
                || nl.contains("sardinia")
                || nl.contains("sicily")
                || nl.contains("gulf_of_lion")
                || nl.contains("sirte")
                || nl.contains("marmara");
            let is_baltic = nl.contains("baltic")
                || nl.contains("bothnia")
                || nl.contains("finland")
                || nl.contains("riga")
                || nl.contains("kattegat")
                || nl.contains("skagerrak")
                || nl.contains("danish");
            let is_black = nl.contains("black_sea") || nl.contains("azov");
            let is_atlantic = !is_med && !is_baltic && !is_black;
            sea_zones.push(SeaZoneData {
                id: sz_id,
                mod_region_id: rg.id,
                name: rg.name.clone(),
                naval_terrain: rg.naval_terrain.clone(),
                is_mediterranean: is_med,
                is_baltic,
                is_black_sea: is_black,
                is_atlantic,
                centroid_x: cx,
                centroid_y: cy,
                coastal_ports: Vec::new(),
                neighbors: Vec::new(),
            });
        } else {
            let rid = local_regions.len() as u16;
            for &p in &rg.provinces {
                prov_to_land_reg.insert(p, rid);
            }
            local_regions.push(StrategicRegionData {
                local_id: rid,
                mod_region_id: rg.id,
                name: rg.name.clone(),
                pixel_area: pc,
                centroid_x: cx,
                centroid_y: cy,
                rain_light_prob: rg.rain_light,
                rain_heavy_prob: rg.rain_heavy,
                mud_factor: rg.mud,
            });
        }
    }

    // Build inter-sea-zone neighbor graph directly from `provinces.bmp` water↔water pixel contacts!
    let mut sz_nb_sets: Vec<HashSet<u16>> = vec![HashSet::new(); sea_zones.len()];
    for &(w1, w2) in &water_adj {
        if let (Some(&z1), Some(&z2)) = (prov_to_sea_zone.get(&w1), prov_to_sea_zone.get(&w2)) {
            if z1 != z2 {
                sz_nb_sets[z1 as usize].insert(z2);
                sz_nb_sets[z2 as usize].insert(z1);
            }
        }
    }
    for (zi, set) in sz_nb_sets.into_iter().enumerate() {
        let mut v: Vec<u16> = set.into_iter().collect();
        v.sort_unstable();
        sea_zones[zi].neighbors = v;
    }

    // 7. Build States & Land Provinces aligned 1-to-1 with `db.states`!
    let mut local_states: Vec<StateData> = Vec::with_capacity(db.states.len());
    let mut state_cores: Vec<Vec<TagId>> = Vec::with_capacity(db.states.len());
    let mut mod_prov_to_local: HashMap<u32, u16> = HashMap::with_capacity(22_000);
    let mut provinces: Vec<ProvinceData> = Vec::with_capacity(22_000);

    for (si, st) in db.states.iter().enumerate() {
        let vp_map: HashMap<u32, u16> = st.vps.iter().copied().collect();
        let fort_map: HashMap<u32, u8> = st.prov_bunkers.iter().copied().collect();
        let cb_map: HashMap<u32, u8> = st.prov_coastal_bunkers.iter().copied().collect();
        let nb_map: HashMap<u32, u8> = st.prov_naval_bases.iter().copied().collect();

        let mut st_sx = 0.0f64;
        let mut st_sy = 0.0f64;
        let mut st_pc = 0u32;
        let mut total_vp = 0u16;

        for &pid in &st.provinces {
            let Some(pdef) = prov_defs.get(&pid) else { continue };
            if !pdef.is_land {
                continue;
            }
            if mod_prov_to_local.contains_key(&pid) {
                continue;
            }
            let lid = provinces.len() as u16;
            mod_prov_to_local.insert(pid, lid);
            let pc = pix_cnt.get(pid as usize).copied().unwrap_or(0);
            let cx = if pc > 0 { (sum_x[pid as usize] / pc as f64) as f32 } else { 0.0 };
            let cy = if pc > 0 { (sum_y[pid as usize] / pc as f64) as f32 } else { 0.0 };
            st_sx += sum_x.get(pid as usize).copied().unwrap_or(0.0);
            st_sy += sum_y.get(pid as usize).copied().unwrap_or(0.0);
            st_pc += pc;

            let vp = vp_map.get(&pid).copied().unwrap_or(0);
            total_vp = total_vp.saturating_add(vp);
            let naval_base = nb_map.get(&pid).copied().unwrap_or(0);
            let adj_sz = land_to_water
                .get(&pid)
                .and_then(|wp| prov_to_sea_zone.get(wp).copied())
                .unwrap_or(u16::MAX);
            if adj_sz != u16::MAX && (naval_base > 0 || pdef.is_coastal) {
                if naval_base > 0 {
                    sea_zones[adj_sz as usize].coastal_ports.push(lid);
                }
            }

            provinces.push(ProvinceData {
                local_id: lid,
                mod_prov_id: pid,
                state_id: st.mod_state_id,
                state_local_id: si as u16,
                region_local_id: prov_to_land_reg.get(&pid).copied().unwrap_or(0),
                initial_owner: st.owner,
                terrain: pdef.terrain,
                vp,
                infra: st.infra,
                fort_level: fort_map.get(&pid).copied().unwrap_or(0),
                coastal_bunker: cb_map.get(&pid).copied().unwrap_or(0),
                naval_base,
                is_supply_hub: supply_nodes.contains(&pid),
                is_coastal: pdef.is_coastal || adj_sz != u16::MAX,
                adjacent_sea_zone: adj_sz,
                centroid_x: cx,
                centroid_y: cy,
                pixel_count: pc,
                edge_start: 0,
                edge_len: 0,
            });
        }

        local_states.push(StateData {
            local_id: si as u16,
            mod_state_id: st.mod_state_id,
            name: st.name.clone(),
            initial_owner: st.owner,
            manpower: st.manpower,
            max_slots: st.max_slots,
            infra: st.infra,
            civ_factories: st.civ,
            mil_factories: st.mil,
            dockyards: st.dockyard,
            air_base_level: st.air_base,
            radar_level: st.radar,
            anti_air_level: st.anti_air,
            resources: st.resources,
            total_vp,
            centroid_x: if st_pc > 0 { (st_sx / st_pc as f64) as f32 } else { 0.0 },
            centroid_y: if st_pc > 0 { (st_sy / st_pc as f64) as f32 } else { 0.0 },
        });
        state_cores.push(st.cores.clone());
    }

    // 8. Build CSR Province Edges, Railways, & Exact `state_neighbors`!
    let n_provs = provinces.len();
    let mut adj_lists: Vec<Vec<ProvinceEdge>> = vec![Vec::new(); n_provs];
    let mut local_railways: Vec<RailwayLink> = Vec::new();
    let mut state_nb_sets: Vec<HashSet<u16>> = vec![HashSet::new(); local_states.len()];

    for (&(mp1, mp2), &(bpx, rsev)) in &raw_land_adj {
        let (Some(&l1), Some(&l2)) = (mod_prov_to_local.get(&mp1), mod_prov_to_local.get(&mp2)) else {
            continue;
        };
        let dx = provinces[l1 as usize].centroid_x - provinces[l2 as usize].centroid_x;
        let dy = provinces[l1 as usize].centroid_y - provinces[l2 as usize].centroid_y;
        let dist_km = ((dx * dx + dy * dy).sqrt() * defines.map_scale_pixel_to_km).max(5.0);
        let river = match rsev {
            1 => RiverCrossing::Small,
            2 => RiverCrossing::Large,
            _ => RiverCrossing::None,
        };
        let key = if mp1 < mp2 { (mp1, mp2) } else { (mp2, mp1) };
        let rail = railway_edges.get(&key).copied().unwrap_or(0);
        let is_strait = straits.contains(&key);
        let bp = bpx.min(u16::MAX as u32) as u16;
        adj_lists[l1 as usize].push(ProvinceEdge {
            to: l2,
            distance_km: dist_km,
            river,
            railway_level: rail,
            is_strait,
            border_pixels: bp,
        });
        adj_lists[l2 as usize].push(ProvinceEdge {
            to: l1,
            distance_km: dist_km,
            river,
            railway_level: rail,
            is_strait,
            border_pixels: bp,
        });
        if rail > 0 {
            local_railways.push(RailwayLink { a: l1, b: l2, level: rail });
        }
        let s1 = provinces[l1 as usize].state_local_id;
        let s2 = provinces[l2 as usize].state_local_id;
        if s1 != s2 {
            state_nb_sets[s1 as usize].insert(s2);
            state_nb_sets[s2 as usize].insert(s1);
        }
    }

    let mut edges: Vec<ProvinceEdge> = Vec::with_capacity(n_provs * 6);
    let mut max_degree = 0u8;
    for (i, mut list) in adj_lists.into_iter().enumerate() {
        list.sort_by_key(|e| e.to);
        list.truncate(255);
        provinces[i].edge_start = edges.len() as u32;
        provinces[i].edge_len = list.len() as u8;
        if list.len() as u8 > max_degree {
            max_degree = list.len() as u8;
        }
        edges.extend(list);
    }

    let state_neighbors: Vec<Vec<u16>> = state_nb_sets
        .into_iter()
        .map(|s| {
            let mut v: Vec<u16> = s.into_iter().collect();
            v.sort_unstable();
            v
        })
        .collect();

    // 9. Exact Capital Province per Tag + Supply Hubs
    let mut tag_capital_prov = vec![u16::MAX; db.tags.len()];
    let mut state_best_prov: Vec<Option<u16>> = vec![None; local_states.len()];
    for p in &provinces {
        let si = p.state_local_id as usize;
        let better = match state_best_prov[si] {
            None => true,
            Some(prev) => p.vp > provinces[prev as usize].vp,
        };
        if better {
            state_best_prov[si] = Some(p.local_id);
        }
    }
    for (&tid, ch) in &db.country_histories {
        if let Some(si) = db.state_idx(ch.capital_state_id) {
            if let Some(pid) = state_best_prov[si as usize] {
                tag_capital_prov[tid as usize] = pid;
            }
        }
    }
    // Fallback for any active tag without explicit history capital
    for p in &provinces {
        let ow = p.initial_owner;
        if ow != TAG_NONE && tag_capital_prov[ow as usize] == u16::MAX {
            tag_capital_prov[ow as usize] = p.local_id;
        }
    }

    let cap_set: HashSet<u16> = tag_capital_prov.iter().copied().filter(|&p| p != u16::MAX).collect();
    let mut supply_hubs: Vec<SupplyHubData> = Vec::new();
    for p in &mut provinces {
        let is_cap = cap_set.contains(&p.local_id);
        if is_cap {
            p.is_supply_hub = true;
        }
        if p.is_supply_hub {
            supply_hubs.push(SupplyHubData {
                hub_id: supply_hubs.len() as u16,
                prov: p.local_id,
                is_capital: is_cap,
                initial_owner: p.initial_owner,
            });
        }
    }

    // 10. Compile ALL Real 1936 Land, Air (`*_1936_air_bba.txt`), & Naval (`*_1936_naval_mtg.txt`) OOBs across ALL Active Tags!
    let mut templates: Vec<DivisionTemplate> = Vec::new();
    let mut tmpl_index: HashMap<(TagId, String), u16> = HashMap::new();
    let mut initial_units: Vec<UnitSpawn> = Vec::new();
    let mut initial_air_wings: Vec<AirWingSpawn> = Vec::new();
    let mut initial_ships: Vec<NavalShipSpawn> = Vec::new();

    // Ensure every active tag has a default infantry fallback template too
    let mut active_tags: HashSet<TagId> = HashSet::new();
    for st in &local_states {
        if st.initial_owner != TAG_NONE {
            active_tags.insert(st.initial_owner);
        }
    }
    let mut active_tags_sorted: Vec<TagId> = active_tags.into_iter().collect();
    active_tags_sorted.sort_unstable();

    // Resolve OOB files via case-insensitive VFS map (mod overrides vanilla)
    let mut oob_files: HashMap<String, PathBuf> = HashMap::new();
    for base in [&vanilla_dir, &mod_dir] {
        let dir = base.join("history/units");
        if let Ok(rd) = fs::read_dir(&dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()).map_or(false, |e| e.eq_ignore_ascii_case("txt")) {
                    if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                        oob_files.insert(stem.to_ascii_lowercase(), p);
                    }
                }
            }
        }
    }

    // Execute Day-0 `init_world_1936` natively so ALL DLC conditionals (`No Step Back`, `By Blood Alone`,
    // `Man the Guns`, `La Resistance`, `Gotterdammerung`) evaluate 100% authentically to collect EVERY
    // active 1936 Land, Air, and Naval OOB!
    let w0 = me_script::init_world_1936(
        &db,
        me_script::HistoricalPolicyMode::StrictHistorical,
        0,
        Vec::new(),
    );
    let mut tag_oobs: HashMap<TagId, Vec<me_script::ir::SymId>> = HashMap::new();
    let mut seen_tag_oob: HashSet<(TagId, String)> = HashSet::new();
    for op in &w0.bridge_ops {
        if let me_script::SimBridgeOp::LoadOob { tag, oob_sym } = *op {
            let name_lo = db.sym_name(oob_sym).to_ascii_lowercase();
            if name_lo.is_empty() {
                continue;
            }
            if seen_tag_oob.insert((tag, name_lo)) {
                tag_oobs.entry(tag).or_default().push(oob_sym);
            }
        }
    }

    for &tid in &active_tags_sorted {
        let default_sz = provinces
            .iter()
            .find(|p| p.initial_owner == tid && p.adjacent_sea_zone != u16::MAX)
            .map(|p| p.adjacent_sea_zone)
            .unwrap_or(0);
        let cap_p = tag_capital_prov[tid as usize];
        let mut by_sz_class: HashMap<(u16, u8), u16> = HashMap::new();

        if let Some(oob_list) = tag_oobs.get(&tid) {
            for &oob_sym in oob_list {
                let oob_name = db.sym_name(oob_sym);
                let oob_lo = oob_name.to_ascii_lowercase();
                // 10a. Land OOB (templates + divisions via detailed regiment parser)
                if let Some(path) = oob_files.get(&oob_lo) {
                    if let Ok((raw_tmpls, raw_units)) = parse_oob(path, tid) {
                        for rt in raw_tmpls {
                            let key = (tid, rt.name.clone());
                            if !tmpl_index.contains_key(&key) {
                                let id = templates.len() as u16;
                                tmpl_index.insert(key, id);
                                templates.push(compile_template(id, &rt));
                            }
                        }
                        for ru in raw_units {
                            let Some(&tmpl_id) = tmpl_index.get(&(tid, ru.template_name.clone())) else {
                                continue;
                            };
                            let prov = mod_prov_to_local
                                .get(&ru.mod_prov_id)
                                .copied()
                                .map(|lp| {
                                    if provinces[lp as usize].initial_owner == tid {
                                        lp
                                    } else {
                                        find_nearest_friendly(&provinces, &edges, lp, tid).unwrap_or(cap_p)
                                    }
                                })
                                .unwrap_or(cap_p);
                            if prov != u16::MAX {
                                initial_units.push(UnitSpawn {
                                    name: ru.name,
                                    country: tid,
                                    template_id: tmpl_id,
                                    prov,
                                    experience: ru.experience,
                                    strength_factor: ru.strength_factor,
                                });
                            }
                        }
                    }
                }
                // 10b & 10c. Real Air OOB (`*_1936_air_bba.txt`) & Naval OOB (`*_1936_naval_mtg.txt`) via `db.find_oob`!
                if let Some(oob) = db.find_oob(oob_sym) {
                    for aw in &oob.air_wings {
                        let Some(sidx) = db.state_idx(aw.state_id) else { continue };
                        let home_prov = state_best_prov[sidx as usize].unwrap_or(0);
                        let reg = provinces[home_prov as usize].region_local_id;
                        let eq_lo = aw.equip_type.to_ascii_lowercase();
                        let (role, mission, aa, ad, ag, sp, ga, rng) = if eq_lo.contains("cas") {
                            (AirRole::Cas, AirMission::CloseAirSupport, 10.0, 12.0, 35.0, 390.0, 18.0, 380.0)
                        } else if eq_lo.contains("medium_plane")
                            || eq_lo.contains("large_plane")
                            || eq_lo.contains("tac")
                            || eq_lo.contains("strat")
                            || eq_lo.contains("nav")
                        {
                            (AirRole::TacBomber, AirMission::StrategicBombing, 8.0, 18.0, 22.0, 420.0, 12.0, 680.0)
                        } else if eq_lo.contains("scout") || eq_lo.contains("recon") || eq_lo.contains("transport") {
                            (AirRole::Recon, AirMission::AirRecon, 4.0, 10.0, 40.0, 450.0, 0.0, 500.0)
                        } else {
                            (AirRole::Fighter, AirMission::AirSuperiority, 22.0, 14.0, 55.0, 510.0, 0.0, 420.0)
                        };
                        initial_air_wings.push(AirWingSpawn {
                            country: tid,
                            name: format!("{} {}", db.tag_name(tid), aw.equip_type),
                            role,
                            default_mission: mission,
                            home_state_local: sidx,
                            initial_region_local: reg,
                            count: aw.amount,
                            air_attack: aa,
                            air_defense: ad,
                            agility: ag,
                            speed: sp,
                            ground_attack: ga,
                            range_px: rng,
                        });
                    }
                    for sh in &oob.ships {
                        let sz = mod_prov_to_local
                            .get(&sh.base_prov)
                            .and_then(|&lp| {
                                let z = provinces[lp as usize].adjacent_sea_zone;
                                if z != u16::MAX { Some(z) } else { None }
                            })
                            .unwrap_or(default_sz);
                        *by_sz_class.entry((sz, sh.hull_class)).or_insert(0) += sh.count;
                    }
                }
            }
        }
        let mut entries: Vec<((u16, u8), u16)> = by_sz_class.into_iter().collect();
        entries.sort_unstable();
        for ((sz, hc), cnt) in entries {
            initial_ships.push(NavalShipSpawn {
                country: tid,
                hull_class: hc,
                count: cnt,
                home_sea_zone: sz,
            });
        }
        // Guarantee at least 1 infantry template for every active tag (for dynamic recruitment / civil wars!)
        if !templates.iter().any(|t| t.country == tid) {
            let mut regs = HashMap::new();
            regs.insert("infantry".to_string(), 9);
            let mut sups = HashSet::new();
            sups.insert("engineer".to_string());
            let rt = RawTemplate {
                name: format!("{} Infantry Division", db.tag_name(tid)),
                country: tid,
                regiments: regs,
                supports: sups,
            };
            let id = templates.len() as u16;
            templates.push(compile_template(id, &rt));
        }
    }

    // 11. Build compact 4× downsampled European map raster for Web 2D client
    let raster = build_raster_crop(
        bmp_w,
        bmp_h,
        &prov_pixels,
        &river_pixels,
        &mod_prov_to_local,
        &is_land_arr,
        4,
    );

    let total_planes: u32 = initial_air_wings.iter().map(|w| w.count as u32).sum();
    let total_ships: u32 = initial_ships.iter().map(|s| s.count as u32).sum();
    println!(
        "Built native Europe 1936 map: tags={} active_tags={} states={} provs={} edges={} land_regions={} sea_zones={} hubs={} rails={}",
        db.tags.len(),
        active_tags_sorted.len(),
        local_states.len(),
        provinces.len(),
        edges.len(),
        local_regions.len(),
        sea_zones.len(),
        supply_hubs.len(),
        local_railways.len(),
    );
    println!(
        "Built native 1936 OOBs: templates={} land_divs={} air_wings={} ({} planes) naval_groups={} ({} ships)",
        templates.len(),
        initial_units.len(),
        initial_air_wings.len(),
        total_planes,
        initial_ships.len(),
        total_ships,
    );

    let scenario = TheaterScenario {
        name: "Magna Europa — Native 1936 Full Europe (Per-Tag Clausewitz IR)".to_string(),
        start_date: "1936-01-01".to_string(),
        max_days,
        defines,
        terrains,
        tags: db.tags.clone(),
        tag_to_id: db.tag_to_id.clone(),
        tag_capital_prov,
        provinces,
        edges,
        max_degree,
        states: local_states,
        state_cores,
        state_neighbors,
        regions: local_regions,
        sea_zones,
        supply_hubs,
        railways: local_railways,
        templates,
        initial_units,
        initial_air_wings,
        initial_ships,
        raster,
    };

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let bytes = scenario.to_bytes()?;
    fs::write(&out_path, &bytes)?;
    println!(
        "Saved {} ({:.2} MB) in {:.2}s!",
        out_path.display(),
        bytes.len() as f64 / (1024.0 * 1024.0),
        t_start.elapsed().as_secs_f32()
    );
    Ok(())
}

fn find_nearest_friendly(
    provinces: &[ProvinceData],
    edges: &[ProvinceEdge],
    start: u16,
    owner: TagId,
) -> Option<u16> {
    let mut visited = vec![false; provinces.len()];
    let mut q = VecDeque::new();
    visited[start as usize] = true;
    q.push_back((start, 0u16));
    while let Some((u, d)) = q.pop_front() {
        if provinces[u as usize].initial_owner == owner {
            return Some(u);
        }
        if d >= 20 {
            continue;
        }
        let p = &provinces[u as usize];
        let s = p.edge_start as usize;
        let e = s + p.edge_len as usize;
        for edge in &edges[s..e] {
            if !visited[edge.to as usize] {
                visited[edge.to as usize] = true;
                q.push_back((edge.to, d + 1));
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
    mod_to_local: &HashMap<u32, u16>,
    is_land: &[bool],
    scale_div: u8,
) -> MapRaster {
    let sd = (scale_div as usize).max(1);
    let w = (bmp_w + sd - 1) / sd;
    let h = (bmp_h + sd - 1) / sd;
    let mut prov_grid = vec![u16::MAX; w * h];
    let mut overlay_flags = vec![0u8; w * h];

    for ry in 0..h {
        let sy = (ry * sd).min(bmp_h - 1);
        for rx in 0..w {
            let sx = (rx * sd).min(bmp_w - 1);
            let si = sy * bmp_w + sx;
            let p = prov_pixels[si];
            let dst = ry * w + rx;
            if p == 0 || !is_land.get(p as usize).copied().unwrap_or(false) {
                overlay_flags[dst] = 8; // water
                continue;
            }
            let lid = mod_to_local.get(&p).copied().unwrap_or(u16::MAX);
            prov_grid[dst] = lid;
            let mut fl = 0u8;
            let rv = river_pixels[si];
            if rv <= 6 {
                fl |= 2;
            } else if rv <= 11 {
                fl |= 4;
            }
            if sx + sd < bmp_w && prov_pixels[si + sd] != p {
                fl |= 1;
            } else if sy + sd < bmp_h && prov_pixels[(sy + sd) * bmp_w + sx] != p {
                fl |= 1;
            }
            overlay_flags[dst] = fl;
        }
    }
    MapRaster {
        width: w as u16,
        height: h as u16,
        crop_x0: 0,
        crop_y0: 0,
        scale_div,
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
        let Ok(val) = cap[3].parse::<f32>() else { continue };
        match key.as_str() {
            "NGame.MAP_SCALE_PIXEL_TO_KM" => d.map_scale_pixel_to_km = val,
            "NMilitary.LAND_SPEED_MODIFIER" => d.land_speed_modifier = val,
            "NMilitary.MIN_SUPPLY_CONSUMPTION" => d.min_supply_consumption = val,
            "NSupply.CAPITAL_SUPPLY_BASE" => d.capital_supply_base = val,
            "NSupply.CAPITAL_INITIAL_SUPPLY_FLOW" => d.capital_initial_supply_flow = val,
            "NSupply.CAPITAL_STARTING_PENALTY_PER_PROVINCE" => d.capital_starting_penalty_per_prov = val,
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
    let clean: String = txt.lines().map(|l| l.split('#').next().unwrap_or("")).collect::<Vec<_>>().join("\n");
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
    let section = &clean[clean.find("categories").unwrap_or(0)..];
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
                if let Some(c) = re_move.captures(body) { p.movement_cost = c[1].parse().unwrap_or(1.0); }
                if let Some(c) = re_cw.captures(body) { p.combat_width = c[1].parse().unwrap_or(70.0); }
                if let Some(c) = re_csw.captures(body) { p.combat_support_width = c[1].parse().unwrap_or(35.0); }
                if let Some(c) = re_att.captures(body) { p.attack_modifier = c[1].parse().unwrap_or(0.0); }
                if let Some(c) = re_attr.captures(body) { p.attrition = c[1].parse().unwrap_or(0.0); }
                if let Some(c) = re_sup.captures(body) { p.supply_flow_penalty = c[1].parse().unwrap_or(0.0); }
                out[tt as usize] = p;
            }
        }
    }
    Ok(out)
}

fn extract_braced_body(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'{') { return None; }
    let mut depth = 0i32;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'{' { depth += 1; }
        else if b == b'}' {
            depth -= 1;
            if depth == 0 { return Some(&s[1..i]); }
        }
    }
    None
}

fn parse_definition_csv(path: &Path) -> Result<(HashMap<u32, RawProvDef>, HashMap<(u8, u8, u8), u32>)> {
    let txt = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut defs = HashMap::with_capacity(45_000);
    let mut rgb_map = HashMap::with_capacity(45_000);
    for line in txt.lines() {
        let parts: Vec<&str> = line.trim().split(';').collect();
        if parts.len() < 7 { continue; }
        let Ok(id) = parts[0].parse::<u32>() else { continue };
        let r: u8 = parts[1].parse().unwrap_or(0);
        let g: u8 = parts[2].parse().unwrap_or(0);
        let b: u8 = parts[3].parse().unwrap_or(0);
        let is_land = parts[4].eq_ignore_ascii_case("land");
        let is_coastal = parts[5].eq_ignore_ascii_case("true");
        let terrain = TerrainType::from_name(parts[6]);
        defs.insert(id, RawProvDef { id, is_land, is_coastal, terrain });
        rgb_map.insert((r, g, b), id);
    }
    Ok((defs, rgb_map))
}

fn parse_provinces_bmp(path: &Path, rgb_map: &HashMap<(u8, u8, u8), u32>) -> Result<(usize, usize, Vec<u32>)> {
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
            if let Some(&pid) = rgb_map.get(&(data[p + 2], data[p + 1], data[p])) {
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
        if parts.len() < 3 { continue; }
        let (Ok(a), Ok(b)) = (parts[0].trim().parse::<u32>(), parts[1].trim().parse::<u32>()) else { continue };
        let ty = parts[2].trim().to_ascii_lowercase();
        let key = if a < b { (a, b) } else { (b, a) };
        if ty == "impassable" {
            impassables.insert(key);
        } else if ty == "sea"
            && is_land.get(a as usize).copied().unwrap_or(false)
            && is_land.get(b as usize).copied().unwrap_or(false)
        {
            straits.insert(key);
        }
    }
    Ok(())
}

fn parse_supply_nodes(path: &Path) -> Result<HashSet<u32>> {
    let txt = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut set = HashSet::new();
    for line in txt.lines() {
        let nums: Vec<u32> = line.split('#').next().unwrap_or("").split_whitespace().filter_map(|t| t.parse().ok()).collect();
        if nums.len() >= 2 { set.insert(nums[1]); }
    }
    Ok(set)
}

fn parse_railways(path: &Path) -> Result<HashMap<(u32, u32), u8>> {
    let txt = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut map: HashMap<(u32, u32), u8> = HashMap::new();
    for line in txt.lines() {
        let nums: Vec<u32> = line.split('#').next().unwrap_or("").split_whitespace().filter_map(|t| t.parse().ok()).collect();
        if nums.len() >= 4 {
            let level = nums[0].min(5) as u8;
            for w in nums[2..].windows(2) {
                let key = if w[0] < w[1] { (w[0], w[1]) } else { (w[1], w[0]) };
                let e = map.entry(key).or_insert(0);
                if level > *e { *e = level; }
            }
        }
    }
    Ok(map)
}

fn parse_strategic_regions(dir: &Path) -> Result<Vec<RawRegion>> {
    let re_id = Regex::new(r"\bid\s*=\s*(\d+)")?;
    let re_provs = Regex::new(r"provinces\s*=\s*\{([^}]+)\}")?;
    let re_nt = Regex::new(r"\bnaval_terrain\s*=\s*([a-zA-Z0-9_]+)")?;
    let re_rl = Regex::new(r"\brain_light\s*=\s*([0-9.]+)")?;
    let re_rh = Regex::new(r"\brain_heavy\s*=\s*([0-9.]+)")?;
    let re_mud = Regex::new(r"\bmud\s*=\s*([0-9.]+)")?;

    let mut paths: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("txt"))
        .collect();
    paths.sort();

    let mut out = Vec::with_capacity(paths.len());
    for path in paths {
        let raw = fs::read(&path)?;
        let txt = String::from_utf8_lossy(&raw);
        let clean: String = txt.lines().map(|l| l.split('#').next().unwrap_or("")).collect::<Vec<_>>().join("\n");
        let Some(idc) = re_id.captures(&clean) else { continue };
        let id: u32 = idc[1].parse().unwrap_or(0);
        let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("region").to_string();
        let naval_terrain = re_nt.captures(&clean).map(|c| c[1].to_string()).unwrap_or_default();
        let provinces: Vec<u32> = re_provs
            .captures(&clean)
            .map(|c| c[1].split_whitespace().filter_map(|t| t.parse().ok()).collect())
            .unwrap_or_default();
        let rain_light = re_rl.captures(&clean).and_then(|c| c[1].parse().ok()).unwrap_or(0.15);
        let rain_heavy = re_rh.captures(&clean).and_then(|c| c[1].parse().ok()).unwrap_or(0.05);
        let mud = re_mud.captures(&clean).and_then(|c| c[1].parse().ok()).unwrap_or(0.2);
        out.push(RawRegion { id, name, naval_terrain, provinces, rain_light, rain_heavy, mud });
    }
    out.sort_by_key(|r| r.id);
    Ok(out)
}

fn parse_oob(path: &Path, country: TagId) -> Result<(Vec<RawTemplate>, Vec<RawUnit>)> {
    let raw = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let txt = String::from_utf8_lossy(&raw);
    let clean: String = txt.lines().map(|l| l.split('#').next().unwrap_or("")).collect::<Vec<_>>().join("\n");

    let re_tmpl = Regex::new(r"division_template\s*=\s*\{")?;
    let re_name = Regex::new(r#"name\s*=\s*"([^"]+)""#)?;
    let re_reg_block = Regex::new(r"regiments\s*=\s*\{")?;
    let re_sup_block = Regex::new(r"support\s*=\s*\{")?;
    let re_unit_entry = Regex::new(r"([a-zA-Z0-9_]+)\s*=\s*\{\s*x\s*=")?;

    let mut templates = Vec::new();
    for m in re_tmpl.find_iter(&clean) {
        let Some(body) = extract_braced_body(&clean[m.end() - 1..]) else { continue };
        let Some(nc) = re_name.captures(body) else { continue };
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
        templates.push(RawTemplate { name: nc[1].to_string(), country, regiments, supports });
    }

    let re_div = Regex::new(r"\bdivision\s*=\s*\{")?;
    let re_loc = Regex::new(r"\blocation\s*=\s*(\d+)")?;
    let re_dt = Regex::new(r#"division_template\s*=\s*"([^"]+)""#)?;
    let re_exp = Regex::new(r"\bstart_experience_factor\s*=\s*([0-9.]+)")?;
    let re_eq = Regex::new(r"\bstart_equipment_factor\s*=\s*([0-9.]+)")?;

    let mut units = Vec::new();
    let mut seq = 1u32;
    for m in re_div.find_iter(&clean) {
        let Some(body) = extract_braced_body(&clean[m.end() - 1..]) else { continue };
        let Some(lc) = re_loc.captures(body) else { continue };
        let Some(tc) = re_dt.captures(body) else { continue };
        let prov: u32 = lc[1].parse().unwrap_or(0);
        let template_name = tc[1].to_string();
        let name = re_name.captures(body).map(|c| c[1].to_string()).unwrap_or_else(|| format!("{} #{}", template_name, seq));
        seq += 1;
        units.push(RawUnit {
            name,
            country,
            template_name,
            mod_prov_id: prov,
            experience: re_exp.captures(body).and_then(|c| c[1].parse().ok()).unwrap_or(0.25),
            strength_factor: re_eq.captures(body).and_then(|c| c[1].parse().ok()).unwrap_or(1.0),
        });
    }
    Ok((templates, units))
}

fn compile_template(id: u16, rt: &RawTemplate) -> DivisionTemplate {
    struct BatStat {
        width: f32, org: f32, hp: f32, speed: f32, soft: f32, hard: f32, def: f32, brk: f32,
        hardness: f32, armor: f32, pierce: f32, supply: f32, manpower: u32, ic: f32,
    }
    let bat = |name: &str| -> BatStat {
        match name {
            "infantry" | "paratrooper" | "marine" => BatStat {
                width: 2.0, org: 60.0, hp: 25.0, speed: 4.0, soft: 9.0, hard: 1.5, def: 28.0, brk: 4.0,
                hardness: 0.0, armor: 0.0, pierce: 4.0, supply: 0.054, manpower: 500, ic: 25.0,
            },
            "mountaineers" => BatStat {
                width: 2.0, org: 70.0, hp: 20.0, speed: 4.0, soft: 9.5, hard: 1.5, def: 31.0, brk: 5.5,
                hardness: 0.0, armor: 0.0, pierce: 4.0, supply: 0.054, manpower: 500, ic: 30.0,
            },
            "cavalry" => BatStat {
                width: 2.0, org: 70.0, hp: 25.0, speed: 6.4, soft: 8.5, hard: 1.2, def: 24.0, brk: 4.5,
                hardness: 0.0, armor: 0.0, pierce: 3.5, supply: 0.09, manpower: 500, ic: 28.0,
            },
            "motorized" => BatStat {
                width: 2.0, org: 60.0, hp: 25.0, speed: 12.0, soft: 9.5, hard: 1.5, def: 28.0, brk: 5.5,
                hardness: 0.10, armor: 0.0, pierce: 4.0, supply: 0.11, manpower: 600, ic: 65.0,
            },
            "light_armor" => BatStat {
                width: 2.0, org: 10.0, hp: 2.0, speed: 10.0, soft: 16.0, hard: 7.0, def: 5.0, brk: 30.0,
                hardness: 0.80, armor: 15.0, pierce: 20.0, supply: 0.198, manpower: 250, ic: 210.0,
            },
            "medium_armor" => BatStat {
                width: 2.0, org: 10.0, hp: 2.0, speed: 8.0, soft: 22.0, hard: 14.0, def: 6.0, brk: 42.0,
                hardness: 0.85, armor: 38.0, pierce: 42.0, supply: 0.22, manpower: 250, ic: 320.0,
            },
            "artillery_brigade" => BatStat {
                width: 3.0, org: 0.0, hp: 0.6, speed: 4.0, soft: 25.0, hard: 2.0, def: 10.0, brk: 6.0,
                hardness: 0.0, armor: 0.0, pierce: 5.0, supply: 0.14, manpower: 250, ic: 80.0,
            },
            _ => BatStat {
                width: 2.0, org: 50.0, hp: 20.0, speed: 4.0, soft: 7.0, hard: 1.0, def: 20.0, brk: 3.5,
                hardness: 0.0, armor: 0.0, pierce: 3.5, supply: 0.06, manpower: 450, ic: 25.0,
            },
        }
    };
    let (mut total_bats, mut width, mut org_sum, mut hp, mut min_speed) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 99.0f32);
    let (mut soft, mut hard, mut def, mut brk, mut hardness_sum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut max_armor, mut armor_sum, mut max_pierce, mut pierce_sum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut supply, mut manpower, mut ic) = (0.0f32, 0u32, 0.0f32);
    let (mut armor_bats, mut mot_bats) = (0u16, 0u16);

    for (bname, &cnt) in &rt.regiments {
        let s = bat(bname);
        let c = cnt as f32;
        total_bats += c;
        width += s.width * c;
        org_sum += s.org * c;
        hp += s.hp * c;
        if s.speed < min_speed { min_speed = s.speed; }
        soft += s.soft * c;
        hard += s.hard * c;
        def += s.def * c;
        brk += s.brk * c;
        hardness_sum += s.hardness * c;
        armor_sum += s.armor * c;
        if s.armor > max_armor { max_armor = s.armor; }
        pierce_sum += s.pierce * c;
        if s.pierce > max_pierce { max_pierce = s.pierce; }
        supply += s.supply * c;
        manpower += s.manpower * cnt as u32;
        ic += s.ic * c;
        if bname.contains("armor") { armor_bats += cnt; }
        if bname == "motorized" || bname.contains("armor") { mot_bats += cnt; }
    }
    let (mut max_entrenchment, mut river_attack_bonus, mut recon) = (5.0f32, 0.0f32, 0.0f32);
    for sup in &rt.supports {
        total_bats += 1.0;
        match sup.as_str() {
            "engineer" => { org_sum += 20.0; hp += 2.0; def += 6.0; max_entrenchment += 5.0; river_attack_bonus += 0.25; supply += 0.02; manpower += 150; ic += 40.0; }
            "artillery" => { hp += 0.6; soft += 15.0; hard += 1.2; def += 6.0; brk += 3.6; supply += 0.08; manpower += 150; ic += 48.0; }
            "recon" | "mot_recon" => { org_sum += 20.0; hp += 2.0; recon += 1.0; soft += 1.5; def += 3.0; supply += 0.02; manpower += 150; ic += 30.0; }
            "anti_tank" => { hard += 12.0; pierce_sum += 40.0; if 40.0 > max_pierce { max_pierce = 40.0; } supply += 0.05; manpower += 150; ic += 45.0; }
            _ => { org_sum += 10.0; hp += 1.0; supply += 0.02; manpower += 100; ic += 25.0; }
        }
    }
    let n = total_bats.max(1.0);
    DivisionTemplate {
        id,
        name: rt.name.clone(),
        country: rt.country,
        is_armor: armor_bats > 0,
        is_motorized: mot_bats > 0 && min_speed >= 8.0,
        combat_width: width.max(2.0),
        max_org: (org_sum / n).max(15.0),
        max_hp: hp.max(10.0),
        recovery_rate: 0.30,
        speed_kmh: if min_speed > 50.0 { 4.0 } else { min_speed },
        soft_attack: soft,
        hard_attack: hard,
        defense: def,
        breakthrough: brk,
        hardness: (hardness_sum / n).clamp(0.0, 0.95),
        armor: 0.4 * max_armor + 0.6 * (armor_sum / n),
        piercing: 0.4 * max_pierce + 0.6 * (pierce_sum / n),
        supply_use: supply.max(0.05),
        max_entrenchment,
        river_attack_bonus,
        recon,
        manpower,
        ic_cost: ic,
    }
}
