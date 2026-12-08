use anyhow::{Context, Result};
use axum::{
    body::Body,
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        State,
    },
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use me_core::protocol::*;
use me_core::*;
use me_script::ir::CompiledScriptDb;
use me_script::world::HistoricalPolicyMode;
use me_sim::{
    bot,
    economy::{write_macro_features_v5, MACRO_FEAT_DIM_V5},
    SimState, PROV_FEAT_DIM, UNIT_FEAT_DIM,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;

#[derive(Clone)]
struct AppState {
    scenario: Arc<TheaterScenario>,
    script_db: Arc<CompiledScriptDb>,
    policy_url: String,
    http: reqwest::Client,
    raster_bytes: Arc<Vec<u8>>,
    meta_json: Arc<ScenarioMeta>,
}

#[derive(Serialize)]
struct ProvMeta {
    id: u16,
    mod_id: u32,
    cx: f32,
    cy: f32,
    vp: u16,
    hub: bool,
    terrain: u8,
    nbs: Vec<u16>,
}

#[derive(Serialize)]
struct RailMeta {
    a: u16,
    b: u16,
    lvl: u8,
}

#[derive(Serialize)]
struct ScenarioMeta {
    name: String,
    start_date: String,
    max_days: u16,
    width: u16,
    height: u16,
    crop_x0: u16,
    crop_y0: u16,
    scale_div: u8,
    tags: Vec<String>,
    provinces: Vec<ProvMeta>,
    railways: Vec<RailMeta>,
    ger_capital: u16,
    pol_capital: u16,
}

#[derive(Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum ClientMsg {
    Reset {
        seed: Option<u64>,
        ger_ctrl: Option<String>,
        pol_ctrl: Option<String>,
        doctrine_ger: Option<u8>,
        doctrine_pol: Option<u8>,
    },
    Play {
        playing: bool,
        speed_ms: Option<u64>,
    },
    Step {
        hours: Option<u32>,
    },
    Perspective {
        mode: ViewPerspective,
    },
    SetControllers {
        ger_ctrl: String,
        pol_ctrl: String,
        doctrine_ger: u8,
        doctrine_pol: u8,
    },
    PlayerCommands {
        commands: Vec<PlayerCommand>,
    },
}

#[derive(Serialize)]
struct ServerFrameEnvelope {
    kind: &'static str,
    ger_ctrl: String,
    pol_ctrl: String,
    doctrine_ger: u8,
    doctrine_pol: u8,
    playing: bool,
    nn_online: bool,
    frame: FrameState,
}

#[derive(Serialize)]
struct PolicyRequest {
    country: CountryId,
    num_provs: usize,
    num_units: usize,
    max_degree: usize,
    actor_prov: Vec<f32>,
    unit_feats: Vec<f32>,
    unit_provs: Vec<i32>,
    unit_target_slot: Vec<u8>,
    unit_alive: Vec<u8>,
    action_mask: Vec<u8>,
    macro_obs: Vec<f32>,
}

#[derive(Deserialize)]
struct PolicyResponse {
    actions: Vec<u8>,
    #[serde(default)]
    micro_budget: Option<f32>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let scenario_path = args
        .iter()
        .position(|a| a == "--scenario")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/europe_1936_native.bin"));

    let scripts_path = args
        .iter()
        .position(|a| a == "--scripts")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/magna_europa_scripts.bin"));

    let web_dir = args
        .iter()
        .position(|a| a == "--web-dir")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("web"));

    let port: u16 = args
        .iter()
        .position(|a| a == "--port")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(8080);

    let policy_url = args
        .iter()
        .position(|a| a == "--policy-url")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| "http://127.0.0.1:8090/act".to_string());

    let bytes =
        fs::read(&scenario_path).with_context(|| format!("reading {}", scenario_path.display()))?;
    let sc = TheaterScenario::from_bytes(&bytes)?;
    let scenario = Arc::new(sc);

    let sbytes =
        fs::read(&scripts_path).with_context(|| format!("reading {}", scripts_path.display()))?;
    let sdb: CompiledScriptDb = bincode::deserialize(&sbytes)?;
    let script_db = Arc::new(sdb);

    let r = &scenario.raster;
    let npix = r.width as usize * r.height as usize;
    let mut raster_bytes = Vec::with_capacity(4 + npix * 3);
    raster_bytes.extend_from_slice(&r.width.to_le_bytes());
    raster_bytes.extend_from_slice(&r.height.to_le_bytes());
    for &p in &r.prov_grid {
        raster_bytes.extend_from_slice(&p.to_le_bytes());
    }
    raster_bytes.extend_from_slice(&r.overlay_flags);

    let cx_offset = r.crop_x0 as f32;
    let cy_offset = r.crop_y0 as f32;
    let sdiv = r.scale_div as f32;

    let provinces: Vec<ProvMeta> = scenario
        .provinces
        .iter()
        .map(|p| ProvMeta {
            id: p.local_id,
            mod_id: p.mod_prov_id,
            cx: (p.centroid_x - cx_offset) / sdiv,
            cy: (p.centroid_y - cy_offset) / sdiv,
            vp: p.vp,
            hub: p.is_supply_hub,
            terrain: p.terrain as u8,
            nbs: scenario.neighbors(p.local_id).iter().map(|e| e.to).collect(),
        })
        .collect();

    let railways: Vec<RailMeta> = scenario
        .railways
        .iter()
        .map(|rl| RailMeta {
            a: rl.a,
            b: rl.b,
            lvl: rl.level,
        })
        .collect();

    let ger_tid_sc = scenario.tag_id("GER");
    let ger_capital = scenario
        .tag_capital_prov
        .get(ger_tid_sc as usize)
        .copied()
        .unwrap_or(0);
    let pol_tid_sc = scenario.tag_id("POL");
    let pol_capital = scenario
        .tag_capital_prov
        .get(pol_tid_sc as usize)
        .copied()
        .unwrap_or(0);

    let meta_json = Arc::new(ScenarioMeta {
        name: scenario.name.clone(),
        start_date: scenario.start_date.clone(),
        max_days: scenario.max_days,
        width: r.width,
        height: r.height,
        crop_x0: r.crop_x0,
        crop_y0: r.crop_y0,
        scale_div: r.scale_div,
        tags: scenario.tags.clone(),
        provinces,
        railways,
        ger_capital,
        pol_capital,
    });

    let app_state = AppState {
        scenario,
        script_db,
        policy_url,
        http: reqwest::Client::builder()
            .timeout(Duration::from_millis(800))
            .build()?,
        raster_bytes: Arc::new(raster_bytes),
        meta_json,
    };

    let policy_url_log = app_state.policy_url.clone();
    let app = Router::new()
        .route("/api/scenario", get(get_scenario))
        .route("/api/raster", get(get_raster))
        .route("/ws", get(ws_handler))
        .fallback_service(ServeDir::new(&web_dir))
        .layer(CorsLayer::permissive())
        .with_state(app_state);

    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    println!("=== Magna Europa Rust Sim Server (Native Clausewitz IR) ===");
    println!("Web Client : http://{}", addr);
    println!("Scenario   : {}", scenario_path.display());
    println!("Scripts    : {}", scripts_path.display());
    println!("Policy URL : {}", policy_url_log);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

async fn get_scenario(State(st): State<AppState>) -> impl IntoResponse {
    Json(st.meta_json.as_ref().clone_via_json())
}

trait CloneViaJson: Serialize {
    fn clone_via_json(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or(serde_json::Value::Null)
    }
}
impl CloneViaJson for ScenarioMeta {}

async fn get_raster(State(st): State<AppState>) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .header(header::CACHE_CONTROL, "public, max-age=3600")
        .body(Body::from(st.raster_bytes.as_ref().clone()))
        .unwrap()
}

async fn ws_handler(ws: WebSocketUpgrade, State(st): State<AppState>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_socket(socket, st))
}

async fn query_nn_policy(
    st: &AppState,
    sim: &SimState,
    country: CountryId,
) -> Option<PolicyResponse> {
    let n = sim.scenario.provinces.len();
    let u = sim.units.len();
    let d = sim.scenario.max_degree as usize;
    let mut actor_prov = vec![0.0f32; n * PROV_FEAT_DIM];
    let mut unit_feats = vec![0.0f32; u * UNIT_FEAT_DIM];
    let mut unit_provs = vec![0i32; u];
    let mut unit_target_slot = vec![0u8; u];
    let mut unit_alive = vec![0u8; u];
    let mut action_mask = vec![0u8; u * (d + 1)];
    let mut macro_obs = vec![0.0f32; MACRO_FEAT_DIM_V5];

    sim.write_actor_prov_features(country, &mut actor_prov);
    sim.write_unit_obs(
        country,
        &mut unit_feats,
        &mut unit_provs,
        &mut unit_target_slot,
        &mut unit_alive,
        &mut action_mask,
    );
    write_macro_features_v5(sim, country, &mut macro_obs);

    let req = PolicyRequest {
        country,
        num_provs: n,
        num_units: u,
        max_degree: d,
        actor_prov,
        unit_feats,
        unit_provs,
        unit_target_slot,
        unit_alive,
        action_mask,
        macro_obs,
    };

    let resp = st.http.post(&st.policy_url).json(&req).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json::<PolicyResponse>().await.ok()
}

async fn handle_socket(mut socket: WebSocket, st: AppState) {
    let mut sim = SimState::new(
        st.scenario.clone(),
        st.script_db.clone(),
        HistoricalPolicyMode::StrictHistorical,
        42,
    );
    let ger_tid = st.script_db.tag_id("GER").unwrap_or(0);
    let pol_tid = st.script_db.tag_id("POL").or_else(|| st.script_db.tag_id("ENG")).unwrap_or(1);

    let mut perspective = ViewPerspective::Germany;
    let mut ger_ctrl = "bot".to_string();
    let mut pol_ctrl = "bot".to_string();
    let mut playing = false;
    let mut speed_ms: u64 = 180;
    let mut nn_online = false;

    let send_frame = |sim: &SimState,
                      perspective: ViewPerspective,
                      ger_ctrl: &str,
                      pol_ctrl: &str,
                      playing: bool,
                      nn_online: bool| {
        let dg = sim.tag_slot(ger_tid).map_or(0, |s| sim.doctrine_mode[s]);
        let dp = sim.tag_slot(pol_tid).map_or(0, |s| sim.doctrine_mode[s]);
        let env = ServerFrameEnvelope {
            kind: "frame",
            ger_ctrl: ger_ctrl.to_string(),
            pol_ctrl: pol_ctrl.to_string(),
            doctrine_ger: dg,
            doctrine_pol: dp,
            playing,
            nn_online,
            frame: sim.to_frame_state(perspective),
        };
        serde_json::to_string(&env).unwrap_or_default()
    };

    if socket
        .send(Message::Text(
            send_frame(&sim, perspective, &ger_ctrl, &pol_ctrl, playing, nn_online).into(),
        ))
        .await
        .is_err()
    {
        return;
    }

    let mut ticker = tokio::time::interval(Duration::from_millis(speed_ms));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    loop {
        tokio::select! {
            maybe_msg = socket.recv() => {
                let Some(Ok(msg)) = maybe_msg else { break; };
                if let Message::Text(txt) = msg {
                    if let Ok(cmd) = serde_json::from_str::<ClientMsg>(&txt) {
                        match cmd {
                            ClientMsg::Reset { seed, ger_ctrl: gc, pol_ctrl: pc, doctrine_ger, doctrine_pol } => {
                                if let Some(g) = gc { ger_ctrl = g; }
                                if let Some(p) = pc { pol_ctrl = p; }
                                sim.reset(seed.unwrap_or(42), false);
                                if let (Some(dg), Some(s)) = (doctrine_ger, sim.tag_slot(ger_tid)) { sim.doctrine_mode[s] = dg.min(1); }
                                if let (Some(dp), Some(s)) = (doctrine_pol, sim.tag_slot(pol_tid)) { sim.doctrine_mode[s] = dp.min(1); }
                                playing = false;
                            }
                            ClientMsg::Play { playing: p, speed_ms: sm } => {
                                playing = p;
                                if let Some(ms) = sm {
                                    speed_ms = ms.clamp(40, 2000);
                                    ticker = tokio::time::interval(Duration::from_millis(speed_ms));
                                    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                                }
                            }
                            ClientMsg::Perspective { mode } => {
                                perspective = mode;
                            }
                            ClientMsg::SetControllers { ger_ctrl: gc, pol_ctrl: pc, doctrine_ger, doctrine_pol } => {
                                ger_ctrl = gc;
                                pol_ctrl = pc;
                                if let Some(s) = sim.tag_slot(ger_tid) { sim.doctrine_mode[s] = doctrine_ger.min(1); }
                                if let Some(s) = sim.tag_slot(pol_tid) { sim.doctrine_mode[s] = doctrine_pol.min(1); }
                            }
                            ClientMsg::PlayerCommands { commands } => {
                                sim.apply_commands(&commands);
                            }
                            ClientMsg::Step { hours } => {
                                let h = hours.unwrap_or(6).clamp(1, 24);
                                nn_online = step_with_controllers(&st, &mut sim, ger_tid, pol_tid, &ger_ctrl, &pol_ctrl, h).await;
                            }
                        }
                        if socket.send(Message::Text(send_frame(&sim, perspective, &ger_ctrl, &pol_ctrl, playing, nn_online).into())).await.is_err() {
                            break;
                        }
                    }
                } else if matches!(msg, Message::Close(_)) {
                    break;
                }
            }
            _ = ticker.tick(), if playing && !sim.done => {
                nn_online = step_with_controllers(&st, &mut sim, ger_tid, pol_tid, &ger_ctrl, &pol_ctrl, 6).await;
                if sim.done {
                    playing = false;
                }
                if socket.send(Message::Text(send_frame(&sim, perspective, &ger_ctrl, &pol_ctrl, playing, nn_online).into())).await.is_err() {
                    break;
                }
            }
        }
    }
}

async fn step_with_controllers(
    st: &AppState,
    sim: &mut SimState,
    ger_tid: CountryId,
    pol_tid: CountryId,
    ger_ctrl: &str,
    pol_ctrl: &str,
    hours: u32,
) -> bool {
    let mut nn_ok = false;
    for (country, ctrl) in [(ger_tid, ger_ctrl), (pol_tid, pol_ctrl)] {
        match ctrl {
            "ai_nn" => {
                if let Some(resp) = query_nn_policy(st, sim, country).await {
                    if let (Some(mb), Some(s)) = (resp.micro_budget, sim.tag_slot(country)) {
                        sim.micro_budget[s] = mb.clamp(0.0, 1.0);
                    }
                    sim.apply_dual_mode_actions(country, &resp.actions);
                    nn_ok = true;
                } else {
                    let cmds = bot::compute_heuristic_commands_cached(sim, country);
                    sim.apply_commands(&cmds);
                }
            }
            "bot" => {
                let cmds = bot::compute_heuristic_commands_cached(sim, country);
                sim.apply_commands(&cmds);
            }
            _ => {}
        }
    }

    sim.step_hours(hours);
    nn_ok
}
