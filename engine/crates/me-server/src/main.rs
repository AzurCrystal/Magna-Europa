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
use me_sim::{
    bot,
    economy::{write_macro_action_masks, write_macro_features, write_macro_features_v5, MACRO_FEAT_DIM, MACRO_FEAT_DIM_V5},
    grand_systems::{GrandSystemsState, NUM_DECISIONS, NUM_FOCUSES, NUM_TECHS},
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
    cap_ger: bool,
    cap_pol: bool,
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
    country: u8,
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
    sr_flags: Vec<u8>,
    #[serde(default)]
    urgency: Vec<f32>,
    #[serde(default)]
    micro_budget: Option<f32>,
}

#[derive(Serialize)]
struct MacroRequest {
    country: u8,
    macro_obs: Vec<f32>,
    focus_mask: Vec<u8>,
    tech_mask: Vec<u8>,
    decision_mask: Vec<u8>,
}

#[derive(Deserialize)]
struct MacroResponse {
    build_weights: [f32; 6],
    prod_weights: [f32; 8],
    recruit_weights: [f32; 3],
    focus_id: u8,
    tech_id: u8,
    decision_id: u8,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let scenario_path = args
        .iter()
        .position(|a| a == "--scenario")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/poland_1939.bin"));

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

    // Pack binary raster: [u16 width][u16 height][u16 prov_grid...][u8 overlay_flags...]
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
            cap_ger: p.is_capital_ger,
            cap_pol: p.is_capital_pol,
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

    let meta_json = Arc::new(ScenarioMeta {
        name: scenario.name.clone(),
        start_date: scenario.start_date.clone(),
        max_days: scenario.max_days,
        width: r.width,
        height: r.height,
        crop_x0: r.crop_x0,
        crop_y0: r.crop_y0,
        scale_div: r.scale_div,
        provinces,
        railways,
        ger_capital: scenario.ger_capital_prov,
        pol_capital: scenario.pol_capital_prov,
    });

    let app_state = AppState {
        scenario,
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
    println!("=== Magna Europa Rust Sim Server ===");
    println!("Web Client : http://{}", addr);
    println!("Scenario   : {}", scenario_path.display());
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
    let mdim = if sim.is_8nation { MACRO_FEAT_DIM_V5 } else { MACRO_FEAT_DIM };
    let mut macro_obs = vec![0.0f32; mdim];

    sim.write_actor_prov_features(country, &mut actor_prov);
    sim.write_unit_obs(
        country,
        &mut unit_feats,
        &mut unit_provs,
        &mut unit_target_slot,
        &mut unit_alive,
        &mut action_mask,
    );
    if sim.is_8nation {
        write_macro_features_v5(sim, country, &mut macro_obs);
    } else {
        write_macro_features(sim, country, &mut macro_obs);
    }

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

async fn query_nn_macro(
    st: &AppState,
    sim: &SimState,
    country: CountryId,
) -> Option<MacroResponse> {
    let macro_url = if let Some(prefix) = st.policy_url.strip_suffix("/act") {
        format!("{}/macro", prefix)
    } else {
        return None;
    };
    let mdim = if sim.is_8nation { MACRO_FEAT_DIM_V5 } else { MACRO_FEAT_DIM };
    let mut macro_obs = vec![0.0f32; mdim];
    let mut focus_mask = vec![0u8; NUM_FOCUSES];
    let mut tech_mask = vec![0u8; NUM_TECHS];
    let mut decision_mask = vec![0u8; NUM_DECISIONS];
    if sim.is_8nation {
        write_macro_features_v5(sim, country, &mut macro_obs);
    } else {
        write_macro_features(sim, country, &mut macro_obs);
    }
    write_macro_action_masks(sim, country, &mut focus_mask, &mut tech_mask, &mut decision_mask);
    let req = MacroRequest {
        country,
        macro_obs,
        focus_mask,
        tech_mask,
        decision_mask,
    };
    let resp = st.http.post(&macro_url).json(&req).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json::<MacroResponse>().await.ok()
}

async fn handle_socket(mut socket: WebSocket, st: AppState) {
    let mut sim = SimState::new(st.scenario.clone(), 42);
    let mut perspective = ViewPerspective::Germany;
    let mut ger_ctrl = "ai_nn".to_string();
    let mut pol_ctrl = "bot".to_string();
    let mut playing = false;
    let mut speed_ms: u64 = 180;
    let mut nn_online = false;

    // Send initial frame immediately
    let send_frame = |sim: &SimState,
                      perspective: ViewPerspective,
                      ger_ctrl: &str,
                      pol_ctrl: &str,
                      playing: bool,
                      nn_online: bool| {
        let env = ServerFrameEnvelope {
            kind: "frame",
            ger_ctrl: ger_ctrl.to_string(),
            pol_ctrl: pol_ctrl.to_string(),
            doctrine_ger: sim.doctrine_mode[0],
            doctrine_pol: sim.doctrine_mode[1],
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
                                if let Some(dg) = doctrine_ger { sim.doctrine_mode[0] = dg.min(1); }
                                if let Some(dp) = doctrine_pol { sim.doctrine_mode[1] = dp.min(1); }
                                sim.reset(seed.unwrap_or(42), false);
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
                                sim.doctrine_mode[0] = doctrine_ger.min(1);
                                sim.doctrine_mode[1] = doctrine_pol.min(1);
                            }
                            ClientMsg::PlayerCommands { commands } => {
                                sim.apply_commands(&commands);
                            }
                            ClientMsg::Step { hours } => {
                                let h = hours.unwrap_or(6).clamp(1, 24);
                                nn_online = step_with_controllers(&st, &mut sim, &ger_ctrl, &pol_ctrl, h).await;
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
                nn_online = step_with_controllers(&st, &mut sim, &ger_ctrl, &pol_ctrl, 6).await;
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
    ger_ctrl: &str,
    pol_ctrl: &str,
    hours: u32,
) -> bool {
    let mut nn_ok = false;

    for (country, ctrl) in [(COUNTRY_GER, ger_ctrl), (COUNTRY_POL, pol_ctrl)] {
        match ctrl {
            "ai_nn" => {
                if sim.hour % 288 == 0 {
                    if let Some(m) = query_nn_macro(st, sim, country).await {
                        let cid = (country as usize).min(1);
                        sim.economy[cid].set_macro_policy(m.build_weights, m.prod_weights, m.recruit_weights);
                        let cur_year = GrandSystemsState::current_year_float(&sim.scenario.start_date, sim.hour);
                        let (g_mut, e_mut) = (&mut sim.grand[cid], &mut sim.economy[cid]);
                        g_mut.try_select_focus(country, m.focus_id, sim.war_active, cur_year);
                        g_mut.try_select_research(m.tech_id);
                        g_mut.try_enact_decision_v5(e_mut, country, m.decision_id, sim.war_active, sim.is_8nation);
                    }
                }
                if let Some(resp) = query_nn_policy(st, sim, country).await {
                    if let Some(mb) = resp.micro_budget {
                        sim.micro_budget[(country as usize).min(1)] = mb.clamp(0.0, 1.0);
                    }
                    if resp.sr_flags.len() == resp.actions.len() && resp.urgency.len() == resp.actions.len() {
                        sim.apply_dual_mode_actions(country, &resp.actions, &resp.sr_flags, &resp.urgency);
                    } else {
                        sim.apply_dense_actions(country, &resp.actions);
                    }
                    nn_ok = true;
                } else {
                    let cmds = bot::compute_heuristic_commands(sim, country);
                    sim.apply_commands(&cmds);
                }
            }
            "bot" => {
                let cmds = bot::compute_heuristic_commands(sim, country);
                sim.apply_commands(&cmds);
            }
            _ => {} // "human": controlled directly via PlayerCommands
        }
    }

    sim.step_hours(hours);
    nn_ok
}
