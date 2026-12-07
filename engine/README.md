# Magna Europa Rust RL Engine (`engine/`) — MVP v0.1

Data-driven, headless HOI4-core simulator in Rust compiled directly from `mods/Magna-Europa/`, paired with a PyTorch RTX 5090 Asymmetric GNN Self-Play RL trainer and a pixel-exact Web 2D tactical client.

## Architecture

- **`crates/me-core`**: Shared data structures (`TheaterScenario`, `ProvinceData`, `DivisionTemplate`, `MapRaster`) and strict human-view `Observation / PlayerCommand` protocol.
- **`crates/me-compiler`**: Offline compiler reading `mods/Magna-Europa/` (read-only) — parses `provinces.bmp`, `rivers.bmp`, `definition.csv`, `adjacencies.csv`, `railways.txt`, `supply_nodes.txt`, `history/states/*.txt` (dated to 1939-09-01), `common/terrain/00_terrain.txt`, `common/defines/EDO_defines.lua`, and 1939 NSB OOBs (`GER_1939_nsb.txt`, `POL_1939_nsb.txt`) into `data/poland_1939.bin`.
- **`crates/me-sim`**: High-speed HOI4 land combat, Magna Europa railway/hub supply network, encirclement/overrun destruction, strict human Fog of War + decayed spatial belief memory, and baseline Fog-of-War heuristic bot.
- **`crates/me-py`**: PyO3 + Rayon multi-threaded vectorized RL environment (`me_sim_py.MeVecEnv`) exposing zero-copy NumPy tensors to PyTorch.
- **`crates/me-server` + `web/`**: Axum HTTP + WebSocket server + Canvas2D tactical client rendering 1:1 Magna Europa map pixels, rivers, railways, supply hubs, NATO-style counters, combat bubbles, Fog-of-War / Supply / AI-Belief heatmaps, and live Human vs AI clicking.
- **`python/me_rl/`**: Asymmetric Actor-Critic Graph Neural Network (`model.py`), RTX 5090 Self-Play PPO trainer (`train_ppo.py`), and local inference server (`policy_server.py`).

## Quickstart (PowerShell, inside `engine/`)

### 1. Recompile Map & Scenario after Mod Updates
```powershell
cargo run --release -p me-compiler -- --mod-dir ..\mods\Magna-Europa --out data\poland_1939.bin
```

### 2. Run Rust Unit Tests & Speed Benchmark
```powershell
cargo test --release -p me-sim -- --nocapture
```

### 3. Build Python Extension (`me_sim_py`) & Train on RTX 5090
```powershell
# Build PyO3 extension into .venv
$env:VIRTUAL_ENV = "$PWD\.venv"
.venv\Scripts\maturin.exe develop --release -m crates\me-py\Cargo.toml

# Train (curriculum vs Rust FoW bot -> Multi-Agent Self-Play League)
$env:PYTHONPATH = "$PWD\python"
.venv\Scripts\python.exe -m me_rl.train_ppo --updates 200 --selfplay-start 40 --num-envs 48 --rollout-steps 64
```

### 4. Launch Web 2D Client (Watch AI vs AI or Play Human vs AI)
Terminal 1 — Neural Network Policy Server (loads trained checkpoint on RTX 5090):
```powershell
$env:PYTHONPATH = "$PWD\python"
.venv\Scripts\python.exe -m me_rl.policy_server --checkpoint checkpoints\poland_1939_latest.pt --port 8090
```
Terminal 2 — Rust Sim + Web Client Server:
```powershell
cargo run --release -p me-server -- --scenario data\poland_1939.bin --web-dir web --port 8080
```
Then open `http://127.0.0.1:8080` in your browser!
