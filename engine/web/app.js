// Magna Europa Rust RL Tactical Web Client
// Renders 1:1 Magna Europa provinces.bmp raster via offscreen ImageData + crisp Canvas2D overlays.

const TERRAIN_NAMES = [
  "Plains", "Forest", "Hills", "Mountain", "Urban",
  "Marsh", "Desert", "Jungle", "Water", "Unknown",
];

// Packed ABGR little-endian 32-bit colors for fast Uint32Array rasterization
const abgr = (r, g, b, a = 255) => ((a << 24) | (b << 16) | (g << 8) | r) >>> 0;

const COL_WATER = abgr(23, 39, 58);
const COL_OUTSIDE = abgr(34, 40, 48);
const COL_BORDER = abgr(18, 22, 28);
const COL_RIVER_S = abgr(66, 135, 205);
const COL_RIVER_L = abgr(42, 108, 188);

const COL_GER_VIS = abgr(88, 101, 118);
const COL_GER_FOG = abgr(50, 58, 69);
const COL_POL_VIS = abgr(184, 96, 109);
const COL_POL_FOG = abgr(102, 54, 62);

let meta = null;
let provGrid = null;      // Uint16Array (w * h)
let overlayFlags = null;  // Uint8Array  (w * h)
let offCanvas = null;
let offCtx = null;
let offImgData = null;
let offPixels32 = null;

let ws = null;
let lastEnv = null;
let selectedProv = null;
let selectedUnitIds = [];

// Camera transform (screen = world * zoom + pan)
let camZoom = 1.25;
let camPanX = 20;
let camPanY = 20;
let isDragging = false;
let dragMoved = false;
let dragStartX = 0;
let dragStartY = 0;
let panStartX = 0;
let panStartY = 0;

const canvas = document.getElementById("map-canvas");
const ctx = canvas.getContext("2d");

// UI elements
const btnPlay = document.getElementById("btn-play");
const btnStep = document.getElementById("btn-step");
const btnReset = document.getElementById("btn-reset");
const btnHalt = document.getElementById("btn-halt");
const btnApplyCtrl = document.getElementById("btn-apply-ctrl");
const speedRange = document.getElementById("speed-range");
const selPerspective = document.getElementById("sel-perspective");
const selMapmode = document.getElementById("sel-mapmode");
const selGerCtrl = document.getElementById("sel-ger-ctrl");
const selPolCtrl = document.getElementById("sel-pol-ctrl");
const selPolDoctrine = document.getElementById("sel-pol-doctrine");
const chkRails = document.getElementById("chk-rails");
const chkUnits = document.getElementById("chk-units");
const chkArrows = document.getElementById("chk-arrows");

async function init() {
  const [metaResp, rasterResp] = await Promise.all([
    fetch("/api/scenario"),
    fetch("/api/raster"),
  ]);
  meta = await metaResp.json();
  const buf = await rasterResp.arrayBuffer();
  const view = new DataView(buf);
  const w = view.getUint16(0, true);
  const h = view.getUint16(2, true);
  const npix = w * h;
  provGrid = new Uint16Array(buf, 4, npix);
  overlayFlags = new Uint8Array(buf, 4 + npix * 2, npix);

  offCanvas = document.createElement("canvas");
  offCanvas.width = w;
  offCanvas.height = h;
  offCtx = offCanvas.getContext("2d");
  offImgData = offCtx.createImageData(w, h);
  offPixels32 = new Uint32Array(offImgData.data.buffer);

  document.getElementById("scenario-title").textContent = meta.name;
  resizeCanvas();
  fitCamera();
  connectWs();
  bindEvents();
}

function resizeCanvas() {
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  render();
}

function fitCamera() {
  if (!meta) return;
  const rect = canvas.parentElement.getBoundingClientRect();
  const sx = (rect.width - 24) / meta.width;
  const sy = (rect.height - 24) / meta.height;
  camZoom = Math.max(0.5, Math.min(sx, sy));
  camPanX = (rect.width - meta.width * camZoom) * 0.5;
  camPanY = (rect.height - meta.height * camZoom) * 0.5;
}

function connectWs() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    if (data.kind === "frame") {
      lastEnv = data;
      updateHud();
      rasterizeMap();
      render();
      refreshInspector();
    }
  };
  ws.onclose = () => {
    setTimeout(connectWs, 1500);
  };
}

function sendMsg(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
  }
}

function updateHud() {
  if (!lastEnv) return;
  const f = lastEnv.frame;
  const dn = f.is_night_central ? "🌙" : "☀";
  document.getElementById("clock-date").textContent = `${dn} ${f.date_str} (D${f.day})`;
  document.getElementById("stat-ger-divs").textContent = f.ger_divs_alive;
  document.getElementById("stat-pol-divs").textContent = f.pol_divs_alive;
  document.getElementById("stat-ger-air").textContent = f.ger_planes_alive ?? 0;
  document.getElementById("stat-pol-air").textContent = f.pol_planes_alive ?? 0;
  document.getElementById("stat-ger-intel").textContent = `${Math.round((f.ger_army_intel ?? 0.35) * 100)}%`;
  document.getElementById("stat-pol-intel").textContent = `${Math.round((f.pol_army_intel ?? 0.25) * 100)}%`;
  document.getElementById("stat-ger-enc").textContent = f.ger_encircled_kills;
  document.getElementById("stat-pol-enc").textContent = f.pol_encircled_kills;

  const gp = Math.round(f.ger_vp_ratio * 100);
  const pp = Math.round(f.pol_vp_ratio * 100);
  document.getElementById("prog-ger-vp").value = Math.min(100, gp);
  document.getElementById("prog-pol-vp").value = Math.min(100, pp);
  document.getElementById("txt-ger-vp").textContent = `${gp}%`;
  document.getElementById("txt-pol-vp").textContent = `${pp}%`;

  btnPlay.textContent = lastEnv.playing ? "⏸ Pause" : "▶ Play";

  const nnBadge = document.getElementById("nn-badge");
  if (lastEnv.nn_online) {
    nnBadge.textContent = "NN Policy Online (RTX 5090)";
    nnBadge.className = "badge badge-ok";
  } else {
    nnBadge.textContent = "NN Offline (Bot Fallback)";
    nnBadge.className = "badge badge-warn";
  }

  const wb = document.getElementById("winner-banner");
  if (f.done) {
    wb.hidden = false;
    wb.textContent =
      f.winner === 0
        ? `德国胜利！(第 ${f.day} 天击溃波兰，包饺子 ${f.ger_encircled_kills} 师)`
        : `波兰守住了防线！(第 ${f.day} 天，包饺子 ${f.pol_encircled_kills} 师)`;
  } else {
    wb.hidden = true;
  }
}

function supplyColor(ratio) {
  if (ratio < 0) return abgr(42, 48, 58); // Fog / enemy
  if (ratio < 0.05) return abgr(170, 45, 165); // Encircled / zero supply
  if (ratio < 0.5) return abgr(205, 65, 65);
  if (ratio < 0.85) return abgr(215, 175, 55);
  return abgr(55, 168, 108);
}

function beliefColor(baseCol, strength) {
  if (strength <= 0.1) return baseCol;
  const t = Math.min(1.0, strength / 350.0);
  const br = baseCol & 255;
  const bg = (baseCol >>> 8) & 255;
  const bb = (baseCol >>> 16) & 255;
  const r = Math.round(br * (1 - t) + 255 * t);
  const g = Math.round(bg * (1 - t) + 95 * t);
  const b = Math.round(bb * (1 - t) + 35 * t);
  return abgr(r, g, b);
}

function rasterizeMap() {
  if (!meta || !lastEnv || !offPixels32) return;
  const f = lastEnv.frame;
  const mode = selMapmode.value;
  const n = meta.provinces.length;
  const provColors = new Uint32Array(n);

  for (let i = 0; i < n; i++) {
    const owner = f.controllers[i];
    const vis = f.visible[i] === 1;
    let col;
    if (mode === "supply") {
      col = supplyColor(f.supply_ratio[i]);
    } else {
      if (owner === 0) {
        col = vis ? COL_GER_VIS : COL_GER_FOG;
      } else {
        col = vis ? COL_POL_VIS : COL_POL_FOG;
      }
      if (mode === "belief") {
        col = beliefColor(col, f.belief_enemy_strength[i]);
      }
    }
    provColors[i] = col;
  }

  // Highlight selected province & legal adjacent targets
  if (selectedProv !== null && selectedProv < n) {
    provColors[selectedProv] = abgr(56, 189, 248);
    if (selectedUnitIds.length > 0) {
      for (const nb of meta.provinces[selectedProv].nbs) {
        const c = provColors[nb];
        const r = Math.min(255, (c & 255) + 38);
        const g = Math.min(255, ((c >>> 8) & 255) + 46);
        const b = Math.min(255, ((c >>> 16) & 255) + 28);
        provColors[nb] = abgr(r, g, b);
      }
    }
  }

  const npix = provGrid.length;
  for (let i = 0; i < npix; i++) {
    const flags = overlayFlags[i];
    if (flags & 8) {
      offPixels32[i] = COL_WATER;
      continue;
    }
    const pid = provGrid[i];
    if (pid === 65535) {
      offPixels32[i] = COL_OUTSIDE;
      continue;
    }
    if (flags & 4) {
      offPixels32[i] = COL_RIVER_L;
    } else if (flags & 2) {
      offPixels32[i] = COL_RIVER_S;
    } else if (flags & 1) {
      offPixels32[i] = COL_BORDER;
    } else {
      offPixels32[i] = provColors[pid];
    }
  }
  offCtx.putImageData(offImgData, 0, 0);
}

function render() {
  if (!meta || !offCanvas) return;
  const rect = canvas.parentElement.getBoundingClientRect();
  ctx.clearRect(0, 0, rect.width, rect.height);
  ctx.fillStyle = "#0d1622";
  ctx.fillRect(0, 0, rect.width, rect.height);

  ctx.save();
  ctx.translate(camPanX, camPanY);
  ctx.scale(camZoom, camZoom);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(offCanvas, 0, 0);

  if (!lastEnv) {
    // 5b. Air Superiority & Weather region badges when Air mapmode selected
  if (selMapmode.value === "air" && f.air_regions) {
    const WEATHER_ICONS = ["☀", "🌧", "⛈", "🟤"];
    ctx.font = `700 ${Math.max(8, 9.5 / camZoom)}px sans-serif`;
    ctx.textAlign = "center";
    for (const r of f.air_regions) {
      const pct = Math.round(r.ger_air_sup * 100);
      const col = pct >= 60 ? "rgba(34,197,94,0.85)" : pct <= 40 ? "rgba(239,68,68,0.85)" : "rgba(234,179,8,0.85)";
      const rw = 52 / camZoom;
      const rh = 20 / camZoom;
      ctx.fillStyle = "rgba(15,20,28,0.84)";
      ctx.fillRect(r.cx - rw * 0.5, r.cy - rh * 0.5, rw, rh);
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.4 / camZoom;
      ctx.strokeRect(r.cx - rw * 0.5, r.cy - rh * 0.5, rw, rh);
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(`${WEATHER_ICONS[r.weather] || ""} ✈${r.ger_fighters}/${r.pol_fighters} ${pct}%`, r.cx, r.cy + 1 / camZoom);
    }
  }

  ctx.restore();
    return;
  }
  const f = lastEnv.frame;

  // 1. Railways & Supply Hubs
  if (chkRails.checked) {
    ctx.lineWidth = 1.0 / camZoom;
    ctx.strokeStyle = "rgba(215, 224, 236, 0.32)";
    ctx.beginPath();
    for (const rl of meta.railways) {
      const pa = meta.provinces[rl.a];
      const pb = meta.provinces[rl.b];
      ctx.moveTo(pa.cx, pa.cy);
      ctx.lineTo(pb.cx, pb.cy);
    }
    ctx.stroke();

    const hubR = Math.max(2.6, 3.6 / camZoom);
    for (const p of meta.provinces) {
      if (!p.hub) continue;
      ctx.fillStyle = p.cap_ger || p.cap_pol ? "#facc15" : "#38bdf8";
      ctx.strokeStyle = "#0b0f14";
      ctx.lineWidth = 1.0 / camZoom;
      ctx.beginPath();
      ctx.moveTo(p.cx, p.cy - hubR);
      ctx.lineTo(p.cx + hubR, p.cy);
      ctx.lineTo(p.cx, p.cy + hubR);
      ctx.lineTo(p.cx - hubR, p.cy);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
  }

  // 2. Major VP city markers
  ctx.font = `600 ${Math.max(8, 10 / camZoom)}px sans-serif`;
  ctx.textAlign = "center";
  for (const p of meta.provinces) {
    if (p.vp < 20) continue;
    const r = p.vp >= 80 ? 4.2 / camZoom : 2.6 / camZoom;
    ctx.fillStyle = p.vp >= 80 ? "#fde047" : "#f8fafc";
    ctx.beginPath();
    ctx.arc(p.cx, p.cy, r, 0, Math.PI * 2);
    ctx.fill();
    if (p.id === meta.ger_capital || p.id === meta.pol_capital || p.vp >= 40) {
      const label =
        p.id === meta.ger_capital ? "Berlin" :
        p.id === meta.pol_capital ? "Warsaw" :
        `VP ${p.vp}`;
      ctx.fillStyle = "rgba(10,14,20,0.8)";
      ctx.fillText(label, p.cx + 0.6 / camZoom, p.cy - r - 2.4 / camZoom);
      ctx.fillStyle = "#f1f5f9";
      ctx.fillText(label, p.cx, p.cy - r - 3 / camZoom);
    }
  }

  // 3. Movement / Attack Arrows
  if (chkArrows.checked) {
    ctx.lineWidth = Math.max(1.2, 2.0 / camZoom);
    for (const u of f.units) {
      if (u.target_prov === null || u.target_prov === undefined) continue;
      const p1 = meta.provinces[u.prov];
      const p2 = meta.provinces[u.target_prov];
      const enemyTile = f.controllers[u.target_prov] !== u.country;
      ctx.strokeStyle = u.retreating
        ? "rgba(248, 113, 113, 0.75)"
        : enemyTile
        ? "rgba(251, 146, 60, 0.85)"
        : "rgba(56, 189, 248, 0.75)";
      ctx.beginPath();
      ctx.moveTo(p1.cx, p1.cy);
      ctx.lineTo(p2.cx, p2.cy);
      ctx.stroke();
    }
  }

  // 4. Stacked Division Counters
  if (chkUnits.checked) {
    const stacks = new Map();
    for (const u of f.units) {
      const key = `${u.prov}:${u.country}`;
      let s = stacks.get(key);
      if (!s) {
        s = { prov: u.prov, country: u.country, count: 0, armor: 0, orgSum: 0, hpSum: 0, encircled: false };
        stacks.set(key, s);
      }
      s.count += 1;
      if (u.is_armor) s.armor += 1;
      s.orgSum += u.org / Math.max(1, u.max_org);
      s.hpSum += u.hp / Math.max(1, u.max_hp);
      if (u.encircled) s.encircled = true;
    }

    const bw = Math.max(11, 16 / camZoom);
    const bh = Math.max(8, 11 / camZoom);
    ctx.font = `700 ${Math.max(7, 8.5 / camZoom)}px monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    for (const s of stacks.values()) {
      const p = meta.provinces[s.prov];
      const x = p.cx - bw * 0.5;
      const y = p.cy - bh * 0.5;

      ctx.fillStyle = s.country === 0 ? "#2c3849" : "#6d2734";
      ctx.fillRect(x, y, bw, bh);

      ctx.strokeStyle = s.encircled
        ? "#ef4444"
        : s.armor > 0
        ? "#facc15"
        : s.prov === selectedProv
        ? "#38bdf8"
        : "#cbd5e1";
      ctx.lineWidth = (s.encircled || s.armor > 0 ? 1.5 : 0.9) / camZoom;
      ctx.strokeRect(x, y, bw, bh);

      // Org & HP mini bars at bottom of counter
      const barH = Math.max(1.2, 1.8 / camZoom);
      const orgFrac = Math.min(1, s.orgSum / s.count);
      const hpFrac = Math.min(1, s.hpSum / s.count);
      ctx.fillStyle = "#22c55e";
      ctx.fillRect(x + 0.5 / camZoom, y + bh - barH * 2, (bw - 1 / camZoom) * orgFrac, barH);
      ctx.fillStyle = "#f59e0b";
      ctx.fillRect(x + 0.5 / camZoom, y + bh - barH, (bw - 1 / camZoom) * hpFrac, barH);

      ctx.fillStyle = s.armor > 0 ? "#fef08a" : "#f8fafc";
      ctx.fillText(String(s.count), p.cx, p.cy - barH * 0.6);
    }

    // 5. Active Combat Bubbles
    const cr = Math.max(5.5, 7.5 / camZoom);
    for (const c of f.combats) {
      const p = meta.provinces[c.defender_prov];
      const pct = Math.round(c.progress * 100);
      ctx.beginPath();
      ctx.arc(p.cx, p.cy - bh * 0.9, cr, 0, Math.PI * 2);
      ctx.fillStyle = pct >= 60 ? "#16a34a" : pct <= 40 ? "#dc2626" : "#d97706";
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1 / camZoom;
      ctx.stroke();
      ctx.fillStyle = "#ffffff";
      ctx.fillText(`${pct}`, p.cx, p.cy - bh * 0.9);
    }
  }

  // 5b. Air Superiority & Weather region badges when Air mapmode selected
  if (selMapmode.value === "air" && f.air_regions) {
    const WEATHER_ICONS = ["☀", "🌧", "⛈", "🟤"];
    ctx.font = `700 ${Math.max(8, 9.5 / camZoom)}px sans-serif`;
    ctx.textAlign = "center";
    for (const r of f.air_regions) {
      const pct = Math.round(r.ger_air_sup * 100);
      const col = pct >= 60 ? "rgba(34,197,94,0.85)" : pct <= 40 ? "rgba(239,68,68,0.85)" : "rgba(234,179,8,0.85)";
      const rw = 52 / camZoom;
      const rh = 20 / camZoom;
      ctx.fillStyle = "rgba(15,20,28,0.84)";
      ctx.fillRect(r.cx - rw * 0.5, r.cy - rh * 0.5, rw, rh);
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.4 / camZoom;
      ctx.strokeRect(r.cx - rw * 0.5, r.cy - rh * 0.5, rw, rh);
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(`${WEATHER_ICONS[r.weather] || ""} ✈${r.ger_fighters}/${r.pol_fighters} ${pct}%`, r.cx, r.cy + 1 / camZoom);
    }
  }

  ctx.restore();
}

function screenToWorld(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (clientX - rect.left - camPanX) / camZoom,
    y: (clientY - rect.top - camPanY) / camZoom,
  };
}

function provAtWorld(wx, wy) {
  if (!meta || !provGrid) return null;
  const gx = Math.floor(wx);
  const gy = Math.floor(wy);
  if (gx < 0 || gy < 0 || gx >= meta.width || gy >= meta.height) return null;
  const pid = provGrid[gy * meta.width + gx];
  return pid === 65535 ? null : pid;
}

function refreshInspector() {
  const infoEl = document.getElementById("prov-info");
  const listEl = document.getElementById("unit-list");
  if (!meta || !lastEnv || selectedProv === null) return;

  const f = lastEnv.frame;
  const p = meta.provinces[selectedProv];
  const owner = f.controllers[selectedProv] === 0 ? "GER" : "POL";
  const vis = f.visible[selectedProv] === 1;
  const sup = f.supply_ratio[selectedProv];
  const belief = f.belief_enemy_strength[selectedProv];

  const combatHere = f.combats.find((c) => c.defender_prov === selectedProv);
  const cbtHtml = combatHere
    ? `<div style="margin-top:4px;color:var(--warn)">⚔ 战术: <b>${combatHere.att_tactic}</b> vs <b>${combatHere.def_tactic}</b> · CAS损组织: ${combatHere.cas_damage_hour.toFixed(2)}/h</div>`
    : "";

  infoEl.innerHTML = `
    <div><strong>Province #${p.id}</strong> (Mod ID ${p.mod_id})</div>
    <div>控制方: <b>${owner}</b> · 视野: <b>${vis ? "可见" : "战争迷雾"}</b></div>
    <div>地形: ${TERRAIN_NAMES[p.terrain] || "?"} · 胜利点: <b>${p.vp}</b> · 补给枢纽: <b>${p.hub ? "是" : "否"}</b></div>
    <div>补给度: <b>${sup < 0 ? "未知" : `${Math.round(sup * 100)}%`}</b> · 迷雾敌力信念: <b>${belief.toFixed(0)}</b></div>
    ${cbtHtml}
  `;

  const here = f.units.filter((u) => u.prov === selectedProv);
  selectedUnitIds = here
    .filter((u) =>
      (u.country === 0 && lastEnv.ger_ctrl === "human") ||
      (u.country === 1 && lastEnv.pol_ctrl === "human")
    )
    .map((u) => u.id);

  btnHalt.disabled = selectedUnitIds.length === 0;

  if (here.length === 0) {
    listEl.textContent = vis ? "该地块当前无部队。" : "迷雾中，无法确认敌军动向。";
    return;
  }

  listEl.innerHTML = here
    .map((u) => {
      const orgP = Math.round((u.org / Math.max(1, u.max_org)) * 100);
      const hpP = Math.round((u.hp / Math.max(1, u.max_hp)) * 100);
      const cls = `unit-item ${u.is_armor ? "armor" : ""} ${u.encircled ? "encircled" : ""}`;
      const tag = u.country === 0 ? "GER" : "POL";
      const status = u.encircled ? "⚠ 被合围" : u.retreating ? "撤退中" : u.in_combat ? "⚔ 交战中" : u.target_prov != null ? `→ #${u.target_prov}` : "驻守";
      return `
        <div class="${cls}">
          <div><strong>[${tag}] ${u.template_name}</strong> (#${u.id})</div>
          <div style="color:var(--muted);font-size:11px">${status} · 补给 ${Math.round(u.supply_ratio * 100)}% · 工事 ${u.entrenchment.toFixed(1)}</div>
          <div class="unit-bars">
            <div class="bar-track" title="Org ${orgP}%"><div class="bar-org" style="width:${orgP}%"></div></div>
            <div class="bar-track" title="HP ${hpP}%"><div class="bar-hp" style="width:${hpP}%"></div></div>
          </div>
        </div>`;
    })
    .join("");
}

function bindEvents() {
  window.addEventListener("resize", resizeCanvas);

  btnPlay.onclick = () => {
    if (!lastEnv) return;
    sendMsg({ cmd: "play", playing: !lastEnv.playing, speed_ms: Number(speedRange.value) });
  };
  btnStep.onclick = () => sendMsg({ cmd: "step", hours: 6 });
  btnReset.onclick = () => {
    selectedProv = null;
    selectedUnitIds = [];
    sendMsg({
      cmd: "reset",
      seed: Math.floor(Math.random() * 100000),
      ger_ctrl: selGerCtrl.value,
      pol_ctrl: selPolCtrl.value,
      doctrine_ger: 0,
      doctrine_pol: Number(selPolDoctrine.value),
    });
  };
  speedRange.oninput = () => {
    if (lastEnv?.playing) {
      sendMsg({ cmd: "play", playing: true, speed_ms: Number(speedRange.value) });
    }
  };
  selPerspective.onchange = () => sendMsg({ cmd: "perspective", mode: selPerspective.value });
  selMapmode.onchange = () => { rasterizeMap(); render(); };
  chkRails.onchange = render;
  chkUnits.onchange = render;
  chkArrows.onchange = render;

  btnApplyCtrl.onclick = () => {
    sendMsg({
      cmd: "set_controllers",
      ger_ctrl: selGerCtrl.value,
      pol_ctrl: selPolCtrl.value,
      doctrine_ger: 0,
      doctrine_pol: Number(selPolDoctrine.value),
    });
  };

  btnHalt.onclick = () => {
    if (selectedUnitIds.length === 0) return;
    sendMsg({
      cmd: "player_commands",
      commands: selectedUnitIds.map((id) => ({ type: "HaltUnit", unit_id: id })),
    });
  };

  // Pan & Zoom + Click select + Right-click move
  canvas.addEventListener("pointerdown", (e) => {
    if (e.button === 0 || e.button === 1) {
      isDragging = true;
      dragMoved = false;
      dragStartX = e.clientX;
      dragStartY = e.clientY;
      panStartX = camPanX;
      panStartY = camPanY;
      canvas.setPointerCapture(e.pointerId);
    }
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!isDragging) return;
    const dx = e.clientX - dragStartX;
    const dy = e.clientY - dragStartY;
    if (Math.hypot(dx, dy) > 4) {
      dragMoved = true;
      canvas.classList.add("dragging");
      camPanX = panStartX + dx;
      camPanY = panStartY + dy;
      render();
    }
  });

  canvas.addEventListener("pointerup", (e) => {
    if (!isDragging) return;
    isDragging = false;
    canvas.classList.remove("dragging");
    if (!dragMoved && e.button === 0) {
      const w = screenToWorld(e.clientX, e.clientY);
      selectedProv = provAtWorld(w.x, w.y);
      refreshInspector();
      rasterizeMap();
      render();
    }
  });

  canvas.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    if (selectedProv === null || selectedUnitIds.length === 0) return;
    const w = screenToWorld(e.clientX, e.clientY);
    const target = provAtWorld(w.x, w.y);
    if (target === null || target === selectedProv) return;
    if (!meta.provinces[selectedProv].nbs.includes(target)) return;
    sendMsg({
      cmd: "player_commands",
      commands: selectedUnitIds.map((id) => ({
        type: "MoveUnit",
        unit_id: id,
        target_prov: target,
      })),
    });
  });

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const nextZoom = Math.max(0.45, Math.min(8.0, camZoom * factor));
    camPanX = mx - ((mx - camPanX) / camZoom) * nextZoom;
    camPanY = my - ((my - camPanY) / camZoom) * nextZoom;
    camZoom = nextZoom;
    render();
  }, { passive: false });

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.code === "Space") {
      e.preventDefault();
      btnPlay.click();
    } else if (e.key === "s" || e.key === "S") {
      btnStep.click();
    } else if (e.key === "r" || e.key === "R") {
      btnReset.click();
    } else if (e.key === "h" || e.key === "H") {
      btnHalt.click();
    }
  });
}

init();
