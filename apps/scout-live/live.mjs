// SCOUT Live 3D — combines Terrain Forge's WebGL2 renderer with the live Python
// SCOUT decision, calibration, explainability, and multi-drone dispatch backend.

import {
  PRESETS,
  DEFAULT_FLEET,
  CLASS_NAMES,
  generateWorld,
  planMissions,
  worldToJSON,
  heightAt,
} from '/terrain/terrain.mjs';
import {Renderer, AGENT_COLORS, SEMANTIC_RGB} from '/terrain/render.mjs';

const $ = id => document.getElementById(id);

const PRESET_EN = {
  hills: 'Open Hills',
  mountains: 'Alpine Ridge',
  valley: 'Rocky Valley',
  island: 'Coastal Island',
  pv_farm: 'Solar PV Farm',
};

const CLASS_EN = {
  exposed_soil: 'Exposed Soil',
  low_vegetation: 'Low Vegetation',
  rock: 'Rock Hazard',
  water: 'Water',
  sand: 'Sand',
};

const DEFAULT_PROMPTS = {
  valley: 'Map the river valley before rover transit. Rocks are critical obstacles; fly 3 UAVs for overview and dispatch 2 LiDAR UGVs to top 10 high-risk hotspots.',
  pv_farm: 'Inspect the solar PV farm for critical electrical faults (multi-cell hotspots, cracked modules, failed diodes). Fly 3 M30T drones; follow up on top 12 risky tables.',
  mountains: 'Survey the alpine ridge for hazardous rock zones with 4 overview UAVs and 1 LiDAR UGV; prioritize top 10 calibrated risk hotspots.',
};

const FLEET_SLIDERS = [
  ['uavs', 'UAV Fleet', 1, 6, 1, v => `${v} drones`],
  ['ugvs', 'Ground UGVs (LiDAR)', 0, 4, 1, v => `${v} rovers`],
  ['hotspots', 'Follow-up Hotspots', 4, 20, 1, v => `${v}`],
];

const TOGGLES = [
  ['scan', 'Scan Coverage'],
  ['paths', 'Flight Paths'],
  ['frusta', 'Sensor Cones'],
  ['labels', '3D Labels'],
  ['contours', 'Contours'],
  ['grid', 'Metric Grid'],
];

const PHASE_EN = {
  idle: 'ready',
  arming: 'arming',
  takeoff: 'takeoff',
  transit: 'transit',
  overview: 'overview scan',
  loiter: 'loiter',
  descend: 'descending',
  inspect: 'close-up inspect',
  climb: 'climbing',
  rtb: 'RTB',
  landing: 'landing',
  landed: 'landed',
  standby: 'standby',
  drive: 'driving',
  lidar_scan: 'LiDAR scan',
  parked: 'parked',
};

function roundRect(g, x, y, w, h, r) {
  g.beginPath();
  g.moveTo(x + r, y);
  g.arcTo(x + w, y, x + w, y + h, r);
  g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r);
  g.arcTo(x, y, x + w, y, r);
  g.closePath();
}

// Subclass Terrain Forge's Renderer solely to render 100% English HUD overlays
// and highlight the currently selected hotspot in 3D without modifying render.mjs.
class ScoutLiveRenderer extends Renderer {
  constructor(glCanvas, hudCanvas) {
    super(glCanvas, hudCanvas);
    this.selectedHotspotId = null;
  }

  drawHUD(states, t, dpr, cw, ch) {
    const g = this.hud;
    g.clearRect(0, 0, cw, ch);
    if (!this.opts.labels) return;
    const w = this.world;

    g.font = `600 ${11 * dpr}px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif`;
    g.textBaseline = 'middle';

    for (const st of states) {
      const s = st.s;
      const p = this.project(s.x, s.y + this.opts.modelScale * (st.a.kind === 'uav' ? 0.6 : 1.4), s.z, cw, ch);
      if (!p) continue;
      const col = AGENT_COLORS[w.agents.indexOf(st.a) % AGENT_COLORS.length];
      const agl = s.y - Math.max(heightAt(w, s.x, s.z), w.waterLevel ?? -1e9);
      const phaseLabel = PHASE_EN[s.phase] || s.phase;
      const txt = `${st.a.id} · ${phaseLabel}${st.a.kind === 'uav' && agl > 1 ? ` · ${agl.toFixed(0)} m AGL` : ''}`;
      const tw = g.measureText(txt).width;
      const pad = 6 * dpr;
      const hgt = 18 * dpr;
      const x = p[0] - tw / 2 - pad;
      const y = p[1] - hgt - 6 * dpr;
      g.fillStyle = 'rgba(10, 14, 22, 0.78)';
      roundRect(g, x, y, tw + pad * 2, hgt, 5 * dpr);
      g.fill();
      g.fillStyle = col;
      g.fillRect(x, y + hgt - 2 * dpr, tw + pad * 2, 2 * dpr);
      g.fillStyle = '#e8eef6';
      g.fillText(txt, x + pad, y + hgt / 2);
      g.strokeStyle = 'rgba(255, 255, 255, 0.35)';
      g.lineWidth = dpr;
      g.beginPath();
      g.moveTo(p[0], y + hgt);
      g.lineTo(p[0], p[1] - 2 * dpr);
      g.stroke();
    }

    if (t >= (w.decisionT ?? 0) - 0.01) {
      g.font = `600 ${10 * dpr}px ui-sans-serif, system-ui, sans-serif`;
      for (const h of w.hotspots) {
        const p = this.project(h.x, heightAt(w, h.x, h.z) + 3.5, h.z, cw, ch);
        if (!p || p[2] > w.size * 1.7) continue;
        const isSel = h.id === this.selectedHotspotId;
        const done = h.assigned === 'ugv' ? h.groundT : h.visitT;
        const ok = done !== undefined && t >= done;
        const close = this.cam.dist < w.size * 0.85 || isSel;
        const tag = h.flippedByCalib ? ' · CAL' : '';
        const txt = close
          ? `#${h.id + 1} ${h.label} · risk ${(h.risk * 100).toFixed(0)}%${tag}${ok ? ' ✓' : ''}`
          : `#${h.id + 1}${ok ? ' ✓' : ` · ${(h.risk * 100).toFixed(0)}%`}`;

        if (isSel) {
          g.strokeStyle = '#38bdf8';
          g.lineWidth = 2.2 * dpr;
          g.beginPath();
          g.arc(p[0], p[1], 14 * dpr, 0, Math.PI * 2);
          g.stroke();
        }

        const tw = g.measureText(txt).width;
        g.fillStyle = isSel ? 'rgba(14, 42, 68, 0.92)' : 'rgba(10, 14, 22, 0.65)';
        roundRect(g, p[0] + 10 * dpr, p[1] - 9 * dpr, tw + 10 * dpr, 18 * dpr, 4 * dpr);
        g.fill();
        if (isSel) {
          g.strokeStyle = '#38bdf8';
          g.lineWidth = 1.2 * dpr;
          g.stroke();
        }
        g.fillStyle = isSel ? '#e0f2fe' : (ok ? '#6ee7b7' : (h.assigned === 'ugv' ? '#fda4af' : '#fcd34d'));
        g.fillText(txt, p[0] + 15 * dpr, p[1]);
      }
    }
  }
}

const state = {
  preset: 'valley',
  seed: 11,
  resolution: 161,
  params: {...PRESETS.valley},
  fleet: {...DEFAULT_FLEET, uavs: 3, ugvs: 2, hotspots: 10},
  engine: 'scout',
  calibrationEnabled: true,
  missCost: 10,
  t: 0,
  playing: true,
  speed: 10,
  selectedHotspotId: 0,
};

let renderer = null;
let world = null;
let scoutResult = null;
let evalRequestId = 0;

function setBusy(on, text = 'Running SCOUT engine…') {
  $('busy-text').textContent = text;
  $('busy').hidden = !on;
}

function fmtT(s) {
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
}

function parsePromptAndApply(text) {
  const low = (text || '').toLowerCase();
  let preset = state.preset;
  if (/solar|pv|panel|hotspot|hot-spot|diode|farm/.test(low)) preset = 'pv_farm';
  else if (/mountain|alpine|ridge|peak|snow/.test(low)) preset = 'mountains';
  else if (/valley|river|rock|rover|terrain|ugv/.test(low)) preset = 'valley';
  else if (/island|coast/.test(low)) preset = 'island';
  else if (/hill/.test(low)) preset = 'hills';

  const uavMatch = low.match(/(\d)\s*(?:uav|drone|m30|mavic)/);
  const ugvMatch = low.match(/(\d)\s*(?:ugv|rover|lidar)/);
  const hsMatch = low.match(/(?:top\s*|budget\s*)?(\d{1,2})\s*(?:hotspot|table|point|target)/);

  state.preset = preset;
  state.params = {...PRESETS[preset]};
  if (uavMatch) state.fleet.uavs = Math.max(1, Math.min(6, parseInt(uavMatch[1], 10)));
  if (ugvMatch) state.fleet.ugvs = Math.max(0, Math.min(4, parseInt(ugvMatch[1], 10)));
  if (hsMatch) state.fleet.hotspots = Math.max(4, Math.min(20, parseInt(hsMatch[1], 10)));
  if (/strict|zero miss|high risk|safety/.test(low)) state.missCost = 18;
  else state.missCost = preset === 'pv_farm' ? 15 : 10;

  syncControls();
  rebuildMission(true);
}

function syncControls() {
  document.querySelectorAll('.presets button').forEach(b => b.classList.toggle('on', b.dataset.preset === state.preset));
  $('seed').value = state.seed;
  $('cal-toggle').checked = state.calibrationEnabled;
  $('miss-cost').value = state.missCost;
  $('miss-out').textContent = state.missCost;
  $('policy-controls').style.opacity = state.engine === 'scout' ? '1' : '0.45';
  fleetSyncers.forEach(fn => fn());
}

async function rebuildMission(resetTime = false) {
  setBusy(true, 'Generating 3D terrain…');
  const reqId = ++evalRequestId;

  await new Promise(r => requestAnimationFrame(() => setTimeout(r, 0)));
  try {
    const keepCam = !!world && world.size === state.params.sizeM && world.preset === state.preset;
    world = generateWorld({
      preset: state.preset,
      seed: state.seed,
      resolution: state.resolution,
      params: state.params,
      fleet: state.fleet,
    });

    scoutResult = null;
    if (state.engine === 'scout') {
      setBusy(true, 'Running live SCOUT decision & explainability…');
      const resp = await fetch('/api/evaluate-world', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          world: worldToJSON(world),
          max_hotspots: state.fleet.hotspots,
          calibration_enabled: state.calibrationEnabled,
          miss_cost: state.missCost,
        }),
      });
      const data = await resp.json();
      if (reqId !== evalRequestId) return;
      if (!resp.ok) throw new Error(data.error || 'SCOUT backend evaluation failed');
      scoutResult = data;

      // Replace heuristic hotspots with real SCOUT-selected hotspots and replan 3D UAV/UGV missions!
      world.hotspots = data.hotspots.map(h => ({
        id: h.id,
        x: h.x,
        y: heightAt(world, h.x, h.z),
        z: h.z,
        risk: h.risk,
        stage1BayesRisk: h.stage1_bayes_risk,
        kind: h.kind,
        label: h.label,
        flippedByCalib: h.flipped_by_calibration,
        actionAfterStage2: h.action_after_stage2,
        explanation: h.explanation,
      }));
      const missions = planMissions(world, state.fleet);
      world.agents = missions.agents;
      world.duration = missions.duration;
      world.overviewEnd = missions.overviewEnd;
      world.scanTime = missions.scanTime;
      $('temp-tag').textContent = `(T=${data.temperatures.stage1.toFixed(2)})`;
    }

    renderer.setWorld(world);
    if (!keepCam) renderer.frameWorld();

    if (resetTime || state.t > world.duration) {
      // Start just before SCOUT decision so the viewer sees the final overview pass,
      // SCOUT hotspots appearing, and UAV/UGV follow-up launching immediately!
      state.t = Math.max(0, (world.decisionT ?? 0) - 4);
    }

    state.selectedHotspotId = world.hotspots.length ? world.hotspots[0].id : null;
    renderer.selectedHotspotId = state.selectedHotspotId;

    buildFollowSelect();
    buildPhases();
    renderExplainPanel();
    $('error').hidden = true;
  } catch (err) {
    console.error(err);
    $('error').textContent = String(err.message || err);
    $('error').hidden = false;
  } finally {
    if (reqId === evalRequestId) setBusy(false);
  }
}

function buildFollowSelect() {
  const sel = $('follow');
  const prev = sel.value;
  sel.innerHTML = '<option value="">Free Orbit</option>' +
    world.agents.map((a, i) => `<option value="${i}">Follow ${a.id}</option>`).join('');
  sel.value = prev && +prev < world.agents.length ? prev : '';
  renderer.opts.follow = sel.value === '' ? null : +sel.value;
}

function buildPhases() {
  const d = world.duration || 1;
  const segs = [
    [world.overviewEnd, 'linear-gradient(90deg, #0e7490, #38bdf8)', 'Stage 1: Overview Scan'],
    [(world.decisionT ?? world.overviewEnd) - world.overviewEnd, '#e2e8f0', 'SCOUT Decision'],
    [d - (world.decisionT ?? world.overviewEnd), 'linear-gradient(90deg, #b45309, #fbbf24)', 'Stage 2: Targeted Follow-up'],
  ];
  $('phases').innerHTML = segs
    .map(([len, bg, title]) => `<div title="${title}" style="width:${(Math.max(0, len) / d) * 100}%;background:${bg}"></div>`)
    .join('');
}

function renderExplainPanel() {
  const pill = $('engine-pill');
  if (state.engine === 'scout' && scoutResult) {
    pill.textContent = state.calibrationEnabled ? 'SCOUT LIVE · CALIBRATED' : 'SCOUT LIVE · UNCALIBRATED';
    pill.className = 'pill live';
  } else {
    pill.textContent = 'HEURISTIC PREVIEW';
    pill.className = 'pill heur';
  }

  // Scorecard
  if (scoutResult && scoutResult.comparison) {
    const cmp = scoutResult.comparison;
    const aud = scoutResult.audit;
    const scCrit = cmp.scout.critical_misses;
    const argCrit = cmp.raw_argmax.critical_misses;
    const confLoss = cmp.confidence_baseline.mean_loss;
    const scLoss = cmp.scout.mean_loss;
    $('score-grid').innerHTML = `
      <div class="score-tile">
        <div class="lbl">Critical Misses</div>
        <div class="val ${scCrit === 0 ? 'good' : 'warn'}">${scCrit} <span style="font-size:11px;color:var(--muted)">vs ${argCrit}</span></div>
        <div class="sub">SCOUT vs Raw AI</div>
      </div>
      <div class="score-tile">
        <div class="lbl">Mean Cost / pt</div>
        <div class="val">${scLoss.toFixed(2)}</div>
        <div class="sub">Base: ${confLoss.toFixed(2)}</div>
      </div>
      <div class="score-tile">
        <div class="lbl">Stage-2 / Calib</div>
        <div class="val good">${aud.stage2_resolved_count} <span style="font-size:11px;color:#c4b5fd">/ ${aud.flipped_by_calibration_count}</span></div>
        <div class="sub">resolved / rescued</div>
      </div>`;
  } else {
    $('score-grid').innerHTML = `
      <div class="score-tile" style="grid-column: span 3;">
        <div class="lbl">Heuristic Mode</div>
        <div class="sub" style="margin-top:4px;color:var(--text)">Switch to <b>SCOUT Engine</b> to run calibrated Bayes risk, baseline comparison, and exact decision explainability.</div>
      </div>`;
  }

  // Ranked hotspot list
  const list = $('hotspot-list');
  if (!world || !world.hotspots.length) {
    list.innerHTML = '<p class="muted">No follow-up hotspots selected.</p>';
    $('inspector').innerHTML = '<p class="muted">Increase Follow-up Hotspots to inspect decisions.</p>';
    return;
  }

  list.innerHTML = world.hotspots.map(h => {
    const active = h.id === state.selectedHotspotId ? 'active' : '';
    const roleTag = h.assigned === 'ugv' ? '<span class="tag ugv">UGV</span>' : '<span class="tag uav">UAV</span>';
    const calTag = h.flippedByCalib ? '<span class="tag cal">CAL</span>' : '';
    const riskTxt = h.stage1BayesRisk !== undefined ? `R=${h.stage1BayesRisk.toFixed(1)}` : `${Math.round(h.risk * 100)}%`;
    return `
      <button class="hs-item ${active}" data-hid="${h.id}">
        <span class="hs-left">
          <span class="hs-num">#${h.id + 1}</span>
          <span class="hs-name">${h.label}</span>
        </span>
        <span class="hs-tags">${calTag}${roleTag}<span class="tag">${riskTxt}</span></span>
      </button>`;
  }).join('');

  list.querySelectorAll('.hs-item').forEach(btn => {
    btn.addEventListener('click', () => {
      const hid = parseInt(btn.dataset.hid, 10);
      selectHotspot(hid, true);
    });
  });

  renderInspector();
}

function selectHotspot(hid, focusCamera = false) {
  state.selectedHotspotId = hid;
  renderer.selectedHotspotId = hid;
  document.querySelectorAll('.hs-item').forEach(b => b.classList.toggle('active', parseInt(b.dataset.hid, 10) === hid));
  renderInspector();

  if (focusCamera && world) {
    const h = world.hotspots.find(x => x.id === hid);
    if (h) {
      renderer.opts.follow = null;
      $('follow').value = '';
      renderer.cam.target = [h.x, heightAt(world, h.x, h.z), h.z];
      renderer.cam.dist = Math.min(renderer.cam.dist, Math.max(55, world.size * 0.34));
      if (state.t < (world.decisionT ?? 0)) {
        state.t = (world.decisionT ?? 0) + 1;
      }
    }
  }
}

function renderInspector() {
  const host = $('inspector');
  const h = world && world.hotspots.find(x => x.id === state.selectedHotspotId);
  if (!h) {
    $('insp-badge').innerHTML = '';
    host.innerHTML = '<p class="muted">Click any hotspot above to inspect its decision.</p>';
    return;
  }

  if (!h.explanation) {
    $('insp-badge').innerHTML = '<span class="pill heur">HEURISTIC</span>';
    host.innerHTML = `<p class="summary-text">Hotspot <b>#${h.id + 1} (${h.label})</b> selected by Terrain Forge's geometric heuristic (normalized score ${(h.risk * 100).toFixed(0)}%). Switch to <b>SCOUT Engine</b> for exact mathematical attribution.</p>`;
    return;
  }

  const ex = h.explanation;
  const isEsc = ex.action === 'escalate';
  $('insp-badge').innerHTML = isEsc
    ? '<span class="pill esc">ESCALATED</span>'
    : '<span class="pill ok">AUTO-CLOSED</span>';

  const bars = (ex.risk_breakdown || []).slice(0, 3).map(f => {
    const pct = Math.round(f.share_of_total_risk * 100);
    const col = f.is_critical_loss ? '#fb7185' : '#38bdf8';
    return `
      <div>
        <div class="rbar-head">
          <span>${f.true_class} <small style="color:var(--muted)">(${(f.probability * 100).toFixed(1)}% × L=${f.loss_if_true})</small></span>
          <span>${f.risk_contribution.toFixed(2)} (${pct}%)</span>
        </div>
        <div class="rbar-track"><div class="rbar-fill" style="width:${Math.max(4, pct)}%;background:${col}"></div></div>
      </div>`;
  }).join('');

  const cf = ex.counterfactuals;
  const flipLine = ex.action === 'auto' && cf.top_threat_prob_to_escalate !== null
    ? `<div class="cf-box"><div class="k">Escalates if P(${cf.top_threat_class})</div><div class="v">≥ ${(cf.top_threat_prob_to_escalate * 100).toFixed(1)}%</div></div>`
    : (cf.confidence_to_autoclose !== null
      ? `<div class="cf-box"><div class="k">Conf. to auto-close</div><div class="v">≥ ${(cf.confidence_to_autoclose * 100).toFixed(1)}%</div></div>`
      : `<div class="cf-box"><div class="k">Threshold c*</div><div class="v">${cf.escalation_cost_flip.toFixed(2)}</div></div>`);

  const calBadge = ex.calibration.flipped_decision
    ? `<div class="pill calib" style="align-self:flex-start;">CALIBRATION RESCUE · T=${ex.calibration.temperature.toFixed(2)} (ΔR ${ex.calibration.risk_delta >= 0 ? '+' : ''}${ex.calibration.risk_delta.toFixed(2)})</div>`
    : '';

  const fleetHtml = ex.fleet_dispatch && ex.fleet_dispatch.status === 'assigned'
    ? `<div class="fleet-note"><b>Multi-Drone Dispatch:</b> ${ex.fleet_dispatch.drone_id} · ${ex.fleet_dispatch.payload_used} @ ${ex.fleet_dispatch.altitude_m} m · Stop #${ex.fleet_dispatch.sequence} (ETA ${ex.fleet_dispatch.arrival_time_s}s).<br>${ex.fleet_dispatch.assignment_note}</div>`
    : '';

  host.innerHTML = `
    ${calBadge}
    <p class="summary-text">${ex.summary_en}</p>
    <div class="risk-bars">${bars || '<p class="muted">Zero residual risk.</p>'}</div>
    <div class="cf-grid">
      <div class="cf-box"><div class="k">Risk Margin</div><div class="v ${cf.risk_margin >= 0 ? 'good' : 'bad'}">${cf.risk_margin >= 0 ? '+' : ''}${cf.risk_margin.toFixed(2)}</div></div>
      ${flipLine}
    </div>
    ${fleetHtml}
  `;
}

function updateStats() {
  if (!world) return;
  const t = state.t;
  const decT = world.decisionT ?? world.overviewEnd;
  const phase = t < world.overviewEnd
    ? 'Stage 1: Overview Scan'
    : t < decT
      ? 'SCOUT Risk Decision'
      : t < world.duration - 0.5
        ? 'Stage 2: Targeted Follow-up'
        : 'Mission Complete';

  let covered = 0;
  const st = world.scanTime;
  for (let k = 0; k < st.length; k += 3) if (st[k] <= t) covered++;
  const cov = covered / Math.ceil(st.length / 3);
  const visible = t >= decT;
  const done = world.hotspots.filter(h => {
    const d = h.assigned === 'ugv' ? h.groundT : h.visitT;
    return d !== undefined && t >= d;
  }).length;

  const bar = CLASS_NAMES
    .map((c, i) => `<div style="width:${world.classFractions[i] * 100}%;background:rgb(${SEMANTIC_RGB[i].join(',')})" title="${CLASS_EN[c]}"></div>`)
    .join('');

  $('stats').innerHTML = `
    <h4>${PRESET_EN[world.preset] || world.preset} · Seed ${world.seed}</h4>
    <div class="kv">
      <span>Area</span><b>${world.size} × ${world.size} m</b>
      <span>Elevation</span><b>${world.minElev.toFixed(0)}–${world.maxElev.toFixed(0)} m</b>
      <span>Fleet</span><b>${state.fleet.uavs} UAV · ${state.fleet.ugvs} UGV</b>
    </div>
    <div class="bar">${bar}</div>
    <div class="phase">Phase: <em>${phase}</em><br>Coverage: <b>${(cov * 100).toFixed(0)}%</b> · Hotspots: <b>${visible ? `${done}/${world.hotspots.length}` : 'pending'}</b></div>`;

  $('clock').textContent = `${fmtT(t)} / ${fmtT(world.duration)}`;
  if (document.activeElement !== $('scrub')) {
    $('scrub').value = Math.round((t / (world.duration || 1)) * 1000);
  }
}

function setupCamera(canvas) {
  let drag = null;
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('pointerdown', e => {
    canvas.setPointerCapture(e.pointerId);
    drag = {x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey};
    canvas.classList.add('drag');
  });
  canvas.addEventListener('pointerup', e => {
    drag = null;
    canvas.classList.remove('drag');
    canvas.releasePointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', e => {
    if (!drag) return;
    const dx = e.clientX - drag.x;
    const dy = e.clientY - drag.y;
    drag.x = e.clientX;
    drag.y = e.clientY;
    const cam = renderer.cam;
    if (drag.pan) {
      if (renderer.opts.follow !== null) { renderer.opts.follow = null; $('follow').value = ''; }
      const k = cam.dist * 0.0016;
      const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
      cam.target[0] += (-dx * cy - dy * sy) * k;
      cam.target[2] += (dx * sy - dy * cy) * k;
    } else {
      cam.yaw -= dx * 0.006;
      cam.pitch = Math.max(0.06, Math.min(1.52, cam.pitch + dy * 0.005));
    }
  });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    const cam = renderer.cam;
    cam.dist = Math.max(8, Math.min(world ? world.size * 3.8 : 3000, cam.dist * Math.exp(e.deltaY * 0.0012)));
  }, {passive: false});
}

const fleetSyncers = [];
let rebuildTimer = null;
function scheduleRebuild(resetTime = false, delay = 180) {
  clearTimeout(rebuildTimer);
  rebuildTimer = setTimeout(() => rebuildMission(resetTime), delay);
}

function init() {
  try {
    renderer = new ScoutLiveRenderer($('gl'), $('hud'));
  } catch (e) {
    $('error').textContent = String(e.message || e);
    $('error').hidden = false;
    return;
  }

  $('prompt').value = DEFAULT_PROMPTS[state.preset];

  // Fleet sliders
  const host = $('fleet-sliders');
  for (const [key, label, min, max, step, fmt] of FLEET_SLIDERS) {
    const wrap = document.createElement('div');
    wrap.className = 'slider';
    wrap.innerHTML = `<div class="top"><span>${label}</span><output></output></div><input type="range" min="${min}" max="${max}" step="${step}">`;
    const input = wrap.querySelector('input');
    const out = wrap.querySelector('output');
    const sync = () => { input.value = state.fleet[key]; out.textContent = fmt(+state.fleet[key]); };
    input.addEventListener('input', () => {
      state.fleet[key] = +input.value;
      out.textContent = fmt(+input.value);
      scheduleRebuild(false);
    });
    host.appendChild(wrap);
    sync();
    fleetSyncers.push(sync);
  }

  // Presets
  document.querySelectorAll('.presets button').forEach(btn => {
    btn.addEventListener('click', () => {
      state.preset = btn.dataset.preset;
      state.params = {...PRESETS[state.preset]};
      state.missCost = state.preset === 'pv_farm' ? 15 : 10;
      if (state.preset === 'pv_farm') state.fleet.ugvs = 0;
      else if (state.fleet.ugvs === 0) state.fleet.ugvs = 2;
      $('prompt').value = DEFAULT_PROMPTS[state.preset] || '';
      syncControls();
      rebuildMission(true);
    });
  });

  $('btn-prompt').addEventListener('click', () => parsePromptAndApply($('prompt').value));
  $('seed').addEventListener('change', () => { state.seed = (+$('seed').value) >>> 0; rebuildMission(true); });
  const reseed = () => { state.seed = Math.floor(Math.random() * 1e5); $('seed').value = state.seed; rebuildMission(true); };
  $('reseed').addEventListener('click', reseed);

  // Engine toggle
  $('engine-mode').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    state.engine = b.dataset.engine;
    [...$('engine-mode').children].forEach(x => x.classList.toggle('on', x === b));
    syncControls();
    rebuildMission(false);
  });

  $('cal-toggle').addEventListener('change', e => {
    state.calibrationEnabled = e.target.checked;
    rebuildMission(false);
  });
  $('miss-cost').addEventListener('input', e => {
    state.missCost = +e.target.value;
    $('miss-out').textContent = state.missCost;
    scheduleRebuild(false, 150);
  });

  // View controls
  $('toggles').innerHTML = TOGGLES.map(([k, l]) => `<label><input type="checkbox" data-k="${k}" ${renderer.opts[k] ? 'checked' : ''}>${l}</label>`).join('');
  $('toggles').addEventListener('change', e => { const k = e.target.dataset.k; if (k) renderer.opts[k] = e.target.checked; });
  $('mode').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    renderer.opts.mode = +b.dataset.mode;
    [...$('mode').children].forEach(x => x.classList.toggle('on', x === b));
  });
  $('follow').addEventListener('change', () => {
    renderer.opts.follow = $('follow').value === '' ? null : +$('follow').value;
    if (renderer.opts.follow !== null) renderer.cam.dist = Math.min(renderer.cam.dist, 70);
    else renderer.frameWorld();
  });

  // Drawer collapse
  $('btn-collapse').addEventListener('click', () => {
    const collapsed = $('explain-drawer').classList.toggle('collapsed');
    $('btn-collapse').textContent = collapsed ? '+' : '−';
  });

  // Playback
  const togglePlay = () => {
    if (!world) return;
    if (!state.playing && state.t >= world.duration - 0.05) state.t = 0;
    state.playing = !state.playing;
    $('play').textContent = state.playing ? '❚❚' : '▶';
  };
  $('play').textContent = '❚❚';
  $('play').addEventListener('click', togglePlay);
  $('btn-jump-decision').addEventListener('click', () => {
    if (!world) return;
    state.t = Math.max(0, (world.decisionT ?? world.overviewEnd) - 1);
  });
  $('speed').addEventListener('change', () => { state.speed = +$('speed').value; });
  $('scrub').addEventListener('input', () => { if (world) state.t = (+$('scrub').value / 1000) * world.duration; });
  window.addEventListener('keydown', e => {
    if (e.target.tagName === 'TEXTAREA' || (e.target.tagName === 'INPUT' && e.target.type !== 'range')) return;
    if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
    if (e.key === 'r' || e.key === 'R') reseed();
  });

  // Export KML / JSON
  $('btn-kml').addEventListener('click', async () => {
    if (!scoutResult || !scoutResult.fleet_plan) return;
    const resp = await fetch('/api/export-kml', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({fleet_plan: scoutResult.fleet_plan}),
    });
    const blob = await resp.blob();
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `scout_${state.preset}_seed${state.seed}_multidrone.kml`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  });

  $('btn-json').addEventListener('click', () => {
    if (!world) return;
    const payload = {world: worldToJSON(world), scout_decisions: scoutResult};
    const blob = new Blob([JSON.stringify(payload, null, 2)], {type: 'application/json'});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `scout_${state.preset}_seed${state.seed}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  });

  setupCamera($('gl'));
  syncControls();
  rebuildMission(true);

  let last = performance.now();
  let statT = 0;
  const loop = now => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (world && state.playing) {
      state.t += dt * state.speed;
      if (state.t >= world.duration) {
        state.t = world.duration;
        state.playing = false;
        $('play').textContent = '▶';
      }
    }
    try { renderer.render(state.t, dt); } catch (e) { console.error(e); }
    statT += dt;
    if (statT > 0.1) { statT = 0; updateStats(); }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

init();
