// SCOUT Terrain Forge — UI wiring: parameters, generation, playback, camera, export.
import {PRESETS, DEFAULT_FLEET, CLASS_NAMES, generateWorld, worldToJSON} from './terrain.mjs';
import {Renderer, AGENT_COLORS, SEMANTIC_RGB} from './render.mjs';

const $ = id => document.getElementById(id);
const CLASS_PL = {exposed_soil: 'odsłonięta gleba', low_vegetation: 'niska roślinność', rock: 'skała', water: 'woda', sand: 'piasek'};

const TERRAIN_SLIDERS = [
  ['sizeM', 'Rozmiar obszaru', 100, 1000, 10, v => `${v} m`],
  ['heightM', 'Deniwelacja', 2, 220, 1, v => `${v} m`],
  ['roughness', 'Szorstkość', 0.2, 0.9, 0.01, v => v.toFixed(2)],
  ['erosion', 'Erozja hydrauliczna', 0, 1, 0.01, v => v.toFixed(2)],
  ['water', 'Woda (pow.)', 0, 0.6, 0.01, v => `${Math.round(v * 100)}%`],
  ['vegetation', 'Roślinność', 0, 1, 0.01, v => `${Math.round(v * 100)}%`],
  ['trees', 'Drzewa', 0, 1, 0.01, v => v.toFixed(2)],
  ['rocks', 'Skały / głazy', 0, 1, 0.01, v => v.toFixed(2)],
];
const FLEET_SLIDERS = [
  ['uavs', 'Drony UAV (RGB)', 1, 6, 1, v => `${v}`],
  ['ugvs', 'Łaziki UGV (LiDAR)', 0, 4, 1, v => `${v}`],
  ['overviewAgl', 'Wysokość przeglądu', 10, 90, 1, v => `${v} m AGL`],
  ['followAgl', 'Wysokość dogrywki', 3, 30, 1, v => `${v} m AGL`],
  ['uavSpeed', 'Prędkość UAV', 3, 18, 0.5, v => `${v} m/s`],
  ['overlap', 'Pokrycie pasów', 0, 0.6, 0.01, v => `${Math.round(v * 100)}%`],
  ['hotspots', 'Hotspoty (dogrywka)', 0, 30, 1, v => `${v}`],
];
const VIEW_SLIDERS = [
  ['modelScale', 'Skala modeli', 1, 16, 0.5, v => `×${v}`],
  ['sunAz', 'Azymut słońca', 0, 360, 1, v => `${v}°`],
  ['sunEl', 'Wysokość słońca', 4, 80, 1, v => `${v}°`],
];
const TOGGLES = [
  ['scan', 'Pokrycie skanu'], ['paths', 'Trasy'], ['frusta', 'Stożki sensorów'], ['labels', 'Etykiety'],
  ['contours', 'Poziomice'], ['grid', 'Siatka'],
];

const state = {
  preset: 'hills', seed: 42, resolution: 193,
  params: {...PRESETS.hills}, fleet: {...DEFAULT_FLEET},
  t: 0, playing: false, speed: 10,
};

let renderer, world;

function readHash() {
  try {
    const h = new URLSearchParams(location.hash.slice(1));
    if (h.get('preset') && PRESETS[h.get('preset')]) { state.preset = h.get('preset'); state.params = {...PRESETS[state.preset]}; }
    if (h.get('seed')) state.seed = parseInt(h.get('seed'), 10) >>> 0;
    if (h.get('res')) state.resolution = parseInt(h.get('res'), 10);
  } catch { /* ignore malformed hash */ }
}
function writeHash() {
  try { history.replaceState(null, '', `#preset=${state.preset}&seed=${state.seed}&res=${state.resolution}`); } catch { /* sandboxed */ }
}

function slider(host, [key, label, min, max, step, fmt], obj, onChange) {
  const wrap = document.createElement('div');
  wrap.className = 'slider';
  wrap.innerHTML = `<div class="top"><span>${label}</span><output></output></div><input type="range" min="${min}" max="${max}" step="${step}">`;
  const input = wrap.querySelector('input'), out = wrap.querySelector('output');
  const sync = () => { input.value = obj()[key]; out.textContent = fmt(+obj()[key]); };
  input.addEventListener('input', () => { obj()[key] = +input.value; out.textContent = fmt(+input.value); onChange(key); });
  host.appendChild(wrap);
  sync();
  return sync;
}

const syncers = [];
let genTimer = null, bakeTimer = null;
function scheduleGenerate(delay = 160) {
  clearTimeout(genTimer);
  genTimer = setTimeout(generate, delay);
}
function scheduleBake() {
  clearTimeout(bakeTimer);
  bakeTimer = setTimeout(() => { if (world) renderer.setWorld(world); }, 120);
}

function generate() {
  $('busy').hidden = false;
  writeHash();
  requestAnimationFrame(() => setTimeout(() => {
    try {
      const keepCam = !!world && world.size === state.params.sizeM;
      world = generateWorld({preset: state.preset, seed: state.seed, resolution: state.resolution, params: state.params, fleet: state.fleet});
      renderer.setWorld(world);
      if (!keepCam) renderer.frameWorld();
      state.t = Math.min(state.t, world.duration);
      buildFollow();
      buildPhases();
      buildLegend();
      $('error').hidden = true;
    } catch (e) {
      console.error(e);
      $('error').textContent = String(e.stack || e);
      $('error').hidden = false;
    }
    $('busy').hidden = true;
  }, 0));
}

function buildFollow() {
  const sel = $('follow');
  const cur = sel.value;
  sel.innerHTML = '<option value="">Orbita (swobodna)</option>' + world.agents.map((a, i) => `<option value="${i}">Śledź ${a.id}</option>`).join('');
  sel.value = cur && +cur < world.agents.length ? cur : '';
  renderer.opts.follow = sel.value === '' ? null : +sel.value;
}

function buildPhases() {
  const d = world.duration || 1;
  const segs = [
    [world.overviewEnd, 'linear-gradient(90deg,#0e7490,#38bdf8)', 'Skan przeglądowy'],
    [world.decisionT - world.overviewEnd, '#f8fafc', 'Decyzja SCOUT'],
    [d - world.decisionT, 'linear-gradient(90deg,#b45309,#fbbf24)', 'Dogrywka UAV / UGV'],
  ];
  $('phases').innerHTML = segs.map(([len, bg, title]) => `<div title="${title}" style="width:${Math.max(0, len) / d * 100}%;background:${bg}"></div>`).join('');
}

function buildLegend() {
  const mode = renderer.opts.mode;
  let html = '';
  if (mode === 1) {
    html = CLASS_NAMES.map((c, i) => world.classFractions[i] > 0 ? `<div class="it"><i style="background:rgb(${SEMANTIC_RGB[i].join(',')})"></i>${CLASS_PL[c]} · ${(world.classFractions[i] * 100).toFixed(0)}%</div>` : '').join('');
  } else if (mode === 2) {
    html = `<div class="it"><i style="background:linear-gradient(#ebe0d6,#e2c47a,#4e9a8a,#1e3a5f)"></i>${world.maxElev.toFixed(0)} m → ${world.minElev.toFixed(0)} m</div>`;
  }
  html += world.agents.map((a, i) => `<div class="it"><i style="background:${AGENT_COLORS[i % AGENT_COLORS.length]}"></i>${a.id} · ${(a.distance / 1000).toFixed(2)} km</div>`).join('');
  html += `<div class="it"><i style="background:#fbbf24"></i>hotspot → UAV</div><div class="it"><i style="background:#fb7185"></i>hotspot → UGV</div><div class="it"><i style="background:#34d399"></i>zweryfikowany</div>`;
  $('legend').innerHTML = html;
}

const fmtT = s => `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

function updateStats() {
  if (!world) return;
  const t = state.t;
  const phase = t < world.overviewEnd ? 'skan przeglądowy' : t < world.decisionT ? 'decyzja: wybór hotspotów' : t < world.duration - 0.5 ? 'dogrywka selektywna' : 'misja zakończona';
  let covered = 0;
  const st = world.scanTime;
  for (let k = 0; k < st.length; k += 3) if (st[k] <= t) covered++;
  const cov = covered / Math.ceil(st.length / 3);
  const visible = t >= world.decisionT;
  const done = world.hotspots.filter(h => { const d = h.assigned === 'ugv' ? h.groundT : h.visitT; return d !== undefined && t >= d; }).length;
  const bar = CLASS_NAMES.map((c, i) => `<div style="width:${world.classFractions[i] * 100}%;background:rgb(${SEMANTIC_RGB[i].join(',')})" title="${CLASS_PL[c]}"></div>`).join('');
  $('stats').innerHTML = `
    <h4>${PRESETS[world.preset].label} · seed ${world.seed}</h4>
    <div class="kv">
      <span>Obszar</span><b>${world.size} × ${world.size} m</b>
      <span>Siatka</span><b>${world.n}² · ${world.cell.toFixed(2)} m</b>
      <span>Wysokości</span><b>${world.minElev.toFixed(0)}–${world.maxElev.toFixed(0)} m</b>
      <span>Obiekty</span><b>${world.objects.length.toLocaleString('pl-PL')}</b>
      <span>Pas skanu</span><b>${world.footprint.toFixed(0)} m / co ${world.laneW.toFixed(0)} m</b>
      <span>Generacja</span><b>${world.genMs.toFixed(0)} ms</b>
    </div>
    <div class="bar">${bar}</div>
    <div class="phase">Faza: <em>${phase}</em><br>Pokrycie: <b>${(cov * 100).toFixed(0)}%</b> · Hotspoty: <b>${visible ? `${done}/${world.hotspots.length}` : '—'}</b></div>`;
  $('clock').textContent = `${fmtT(t)} / ${fmtT(world.duration)}`;
  if (document.activeElement !== $('scrub')) $('scrub').value = Math.round(t / (world.duration || 1) * 1000);
}

function setupCamera(canvas) {
  let drag = null;
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('pointerdown', e => {
    canvas.setPointerCapture(e.pointerId);
    drag = {x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey};
    canvas.classList.add('drag');
  });
  canvas.addEventListener('pointerup', e => { drag = null; canvas.classList.remove('drag'); canvas.releasePointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', e => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    const cam = renderer.cam;
    if (drag.pan) {
      if (renderer.opts.follow !== null) { renderer.opts.follow = null; $('follow').value = ''; }
      const k = cam.dist * 0.0016;
      const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
      cam.target[0] += (-dx * cy - dy * sy) * k;
      cam.target[2] += (dx * sy - dy * cy) * k;
    } else {
      cam.yaw -= dx * 0.006;
      cam.pitch = Math.max(0.05, Math.min(1.52, cam.pitch + dy * 0.005));
    }
  });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    const cam = renderer.cam;
    cam.dist = Math.max(6, Math.min(world ? world.size * 4 : 4000, cam.dist * Math.exp(e.deltaY * 0.0012)));
  }, {passive: false});
}

function init() {
  readHash();
  try {
    renderer = new Renderer($('gl'), $('hud'));
  } catch (e) {
    $('error').textContent = String(e.message || e);
    $('error').hidden = false;
    return;
  }
  const presetSel = $('preset');
  presetSel.innerHTML = Object.entries(PRESETS).map(([k, p]) => `<option value="${k}">${p.label}</option>`).join('');
  presetSel.value = state.preset;
  presetSel.addEventListener('change', () => {
    state.preset = presetSel.value;
    state.params = {...PRESETS[state.preset]};
    syncers.forEach(s => s());
    state.t = 0;
    scheduleGenerate(0);
  });
  $('seed').value = state.seed;
  $('seed').addEventListener('change', () => { state.seed = (+$('seed').value) >>> 0; scheduleGenerate(0); });
  const reseed = () => { state.seed = Math.floor(Math.random() * 1e6); $('seed').value = state.seed; scheduleGenerate(0); };
  $('reseed').addEventListener('click', reseed);
  $('resolution').value = String(state.resolution);
  $('resolution').addEventListener('change', () => { state.resolution = +$('resolution').value; scheduleGenerate(0); });

  for (const def of TERRAIN_SLIDERS) syncers.push(slider($('terrain-sliders'), def, () => state.params, () => scheduleGenerate()));
  for (const def of FLEET_SLIDERS) syncers.push(slider($('fleet-sliders'), def, () => state.fleet, () => scheduleGenerate()));
  for (const def of VIEW_SLIDERS) slider($('view-sliders'), def, () => renderer.opts, key => { if (key === 'sunAz' || key === 'sunEl') scheduleBake(); });

  $('toggles').innerHTML = TOGGLES.map(([k, l]) => `<label><input type="checkbox" data-k="${k}" ${renderer.opts[k] ? 'checked' : ''}>${l}</label>`).join('');
  $('toggles').addEventListener('change', e => { const k = e.target.dataset.k; if (k) renderer.opts[k] = e.target.checked; });
  $('mode').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    renderer.opts.mode = +b.dataset.mode;
    [...$('mode').children].forEach(x => x.classList.toggle('on', x === b));
    if (world) buildLegend();
  });
  $('follow').addEventListener('change', () => {
    renderer.opts.follow = $('follow').value === '' ? null : +$('follow').value;
    if (renderer.opts.follow !== null) renderer.cam.dist = Math.min(renderer.cam.dist, 70);
    else renderer.frameWorld();
  });

  const togglePlay = () => {
    if (!world) return;
    if (!state.playing && state.t >= world.duration - 0.01) state.t = 0;
    state.playing = !state.playing;
    $('play').textContent = state.playing ? '❚❚' : '▶';
  };
  $('play').addEventListener('click', togglePlay);
  $('speed').addEventListener('change', () => { state.speed = +$('speed').value; });
  $('scrub').addEventListener('input', () => { if (world) state.t = +$('scrub').value / 1000 * world.duration; });
  window.addEventListener('keydown', e => {
    if (e.target.tagName === 'INPUT' && e.target.type !== 'range') return;
    if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
    if (e.key === 'r' || e.key === 'R') reseed();
  });

  $('btn-png').addEventListener('click', () => {
    const a = document.createElement('a');
    const c = document.createElement('canvas');
    c.width = $('gl').width; c.height = $('gl').height;
    const g = c.getContext('2d'); g.drawImage($('gl'), 0, 0); g.drawImage($('hud'), 0, 0);
    a.href = c.toDataURL('image/png');
    a.download = `scout-terrain-${state.preset}-${state.seed}.png`;
    a.click();
  });
  $('btn-json').addEventListener('click', () => {
    if (!world) return;
    const blob = new Blob([JSON.stringify(worldToJSON(world))], {type: 'application/json'});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `scout-terrain-${state.preset}-${state.seed}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  });

  setupCamera($('gl'));
  generate();

  let last = performance.now(), statT = 0;
  const loop = now => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (world && state.playing) {
      state.t += dt * state.speed;
      if (state.t >= world.duration) { state.t = world.duration; state.playing = false; $('play').textContent = '▶'; }
    }
    try { renderer.render(state.t, dt); } catch (e) { console.error(e); }
    statT += dt;
    if (statT > 0.1) { statT = 0; updateStats(); }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  window.__forge = {state, get world() { return world; }, renderer};
}

init();
