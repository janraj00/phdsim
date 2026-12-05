// SCOUT Terrain Forge — deterministic procedural terrain, semantic classes,
// scene objects and two-stage UAV/UGV mission synthesis. Pure JS, no DOM, so it
// runs (and is tested) under Node as well as in the browser.

export const CLASS_NAMES = ['exposed_soil', 'low_vegetation', 'rock', 'water', 'sand'];
export const CLASS = {SOIL: 0, VEG: 1, ROCK: 2, WATER: 3, SAND: 4};

export const PRESETS = {
  hills: {
    label: 'Pagórki (teren otwarty)',
    sizeM: 280, heightM: 22, roughness: 0.52, erosion: 0.55, water: 0,
    vegetation: 0.55, rocks: 0.35, trees: 0.45,
  },
  mountains: {
    label: 'Góry (grzbiety + erozja)',
    sizeM: 520, heightM: 100, roughness: 0.56, erosion: 0.8, water: 0.06,
    vegetation: 0.45, rocks: 0.6, trees: 0.55,
  },
  valley: {
    label: 'Dolina z rzeką',
    sizeM: 400, heightM: 46, roughness: 0.5, erosion: 0.6, water: 0.07,
    vegetation: 0.7, rocks: 0.3, trees: 0.65,
  },
  island: {
    label: 'Wyspa / wybrzeże',
    sizeM: 440, heightM: 55, roughness: 0.55, erosion: 0.6, water: 0.42,
    vegetation: 0.6, rocks: 0.45, trees: 0.5,
  },
  pv_farm: {
    label: 'Farma fotowoltaiczna',
    sizeM: 260, heightM: 7, roughness: 0.4, erosion: 0.15, water: 0,
    vegetation: 0.85, rocks: 0.1, trees: 0.2,
  },
};

export const DEFAULT_FLEET = {
  uavs: 2, ugvs: 2, overviewAgl: 32, followAgl: 9, uavSpeed: 9, ugvSpeed: 2.2,
  hotspots: 10, fovDeg: 70, overlap: 0.2, hoverS: 4,
};

// ---------------------------------------------------------------- RNG + noise

export function mulberry32(seed) {
  let a = (seed >>> 0) || 0x9e3779b9;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const GRAD2 = [[1, 1], [-1, 1], [1, -1], [-1, -1], [1, 0], [-1, 0], [0, 1], [0, -1]];
const F2 = 0.5 * (Math.sqrt(3) - 1);
const G2 = (3 - Math.sqrt(3)) / 6;

export function makeSimplex2D(rng) {
  const p = new Uint8Array(256);
  for (let i = 0; i < 256; i++) p[i] = i;
  for (let i = 255; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const t = p[i]; p[i] = p[j]; p[j] = t;
  }
  const perm = new Uint8Array(512);
  for (let i = 0; i < 512; i++) perm[i] = p[i & 255];
  return (x, y) => {
    const s = (x + y) * F2;
    const i = Math.floor(x + s), j = Math.floor(y + s);
    const t = (i + j) * G2;
    const x0 = x - (i - t), y0 = y - (j - t);
    const i1 = x0 > y0 ? 1 : 0, j1 = 1 - i1;
    const x1 = x0 - i1 + G2, y1 = y0 - j1 + G2;
    const x2 = x0 - 1 + 2 * G2, y2 = y0 - 1 + 2 * G2;
    const ii = i & 255, jj = j & 255;
    let n = 0;
    let t0 = 0.5 - x0 * x0 - y0 * y0;
    if (t0 > 0) { const g = GRAD2[perm[ii + perm[jj]] & 7]; t0 *= t0; n += t0 * t0 * (g[0] * x0 + g[1] * y0); }
    let t1 = 0.5 - x1 * x1 - y1 * y1;
    if (t1 > 0) { const g = GRAD2[perm[ii + i1 + perm[jj + j1]] & 7]; t1 *= t1; n += t1 * t1 * (g[0] * x1 + g[1] * y1); }
    let t2 = 0.5 - x2 * x2 - y2 * y2;
    if (t2 > 0) { const g = GRAD2[perm[ii + 1 + perm[jj + 1]] & 7]; t2 *= t2; n += t2 * t2 * (g[0] * x2 + g[1] * y2); }
    return 70 * n;
  };
}

function fbm(noise, x, y, octaves, gain, lacunarity = 2.0) {
  let amp = 1, freq = 1, sum = 0, norm = 0;
  for (let o = 0; o < octaves; o++) {
    sum += amp * noise(x * freq + o * 17.31, y * freq - o * 9.17);
    norm += amp;
    amp *= gain;
    freq *= lacunarity;
  }
  return sum / norm;
}

function ridged(noise, x, y, octaves, gain) {
  let amp = 0.5, freq = 1, sum = 0, weight = 1, norm = 0;
  for (let o = 0; o < octaves; o++) {
    let n = 1 - Math.abs(noise(x * freq + o * 31.7, y * freq + o * 5.3));
    n *= n;
    n *= weight;
    weight = Math.min(1, Math.max(0, n * 2));
    sum += n * amp;
    norm += amp;
    amp *= gain;
    freq *= 2.03;
  }
  return sum / norm;
}

const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const lerp = (a, b, t) => a + (b - a) * t;

// ---------------------------------------------------------------- heightfield

function baseHeights(preset, n, rng, params) {
  const noise = makeSimplex2D(rng);
  const warpN = makeSimplex2D(rng);
  const H = new Float32Array(n * n);
  const octaves = 7;
  const gain = 0.32 + params.roughness * 0.36;
  const riverPhase = rng() * Math.PI * 2;
  const riverAmp = 0.12 + rng() * 0.08;
  const islandCx = 0.5 + (rng() - 0.5) * 0.1, islandCy = 0.5 + (rng() - 0.5) * 0.1;

  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const u = i / (n - 1), v = j / (n - 1);
      let h;
      if (preset === 'mountains') {
        const wx = u * 2.2 + 0.6 * fbm(warpN, u * 1.6, v * 1.6, 4, 0.5);
        const wy = v * 2.2 + 0.6 * fbm(warpN, u * 1.6 + 7.7, v * 1.6 - 3.1, 4, 0.5);
        const r = ridged(noise, wx, wy, octaves, gain);
        const b = fbm(noise, u * 1.3 + 40, v * 1.3, 4, 0.5) * 0.5 + 0.5;
        h = 0.62 * r + 0.38 * b;
        h = Math.pow(clamp(h, 0, 1), 1.2);
      } else if (preset === 'valley') {
        const wx = u * 2.0 + 0.35 * fbm(warpN, u * 2, v * 2, 3, 0.5);
        const wy = v * 2.0 + 0.35 * fbm(warpN, u * 2 + 5, v * 2, 3, 0.5);
        const hills = fbm(noise, wx, wy, octaves, gain) * 0.5 + 0.5;
        const ridge = ridged(noise, wx * 0.8 + 11, wy * 0.8, 5, gain);
        const center = 0.5 + riverAmp * Math.sin(v * Math.PI * 2.1 + riverPhase)
          + 0.05 * fbm(warpN, v * 3 + 9, 1.3, 3, 0.5);
        const d = Math.abs(u - center);
        const valley = smooth(0.0, 0.42, d);
        const channel = 1 - smooth(0.0, 0.035, d);
        h = (0.15 + 0.85 * valley) * (0.55 * hills + 0.45 * ridge) + 0.06 - 0.12 * channel;
      } else if (preset === 'island') {
        const wx = u * 2.4 + 0.5 * fbm(warpN, u * 2, v * 2, 4, 0.5);
        const wy = v * 2.4 + 0.5 * fbm(warpN, u * 2 + 3, v * 2 - 6, 4, 0.5);
        const base = fbm(noise, wx, wy, octaves, gain) * 0.5 + 0.5;
        const r = ridged(noise, wx * 0.9 + 21, wy * 0.9, 5, gain);
        const dx = (u - islandCx) / 0.46, dy = (v - islandCy) / 0.42;
        const dist = Math.sqrt(dx * dx + dy * dy) + 0.18 * fbm(warpN, u * 3, v * 3 + 11, 3, 0.5);
        const fall = 1 - smooth(0.35, 1.0, dist);
        h = fall * (0.45 * base + 0.55 * r) * 1.15 + 0.02;
      } else if (preset === 'pv_farm') {
        const b = fbm(noise, u * 1.4, v * 1.4, 5, gain) * 0.5 + 0.5;
        const tilt = 0.25 * (1 - v);
        h = 0.55 * b + tilt;
        // flatten the PV block a bit (earthworks)
        const inX = smooth(0.08, 0.16, u) * (1 - smooth(0.84, 0.92, u));
        const inY = smooth(0.12, 0.2, v) * (1 - smooth(0.8, 0.88, v));
        const pad = inX * inY;
        h = lerp(h, 0.45 * h + 0.25, pad * 0.75);
      } else { // hills
        const wx = u * 2.0 + 0.4 * fbm(warpN, u * 1.8, v * 1.8, 4, 0.5);
        const wy = v * 2.0 + 0.4 * fbm(warpN, u * 1.8 - 4, v * 1.8 + 2, 4, 0.5);
        const b = fbm(noise, wx, wy, octaves, gain) * 0.5 + 0.5;
        const r = ridged(noise, wx * 1.2 + 8, wy * 1.2, 5, gain);
        h = 0.7 * b + 0.3 * r;
      }
      H[j * n + i] = h;
    }
  }
  normalize01(H);
  return H;
}

function normalize01(H) {
  let lo = Infinity, hi = -Infinity;
  for (let k = 0; k < H.length; k++) { if (H[k] < lo) lo = H[k]; if (H[k] > hi) hi = H[k]; }
  const span = hi - lo || 1;
  for (let k = 0; k < H.length; k++) H[k] = (H[k] - lo) / span;
}

// Particle-based hydraulic erosion (after H. Beyer / S. Lague) on a normalized
// heightmap. Also accumulates a flow map that later drives moisture/vegetation.
export function erode(H, n, droplets, rng, flow) {
  const radius = 3;
  const brushOff = [], brushW = [];
  let wsum = 0;
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d <= radius) { brushOff.push([dx, dy]); const w = 1 - d / radius; brushW.push(w); wsum += w; }
    }
  }
  for (let k = 0; k < brushW.length; k++) brushW[k] /= wsum;

  const inertia = 0.05, capacity = 4, minCap = 0.01, depositR = 0.3, erodeR = 0.3;
  const evaporate = 0.015, gravity = 4, maxLife = 40;

  const hg = (x, y) => {
    const cx = Math.floor(x), cy = Math.floor(y);
    const fx = x - cx, fy = y - cy;
    const k = cy * n + cx;
    const a = H[k], b = H[k + 1], c = H[k + n], d = H[k + n + 1];
    return {
      h: a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy,
      gx: (b - a) * (1 - fy) + (d - c) * fy,
      gy: (c - a) * (1 - fx) + (d - b) * fx,
    };
  };

  for (let it = 0; it < droplets; it++) {
    let x = rng() * (n - 2), y = rng() * (n - 2);
    let dirX = 0, dirY = 0, speed = 1, water = 1, sed = 0;
    for (let life = 0; life < maxLife; life++) {
      const nx = Math.floor(x), ny = Math.floor(y);
      const node = ny * n + nx;
      const ox = x - nx, oy = y - ny;
      const g = hg(x, y);
      dirX = dirX * inertia - g.gx * (1 - inertia);
      dirY = dirY * inertia - g.gy * (1 - inertia);
      const len = Math.hypot(dirX, dirY);
      if (len === 0) break;
      dirX /= len; dirY /= len;
      x += dirX; y += dirY;
      if (x < 0 || x >= n - 1 || y < 0 || y >= n - 1) break;
      if (flow) flow[node] += water;
      const dH = hg(x, y).h - g.h;
      const cap = Math.max(-dH * speed * water * capacity, minCap);
      if (sed > cap || dH > 0) {
        const amt = dH > 0 ? Math.min(dH, sed) : (sed - cap) * depositR;
        sed -= amt;
        H[node] += amt * (1 - ox) * (1 - oy);
        H[node + 1] += amt * ox * (1 - oy);
        H[node + n] += amt * (1 - ox) * oy;
        H[node + n + 1] += amt * ox * oy;
      } else {
        const amt = Math.min((cap - sed) * erodeR, -dH);
        for (let b = 0; b < brushOff.length; b++) {
          const bx = nx + brushOff[b][0], by = ny + brushOff[b][1];
          if (bx < 0 || by < 0 || bx >= n || by >= n) continue;
          const k = by * n + bx;
          const w = amt * brushW[b];
          const d = H[k] < w ? H[k] : w;
          H[k] -= d;
          sed += d;
        }
      }
      speed = Math.sqrt(Math.max(0, speed * speed + dH * gravity));
      water *= 1 - evaporate;
    }
  }
}

function blur(src, n, passes = 1) {
  let a = src, b = new Float32Array(src.length);
  for (let p = 0; p < passes; p++) {
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        let s = 0, c = 0;
        for (let dj = -1; dj <= 1; dj++) {
          const jj = j + dj; if (jj < 0 || jj >= n) continue;
          for (let di = -1; di <= 1; di++) {
            const ii = i + di; if (ii < 0 || ii >= n) continue;
            s += a[jj * n + ii]; c++;
          }
        }
        b[j * n + i] = s / c;
      }
    }
    const t = a; a = b; b = t === src ? new Float32Array(src.length) : t;
  }
  return a;
}

// ---------------------------------------------------------------- world build

export function generateWorld(opts = {}) {
  const presetKey = PRESETS[opts.preset] ? opts.preset : 'hills';
  const P = {...PRESETS[presetKey], ...opts.params};
  const fleet = {...DEFAULT_FLEET, ...opts.fleet};
  const seed = (opts.seed ?? 1) >>> 0;
  const n = clamp(Math.round(opts.resolution ?? 193), 33, 385);
  const rng = mulberry32(seed);
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();

  const H = baseHeights(presetKey, n, rng, P);
  const flow = new Float32Array(n * n);
  const droplets = Math.round(P.erosion * 1.6 * n * n);
  if (droplets > 0) erode(H, n, droplets, mulberry32(seed ^ 0xa5a5), flow);
  const Hs = blur(H, n, 1);
  for (let k = 0; k < H.length; k++) H[k] = 0.6 * Hs[k] + 0.4 * H[k];
  normalize01(H);

  const size = P.sizeM;
  const cell = size / (n - 1);
  const elev = new Float32Array(n * n);
  for (let k = 0; k < H.length; k++) elev[k] = H[k] * P.heightM;
  // `water` is the target fraction of the area that lies under water
  let waterLevel = -Infinity;
  if (P.water > 0) {
    const sorted = Float32Array.from(elev).sort();
    waterLevel = sorted[Math.min(sorted.length - 1, Math.floor(clamp(P.water, 0, 0.9) * sorted.length))] + 0.01;
  }

  // normals + slope (metres)
  const normals = new Float32Array(n * n * 3);
  const slope = new Float32Array(n * n);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const hl = elev[j * n + Math.max(0, i - 1)], hr = elev[j * n + Math.min(n - 1, i + 1)];
      const hd = elev[Math.max(0, j - 1) * n + i], hu = elev[Math.min(n - 1, j + 1) * n + i];
      const sx = (i === 0 || i === n - 1) ? 1 : 2, sz = (j === 0 || j === n - 1) ? 1 : 2;
      const dx = (hr - hl) / (sx * cell), dz = (hu - hd) / (sz * cell);
      let nx = -dx, ny = 1, nz = -dz;
      const l = Math.hypot(nx, ny, nz);
      nx /= l; ny /= l; nz /= l;
      const k = j * n + i;
      normals[k * 3] = nx; normals[k * 3 + 1] = ny; normals[k * 3 + 2] = nz;
      slope[k] = Math.acos(ny) * 180 / Math.PI;
    }
  }

  // moisture from accumulated flow + low ground + water proximity
  const crng = mulberry32(seed ^ 0x51c3);
  const cn = makeSimplex2D(crng);
  const cn2 = makeSimplex2D(crng);
  let fmax = 0;
  for (let k = 0; k < flow.length; k++) if (flow[k] > fmax) fmax = flow[k];
  const flowN = new Float32Array(n * n);
  for (let k = 0; k < flow.length; k++) flowN[k] = fmax > 0 ? Math.sqrt(flow[k] / fmax) : 0;
  const flowB = blur(flowN, n, 2);

  const classes = new Uint8Array(n * n);
  const moisture = new Float32Array(n * n);
  const vegScore = new Float32Array(n * n);
  const landVeg = [];
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const k = j * n + i;
      const u = i / (n - 1), v = j / (n - 1);
      const h = elev[k], hn = H[k], s = slope[k];
      const pat = fbm(cn, u * 6, v * 6, 4, 0.55);
      const pat2 = fbm(cn2, u * 14, v * 14, 3, 0.5);
      const m = clamp(0.35 + 0.3 * pat + 0.9 * flowB[k] - 0.3 * hn
        + (waterLevel > -Infinity ? 0.5 * (1 - smooth(0, P.heightM * 0.12, h - waterLevel)) : 0), 0, 1);
      moisture[k] = m;
      let c;
      if (h < waterLevel) c = CLASS.WATER;
      else if (waterLevel > -Infinity && h < waterLevel + Math.max(0.8, P.heightM * 0.02) && s < 16 && presetKey !== 'mountains') c = CLASS.SAND;
      else {
        const rockScore = smooth(26, 42, s) + 0.6 * smooth(0.3, 0.7, pat2 * 0.5 + 0.5) * P.rocks
          + (presetKey === 'mountains' ? 0.6 * smooth(0.7, 0.9, hn) : 0) - 0.2;
        c = rockScore > 0.5 ? CLASS.ROCK : 255;
      }
      classes[k] = c;
      if (c === 255) {
        vegScore[k] = m - 0.6 * smooth(22, 40, s) + 0.15 * pat2;
        landVeg.push(vegScore[k]);
      }
    }
  }
  landVeg.sort((a, b) => a - b);
  const vegThr = landVeg.length ? landVeg[Math.floor(clamp(1 - P.vegetation, 0, 0.999) * landVeg.length)] : 0;
  const counts = [0, 0, 0, 0, 0];
  for (let k = 0; k < classes.length; k++) {
    if (classes[k] === 255) classes[k] = vegScore[k] >= vegThr ? CLASS.VEG : CLASS.SOIL;
    counts[classes[k]]++;
  }

  const world = {
    format: 'scout-terrain-v1',
    preset: presetKey, seed, n, size, cell,
    params: P, fleet,
    heightM: P.heightM, waterLevel: Number.isFinite(waterLevel) ? waterLevel : null,
    elev, normals, slope, classes, moisture,
    classFractions: counts.map(c => c / (n * n)),
  };
  world.minElev = Math.min(...sampleMinMax(elev).slice(0, 1));
  world.maxElev = sampleMinMax(elev)[1];

  world.objects = placeObjects(world, mulberry32(seed ^ 0x77e1), presetKey, P);
  world.hotspots = pickHotspots(world, mulberry32(seed ^ 0x3c3c), fleet.hotspots);
  world.base = findBase(world);
  const missions = planMissions(world, fleet);
  world.agents = missions.agents;
  world.duration = missions.duration;
  world.overviewEnd = missions.overviewEnd;
  world.scanTime = missions.scanTime;
  world.genMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
  return world;
}

function sampleMinMax(a) {
  let lo = Infinity, hi = -Infinity;
  for (let k = 0; k < a.length; k++) { if (a[k] < lo) lo = a[k]; if (a[k] > hi) hi = a[k]; }
  return [lo, hi];
}

export function heightAt(world, x, z) {
  const {n, cell, elev} = world;
  const half = world.size / 2;
  const fx = clamp((x + half) / cell, 0, n - 1.0001);
  const fz = clamp((z + half) / cell, 0, n - 1.0001);
  const i = Math.floor(fx), j = Math.floor(fz);
  const tx = fx - i, tz = fz - j;
  const k = j * n + i;
  const a = elev[k], b = elev[k + 1], c = elev[k + n], d = elev[k + n + 1];
  return a * (1 - tx) * (1 - tz) + b * tx * (1 - tz) + c * (1 - tx) * tz + d * tx * tz;
}

export function classAt(world, x, z) {
  const {n, cell} = world;
  const half = world.size / 2;
  const i = clamp(Math.round((x + half) / cell), 0, n - 1);
  const j = clamp(Math.round((z + half) / cell), 0, n - 1);
  return world.classes[j * n + i];
}

function slopeAt(world, x, z) {
  const {n, cell} = world;
  const half = world.size / 2;
  const i = clamp(Math.round((x + half) / cell), 0, n - 1);
  const j = clamp(Math.round((z + half) / cell), 0, n - 1);
  return world.slope[j * n + i];
}

const toWorld = (world, i, j) => [i * world.cell - world.size / 2, j * world.cell - world.size / 2];

// ---------------------------------------------------------------- objects

function placeObjects(world, rng, presetKey, P) {
  const objs = [];
  const half = world.size / 2;
  const area = world.size * world.size;
  const surfaceY = (x, z) => Math.max(heightAt(world, x, z), -1e9);

  // PV block first so trees avoid it
  const pvRect = presetKey === 'pv_farm'
    ? {x0: -half + world.size * 0.16, x1: half - world.size * 0.16, z0: -half + world.size * 0.2, z1: half - world.size * 0.2}
    : null;
  const inPv = (x, z) => pvRect && x > pvRect.x0 - 6 && x < pvRect.x1 + 6 && z > pvRect.z0 - 6 && z < pvRect.z1 + 6;

  if (pvRect) {
    const rowPitch = 7.5, tableDepth = 4.2, segLen = 22, gap = 1.5, tilt = 25 * Math.PI / 180;
    let row = 0;
    for (let z = pvRect.z0; z <= pvRect.z1; z += rowPitch, row++) {
      const road = Math.abs(z - (pvRect.z0 + pvRect.z1) / 2) < rowPitch * 0.6;
      if (road) continue;
      let col = 0;
      for (let x = pvRect.x0; x + segLen <= pvRect.x1; x += segLen + gap, col++) {
        if (Math.abs(x + segLen / 2) < (segLen + gap) * 0.55) continue; // central N-S service road
        const cx = x + segLen / 2;
        const y = Math.min(surfaceY(cx - segLen / 2, z), surfaceY(cx + segLen / 2, z), surfaceY(cx, z));
        objs.push({type: 'pv', x: cx, y: y + 1.35, z, len: segLen, depth: tableDepth, tilt, row, col});
      }
    }
  }

  const treeTarget = Math.round(P.trees * area / 260);
  let tries = 0;
  while (objs.filter(o => o.type === 'tree').length < treeTarget && tries < treeTarget * 12) {
    tries++;
    const x = (rng() - 0.5) * world.size * 0.98, z = (rng() - 0.5) * world.size * 0.98;
    if (inPv(x, z)) continue;
    const c = classAt(world, x, z);
    if (c === CLASS.WATER || c === CLASS.SAND) continue;
    const s = slopeAt(world, x, z);
    if (s > 32) continue;
    const hn = (heightAt(world, x, z) - world.minElev) / (world.maxElev - world.minElev || 1);
    const p = c === CLASS.VEG ? 0.9 : c === CLASS.SOIL ? 0.18 : 0.05;
    const alpine = presetKey === 'mountains' ? 1 - smooth(0.55, 0.75, hn) : 1;
    if (rng() > p * alpine) continue;
    const conifer = presetKey === 'mountains' ? rng() < 0.85 : rng() < 0.4;
    const hgt = (conifer ? 7 : 5.5) + rng() * (conifer ? 9 : 6);
    objs.push({type: conifer ? 'conifer' : 'broadleaf', x, y: heightAt(world, x, z) - 0.3, z, s: hgt, rot: rng() * Math.PI * 2, tint: rng()});
  }

  const rockTarget = Math.round(P.rocks * area / 900);
  tries = 0;
  let placed = 0;
  while (placed < rockTarget && tries < rockTarget * 10) {
    tries++;
    const x = (rng() - 0.5) * world.size * 0.97, z = (rng() - 0.5) * world.size * 0.97;
    if (inPv(x, z)) continue;
    const c = classAt(world, x, z);
    if (c === CLASS.WATER) continue;
    if (c !== CLASS.ROCK && rng() > 0.25) continue;
    const r = 0.5 + Math.pow(rng(), 2.2) * 3.2;
    objs.push({type: 'rock', x, y: heightAt(world, x, z) - r * 0.3, z, s: r, rot: rng() * Math.PI * 2, tint: rng(), squash: 0.55 + rng() * 0.4});
    placed++;
  }
  return objs;
}

// ---------------------------------------------------------------- hotspots

function pickHotspots(world, rng, count) {
  if (count <= 0) return [];
  const {n, classes} = world;
  const half = world.size / 2;
  const minSep = world.size / Math.max(4, Math.sqrt(count) * 2.2);
  const cands = [];

  if (world.preset === 'pv_farm') {
    const pv = world.objects.filter(o => o.type === 'pv');
    for (const o of pv) {
      const r = rng();
      cands.push({x: o.x + (rng() - 0.5) * o.len * 0.8, z: o.z, risk: r, kind: 'pv_hotspot', label: r > 0.7 ? 'Hot-Spot-Multi' : r > 0.4 ? 'Diode' : 'Cell'});
    }
  } else {
    const noise = makeSimplex2D(rng);
    const step = Math.max(1, Math.floor(n / 64));
    for (let j = 3; j < n - 3; j += step) {
      for (let i = 3; i < n - 3; i += step) {
        const k = j * n + i;
        const c = classes[k];
        if (c === CLASS.WATER) continue;
        // class-boundary ambiguity: how mixed is the 5x5 neighbourhood?
        const hist = [0, 0, 0, 0, 0];
        for (let dj = -2; dj <= 2; dj++) for (let di = -2; di <= 2; di++) hist[classes[(j + dj) * n + i + di]]++;
        const pmax = Math.max(...hist) / 25;
        const ambiguity = 1 - pmax;
        const rockNear = hist[CLASS.ROCK] / 25;
        const anomaly = noise(i * 0.09, j * 0.09) * 0.5 + 0.5;
        const risk = 0.55 * ambiguity + 0.35 * rockNear * (c !== CLASS.ROCK ? 1 : 0.4) + 0.25 * anomaly * rng();
        const [x, z] = toWorld(world, i, j);
        cands.push({x, z, risk, kind: rockNear > 0.2 ? 'rock' : 'boundary', label: rockNear > 0.2 ? 'rock?' : CLASS_NAMES[c]});
      }
    }
  }
  cands.sort((a, b) => b.risk - a.risk);
  const out = [];
  for (const c of cands) {
    if (Math.abs(c.x) > half * 0.92 || Math.abs(c.z) > half * 0.92) continue;
    if (out.some(o => Math.hypot(o.x - c.x, o.z - c.z) < minSep)) continue;
    out.push({...c, y: heightAt(world, c.x, c.z), id: out.length});
    if (out.length >= count) break;
  }
  const rmax = Math.max(...out.map(o => o.risk), 1e-6), rmin = Math.min(...out.map(o => o.risk));
  for (const o of out) o.risk = 0.35 + 0.65 * (o.risk - rmin) / (rmax - rmin || 1);
  return out;
}

function findBase(world) {
  const half = world.size / 2;
  const cands = [];
  for (let a = 0; a < 48; a++) {
    for (const r of [0.86, 0.78, 0.68, 0.55, 0.4, 0.2]) {
      const ang = Math.PI * 0.75 + a * 0.13;
      const x = Math.cos(ang) * half * r * 0.98, z = Math.sin(ang) * half * r * 0.98;
      const c = classAt(world, x, z);
      if (c === CLASS.WATER) continue;
      const s = slopeAt(world, x, z);
      cands.push({x, z, score: s + (c === CLASS.ROCK ? 15 : 0) + r * -8});
    }
  }
  cands.sort((a, b) => a.score - b.score);
  const b = cands[0] || {x: 0, z: 0};
  if (world.preset === 'pv_farm') { b.x = -half * 0.86; b.z = half * 0.86; }
  return {x: b.x, z: b.z, y: heightAt(world, b.x, b.z)};
}

// ---------------------------------------------------------------- missions

function maxHeightAround(world, x, z, r) {
  let m = -Infinity;
  for (const [dx, dz] of [[0, 0], [r, 0], [-r, 0], [0, r], [0, -r], [r * 0.7, r * 0.7], [-r * 0.7, r * 0.7], [r * 0.7, -r * 0.7], [-r * 0.7, -r * 0.7]]) {
    m = Math.max(m, heightAt(world, x + dx, z + dz));
  }
  if (world.waterLevel !== null) m = Math.max(m, world.waterLevel);
  for (const o of world.objects) {
    if (o.type === 'pv') continue;
    if ((o.type === 'conifer' || o.type === 'broadleaf') && Math.abs(o.x - x) < r && Math.abs(o.z - z) < r) m = Math.max(m, o.y + o.s);
  }
  return m;
}

// Terrain-following densification of a 2D polyline with climb-rate limiting.
function densifyAir(world, pts2d, agl, step, clearance) {
  const out = [];
  for (let s = 0; s < pts2d.length - 1; s++) {
    const [ax, az] = pts2d[s], [bx, bz] = pts2d[s + 1];
    const len = Math.hypot(bx - ax, bz - az);
    const k = Math.max(1, Math.ceil(len / step));
    for (let q = 0; q < k; q++) {
      const t = q / k;
      out.push([lerp(ax, bx, t), 0, lerp(az, bz, t)]);
    }
  }
  const last = pts2d[pts2d.length - 1];
  out.push([last[0], 0, last[1]]);
  for (const p of out) p[1] = maxHeightAround(world, p[0], p[2], clearance) + agl;
  // limit climb/descent gradient to ~ 0.35 (forward + backward pass keeps clearance)
  const maxGrad = 0.35;
  for (let i = 1; i < out.length; i++) {
    const d = Math.hypot(out[i][0] - out[i - 1][0], out[i][2] - out[i - 1][2]);
    out[i][1] = Math.max(out[i][1], out[i - 1][1] - d * maxGrad);
  }
  for (let i = out.length - 2; i >= 0; i--) {
    const d = Math.hypot(out[i][0] - out[i + 1][0], out[i][2] - out[i + 1][2]);
    out[i][1] = Math.max(out[i][1], out[i + 1][1] - d * maxGrad);
  }
  return out;
}

function tourOrder(start, pts) {
  // nearest neighbour + 2-opt (open path starting at `start`)
  const rest = pts.slice();
  const order = [];
  let cur = start;
  while (rest.length) {
    let bi = 0, bd = Infinity;
    for (let i = 0; i < rest.length; i++) {
      const d = Math.hypot(rest[i].x - cur.x, rest[i].z - cur.z);
      if (d < bd) { bd = d; bi = i; }
    }
    cur = rest.splice(bi, 1)[0];
    order.push(cur);
  }
  const path = [start, ...order];
  const D = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
  let improved = true, guard = 0;
  while (improved && guard++ < 50) {
    improved = false;
    for (let i = 1; i < path.length - 2; i++) {
      for (let j = i + 1; j < path.length - 1; j++) {
        const delta = D(path[i - 1], path[j]) + D(path[i], path[j + 1]) - D(path[i - 1], path[i]) - D(path[j], path[j + 1]);
        if (delta < -1e-6) { path.splice(i, j - i + 1, ...path.slice(i, j + 1).reverse()); improved = true; }
      }
    }
  }
  return path.slice(1);
}

class Timeline {
  constructor(id, kind, start) {
    this.id = id; this.kind = kind; this.samples = [];
    this.t = start.t ?? 0;
    this.push(start.p, start.phase ?? 'idle');
  }
  push(p, phase, extra) {
    this.samples.push({t: this.t, x: p[0], y: p[1], z: p[2], phase, ...extra});
  }
  get last() { return this.samples[this.samples.length - 1]; }
  moveAlong(points, speed, phase) {
    for (const p of points) {
      const l = this.last;
      const d = Math.hypot(p[0] - l.x, p[1] - l.y, p[2] - l.z);
      if (d < 1e-6) continue;
      this.t += d / speed;
      this.push(p, phase);
    }
  }
  wait(dur, phase, extra) {
    const l = this.last;
    this.t += dur;
    this.push([l.x, l.y, l.z], phase, extra);
  }
}


// ---------------------------------------------------------------- UGV path planning

class MinHeap {
  constructor() { this.k = []; this.v = []; }
  get size() { return this.k.length; }
  push(key, val) {
    const k = this.k, v = this.v; let i = k.length; k.push(key); v.push(val);
    while (i > 0) { const p = (i - 1) >> 1; if (k[p] <= key) break; k[i] = k[p]; v[i] = v[p]; i = p; }
    k[i] = key; v[i] = val;
  }
  pop() {
    const k = this.k, v = this.v; const top = v[0]; const lk = k.pop(), lv = v.pop();
    if (k.length) {
      let i = 0; const n = k.length;
      for (;;) {
        let c = 2 * i + 1; if (c >= n) break;
        if (c + 1 < n && k[c + 1] < k[c]) c++;
        if (k[c] >= lk) break;
        k[i] = k[c]; v[i] = v[c]; i = c;
      }
      k[i] = lk; v[i] = lv;
    }
    return top;
  }
}

// Grid A* for ground robots: water and slopes above maxSlope are impassable,
// slope and climb are penalised. If the goal itself is unreachable, the robot
// goes to the closest reachable stand-off point within `standoff` metres.
export function planGroundPath(world, sx, sz, gx, gz, {maxSlope = 28, goalR = 3.5, standoff = 30} = {}) {
  const {n, cell, elev, slope, classes} = world;
  const half = world.size / 2;
  const st = n > 200 ? 2 : 1;
  const m = Math.floor((n - 1) / st) + 1;
  const fine = (i, j) => Math.min(n - 1, j * st) * n + Math.min(n - 1, i * st);
  const toIJ = (x, z) => [clamp(Math.round((x + half) / (cell * st)), 0, m - 1), clamp(Math.round((z + half) / (cell * st)), 0, m - 1)];
  const pass = new Uint8Array(m * m);
  for (let j = 0; j < m; j++) for (let i = 0; i < m; i++) {
    const k = fine(i, j);
    pass[j * m + i] = classes[k] !== CLASS.WATER && slope[k] <= maxSlope ? 1 : 0;
  }
  const [si, sj] = toIJ(sx, sz);
  const [gi, gj] = toIJ(gx, gz);
  const g = new Float32Array(m * m).fill(Infinity);
  const from = new Int32Array(m * m).fill(-1);
  const closed = new Uint8Array(m * m);
  const D = cell * st;
  const s0 = sj * m + si;
  g[s0] = 0;
  const heap = new MinHeap();
  const hfun = (i, j) => Math.hypot(i - gi, j - gj) * D;
  heap.push(hfun(si, sj), s0);
  let best = -1, bestD = Infinity, found = -1, expansions = 0;
  const nb = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];
  while (heap.size && expansions < m * m) {
    const cur = heap.pop();
    if (closed[cur]) continue;
    closed[cur] = 1; expansions++;
    const ci = cur % m, cj = (cur / m) | 0;
    const dGoal = Math.hypot(ci - gi, cj - gj) * D;
    if (dGoal <= goalR) { found = cur; break; }
    if (dGoal < bestD) { bestD = dGoal; best = cur; }
    for (const [di, dj] of nb) {
      const ni = ci + di, nj = cj + dj;
      if (ni < 0 || nj < 0 || ni >= m || nj >= m) continue;
      const nk = nj * m + ni;
      if (!pass[nk] || closed[nk]) continue;
      const dist = (di && dj ? Math.SQRT2 : 1) * D;
      const fk = fine(ni, nj), ck = fine(ci, cj);
      const climb = Math.abs(elev[fk] - elev[ck]) / dist;
      const sl = slope[fk] / maxSlope;
      const cost = dist * (1 + 2.2 * sl * sl + 3 * climb);
      const ng = g[cur] + cost;
      if (ng < g[nk]) { g[nk] = ng; from[nk] = cur; heap.push(ng + hfun(ni, nj), nk); }
    }
  }
  let end = found;
  if (end < 0) { if (best < 0 || bestD > standoff) return null; end = best; }
  const cells = [];
  for (let c = end; c >= 0; c = from[c]) cells.push(c);
  cells.reverse();
  let pts = cells.map(c => [(c % m) * D - half, ((c / m) | 0) * D - half]);
  if (found >= 0) pts[pts.length - 1] = [gx, gz];
  pts[0] = [sx, sz];
  // Chaikin smoothing keeps the drive natural-looking
  for (let it = 0; it < 2 && pts.length > 2; it++) {
    const q = [pts[0]];
    for (let i = 0; i < pts.length - 1; i++) {
      const [ax, az] = pts[i], [bx, bz] = pts[i + 1];
      q.push([0.75 * ax + 0.25 * bx, 0.75 * az + 0.25 * bz], [0.25 * ax + 0.75 * bx, 0.25 * az + 0.75 * bz]);
    }
    q.push(pts[pts.length - 1]);
    pts = q;
  }
  return {points: pts, reachedGoal: found >= 0, standoff: found >= 0 ? 0 : bestD};
}

export function planMissions(world, fleet) {
  const half = world.size / 2;
  const base = world.base;
  const agents = [];
  const fovHalf = (fleet.fovDeg * Math.PI / 180) / 2;
  const footprint = 2 * fleet.overviewAgl * Math.tan(fovHalf);
  const laneW = Math.max(6, footprint * (1 - fleet.overlap));
  const margin = Math.min(laneW * 0.5, half * 0.1);
  const lanes = [];
  for (let x = -half + margin; x <= half - margin + 1e-6; x += laneW) lanes.push(x);
  const nU = Math.max(0, Math.round(fleet.uavs));
  const step = Math.max(world.cell * 1.5, 2);
  const clear = Math.max(world.cell, footprint * 0.15);
  const scanTime = new Float32Array(world.n * world.n).fill(1e9);

  let overviewEnd = 0;
  const uavEndPos = [];
  for (let a = 0; a < nU; a++) {
    const lo = Math.floor(a * lanes.length / nU), hi = Math.floor((a + 1) * lanes.length / nU);
    const my = lanes.slice(lo, hi);
    const padOff = (a - (nU - 1) / 2) * 6;
    const pad = [base.x + padOff, base.y + 0.25, base.z];
    const tl = new Timeline(`UAV-${a + 1}`, 'uav', {p: pad, phase: 'idle', t: a * 6});
    tl.wait(2, 'arming');
    // take off vertically
    const firstLaneStart = my.length ? [my[0], (a % 2 ? half : -half) * (1 - margin / half * 0.3)] : [base.x, base.z];
    const climbY = maxHeightAround(world, pad[0], pad[2], clear) + fleet.overviewAgl;
    tl.moveAlong([[pad[0], climbY, pad[2]]], 3, 'takeoff');
    // transit to first lane
    tl.moveAlong(densifyAir(world, [[pad[0], pad[2]], firstLaneStart], fleet.overviewAgl, step * 2, clear).slice(1), fleet.uavSpeed * 1.3, 'transit');
    // lawnmower
    const pts = [];
    let dir = a % 2 ? -1 : 1;
    for (const lx of my) {
      const z0 = -dir * (half - margin), z1 = dir * (half - margin);
      pts.push([lx, z0], [lx, z1]);
      dir = -dir;
    }
    if (pts.length) {
      const air = densifyAir(world, pts, fleet.overviewAgl, step, clear);
      const before = tl.samples.length;
      tl.moveAlong(air, fleet.uavSpeed, 'overview');
      // coverage stamping
      const r = footprint / 2;
      const rc = Math.ceil(r / world.cell);
      for (let s = before; s < tl.samples.length; s++) {
        const sm = tl.samples[s];
        const ci = Math.round((sm.x + half) / world.cell), cj = Math.round((sm.z + half) / world.cell);
        for (let dj = -rc; dj <= rc; dj++) {
          const jj = cj + dj; if (jj < 0 || jj >= world.n) continue;
          for (let di = -rc; di <= rc; di++) {
            const ii = ci + di; if (ii < 0 || ii >= world.n) continue;
            const k = jj * world.n + ii;
            if (sm.t < scanTime[k]) scanTime[k] = sm.t;
          }
        }
      }
    }
    overviewEnd = Math.max(overviewEnd, tl.t);
    uavEndPos.push(tl.last);
    agents.push(tl);
  }

  // Selective follow-up: risk analysis "happens" once the overview finishes.
  const decisionT = overviewEnd + 3;
  const hs = world.hotspots.slice();
  // ground-reachable, highest-risk hotspots are escalated to UGVs (LiDAR)
  const nG = Math.max(0, Math.round(fleet.ugvs));
  const ugvShare = nG > 0 ? Math.max(1, Math.round(hs.length * 0.35)) : 0;
  // UGV reachability: an A* ground path from the base to the hotspot or to a
  // LiDAR stand-off point within range.
  const lidarRange = 30;
  const reachable = h => {
    const path = planGroundPath(world, base.x, base.z + 8 * Math.sign(-base.z || 1), h.x, h.z, {standoff: lidarRange});
    return !!path;
  };
  const byRisk = hs.slice().sort((a, b) => b.risk - a.risk);
  const ugvSet = new Set();
  for (const h of byRisk) { if (ugvSet.size >= ugvShare) break; if (reachable(h)) ugvSet.add(h.id); }
  for (const h of hs) h.assigned = ugvSet.has(h.id) ? 'ugv' : 'uav';

  // UAV follow-up: assign air hotspots greedily to the drone ending closest, balanced
  const airHs = hs.filter(h => h.assigned === 'uav');
  const buckets = agents.map(() => []);
  if (agents.length) {
    const cap = Math.ceil(airHs.length / agents.length);
    const pairs = [];
    airHs.forEach(h => agents.forEach((tl, ai) => pairs.push({h, ai, d: Math.hypot(h.x - uavEndPos[ai].x, h.z - uavEndPos[ai].z)})));
    pairs.sort((a, b) => a.d - b.d);
    const taken = new Set();
    for (const p of pairs) {
      if (taken.has(p.h.id) || buckets[p.ai].length >= cap) continue;
      buckets[p.ai].push(p.h); taken.add(p.h.id);
    }
  }
  agents.forEach((tl, ai) => {
    if (tl.t < decisionT) tl.wait(decisionT - tl.t, 'loiter');
    const order = tourOrder({x: tl.last.x, z: tl.last.z}, buckets[ai]);
    for (const h of order) {
      const leg = densifyAir(world, [[tl.last.x, tl.last.z], [h.x, h.z]], fleet.overviewAgl * 0.8, step * 2, clear);
      tl.moveAlong(leg.slice(1), fleet.uavSpeed * 1.2, 'transit');
      const lowY = maxHeightAround(world, h.x, h.z, Math.max(3, world.cell)) + fleet.followAgl;
      tl.moveAlong([[h.x, lowY, h.z]], 2.5, 'descend');
      tl.wait(fleet.hoverS, 'inspect', {hotspot: h.id});
      if (h.visitT === undefined || tl.t < h.visitT) { h.visitT = tl.t; h.visitBy = tl.id; }
      tl.moveAlong([[h.x, maxHeightAround(world, h.x, h.z, clear) + fleet.overviewAgl * 0.8, h.z]], 3, 'climb');
    }
    // return to base & land
    const padOff = (ai - (agents.length - 1) / 2) * 6;
    const pad = [base.x + padOff, base.y + 0.25, base.z];
    const leg = densifyAir(world, [[tl.last.x, tl.last.z], [pad[0], pad[2]]], fleet.overviewAgl * 0.8, step * 2, clear);
    tl.moveAlong(leg.slice(1), fleet.uavSpeed * 1.3, 'rtb');
    tl.moveAlong([pad], 2, 'landing');
    tl.wait(2, 'landed');
  });

  // UGVs: dispatched only after the decision, drive to escalated hotspots
  const ugvHs = hs.filter(h => h.assigned === 'ugv');
  const ugvBuckets = Array.from({length: nG}, () => []);
  ugvHs.sort((a, b) => Math.atan2(a.z - base.z, a.x - base.x) - Math.atan2(b.z - base.z, b.x - base.x));
  ugvHs.forEach((h, i) => ugvBuckets[Math.floor(i * nG / Math.max(1, ugvHs.length))].push(h));
  const roverY = (x, z) => Math.max(heightAt(world, x, z), world.waterLevel ?? -Infinity) + 0.05;
  for (let g = 0; g < nG; g++) {
    const off = (g - (nG - 1) / 2) * 5;
    const start = [base.x + off, roverY(base.x + off, base.z + 8), base.z + 8 * Math.sign(-base.z || 1)];
    start[1] = roverY(start[0], start[2]);
    const tl = new Timeline(`UGV-${g + 1}`, 'ugv', {p: start, phase: 'idle', t: 0});
    tl.wait(decisionT + 2 + g * 3, 'standby');
    const order = tourOrder({x: start[0], z: start[2]}, ugvBuckets[g]);
    const roll = (pts2) => {
      const out = [];
      for (let q = 1; q < pts2.length; q++) {
        const [ax, az] = pts2[q - 1], [bx, bz] = pts2[q];
        const L = Math.hypot(bx - ax, bz - az);
        const k = Math.max(1, Math.ceil(L / Math.max(1.5, world.cell)));
        for (let r = 1; r <= k; r++) { const x = lerp(ax, bx, r / k), z = lerp(az, bz, r / k); out.push([x, roverY(x, z), z]); }
      }
      tl.moveAlong(out, fleet.ugvSpeed, 'drive');
    };
    const drive = (tx, tz, standoff = 0) => {
      const l = tl.last;
      const path = planGroundPath(world, l.x, l.z, tx, tz, {standoff: Math.max(standoff, 4)});
      if (!path) return false;
      roll(path.points);
      return true;
    };
    for (const h of order) {
      if (!drive(h.x, h.z, lidarRange)) continue;
      tl.wait(fleet.hoverS * 3, 'lidar_scan', {hotspot: h.id});
      if (h.groundT === undefined || tl.t < h.groundT) { h.groundT = tl.t; h.groundBy = tl.id; }
    }
    drive(start[0], start[2]);
    tl.wait(2, 'parked');
    agents.push(tl);
  }

  let duration = 0;
  for (const a of agents) duration = Math.max(duration, a.t);
  for (const a of agents) if (a.t < duration) a.wait(duration - a.t, a.last.phase);

  // distances / KPIs
  for (const a of agents) {
    let d = 0;
    for (let i = 1; i < a.samples.length; i++) {
      const p = a.samples[i - 1], q = a.samples[i];
      d += Math.hypot(q.x - p.x, q.y - p.y, q.z - p.z);
    }
    a.distance = d;
  }
  world.decisionT = decisionT;
  world.footprint = footprint;
  world.laneW = laneW;
  return {
    agents: agents.map(a => ({id: a.id, kind: a.kind, samples: a.samples, distance: a.distance})),
    duration, overviewEnd, scanTime,
  };
}

// Binary-search interpolation of an agent's state at time t.
export function agentStateAt(agent, t) {
  const s = agent.samples;
  if (t <= s[0].t) return {...s[0], idx: 0, heading: headingOf(s, 0)};
  if (t >= s[s.length - 1].t) return {...s[s.length - 1], idx: s.length - 1, heading: headingOf(s, s.length - 1)};
  let lo = 0, hi = s.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (s[mid].t <= t) lo = mid; else hi = mid; }
  const a = s[lo], b = s[hi];
  const f = (t - a.t) / ((b.t - a.t) || 1);
  const dx = b.x - a.x, dz = b.z - a.z, dy = b.y - a.y;
  const hd = Math.hypot(dx, dz);
  return {
    t, x: a.x + dx * f, y: a.y + dy * f, z: a.z + dz * f,
    phase: b.phase, idx: lo, f,
    speed: Math.hypot(dx, dy, dz) / ((b.t - a.t) || 1),
    heading: hd > 1e-4 ? Math.atan2(dx, dz) : headingOf(s, lo),
    vx: dx / ((b.t - a.t) || 1), vz: dz / ((b.t - a.t) || 1),
  };
}

function headingOf(s, i) {
  for (let k = i; k < s.length - 1; k++) {
    const dx = s[k + 1].x - s[k].x, dz = s[k + 1].z - s[k].z;
    if (Math.hypot(dx, dz) > 1e-3) return Math.atan2(dx, dz);
  }
  for (let k = Math.min(i, s.length - 1); k > 0; k--) {
    const dx = s[k].x - s[k - 1].x, dz = s[k].z - s[k - 1].z;
    if (Math.hypot(dx, dz) > 1e-3) return Math.atan2(dx, dz);
  }
  return 0;
}

// ---------------------------------------------------------------- export

export function worldToJSON(world) {
  const r2 = v => Math.round(v * 100) / 100;
  return {
    format: 'scout-terrain-v1',
    generator: 'apps/scout-terrain',
    preset: world.preset,
    seed: world.seed,
    params: world.params,
    fleet: world.fleet,
    grid: {
      n: world.n, size_m: world.size, cell_size_m: r2(world.cell),
      origin: 'centre; x east, z south, y up (metres); row-major j*n+i',
    },
    water_level_m: world.waterLevel === null ? null : r2(world.waterLevel),
    class_names: CLASS_NAMES,
    class_fractions: world.classFractions.map(r2),
    elevation_m: Array.from(world.elev, r2),
    classes: Array.from(world.classes),
    objects: world.objects.map(o => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, typeof v === 'number' ? r2(v) : v]))),
    base: {x: r2(world.base.x), y: r2(world.base.y), z: r2(world.base.z)},
    hotspots: world.hotspots.map(h => ({
      id: h.id, x: r2(h.x), y: r2(h.y), z: r2(h.z), risk: r2(h.risk), kind: h.kind, label: h.label,
      assigned: h.assigned, uav_visit_s: h.visitT === undefined ? null : r2(h.visitT),
      ugv_visit_s: h.groundT === undefined ? null : r2(h.groundT),
    })),
    mission: {
      duration_s: r2(world.duration), overview_end_s: r2(world.overviewEnd), decision_s: r2(world.decisionT),
      footprint_m: r2(world.footprint), lane_spacing_m: r2(world.laneW),
      agents: world.agents.map(a => ({
        id: a.id, kind: a.kind, distance_m: r2(a.distance),
        samples: a.samples.map(s => ({t: r2(s.t), x: r2(s.x), y: r2(s.y), z: r2(s.z), phase: s.phase, ...(s.hotspot !== undefined ? {hotspot: s.hotspot} : {})})),
      })),
    },
  };
}
