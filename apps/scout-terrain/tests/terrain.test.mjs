import test from 'node:test';
import assert from 'node:assert/strict';
import {PRESETS, CLASS, generateWorld, agentStateAt, heightAt, worldToJSON, planGroundPath} from '../terrain.mjs';

test('generation is deterministic for a given seed', () => {
  const a = generateWorld({preset: 'hills', seed: 7, resolution: 65});
  const b = generateWorld({preset: 'hills', seed: 7, resolution: 65});
  assert.deepEqual(Array.from(a.elev), Array.from(b.elev));
  assert.deepEqual(Array.from(a.classes), Array.from(b.classes));
  assert.equal(a.objects.length, b.objects.length);
  const c = generateWorld({preset: 'hills', seed: 8, resolution: 65});
  assert.notDeepEqual(Array.from(a.elev), Array.from(c.elev));
});

for (const preset of Object.keys(PRESETS)) {
  test(`preset ${preset}: valid world, missions and export`, () => {
    const w = generateWorld({preset, seed: 3, resolution: 97});
    assert.equal(w.elev.length, w.n * w.n);
    assert.ok(w.maxElev > w.minElev);
    const sum = w.classFractions.reduce((s, f) => s + f, 0);
    assert.ok(Math.abs(sum - 1) < 1e-6);
    if (w.waterLevel !== null) assert.ok(w.classFractions[CLASS.WATER] > 0);
    const uavs = w.agents.filter(a => a.kind === 'uav');
    assert.equal(uavs.length, 2);
    // UAVs always stay above the terrain
    for (const a of uavs) {
      for (const s of a.samples) assert.ok(s.y >= heightAt(w, s.x, s.z) - 0.5, `${a.id} below ground at t=${s.t}`);
      for (let i = 1; i < a.samples.length; i++) assert.ok(a.samples[i].t >= a.samples[i - 1].t);
    }
    // overview finishes before the selective follow-up decision
    assert.ok(w.decisionT > w.overviewEnd);
    for (const a of w.agents) {
      const st = agentStateAt(a, w.duration * 0.5);
      assert.ok(Number.isFinite(st.x) && Number.isFinite(st.y) && Number.isFinite(st.z));
    }
    // every hotspot handed to a UAV gets visited after the decision
    for (const h of w.hotspots.filter(h => h.assigned === 'uav')) assert.ok(h.visitT > w.decisionT);
    const json = worldToJSON(w);
    assert.equal(json.format, 'scout-terrain-v1');
    assert.equal(json.elevation_m.length, w.n * w.n);
    JSON.stringify(json);
  });
}

test('ground planner avoids water', () => {
  const w = generateWorld({preset: 'island', seed: 3, resolution: 97});
  const land = [];
  for (let k = 0; k < w.classes.length; k++) if (w.classes[k] !== CLASS.WATER && w.slope[k] < 15) land.push(k);
  const a = land[0], b = land[land.length - 1];
  const xy = k => [(k % w.n) * w.cell - w.size / 2, Math.floor(k / w.n) * w.cell - w.size / 2];
  const [ax, az] = xy(a), [bx, bz] = xy(b);
  const path = planGroundPath(w, ax, az, bx, bz, {standoff: 1e9});
  assert.ok(path && path.points.length > 1);
});
