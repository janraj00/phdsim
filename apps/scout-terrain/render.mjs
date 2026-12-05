// SCOUT Terrain Forge — WebGL2 renderer: lit heightfield with baked sun/tree
// shadows, diorama pedestal, animated water, instanced vegetation/rocks/PV,
// X500-style quadcopters with spinning rotors, 6-wheel UGVs, sensor frusta,
// scan-coverage reveal, hotspot beacons and flown-path ribbons.
import {CLASS, heightAt, agentStateAt, makeSimplex2D, mulberry32} from './terrain.mjs';

// ------------------------------------------------------------------ math
const M = {
  ident() { const m = new Float32Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m; },
  mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
    return o;
  },
  persp(fov, asp, n, f) {
    const t = 1 / Math.tan(fov / 2), nf = 1 / (n - f), m = new Float32Array(16);
    m[0] = t / asp; m[5] = t; m[10] = (f + n) * nf; m[11] = -1; m[14] = 2 * f * n * nf; return m;
  },
  lookAt(e, c, up) {
    let zx = e[0] - c[0], zy = e[1] - c[1], zz = e[2] - c[2];
    let l = Math.hypot(zx, zy, zz) || 1; zx /= l; zy /= l; zz /= l;
    let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
    l = Math.hypot(xx, xy, xz) || 1; xx /= l; xy /= l; xz /= l;
    const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    const m = new Float32Array(16);
    m[0] = xx; m[1] = yx; m[2] = zx; m[4] = xy; m[5] = yy; m[6] = zy; m[8] = xz; m[9] = yz; m[10] = zz;
    m[12] = -(xx * e[0] + xy * e[1] + xz * e[2]);
    m[13] = -(yx * e[0] + yy * e[1] + yz * e[2]);
    m[14] = -(zx * e[0] + zy * e[1] + zz * e[2]);
    m[15] = 1; return m;
  },
  inv(a) {
    const o = new Float32Array(16);
    const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = a;
    const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
    const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
    const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
    const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (!det) return M.ident();
    det = 1 / det;
    o[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det; o[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
    o[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det; o[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
    o[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det; o[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
    o[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det; o[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
    o[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det; o[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
    o[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det; o[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
    o[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det; o[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
    o[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det; o[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
    return o;
  },
};

// Writes T * Ry(yaw) * Rx(pitch) * Rz(roll) * S into out[off..off+16]
function writeTRS(out, off, x, y, z, yaw, pitch, roll, sx, sy, sz) {
  const cy = Math.cos(yaw), sy_ = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const cr = Math.cos(roll), sr = Math.sin(roll);
  // R = Ry * Rx * Rz
  const r00 = cy * cr + sy_ * sp * sr, r01 = -cy * sr + sy_ * sp * cr, r02 = sy_ * cp;
  const r10 = cp * sr, r11 = cp * cr, r12 = -sp;
  const r20 = -sy_ * cr + cy * sp * sr, r21 = sy_ * sr + cy * sp * cr, r22 = cy * cp;
  out[off] = r00 * sx; out[off + 1] = r10 * sx; out[off + 2] = r20 * sx; out[off + 3] = 0;
  out[off + 4] = r01 * sy; out[off + 5] = r11 * sy; out[off + 6] = r21 * sy; out[off + 7] = 0;
  out[off + 8] = r02 * sz; out[off + 9] = r12 * sz; out[off + 10] = r22 * sz; out[off + 11] = 0;
  out[off + 12] = x; out[off + 13] = y; out[off + 14] = z; out[off + 15] = 1;
}

const hex = h => [parseInt(h.slice(1, 3), 16) / 255, parseInt(h.slice(3, 5), 16) / 255, parseInt(h.slice(5, 7), 16) / 255];
export const AGENT_COLORS = ['#38bdf8', '#fbbf24', '#e879f9', '#34d399', '#fb7185', '#a78bfa', '#f97316', '#22d3ee'];
export const SEMANTIC_RGB = [[204, 142, 90], [96, 156, 98], [122, 138, 154], [56, 132, 196], [224, 192, 128]];

// ------------------------------------------------------------------ shaders
const COMMON = `
uniform vec3 uSun; uniform vec3 uSunCol; uniform vec3 uSkyCol; uniform vec3 uGroundCol;
uniform vec3 uCam; uniform vec3 uFogCol; uniform float uFogDen; uniform float uExposure;
vec3 toLin(vec3 c){ return pow(max(c, vec3(0.0)), vec3(2.2)); }
vec3 tonemap(vec3 x){ x *= uExposure; vec3 a = x*(2.51*x+0.03); vec3 b = x*(2.43*x+0.59)+0.14; return pow(clamp(a/b,0.0,1.0), vec3(1.0/2.2)); }
vec3 shade(vec3 alb, vec3 n, float sh, float ao){
  float ndl = max(dot(n, uSun), 0.0);
  float wrap = max(dot(n, uSun)*0.5+0.5, 0.0);
  vec3 amb = mix(uGroundCol, uSkyCol, n.y*0.5+0.5);
  return alb*(amb*ao*0.62 + uSunCol*(ndl*sh*2.9 + wrap*0.05));
}
vec3 applyFog(vec3 c, vec3 p){ float d = length(p-uCam); float f = 1.0-exp(-pow(d*uFogDen, 1.6)); return mix(c, uFogCol, clamp(f,0.0,1.0)); }
`;

const TERRAIN_VS = `#version 300 es
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; layout(location=2) in vec3 aAlb;
layout(location=3) in vec3 aSem; layout(location=4) in vec2 aSh; layout(location=5) in float aScan;
uniform mat4 uVP;
out vec3 vPos; out vec3 vNor; out vec3 vAlb; out vec3 vSem; out vec2 vSh; out float vScan;
void main(){ vPos=aPos; vNor=aNor; vAlb=aAlb; vSem=aSem; vSh=aSh; vScan=aScan; gl_Position=uVP*vec4(aPos,1.0); }`;

const TERRAIN_FS = `#version 300 es
precision highp float;
in vec3 vPos; in vec3 vNor; in vec3 vAlb; in vec3 vSem; in vec2 vSh; in float vScan;
${COMMON}
uniform int uMode; uniform float uHmin; uniform float uHmax; uniform float uWater;
uniform bool uContours; uniform bool uGrid; uniform bool uScan; uniform float uTime; uniform float uGridStep;
uniform float uContourStep;
out vec4 frag;
vec3 elevRamp(float t){
  vec3 s0=vec3(30,58,95)/255., s1=vec3(44,106,134)/255., s2=vec3(78,154,138)/255., s3=vec3(158,188,128)/255.,
       s4=vec3(226,196,122)/255., s5=vec3(198,126,86)/255., s6=vec3(235,224,214)/255.;
  t=clamp(t,0.,1.)*6.0;
  if(t<1.) return mix(s0,s1,t); if(t<2.) return mix(s1,s2,t-1.); if(t<3.) return mix(s2,s3,t-2.);
  if(t<4.) return mix(s3,s4,t-3.); if(t<5.) return mix(s4,s5,t-4.); return mix(s5,s6,t-5.);
}
void main(){
  vec3 n = normalize(vNor);
  vec3 base = uMode==1 ? vSem : (uMode==2 ? elevRamp((vPos.y-uHmin)/max(uHmax-uHmin,1e-3)) : vAlb);
  float sh = uMode==0 ? vSh.x : mix(1.0, vSh.x, 0.45);
  vec3 col = shade(toLin(base), n, sh, vSh.y);
  if (uMode==0 && vPos.y < uWater) { float d = uWater - vPos.y; col *= mix(vec3(1.0), vec3(0.25,0.45,0.55), clamp(d/4.0,0.,1.)); }
  if (uContours) {
    float h = vPos.y / uContourStep; float w = fwidth(h);
    float l = 1.0 - smoothstep(0.0, w*1.2, abs(fract(h-0.5)-0.5));
    float major = 1.0 - smoothstep(0.0, w*1.6, abs(fract(h/5.0-0.5)-0.5)*5.0);
    col = mix(col, col*0.35, l*0.55); col = mix(col, col*0.2, major*0.5);
  }
  if (uGrid) {
    vec2 g = vPos.xz / uGridStep; vec2 w = fwidth(g);
    vec2 gl = 1.0 - smoothstep(vec2(0.0), w*1.3, abs(fract(g-0.5)-0.5));
    col = mix(col, vec3(0.9,0.97,1.0)*0.6, max(gl.x, gl.y)*0.35);
  }
  if (uScan) {
    float age = uTime - vScan;
    if (age < 0.0) { float l = dot(col, vec3(0.3,0.59,0.11)); col = mix(col, vec3(l)*vec3(0.75,0.82,0.95), 0.6)*0.55; }
    else { float wave = exp(-age*0.9); col += vec3(0.15,0.65,0.95)*wave*0.35; }
  }
  col = applyFog(col, vPos);
  frag = vec4(tonemap(col), 1.0);
}`;

const SOLID_VS = `#version 300 es
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; layout(location=2) in vec4 aCol;
layout(location=3) in vec4 iM0; layout(location=4) in vec4 iM1; layout(location=5) in vec4 iM2; layout(location=6) in vec4 iM3;
layout(location=7) in vec4 iCol;
uniform mat4 uVP;
out vec3 vPos; out vec3 vNor; out vec4 vCol; out vec4 vTint;
void main(){
  mat4 m = mat4(iM0, iM1, iM2, iM3);
  vec4 wp = m*vec4(aPos,1.0); vPos = wp.xyz;
  vNor = normalize(mat3(m)*aNor); vCol = aCol; vTint = iCol;
  gl_Position = uVP*wp;
}`;

const SOLID_FS = `#version 300 es
precision highp float;
in vec3 vPos; in vec3 vNor; in vec4 vCol; in vec4 vTint;
${COMMON}
uniform float uUnlit; uniform float uAlpha;
out vec4 frag;
void main(){
  vec3 n = normalize(vNor); if (!gl_FrontFacing) n = -n;
  vec3 c = mix(vCol.rgb, vCol.rgb*vTint.rgb, vCol.a);
  vec3 lin = toLin(c);
  vec3 col = mix(shade(lin, n, 1.0, 1.0), lin*1.6, uUnlit);
  col = applyFog(col, vPos);
  frag = vec4(tonemap(col), vTint.a*uAlpha);
}`;

const LINE_VS = `#version 300 es
layout(location=0) in vec3 aPos; uniform mat4 uVP; out vec3 vPos;
void main(){ vPos=aPos; gl_Position=uVP*vec4(aPos,1.0); }`;
const LINE_FS = `#version 300 es
precision highp float; in vec3 vPos; uniform vec4 uColor; out vec4 frag;
void main(){ frag = uColor; }`;

const SKY_VS = `#version 300 es
out vec2 vNdc; void main(){ vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2)*2.0-1.0; vNdc=p; gl_Position=vec4(p,0.9999,1.0); }`;
const SKY_FS = `#version 300 es
precision highp float; in vec2 vNdc; uniform mat4 uInvVP; uniform vec3 uCam; uniform vec3 uSun;
uniform vec3 uZenith; uniform vec3 uHorizon; uniform vec3 uFogCol; uniform float uExposure; out vec4 frag;
vec3 tonemap(vec3 x){ x*=uExposure; vec3 a=x*(2.51*x+0.03); vec3 b=x*(2.43*x+0.59)+0.14; return pow(clamp(a/b,0.,1.),vec3(1.0/2.2)); }
void main(){
  vec4 p = uInvVP*vec4(vNdc, 1.0, 1.0); vec3 d = normalize(p.xyz/p.w - uCam);
  float h = d.y;
  vec3 c = mix(uHorizon, uZenith, pow(clamp(h,0.0,1.0), 0.55));
  c = mix(c, uFogCol, smoothstep(0.02, -0.25, h));
  float s = max(dot(d, uSun), 0.0);
  c += vec3(1.0,0.85,0.6)*(pow(s, 900.0)*8.0 + pow(s, 12.0)*0.25);
  frag = vec4(tonemap(c), 1.0);
}`;

const WATER_VS = `#version 300 es
layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; uniform mat4 uVP; out vec3 vPos; out vec3 vNor;
void main(){ vPos=aPos; vNor=aNor; gl_Position=uVP*vec4(aPos,1.0); }`;
const WATER_FS = `#version 300 es
precision highp float; in vec3 vPos; in vec3 vNor;
${COMMON}
uniform float uTime; uniform sampler2D uHeight; uniform float uSize; uniform float uN; uniform float uWater;
out vec4 frag;
float terrainH(vec2 xz){
  vec2 g = clamp((xz + uSize*0.5)/uSize*(uN-1.0), vec2(0.0), vec2(uN-1.001));
  ivec2 i = ivec2(floor(g)); vec2 f = fract(g);
  float a=texelFetch(uHeight,i,0).r, b=texelFetch(uHeight,i+ivec2(1,0),0).r, c=texelFetch(uHeight,i+ivec2(0,1),0).r, d=texelFetch(uHeight,i+ivec2(1,1),0).r;
  return mix(mix(a,b,f.x), mix(c,d,f.x), f.y);
}
void main(){
  vec3 n = normalize(vNor);
  bool top = n.y > 0.5;
  if (top) {
    vec2 p = vPos.xz;
    float t = uTime;
    vec2 g = vec2(0.0);
    g += 0.16*vec2(cos(p.x*0.21+t*1.1), cos(p.y*0.17+t*0.9));
    g += 0.09*vec2(cos((p.x+p.y)*0.43+t*1.7), cos((p.x-p.y)*0.37-t*1.3));
    g += 0.05*vec2(cos(p.x*1.1-t*2.3+p.y*0.4), cos(p.y*0.95+t*2.1));
    n = normalize(vec3(-g.x*0.35, 1.0, -g.y*0.35));
  }
  vec3 v = normalize(uCam - vPos);
  float fres = 0.04 + 0.96*pow(1.0 - max(dot(n, v), 0.0), 5.0);
  float depth = top ? max(uWater - terrainH(vPos.xz), 0.0) : max(uWater - vPos.y, 0.0);
  vec3 shallow = toLin(vec3(0.33,0.62,0.62)), deep = toLin(vec3(0.05,0.2,0.32));
  vec3 body = mix(shallow, deep, clamp(depth/8.0, 0.0, 1.0));
  vec3 refl = mix(uSkyCol*1.2, uFogCol, 0.3);
  vec3 col = mix(body*(0.35+0.65*max(dot(n,uSun),0.0)), refl, fres*0.8);
  vec3 hv = normalize(uSun + v);
  col += uSunCol*pow(max(dot(n, hv), 0.0), 220.0)*3.0;
  float foam = top ? smoothstep(0.7, 0.0, depth) * (0.55 + 0.45*sin(uTime*1.6 + vPos.x*0.6 + vPos.z*0.4)) : 0.0;
  col = mix(col, vec3(0.95), foam*0.5);
  float alpha = top ? clamp(0.35 + depth*0.18 + fres*0.4, 0.0, 0.92) : 0.55;
  col = applyFog(col, vPos);
  frag = vec4(tonemap(col), alpha);
}`;

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) + '\n' + src.split('\n').map((l, i) => `${i + 1}: ${l}`).join('\n'));
  return s;
}
function program(gl, vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = {};
  const nU = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < nU; i++) { const info = gl.getActiveUniform(p, i); u[info.name] = gl.getUniformLocation(p, info.name); }
  return {p, u};
}

// ------------------------------------------------------------------ geometry builder
// Flat-shaded triangles: pos3 nor3 col4 (col.a = how much the instance tint applies)
class Geo {
  constructor() { this.v = []; this.xf = null; }
  _t(p) {
    if (!this.xf) return p;
    const {ry = 0, rx = 0, rz = 0, t = [0, 0, 0]} = this.xf;
    let [x, y, z] = p;
    if (rz) { const c = Math.cos(rz), s = Math.sin(rz); [x, y] = [x * c - y * s, x * s + y * c]; }
    if (rx) { const c = Math.cos(rx), s = Math.sin(rx); [y, z] = [y * c - z * s, y * s + z * c]; }
    if (ry) { const c = Math.cos(ry), s = Math.sin(ry); [x, z] = [x * c + z * s, -x * s + z * c]; }
    return [x + t[0], y + t[1], z + t[2]];
  }
  with(xf, fn) { const old = this.xf; this.xf = xf; fn(); this.xf = old; return this; }
  tri(a, b, c, col, tint = 0, smoothN = null) {
    a = this._t(a); b = this._t(b); c = this._t(c);
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
    const cols = Array.isArray(col[0]) ? col : [col, col, col];
    [a, b, c].forEach((p, i) => {
      const nn = smoothN ? smoothN[i] : [nx, ny, nz];
      this.v.push(p[0], p[1], p[2], nn[0], nn[1], nn[2], cols[i][0], cols[i][1], cols[i][2], tint);
    });
    return this;
  }
  quad(a, b, c, d, col, tint = 0) { return this.tri(a, b, c, col, tint).tri(a, c, d, col, tint); }
  box(cx, cy, cz, sx, sy, sz, col, tint = 0) {
    const x0 = cx - sx / 2, x1 = cx + sx / 2, y0 = cy - sy / 2, y1 = cy + sy / 2, z0 = cz - sz / 2, z1 = cz + sz / 2;
    this.quad([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], col, tint);
    this.quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], col, tint);
    this.quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], col, tint);
    this.quad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], col, tint);
    this.quad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], col, tint);
    this.quad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], col, tint);
    return this;
  }
  cyl(cx, cy, cz, r, h, seg, col, tint = 0, axis = 'y', r2 = r) {
    const P = (a, y, rr) => {
      const u = Math.cos(a) * rr, w = Math.sin(a) * rr;
      if (axis === 'x') return [cx + y, cy + u, cz + w];
      if (axis === 'z') return [cx + u, cy + w, cz + y];
      return [cx + u, cy + y, cz + w];
    };
    const y0 = -h / 2, y1 = h / 2;
    for (let i = 0; i < seg; i++) {
      const a0 = i / seg * Math.PI * 2, a1 = (i + 1) / seg * Math.PI * 2;
      this.quad(P(a0, y0, r), P(a0, y1, r2), P(a1, y1, r2), P(a1, y0, r), col, tint);
      if (r2 > 0) this.tri(P(a0, y1, 0), P(a1, y1, r2), P(a0, y1, r2), col, tint);
      this.tri(P(a0, y0, 0), P(a0, y0, r), P(a1, y0, r), col, tint);
    }
    return this;
  }
  cone(cx, cy, cz, r, h, seg, col, tint = 0) { return this.cyl(cx, cy + h / 2, cz, r, h, seg, col, tint, 'y', 0.0001); }
  ico(cx, cy, cz, r, col, tint = 0, jitter = 0, rng = Math.random, sub = 1, squash = 1) {
    const t = (1 + Math.sqrt(5)) / 2;
    let verts = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
      .map(v => { const l = Math.hypot(...v); return v.map(c => c / l); });
    let faces = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
      [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
    for (let s = 0; s < sub; s++) {
      const cache = new Map(), nf = [];
      const mid = (a, b) => {
        const key = a < b ? `${a}_${b}` : `${b}_${a}`;
        if (cache.has(key)) return cache.get(key);
        const m = verts[a].map((c, i) => (c + verts[b][i]) / 2); const l = Math.hypot(...m);
        verts.push(m.map(c => c / l)); cache.set(key, verts.length - 1); return verts.length - 1;
      };
      for (const [a, b, c] of faces) { const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a); nf.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]); }
      faces = nf;
    }
    const vv = verts.map(v => { const k = 1 + (rng() - 0.5) * 2 * jitter; return [cx + v[0] * r * k, cy + v[1] * r * k * squash, cz + v[2] * r * k]; });
    for (const [a, b, c] of faces) this.tri(vv[a], vv[b], vv[c], col, tint);
    return this;
  }
  ring(r0, r1, seg, col, tint = 1) {
    for (let i = 0; i < seg; i++) {
      const a0 = i / seg * Math.PI * 2, a1 = (i + 1) / seg * Math.PI * 2;
      const p = (a, r) => [Math.cos(a) * r, 0, Math.sin(a) * r];
      this.quad(p(a0, r0), p(a0, r1), p(a1, r1), p(a1, r0), col, tint);
    }
    return this;
  }
  disc(r, seg, col, tint = 1) {
    for (let i = 0; i < seg; i++) {
      const a0 = i / seg * Math.PI * 2, a1 = (i + 1) / seg * Math.PI * 2;
      this.tri([0, 0, 0], [Math.cos(a0) * r, 0, Math.sin(a0) * r], [Math.cos(a1) * r, 0, Math.sin(a1) * r], col, tint);
    }
    return this;
  }
  array() { return new Float32Array(this.v); }
}

const C = (r, g, b) => [r / 255, g / 255, b / 255];

function droneGeo() {
  const g = new Geo();
  const dark = C(38, 42, 50), mid = C(70, 76, 88), white = C(240, 244, 248);
  g.box(0, 0.05, 0, 0.2, 0.06, 0.26, dark);
  g.box(0, 0.095, -0.01, 0.15, 0.035, 0.2, white, 1); // tinted canopy
  g.box(0, 0.12, -0.07, 0.05, 0.02, 0.05, dark); // GPS mast base
  g.cyl(0, 0.145, -0.07, 0.035, 0.012, 10, white, 0.2);
  for (let k = 0; k < 4; k++) {
    const a = Math.PI / 4 + k * Math.PI / 2;
    g.with({ry: a}, () => {
      g.box(0, 0.06, 0.17, 0.024, 0.024, 0.3, mid);
      g.cyl(0, 0.08, 0.32, 0.03, 0.05, 10, dark);
      g.cyl(0, 0.11, 0.32, 0.008, 0.02, 6, white, 0.3);
    });
  }
  // landing skids
  for (const sx of [-0.1, 0.1]) {
    g.box(sx, -0.03, 0.06, 0.012, 0.11, 0.012, mid);
    g.box(sx, -0.03, -0.08, 0.012, 0.11, 0.012, mid);
    g.box(sx, -0.085, 0, 0.016, 0.016, 0.3, dark);
  }
  // gimbal + camera
  g.box(0, -0.005, 0.12, 0.04, 0.03, 0.04, dark);
  g.box(0, -0.04, 0.12, 0.06, 0.05, 0.05, C(28, 30, 36));
  g.cyl(0, -0.04, 0.15, 0.016, 0.02, 10, C(20, 120, 200), 0, 'z');
  // nav LEDs
  g.box(0.22, 0.075, 0.22, 0.02, 0.02, 0.02, C(30, 255, 120));
  g.box(-0.22, 0.075, 0.22, 0.02, 0.02, 0.02, C(30, 255, 120));
  g.box(0.22, 0.075, -0.22, 0.02, 0.02, 0.02, C(255, 40, 40));
  g.box(-0.22, 0.075, -0.22, 0.02, 0.02, 0.02, C(255, 40, 40));
  return g.array();
}
function bladeGeo() {
  const g = new Geo();
  g.box(0, 0, 0, 0.26, 0.006, 0.028, C(200, 206, 214));
  g.with({ry: 0.18}, () => g.box(0, 0.002, 0, 0.26, 0.004, 0.02, C(200, 206, 214)));
  return g.array();
}
function rotorDiscGeo() { return new Geo().disc(0.14, 24, C(255, 255, 255), 1).array(); }
function roverGeo() {
  const g = new Geo();
  const dark = C(36, 40, 46), mid = C(84, 90, 100), white = C(236, 240, 245);
  g.box(0, 0.32, 0, 0.56, 0.18, 0.9, mid);
  g.box(0, 0.44, -0.03, 0.5, 0.06, 0.72, white, 1);
  g.box(0, 0.33, 0.47, 0.4, 0.1, 0.04, dark); // bumper
  for (const z of [-0.33, 0, 0.33]) {
    for (const x of [-0.34, 0.34]) {
      g.cyl(x, 0.15, z, 0.15, 0.1, 12, C(26, 28, 32), 0, 'x');
      g.cyl(x + Math.sign(x) * 0.052, 0.15, z, 0.06, 0.01, 8, C(150, 156, 165), 0, 'x');
    }
    g.box(0, 0.2, z, 0.62, 0.04, 0.05, dark);
  }
  g.box(0, 0.62, 0.18, 0.05, 0.32, 0.05, dark); // mast
  g.cyl(0, 0.8, 0.18, 0.07, 0.08, 14, C(40, 44, 52));
  g.cyl(0, 0.8, 0.18, 0.072, 0.02, 14, C(80, 230, 255));
  g.box(0.12, 0.5, 0.4, 0.07, 0.05, 0.04, C(20, 20, 24));
  g.box(-0.12, 0.5, 0.4, 0.07, 0.05, 0.04, C(20, 20, 24));
  return g.array();
}
function coniferGeo() {
  const g = new Geo();
  g.cyl(0, 0.12, 0, 0.035, 0.24, 6, C(92, 64, 44));
  g.cone(0, 0.16, 0, 0.26, 0.42, 7, C(52, 92, 58), 1);
  g.cone(0, 0.42, 0, 0.2, 0.36, 7, C(58, 102, 62), 1);
  g.cone(0, 0.66, 0, 0.13, 0.34, 7, C(66, 112, 68), 1);
  return g.array();
}
function broadleafGeo() {
  const g = new Geo();
  g.cyl(0, 0.2, 0, 0.04, 0.4, 6, C(100, 72, 50));
  const r = mulberry32(7);
  g.ico(0, 0.62, 0, 0.3, C(88, 132, 64), 1, 0.18, r, 1, 0.9);
  g.ico(0.12, 0.52, 0.08, 0.2, C(80, 124, 58), 1, 0.2, r, 1);
  g.ico(-0.12, 0.55, -0.06, 0.2, C(96, 140, 70), 1, 0.2, r, 1);
  return g.array();
}
function rockGeo() { return new Geo().ico(0, 0, 0, 1, C(150, 146, 138), 1, 0.28, mulberry32(3), 1).array(); }
function pvGeo() {
  const g = new Geo();
  g.box(0, 0, 0, 1, 0.05, 1, C(26, 44, 86));
  // cell grid strips (slightly raised, lighter) to read as modules
  for (let i = 1; i < 8; i++) g.box(-0.5 + i / 8, 0.027, 0, 0.004, 0.004, 1, C(150, 165, 190));
  g.box(0, 0.027, 0, 1, 0.004, 0.006, C(150, 165, 190));
  g.box(0, -0.02, 0.5, 1, 0.03, 0.02, C(180, 186, 196));
  g.box(0, -0.02, -0.5, 1, 0.03, 0.02, C(180, 186, 196));
  return g.array();
}
function postGeo() { return new Geo().box(0, 0.5, 0, 1, 1, 1, C(150, 156, 166)).array(); }
function pyramidGeo() {
  const g = new Geo();
  const a = [0, 0, 0], p = [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]];
  for (let i = 0; i < 4; i++) g.tri(a, p[(i + 1) % 4], p[i], C(255, 255, 255), 1);
  return g.array();
}
function beamGeo() { return new Geo().cyl(0, 0.5, 0, 1, 1, 14, C(255, 255, 255), 1, 'y', 0.25).array(); }
function ringGeo() { return new Geo().ring(0.78, 1.0, 40, C(255, 255, 255), 1).array(); }
function discGeo() { return new Geo().disc(1, 28, C(255, 255, 255), 1).array(); }
function padGeo() {
  const g = new Geo();
  g.cyl(0, 0.05, 0, 1, 0.1, 32, C(60, 64, 72));
  g.with({t: [0, 0.101, 0]}, () => {
    g.ring(0.82, 0.9, 40, C(250, 250, 250), 0);
    g.box(-0.25, 0, 0, 0.09, 0.004, 0.6, C(250, 250, 250));
    g.box(0.25, 0, 0, 0.09, 0.004, 0.6, C(250, 250, 250));
    g.box(0, 0, 0, 0.5, 0.004, 0.09, C(250, 250, 250));
  });
  return g.array();
}
function stationGeo() {
  const g = new Geo();
  g.box(0, 0.6, 0, 2.4, 1.2, 1.4, C(220, 224, 230));
  g.box(0, 1.24, 0, 2.5, 0.08, 1.5, C(70, 76, 88));
  g.box(0.6, 1.9, 0.2, 0.06, 1.3, 0.06, C(70, 76, 88));
  g.cyl(0.6, 2.6, 0.2, 0.25, 0.04, 12, C(240, 240, 245));
  g.box(-0.5, 0.7, 0.71, 0.9, 0.5, 0.02, C(40, 60, 90));
  return g.array();
}

// ------------------------------------------------------------------ renderer
const INST_FLOATS = 20;

export class Renderer {
  constructor(canvas, hud) {
    this.canvas = canvas;
    this.hud = hud;
    this.hctx = hud.getContext('2d');
    const gl = canvas.getContext('webgl2', {antialias: true, preserveDrawingBuffer: true, alpha: false});
    if (!gl) throw new Error('WebGL2 nie jest dostępny w tej przeglądarce.');
    this.gl = gl;
    this.pTerrain = program(gl, TERRAIN_VS, TERRAIN_FS);
    this.pSolid = program(gl, SOLID_VS, SOLID_FS);
    this.pLine = program(gl, LINE_VS, LINE_FS);
    this.pSky = program(gl, SKY_VS, SKY_FS);
    this.pWater = program(gl, WATER_VS, WATER_FS);
    this.skyVao = gl.createVertexArray();
    this.meshes = {};
    const add = (name, arr) => { this.meshes[name] = this._mesh(arr); };
    add('drone', droneGeo()); add('blade', bladeGeo()); add('rotorDisc', rotorDiscGeo());
    add('rover', roverGeo()); add('conifer', coniferGeo()); add('broadleaf', broadleafGeo());
    add('rock', rockGeo()); add('pv', pvGeo()); add('post', postGeo()); add('pyramid', pyramidGeo());
    add('beam', beamGeo()); add('ring', ringGeo()); add('disc', discGeo()); add('pad', padGeo()); add('station', stationGeo());

    this.cam = {yaw: -0.75, pitch: 0.62, dist: 500, target: [0, 0, 0], fov: 45 * Math.PI / 180};
    this.camGoal = null;
    this.opts = {
      mode: 0, contours: false, grid: false, scan: true, paths: true, frusta: true, labels: true,
      modelScale: 7, sunAz: 205, sunEl: 38, exposure: 1.0, follow: null,
    };
    this.world = null;
    this.time = 0;
    this.clock = 0;
    this._lastFrame = performance.now();
  }

  _mesh(arr) {
    const gl = this.gl;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 40, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 40, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 40, 24);
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, ib);
    for (let i = 0; i < 5; i++) {
      gl.enableVertexAttribArray(3 + i);
      gl.vertexAttribPointer(3 + i, 4, gl.FLOAT, false, INST_FLOATS * 4, i * 16);
      gl.vertexAttribDivisor(3 + i, 1);
    }
    gl.bindVertexArray(null);
    return {vao, ib, count: arr.length / 10, cap: 0, data: new Float32Array(0), n: 0};
  }

  _inst(name, list, fill) {
    // list length -> fills instance buffer using fill(i, out, off)
    const m = this.meshes[name];
    const need = list * INST_FLOATS;
    if (m.data.length < need) m.data = new Float32Array(Math.max(need, m.data.length * 2, INST_FLOATS * 4));
    for (let i = 0; i < list; i++) fill(i, m.data, i * INST_FLOATS);
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, m.ib);
    if (m.cap < need) { gl.bufferData(gl.ARRAY_BUFFER, m.data, gl.DYNAMIC_DRAW); m.cap = m.data.length; }
    else gl.bufferSubData(gl.ARRAY_BUFFER, 0, m.data, 0, need);
    m.n = list;
  }

  _draw(name, {unlit = 0, alpha = 1} = {}) {
    const m = this.meshes[name];
    if (!m.n) return;
    const gl = this.gl;
    gl.uniform1f(this.pSolid.u.uUnlit, unlit);
    gl.uniform1f(this.pSolid.u.uAlpha, alpha);
    gl.bindVertexArray(m.vao);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, m.count, m.n);
  }

  // ---------------------------------------------------------- world upload
  setWorld(world) {
    const gl = this.gl;
    this.world = world;
    const {n, size, cell, elev, normals, classes} = world;
    const half = size / 2;
    const sun = this.sunDir();

    // sun shadows (soft) + cavity AO
    const shadow = new Float32Array(n * n).fill(1);
    const tanEl = Math.tan(this.opts.sunEl * Math.PI / 180);
    const sdx = sun[0], sdz = sun[2];
    const sl = Math.hypot(sdx, sdz) || 1;
    const stepX = sdx / sl, stepZ = sdz / sl;
    const maxSteps = Math.min(n * 1.5, 220);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const h0 = elev[j * n + i] + 0.05;
        let s = 1;
        for (let q = 1; q < maxSteps; q++) {
          const fi = i + stepX * q, fj = j + stepZ * q;
          if (fi < 0 || fj < 0 || fi > n - 1 || fj > n - 1) break;
          const ii = Math.round(fi), jj = Math.round(fj);
          const rayH = h0 + tanEl * q * cell;
          const th = elev[jj * n + ii];
          if (th > rayH + 6) { s = 0; break; }
          const d = (rayH - th) / (q * cell * 0.06 + 0.4);
          if (d < s) s = Math.max(0, d);
          if (rayH > world.maxElev) break;
        }
        shadow[j * n + i] = s;
      }
    }
    // object shadows stamped into the terrain
    const offK = 1 / Math.max(tanEl, 0.2);
    const stamp = (x, z, r, strength) => {
      const ci = Math.round((x + half) / cell), cj = Math.round((z + half) / cell);
      const rc = Math.ceil(r / cell);
      for (let dj = -rc; dj <= rc; dj++) for (let di = -rc; di <= rc; di++) {
        const ii = ci + di, jj = cj + dj;
        if (ii < 0 || jj < 0 || ii >= n || jj >= n) continue;
        const d = Math.hypot(di * cell, dj * cell) / r;
        if (d > 1) continue;
        const k = jj * n + ii;
        shadow[k] = Math.min(shadow[k], 1 - strength * (1 - d * d));
      }
    };
    for (const o of world.objects) {
      if (o.type === 'conifer' || o.type === 'broadleaf') {
        const off = o.s * 0.45 * offK;
        stamp(o.x - stepX * off, o.z - stepZ * off, o.s * (o.type === 'conifer' ? 0.26 : 0.34) * Math.max(1, offK * 0.6), 0.75);
      } else if (o.type === 'rock') {
        stamp(o.x - stepX * o.s * 0.4, o.z - stepZ * o.s * 0.4, o.s * 1.2, 0.5);
      } else if (o.type === 'pv') {
        for (let t = -0.5; t <= 0.5; t += 0.08) stamp(o.x + t * o.len - stepX * 1.2 * offK, o.z - stepZ * 1.2 * offK, o.depth * 0.42, 0.6);
      }
    }
    let ao = new Float32Array(n * n);
    {
      const R = Math.max(2, Math.round(6 / cell));
      // box blur via summed area table
      const S = new Float64Array((n + 1) * (n + 1));
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) S[(j + 1) * (n + 1) + i + 1] = elev[j * n + i] + S[j * (n + 1) + i + 1] + S[(j + 1) * (n + 1) + i] - S[j * (n + 1) + i];
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        const i0 = Math.max(0, i - R), i1 = Math.min(n - 1, i + R), j0 = Math.max(0, j - R), j1 = Math.min(n - 1, j + R);
        const area = (i1 - i0 + 1) * (j1 - j0 + 1);
        const sum = S[(j1 + 1) * (n + 1) + i1 + 1] - S[j0 * (n + 1) + i1 + 1] - S[(j1 + 1) * (n + 1) + i0] + S[j0 * (n + 1) + i0];
        const cav = sum / area - elev[j * n + i];
        ao[j * n + i] = Math.max(0.45, Math.min(1.1, 1 - cav * 0.12));
      }
    }

    // albedo
    const rng = mulberry32(world.seed ^ 0xbeef);
    const nz = makeSimplex2D(rng), nz2 = makeSimplex2D(rng);
    const hspan = world.maxElev - world.minElev || 1;
    const V = 15;
    const data = new Float32Array(n * n * V);
    const scan = world.scanTime;
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const k = j * n + i, o = k * V;
        const x = i * cell - half, z = j * cell - half, y = elev[k];
        const v1 = nz(x * 0.035, z * 0.035) * 0.5 + 0.5;
        const v2 = nz2(x * 0.18, z * 0.18) * 0.5 + 0.5;
        const m = world.moisture[k], s = world.slope[k], hn = (y - world.minElev) / hspan;
        let a;
        switch (classes[k]) {
          case CLASS.VEG: a = mixc(mixc([0.36, 0.47, 0.2], [0.22, 0.38, 0.16], m), [0.45, 0.5, 0.24], v1 * 0.45); a = mixc(a, [0.3, 0.42, 0.18], v2 * 0.3); break;
          case CLASS.ROCK: a = mixc([0.5, 0.48, 0.45], [0.38, 0.37, 0.36], v2); a = mixc(a, [0.56, 0.5, 0.42], v1 * 0.3); break;
          case CLASS.WATER: a = mixc([0.55, 0.5, 0.38], [0.36, 0.34, 0.28], v2); break;
          case CLASS.SAND: a = mixc([0.82, 0.75, 0.57], [0.74, 0.66, 0.5], v2); break;
          default: a = mixc([0.55, 0.43, 0.3], [0.44, 0.34, 0.24], v2); a = mixc(a, [0.52, 0.48, 0.32], v1 * 0.35);
        }
        if (world.preset === 'mountains') {
          const snow = smoothstep(0.66, 0.82, hn + (v1 - 0.5) * 0.12) * (1 - smoothstep(38, 55, s));
          a = mixc(a, [0.93, 0.95, 0.98], snow);
        }
        if (world.preset === 'pv_farm' && classes[k] !== CLASS.WATER) {
          // gravel service roads
          const xr = Math.abs(x), zr = Math.abs(z);
          if ((xr < 3.2 && zr < half * 0.62) || (zr < 3.2 && xr < half * 0.7)) a = mixc([0.62, 0.6, 0.56], [0.52, 0.5, 0.47], v2);
        }
        const sem = SEMANTIC_RGB[classes[k]];
        data[o] = x; data[o + 1] = y; data[o + 2] = z;
        data[o + 3] = normals[k * 3]; data[o + 4] = normals[k * 3 + 1]; data[o + 5] = normals[k * 3 + 2];
        data[o + 6] = a[0]; data[o + 7] = a[1]; data[o + 8] = a[2];
        data[o + 9] = sem[0] / 255; data[o + 10] = sem[1] / 255; data[o + 11] = sem[2] / 255;
        data[o + 12] = shadow[k]; data[o + 13] = ao[k];
        data[o + 14] = scan ? scan[k] : 0;
      }
    }
    const idx = new Uint32Array((n - 1) * (n - 1) * 6);
    let q = 0;
    for (let j = 0; j < n - 1; j++) for (let i = 0; i < n - 1; i++) {
      const a = j * n + i, b = a + 1, c = a + n, d = c + 1;
      idx[q++] = a; idx[q++] = c; idx[q++] = b; idx[q++] = b; idx[q++] = c; idx[q++] = d;
    }
    if (this.terrain) { gl.deleteVertexArray(this.terrain.vao); gl.deleteBuffer(this.terrain.vb); gl.deleteBuffer(this.terrain.eb); }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    const st = V * 4;
    [[0, 3, 0], [1, 3, 12], [2, 3, 24], [3, 3, 36], [4, 2, 48], [5, 1, 56]].forEach(([l, s, off]) => {
      gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, s, gl.FLOAT, false, st, off);
    });
    const eb = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, eb);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    this.terrain = {vao, vb, eb, count: idx.length};

    // pedestal walls (as a solid mesh with one identity instance)
    const bottom = world.minElev - Math.max(6, world.heightM * 0.22);
    this.bottom = bottom;
    const ped = new Geo();
    const top = [0.42, 0.32, 0.23], bot = [0.16, 0.12, 0.1];
    const strata = y => { const t = (y - bottom) / ((world.maxElev - bottom) || 1); const band = 0.9 + 0.1 * Math.sin(y * 1.3); return mixc(bot, top, t).map(c => c * band); };
    const edge = (pts) => {
      for (let s = 0; s < pts.length - 1; s++) {
        const [ax, az] = pts[s], [bx, bz] = pts[s + 1];
        const ay = heightAt(world, ax, az), by = heightAt(world, bx, bz);
        ped.tri([ax, bottom, az], [bx, by, bz], [ax, ay, az], [strata(bottom), strata(by), strata(ay)]);
        ped.tri([ax, bottom, az], [bx, bottom, bz], [bx, by, bz], [strata(bottom), strata(bottom), strata(by)]);
      }
    };
    const line = (x0, z0, x1, z1) => { const pts = []; for (let i = 0; i < n; i++) { const t = i / (n - 1); pts.push([x0 + (x1 - x0) * t, z0 + (z1 - z0) * t]); } return pts; };
    edge(line(-half, half, half, half));
    edge(line(half, half, half, -half));
    edge(line(half, -half, -half, -half));
    edge(line(-half, -half, -half, half));
    ped.quad([-half, bottom, -half], [half, bottom, -half], [half, bottom, half], [-half, bottom, half], bot);
    if (this.meshes.pedestal) gl.deleteVertexArray(this.meshes.pedestal.vao);
    this.meshes.pedestal = this._mesh(ped.array());
    this._inst('pedestal', 1, (i, o, off) => writeTRS(o, off, 0, 0, 0, 0, 0, 0, 1, 1, 1));
    for (let k = 16; k < 20; k++) this.meshes.pedestal.data[k] = 1;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshes.pedestal.ib);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.meshes.pedestal.data, 0, INST_FLOATS);

    // water volume
    if (this.water) { gl.deleteVertexArray(this.water.vao); }
    this.water = null;
    if (world.waterLevel !== null) {
      const wl = world.waterLevel;
      const w = [];
      const pushQ = (a, b, c, d, nn) => { for (const p of [a, b, c, a, c, d]) w.push(...p, ...nn); };
      pushQ([-half, wl, -half], [-half, wl, half], [half, wl, half], [half, wl, -half], [0, 1, 0]);
      const sideEdge = (x0, z0, x1, z1, nn) => {
        const K = n - 1;
        for (let i = 0; i < K; i++) {
          const ax = x0 + (x1 - x0) * i / K, az = z0 + (z1 - z0) * i / K;
          const bx = x0 + (x1 - x0) * (i + 1) / K, bz = z0 + (z1 - z0) * (i + 1) / K;
          const ha = heightAt(world, ax, az), hb = heightAt(world, bx, bz);
          if (ha >= wl && hb >= wl) continue;
          pushQ([ax, Math.min(ha, wl), az], [bx, Math.min(hb, wl), bz], [bx, wl, bz], [ax, wl, az], nn);
        }
      };
      sideEdge(-half, half, half, half, [0, 0, 1]);
      sideEdge(half, -half, -half, -half, [0, 0, -1]);
      sideEdge(half, half, half, -half, [1, 0, 0]);
      sideEdge(-half, -half, -half, half, [-1, 0, 0]);
      const vao2 = gl.createVertexArray();
      gl.bindVertexArray(vao2);
      const b2 = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b2);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(w), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
      gl.bindVertexArray(null);
      this.water = {vao: vao2, count: w.length / 6};
    }
    if (this.heightTex) gl.deleteTexture(this.heightTex);
    this.heightTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.heightTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, n, n, 0, gl.RED, gl.FLOAT, elev);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);

    // static instances
    const byType = t => world.objects.filter(o => o.type === t);
    const con = byType('conifer'), brd = byType('broadleaf'), rocks = byType('rock'), pv = byType('pv');
    const treeTint = (o, out, off) => { const v = 0.82 + o.tint * 0.3; out[off + 16] = v * (0.95 + o.tint * 0.1); out[off + 17] = v; out[off + 18] = v * (0.9 - o.tint * 0.1); out[off + 19] = 1; };
    this._inst('conifer', con.length, (i, o, off) => { const t = con[i]; writeTRS(o, off, t.x, t.y, t.z, t.rot, 0, 0, t.s, t.s, t.s); treeTint(t, o, off); });
    this._inst('broadleaf', brd.length, (i, o, off) => { const t = brd[i]; writeTRS(o, off, t.x, t.y, t.z, t.rot, 0, 0, t.s * 1.1, t.s, t.s * 1.1); treeTint(t, o, off); });
    this._inst('rock', rocks.length, (i, o, off) => {
      const t = rocks[i]; writeTRS(o, off, t.x, t.y, t.z, t.rot, (t.tint - 0.5) * 0.4, 0, t.s * 1.2, t.s * t.squash, t.s);
      const v = 0.75 + t.tint * 0.35; o[off + 16] = v; o[off + 17] = v * 0.98; o[off + 18] = v * 0.95; o[off + 19] = 1;
    });
    this._inst('pv', pv.length, (i, o, off) => { const t = pv[i]; writeTRS(o, off, t.x, t.y, t.z, 0, t.tilt, 0, t.len, 1, t.depth); o[off + 16] = o[off + 17] = o[off + 18] = o[off + 19] = 1; });
    const posts = [];
    for (const t of pv) for (const f of [-0.42, 0, 0.42]) posts.push({x: t.x + f * t.len, z: t.z, top: t.y});
    this._inst('post', posts.length, (i, o, off) => {
      const p = posts[i]; const g = heightAt(world, p.x, p.z);
      writeTRS(o, off, p.x, g, p.z, 0, 0, 0, 0.12, p.top - g, 0.12); o[off + 16] = o[off + 17] = o[off + 18] = o[off + 19] = 1;
    });
    const b = world.base;
    const nU = world.agents.filter(a => a.kind === 'uav').length;
    const pads = [];
    for (let a = 0; a < nU; a++) pads.push([b.x + (a - (nU - 1) / 2) * 6, b.z]);
    this._inst('pad', pads.length, (i, o, off) => {
      const [x, z] = pads[i]; writeTRS(o, off, x, heightAt(world, x, z) - 0.05, z, 0, 0, 0, 2.4, 3, 2.4);
      const c = hex(AGENT_COLORS[i % AGENT_COLORS.length]); o[off + 16] = c[0]; o[off + 17] = c[1]; o[off + 18] = c[2]; o[off + 19] = 1;
    });
    this._inst('station', 1, (i, o, off) => {
      const x = b.x, z = b.z - 9; writeTRS(o, off, x, heightAt(world, x, z) - 0.1, z, 0.3, 0, 0, 1.6, 1.6, 1.6);
      o[off + 16] = o[off + 17] = o[off + 18] = o[off + 19] = 1;
    });

    // paths: planned polylines + flown ribbons
    if (this.paths) for (const p of this.paths) { gl.deleteVertexArray(p.lineVao); gl.deleteVertexArray(p.ribVao); }
    this.paths = world.agents.map((a, ai) => {
      const s = a.samples;
      const line = new Float32Array(s.length * 3);
      s.forEach((p, i) => { line[i * 3] = p.x; line[i * 3 + 1] = p.y + (a.kind === 'ugv' ? 0.3 : 0); line[i * 3 + 2] = p.z; });
      const lineVao = gl.createVertexArray();
      gl.bindVertexArray(lineVao);
      const lb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, lb); gl.bufferData(gl.ARRAY_BUFFER, line, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
      const rib = new Float32Array(s.length * 6);
      let px = 1, pz = 0;
      const w = (a.kind === 'ugv' ? 0.11 : 0.13) * this.opts.modelScale;
      for (let i = 0; i < s.length; i++) {
        const j0 = Math.max(0, i - 1), j1 = Math.min(s.length - 1, i + 1);
        const dx = s[j1].x - s[j0].x, dz = s[j1].z - s[j0].z;
        const l = Math.hypot(dx, dz);
        if (l > 1e-3) { px = -dz / l; pz = dx / l; }
        const y = s[i].y + (a.kind === 'ugv' ? 0.15 : 0);
        rib.set([s[i].x + px * w, y, s[i].z + pz * w, s[i].x - px * w, y, s[i].z - pz * w], i * 6);
      }
      const ribVao = gl.createVertexArray();
      gl.bindVertexArray(ribVao);
      const rb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, rb); gl.bufferData(gl.ARRAY_BUFFER, rib, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
      gl.bindVertexArray(null);
      return {lineVao, ribVao, count: s.length, color: hex(AGENT_COLORS[ai % AGENT_COLORS.length])};
    });
    // tether (dynamic 2-pt lines)
    if (!this.dynLine) {
      this.dynLine = {vao: gl.createVertexArray(), buf: gl.createBuffer()};
      gl.bindVertexArray(this.dynLine.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.dynLine.buf);
      gl.bufferData(gl.ARRAY_BUFFER, 4096 * 12, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
      gl.bindVertexArray(null);
    }
  }

  sunDir() {
    const az = this.opts.sunAz * Math.PI / 180, el = this.opts.sunEl * Math.PI / 180;
    return [Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az)];
  }

  frameWorld() {
    if (!this.world) return;
    const w = this.world;
    this.cam.target = [0, (w.minElev + w.maxElev) * 0.35, 0];
    this.cam.dist = w.size * 1.35;
    this.cam.pitch = 0.62;
  }

  // ---------------------------------------------------------- frame
  render(t, dtReal) {
    const gl = this.gl, w = this.world;
    this.clock += dtReal;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.round(this.canvas.clientWidth * dpr), ch = Math.round(this.canvas.clientHeight * dpr);
    if (this.canvas.width !== cw || this.canvas.height !== ch) { this.canvas.width = cw; this.canvas.height = ch; }
    if (this.hud.width !== cw || this.hud.height !== ch) { this.hud.width = cw; this.hud.height = ch; }
    gl.viewport(0, 0, cw, ch);
    if (!w) { gl.clearColor(0.05, 0.07, 0.1, 1); gl.clear(gl.COLOR_BUFFER_BIT); return; }

    // states
    const states = w.agents.map(a => ({a, s: agentStateAt(a, t)}));
    this.states = states;

    // follow camera
    const cam = this.cam;
    if (this.opts.follow !== null && states[this.opts.follow]) {
      const s = states[this.opts.follow].s;
      const k = 1 - Math.exp(-dtReal * 4);
      cam.target = cam.target.map((v, i) => v + ([s.x, s.y, s.z][i] - v) * k);
    }
    const cp = Math.cos(cam.pitch);
    const eye = [cam.target[0] + cam.dist * cp * Math.sin(cam.yaw), cam.target[1] + cam.dist * Math.sin(cam.pitch), cam.target[2] + cam.dist * cp * Math.cos(cam.yaw)];
    const groundAtEye = heightAt(w, eye[0], eye[2]) + 2;
    if (eye[1] < groundAtEye && Math.abs(eye[0]) < w.size / 2 && Math.abs(eye[2]) < w.size / 2) eye[1] = groundAtEye;
    const near = Math.max(0.2, cam.dist * 0.004), far = cam.dist * 6 + w.size * 4;
    const proj = M.persp(cam.fov, cw / ch, near, far);
    const view = M.lookAt(eye, cam.target, [0, 1, 0]);
    const vp = M.mul(proj, view);
    this.vp = vp; this.eye = eye;

    const sun = this.sunDir();
    const elev = this.opts.sunEl / 90;
    const sunCol = mixc([1.0, 0.62, 0.38], [1.0, 0.94, 0.86], Math.min(1, elev * 2.2));
    const skyCol = [0.3, 0.5, 0.85].map(c => c * 0.62);
    const groundCol = [0.22, 0.2, 0.17];
    const fogCol = mixc([0.8, 0.64, 0.55], [0.6, 0.74, 0.9], Math.min(1, elev * 2)).map(c => Math.pow(c, 2.2));
    const zenith = [0.05, 0.16, 0.48];
    const fogDen = 1 / (w.size * 4.8);

    const setCommon = prog => {
      const u = prog.u;
      gl.uniformMatrix4fv(u.uVP, false, vp);
      if (u.uSun) gl.uniform3fv(u.uSun, sun);
      if (u.uSunCol) gl.uniform3fv(u.uSunCol, sunCol);
      if (u.uSkyCol) gl.uniform3fv(u.uSkyCol, skyCol);
      if (u.uGroundCol) gl.uniform3fv(u.uGroundCol, groundCol);
      if (u.uCam) gl.uniform3fv(u.uCam, eye);
      if (u.uFogCol) gl.uniform3fv(u.uFogCol, fogCol);
      if (u.uFogDen) gl.uniform1f(u.uFogDen, fogDen);
      if (u.uExposure) gl.uniform1f(u.uExposure, this.opts.exposure);
    };

    // sky
    gl.disable(gl.DEPTH_TEST); gl.depthMask(false); gl.disable(gl.BLEND);
    gl.useProgram(this.pSky.p);
    gl.uniformMatrix4fv(this.pSky.u.uInvVP, false, M.inv(vp));
    gl.uniform3fv(this.pSky.u.uCam, eye); gl.uniform3fv(this.pSky.u.uSun, sun);
    gl.uniform3fv(this.pSky.u.uZenith, zenith); gl.uniform3fv(this.pSky.u.uHorizon, fogCol.map(c => c * 1.05));
    gl.uniform3fv(this.pSky.u.uFogCol, fogCol.map(c => c * 0.55)); gl.uniform1f(this.pSky.u.uExposure, this.opts.exposure);
    gl.bindVertexArray(this.skyVao); gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.depthFunc(gl.LEQUAL);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK);

    // terrain
    const pt = this.pTerrain;
    gl.useProgram(pt.p); setCommon(pt);
    gl.uniform1i(pt.u.uMode, this.opts.mode);
    gl.uniform1f(pt.u.uHmin, w.minElev); gl.uniform1f(pt.u.uHmax, w.maxElev);
    gl.uniform1f(pt.u.uWater, w.waterLevel ?? -1e9);
    gl.uniform1i(pt.u.uContours, this.opts.contours ? 1 : 0);
    gl.uniform1i(pt.u.uGrid, this.opts.grid ? 1 : 0);
    gl.uniform1i(pt.u.uScan, this.opts.scan && t > 0 ? 1 : 0);
    gl.uniform1f(pt.u.uTime, t);
    gl.uniform1f(pt.u.uGridStep, niceStep(w.size / 12));
    gl.uniform1f(pt.u.uContourStep, niceStep(w.heightM / 18));
    gl.bindVertexArray(this.terrain.vao);
    gl.drawElements(gl.TRIANGLES, this.terrain.count, gl.UNSIGNED_INT, 0);

    // solids
    const ps = this.pSolid;
    gl.useProgram(ps.p); setCommon(ps);
    gl.disable(gl.CULL_FACE);
    this._draw('pedestal');
    this._draw('conifer'); this._draw('broadleaf'); this._draw('rock');
    this._draw('pv'); this._draw('post'); this._draw('pad'); this._draw('station');

    // dynamic: agents
    const S = this.opts.modelScale;
    const uav = states.filter(x => x.a.kind === 'uav');
    const ugv = states.filter(x => x.a.kind === 'ugv');
    const colOf = st => hex(AGENT_COLORS[w.agents.indexOf(st.a) % AGENT_COLORS.length]);
    const tilt = st => {
      const sp = st.s.speed || 0;
      const moving = st.s.phase !== 'inspect' && st.s.phase !== 'loiter' && st.s.phase !== 'landed' && st.s.phase !== 'idle';
      return moving ? Math.min(0.32, sp / 40) : 0;
    };
    this._inst('drone', uav.length, (i, o, off) => {
      const st = uav[i], s = st.s, c = colOf(st);
      writeTRS(o, off, s.x, s.y + 0.09 * S, s.z, s.heading, tilt(st), 0, S, S, S);
      o[off + 16] = c[0]; o[off + 17] = c[1]; o[off + 18] = c[2]; o[off + 19] = 1;
    });
    // rotors
    const spinning = st => !['idle', 'landed'].includes(st.s.phase);
    const rotorPos = [];
    for (const st of uav) {
      const s = st.s;
      for (let k = 0; k < 4; k++) {
        const a = Math.PI / 4 + k * Math.PI / 2;
        // local offset rotated by heading, plus small pitch lift ignored
        const lx = Math.sin(a) * 0.32, lz = Math.cos(a) * 0.32;
        const ch_ = Math.cos(s.heading), sh_ = Math.sin(s.heading);
        const p = tilt(st);
        const wx = lx * ch_ + lz * Math.cos(p) * sh_, wz = -lx * sh_ + lz * Math.cos(p) * ch_;
        const wy = 0.14 - lz * Math.sin(p);
        const spin = spinning(st) ? this.clock * 38 * (k % 2 ? 1 : -1) : k * 0.7;
        rotorPos.push({x: s.x + wx * S, y: s.y + (wy + 0.09) * S, z: s.z + wz * S, spin, pitch: p, heading: s.heading, on: spinning(st)});
      }
    }
    this._draw('drone');
    // blades only drawn crisp when stopped; blurred disc when spinning
    const stopped = rotorPos.filter(r => !r.on);
    this._inst('blade', stopped.length, (i, o, off) => { const r = stopped[i]; writeTRS(o, off, r.x, r.y, r.z, r.spin, 0, 0, S, S, S); o[off + 16] = o[off + 17] = o[off + 18] = o[off + 19] = 1; });
    this._draw('blade');
    this._inst('rover', ugv.length, (i, o, off) => {
      const st = ugv[i], s = st.s, c = colOf(st);
      const L = 0.45 * S;
      const fx = Math.sin(s.heading), fz = Math.cos(s.heading);
      const hf = heightAt(w, s.x + fx * L, s.z + fz * L), hb = heightAt(w, s.x - fx * L, s.z - fz * L);
      const hl = heightAt(w, s.x - fz * L, s.z + fx * L), hr = heightAt(w, s.x + fz * L, s.z - fx * L);
      const pitch = -Math.atan2(hf - hb, 2 * L), roll = Math.atan2(hl - hr, 2 * L) * 0.8;
      const bump = st.s.phase === 'drive' ? Math.sin(this.clock * 18 + i) * 0.006 * S : 0;
      writeTRS(o, off, s.x, Math.max(s.y, (hf + hb) / 2) + bump, s.z, s.heading, pitch, roll, S * 1.1, S * 1.1, S * 1.1);
      o[off + 16] = c[0]; o[off + 17] = c[1]; o[off + 18] = c[2]; o[off + 19] = 1;
    });
    this._draw('rover');

    // --------------- translucent pass
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);

    // water
    if (this.water) {
      const pw = this.pWater;
      gl.useProgram(pw.p); setCommon(pw);
      gl.uniform1f(pw.u.uTime, this.clock);
      gl.uniform1f(pw.u.uSize, w.size); gl.uniform1f(pw.u.uN, w.n); gl.uniform1f(pw.u.uWater, w.waterLevel);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.heightTex); gl.uniform1i(pw.u.uHeight, 0);
      gl.bindVertexArray(this.water.vao); gl.drawArrays(gl.TRIANGLES, 0, this.water.count);
    }

    // paths
    if (this.opts.paths) {
      const pl = this.pLine;
      gl.useProgram(pl.p); gl.uniformMatrix4fv(pl.u.uVP, false, vp);
      states.forEach((st, ai) => {
        const p = this.paths[ai];
        const k = Math.min(p.count, st.s.idx + 1);
        gl.uniform4f(pl.u.uColor, p.color[0], p.color[1], p.color[2], 0.32);
        gl.bindVertexArray(p.lineVao);
        if (p.count - k + 1 > 1) gl.drawArrays(gl.LINE_STRIP, Math.max(0, k - 1), p.count - k + 1);
        gl.uniform4f(pl.u.uColor, Math.min(1, p.color[0] * 1.2), Math.min(1, p.color[1] * 1.2), Math.min(1, p.color[2] * 1.2), 0.85);
        gl.bindVertexArray(p.ribVao);
        if (k > 1) gl.drawArrays(gl.TRIANGLE_STRIP, 0, k * 2);
      });
      // drop tethers from UAVs to the ground
      const tv = new Float32Array(uav.length * 6);
      uav.forEach((st, i) => { const s = st.s; tv.set([s.x, s.y, s.z, s.x, heightAt(w, s.x, s.z), s.z], i * 6); });
      gl.bindBuffer(gl.ARRAY_BUFFER, this.dynLine.buf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, tv);
      gl.uniform4f(pl.u.uColor, 1, 1, 1, 0.28);
      gl.bindVertexArray(this.dynLine.vao); gl.drawArrays(gl.LINES, 0, uav.length * 2);
    }

    gl.useProgram(ps.p); setCommon(ps);
    // drone ground shadows
    const shadows = [...uav, ...ugv];
    this._inst('disc', shadows.length, (i, o, off) => {
      const s = shadows[i].s; const g = Math.max(heightAt(w, s.x, s.z), w.waterLevel ?? -1e9) + 0.08;
      const agl = Math.max(0, s.y - g);
      const r = S * (shadows[i].a.kind === 'uav' ? 0.38 : 0.55) * (1 + agl * 0.004);
      writeTRS(o, off, s.x, g, s.z, 0, 0, 0, r, 1, r);
      o[off + 16] = o[off + 17] = o[off + 18] = 0; o[off + 19] = Math.max(0.12, 0.45 - agl * 0.004);
    });
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    this._draw('disc', {unlit: 1});

    // rotor blur discs
    const spinR = rotorPos.filter(r => r.on);
    this._inst('rotorDisc', spinR.length, (i, o, off) => {
      const r = spinR[i]; writeTRS(o, off, r.x, r.y, r.z, r.heading, r.pitch, 0, S, S, S);
      o[off + 16] = 0.85; o[off + 17] = 0.9; o[off + 18] = 0.95; o[off + 19] = 0.22;
    });
    this._draw('rotorDisc', {unlit: 0.4});

    // hotspots (revealed after the overview decision)
    const hsVisible = t >= (w.decisionT ?? 0) - 0.01;
    const hs = hsVisible ? w.hotspots : [];
    const pulse = 0.5 + 0.5 * Math.sin(this.clock * 3);
    const hsColor = h => {
      const done = (h.assigned === 'ugv' ? h.groundT : h.visitT);
      if (done !== undefined && t >= done) return [0.2, 0.83, 0.6];
      return h.assigned === 'ugv' ? [0.98, 0.44, 0.52] : [0.98, 0.75, 0.15];
    };
    const hsR = Math.max(3, w.size * 0.012);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    this._inst('ring', hs.length * 2, (i, o, off) => {
      const h = hs[i >> 1]; const c = hsColor(h);
      const r = hsR * (i & 1 ? 1.0 + pulse * 0.6 : 0.6) * (0.8 + h.risk * 0.5);
      writeTRS(o, off, h.x, heightAt(w, h.x, h.z) + 0.25, h.z, 0, 0, 0, r, 1, r);
      o[off + 16] = c[0]; o[off + 17] = c[1]; o[off + 18] = c[2]; o[off + 19] = i & 1 ? 0.9 - pulse * 0.6 : 0.95;
    });
    this._draw('ring', {unlit: 1});
    this._inst('beam', hs.length, (i, o, off) => {
      const h = hs[i]; const c = hsColor(h);
      const hh = w.heightM * 0.4 + 15 + h.risk * 25;
      writeTRS(o, off, h.x, heightAt(w, h.x, h.z), h.z, 0, 0, 0, hsR * 0.12, hh, hsR * 0.12);
      o[off + 16] = c[0]; o[off + 17] = c[1]; o[off + 18] = c[2]; o[off + 19] = 0.2;
    });
    this._draw('beam', {unlit: 1});

    // sensor frusta / scan rings
    if (this.opts.frusta) {
      const fr = [];
      for (const st of uav) {
        const s = st.s; const c = colOf(st);
        const g = Math.max(heightAt(w, s.x, s.z), w.waterLevel ?? -1e9);
        const agl = s.y - g;
        if (s.phase === 'overview') {
          const half_ = w.footprint / 2;
          fr.push({x: s.x, y: s.y, z: s.z, yaw: s.heading, sx: half_, sy: agl, sz: half_ * 0.75, c, a: 0.14});
        } else if (s.phase === 'inspect' || s.phase === 'descend') {
          const r = Math.max(1.5, agl * Math.tan(25 * Math.PI / 180));
          fr.push({x: s.x, y: s.y, z: s.z, yaw: s.heading + this.clock * 0.6, sx: r, sy: agl, sz: r, c, a: 0.22});
        }
      }
      this._inst('pyramid', fr.length, (i, o, off) => {
        const f = fr[i]; writeTRS(o, off, f.x, f.y, f.z, f.yaw, 0, 0, f.sx, f.sy, f.sz);
        o[off + 16] = f.c[0]; o[off + 17] = f.c[1]; o[off + 18] = f.c[2]; o[off + 19] = f.a;
      });
      this._draw('pyramid', {unlit: 0.8});
      const lid = ugv.filter(st => st.s.phase === 'lidar_scan');
      this._inst('ring', lid.length * 3, (i, o, off) => {
        const st = lid[Math.floor(i / 3)], s = st.s;
        const ph = ((this.clock * 0.7 + (i % 3) / 3) % 1);
        const r = 2 + ph * 26;
        writeTRS(o, off, s.x, heightAt(w, s.x, s.z) + 0.4, s.z, 0, 0, 0, r, 1, r);
        o[off + 16] = 0.3; o[off + 17] = 0.9; o[off + 18] = 1; o[off + 19] = (1 - ph) * 0.7;
      });
      this._draw('ring', {unlit: 1});
    }

    gl.depthMask(true); gl.disable(gl.BLEND);
    this.drawHud(t, states, cw, ch, dpr);
  }

  project(x, y, z, cw, ch) {
    const m = this.vp;
    const cx = m[0] * x + m[4] * y + m[8] * z + m[12];
    const cy = m[1] * x + m[5] * y + m[9] * z + m[13];
    const cwv = m[3] * x + m[7] * y + m[11] * z + m[15];
    if (cwv <= 0.01) return null;
    return [(cx / cwv * 0.5 + 0.5) * cw, (1 - (cy / cwv * 0.5 + 0.5)) * ch, cwv];
  }

  drawHud(t, states, cw, ch, dpr) {
    const g = this.hctx;
    g.clearRect(0, 0, cw, ch);
    if (!this.opts.labels) return;
    const w = this.world;
    g.font = `${600} ${11 * dpr}px ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif`;
    g.textBaseline = 'middle';
    const PH = {
      idle: 'gotowy', arming: 'uzbrajanie', takeoff: 'start', transit: 'przelot', overview: 'skan przeglądowy',
      loiter: 'oczekiwanie', descend: 'zniżanie', inspect: 'inspekcja z bliska', climb: 'wznoszenie', rtb: 'powrót',
      landing: 'lądowanie', landed: 'wylądował', standby: 'w gotowości', drive: 'jazda', lidar_scan: 'skan LiDAR', parked: 'zaparkowany',
    };
    for (const st of states) {
      const s = st.s;
      const p = this.project(s.x, s.y + this.opts.modelScale * (st.a.kind === 'uav' ? 0.6 : 1.4), s.z, cw, ch);
      if (!p) continue;
      const col = AGENT_COLORS[w.agents.indexOf(st.a) % AGENT_COLORS.length];
      const agl = s.y - Math.max(heightAt(w, s.x, s.z), w.waterLevel ?? -1e9);
      const txt = `${st.a.id} · ${PH[s.phase] || s.phase}${st.a.kind === 'uav' && agl > 1 ? ` · ${agl.toFixed(0)} m AGL` : ''}`;
      const tw = g.measureText(txt).width;
      const pad = 6 * dpr, hgt = 18 * dpr;
      const x = p[0] - tw / 2 - pad, y = p[1] - hgt - 6 * dpr;
      g.fillStyle = 'rgba(10,14,22,0.72)';
      roundRect(g, x, y, tw + pad * 2, hgt, 5 * dpr); g.fill();
      g.fillStyle = col; g.fillRect(x, y + hgt - 2 * dpr, tw + pad * 2, 2 * dpr);
      g.fillStyle = '#e8eef6'; g.fillText(txt, x + pad, y + hgt / 2);
      g.strokeStyle = 'rgba(255,255,255,0.35)'; g.lineWidth = dpr;
      g.beginPath(); g.moveTo(p[0], y + hgt); g.lineTo(p[0], p[1] - 2 * dpr); g.stroke();
    }
    if (t >= (w.decisionT ?? 0) - 0.01) {
      g.font = `${600} ${10 * dpr}px ui-sans-serif, system-ui, sans-serif`;
      for (const h of w.hotspots) {
        const p = this.project(h.x, heightAt(w, h.x, h.z) + 3, h.z, cw, ch);
        if (!p || p[2] > w.size * 1.6) continue;
        const done = (h.assigned === 'ugv' ? h.groundT : h.visitT);
        const ok = done !== undefined && t >= done;
        const close = this.cam.dist < w.size * 0.7;
        const txt = close ? `#${h.id + 1} ${h.label} · ryzyko ${(h.risk * 100).toFixed(0)}%${h.assigned === 'ugv' ? ' · UGV' : ''}${ok ? ' ✓' : ''}` : `#${h.id + 1}${ok ? ' ✓' : ` · ${(h.risk * 100).toFixed(0)}%`}`;
        g.fillStyle = 'rgba(10,14,22,0.55)';
        const tw = g.measureText(txt).width;
        roundRect(g, p[0] + 8 * dpr, p[1] - 8 * dpr, tw + 10 * dpr, 16 * dpr, 4 * dpr); g.fill();
        g.fillStyle = ok ? '#6ee7b7' : (h.assigned === 'ugv' ? '#fda4af' : '#fcd34d');
        g.fillText(txt, p[0] + 13 * dpr, p[1]);
      }
    }
  }
}

function roundRect(g, x, y, w, h, r) {
  g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}
function mixc(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
function smoothstep(a, b, x) { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); }
function niceStep(x) { const p = Math.pow(10, Math.floor(Math.log10(x))); const f = x / p; return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p; }
