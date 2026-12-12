// CDI Workbench: interactive image view on a canvas, no interpolation (nearest neighbour), colour maps,
// value range and log scale, wheel zoom around the cursor, drag to pan, pixel read-out, overlays (masks) and their
// editing: brush add / remove, polygon add / remove, contour (drag the vertices of the mask's boundary polygons;
// double-click on an edge inserts a vertex), undo (Ctrl+Z).
'use strict';

const CMAPS = {};  // name -> Uint8Array(768), filled from /api/colormaps
// the colour maps offered, in this order: patterns and objects, and residuals (balanced around 0)
const CM_IMG = ['gray', 'bone', 'pink', 'hot', 'viridis', 'plasma', 'inferno', 'magma', 'cividis', 'jet', 'turbo', 'nipy_spectral'];
const CM_RES = ['RdBu_r', 'bwr', 'seismic', 'twilight_shifted'];

function b64ToF32(o) {  // float32, or the server's int16 asinh fixed point (b64q: half the size) -> Float32Array
  const b = atob(o.f32 ?? o.q16); const u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i);
  if (o.f32 != null) return new Float32Array(u.buffer);
  const q = new Int16Array(u.buffer), out = new Float32Array(q.length), k = o.ymax / 32766, sc = o.s;
  for (let i = 0; i < q.length; i++) out[i] = q[i] === -32768 ? NaN : sc * Math.sinh(q[i] * k);
  return out;
}
function b64ToU8(o) { const b = atob(o.u8); const u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; }
function u8ToB64(m, shape) { let s = ''; const ch = 0x8000; for (let i = 0; i < m.length; i += ch) s += String.fromCharCode.apply(null, m.subarray(i, i + ch)); return {shape, u8: btoa(s)}; }

function decodeBin(buf, headers) {  // the server's int16 asinh fixed point (X-Enc) -> Float32Array, NaN = masked
  const e = JSON.parse(headers.get('X-Enc') || '{}');
  if (e.enc !== 'asinh16') return new Float32Array(buf);
  const q = new Int16Array(buf), out = new Float32Array(q.length), k = e.ymax / 32766, sc = e.s;
  for (let i = 0; i < q.length; i++) out[i] = q[i] === -32768 ? NaN : sc * Math.sinh(q[i] * k);
  return out;
}
async function getBin(url, signal) {  // binary image data: {arr, w, h, meta}
  const r = await fetch(url, {signal});
  if (!r.ok) throw new Error((await r.text()).slice(0, 300));
  const sh = (r.headers.get('X-Shape') || '').split(',').map(Number);
  return {arr: decodeBin(await r.arrayBuffer(), r.headers), h: sh[0], w: sh[1], meta: JSON.parse(r.headers.get('X-Meta') || '{}')};
}

// the colour mapping on the GPU (WebGL2: the data as a float texture, the colour map as a lookup texture; one
// context shared by all views); the same rule as the canvas loop below, which stays the fallback
const GLMAP = (() => {
  let gl = null, cv = null, prog = null, dtex = null, ltex = null, U = {}, ok = null;
  const VS = `#version 300 es
in vec2 p; void main() { gl_Position = vec4(p, 0.0, 1.0); }`;
  const FS = `#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D data; uniform sampler2D lut; uniform float a, sc, vmin; uniform int lg, h;
out vec4 o;
void main() {
  ivec2 ij = ivec2(int(gl_FragCoord.x), h - 1 - int(gl_FragCoord.y));
  float x = texelFetch(data, ij, 0).r;
  if (isnan(x) || isinf(x) || !(abs(x) < 3.0e38)) { o = vec4(46.0, 46.0, 56.0, 255.0) / 255.0; return; }
  if (lg == 1) x = log(max(max(x, vmin), 1e-12)) / log(10.0);
  int k = int(clamp(floor((x - a) * sc + 0.5), 0.0, 255.0));
  o = vec4(texelFetch(lut, ivec2(k, 0), 0).rgb, 1.0);
}`;
  function init() {
    if (ok !== null) return ok;
    try {
      cv = document.createElement('canvas');
      gl = cv.getContext('webgl2', {preserveDrawingBuffer: true, antialias: false, premultipliedAlpha: false, alpha: false});
      if (!gl) return (ok = false);
      const sh = (t, src) => { const x = gl.createShader(t); gl.shaderSource(x, src); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x)); return x; };
      prog = gl.createProgram(); gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
      gl.useProgram(prog);
      const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      const lp = gl.getAttribLocation(prog, 'p'); gl.enableVertexAttribArray(lp); gl.vertexAttribPointer(lp, 2, gl.FLOAT, false, 0, 0);
      for (const n of ['data', 'lut', 'a', 'sc', 'vmin', 'lg', 'h']) U[n] = gl.getUniformLocation(prog, n);
      const mk = () => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v); return t; };
      dtex = mk(); ltex = mk();
      cv.addEventListener('webglcontextlost', () => { ok = false; });
      ok = true;
      ok = selfTest();  // a wrong rendering (e.g. a driver issue) turns the GPU path off
      if (!ok) console.warn('WebGL colour mapping off: its self-test differs from the canvas rendering');
    } catch (e) { console.warn('WebGL colour mapping off:', e); ok = false; }
    return ok;
  }
  // data (Float32Array w x h) -> the 2D canvas `off` (w x h); false if WebGL is not available
  function render(off, data, w, h, lut, a, sc, vmin, lg) {
    if (!init() || w * h !== data.length) return false;
    try {
      cv.width = w; cv.height = h; gl.viewport(0, 0, w, h);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, dtex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, w, h, 0, gl.RED, gl.FLOAT, data);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, ltex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB8, 256, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, lut);
      gl.uniform1i(U.data, 0); gl.uniform1i(U.lut, 1); gl.uniform1f(U.a, a); gl.uniform1f(U.sc, sc); gl.uniform1f(U.vmin, vmin);
      gl.uniform1i(U.lg, lg ? 1 : 0); gl.uniform1i(U.h, h);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      if (gl.getError() !== gl.NO_ERROR) return false;
      const c = off.getContext('2d'); c.clearRect(0, 0, w, h); c.drawImage(cv, 0, 0);
      return true;
    } catch (e) { console.warn('WebGL colour mapping failed:', e); ok = false; return false; }
  }
  function selfTest() {  // 7 x 5 values incl. NaN, linear and log, with a lookup table that encodes the index: GL vs JS
    const w = 7, h = 5, d = new Float32Array(w * h), lut = new Uint8Array(768), off = document.createElement('canvas');
    for (let i = 0; i < d.length; i++) d[i] = i === 9 ? NaN : (i * 37 % 29) * 3.5 + 0.25;
    for (let k = 0; k < 256; k++) { lut[3 * k] = k; lut[3 * k + 1] = 255 - k; lut[3 * k + 2] = (k * 7) & 255; }
    off.width = w; off.height = h;
    for (const lg of [false, true]) {
      const vmin = 0.5, vmax = 90, a = lg ? Math.log10(vmin) : vmin, b = lg ? Math.log10(vmax) : vmax, sc = 255 / (b - a);
      if (!render(off, d, w, h, lut, a, sc, vmin, lg)) return false;
      const px = off.getContext('2d').getImageData(0, 0, w, h).data;
      for (let i = 0; i < d.length; i++) {
        if (!Number.isFinite(d[i])) { if (px[4 * i] !== 46 || px[4 * i + 2] !== 56) return false; continue; }
        const x = lg ? Math.log10(Math.max(d[i], vmin, 1e-12)) : d[i], k = Math.max(0, Math.min(255, Math.round((x - a) * sc)));
        if (Math.abs(px[4 * i] - k) > 1 || Math.abs(px[4 * i + 1] - (255 - px[4 * i])) > 0) return false;
      }
    }
    return true;
  }
  return {render};
})();

function percentile(arr, ps, positiveOnly) {
  const v = [];
  const step = Math.max(1, Math.floor(arr.length / 30000));
  for (let i = 0; i < arr.length; i += step) { const x = arr[i]; if (Number.isFinite(x) && (!positiveOnly || x > 0)) v.push(x); }
  if (!v.length) return ps.map(() => (positiveOnly ? 1 : 0));
  v.sort((a, b) => a - b);
  return ps.map(p => v[Math.min(v.length - 1, Math.max(0, Math.round(p / 100 * (v.length - 1))))]);
}

function niceLin(a, b, n = 6) {  // about n round values in [a, b]
  const span = b - a; if (!(span > 0)) return [a];
  const st = 10 ** Math.floor(Math.log10(span / n)), m = [1, 2, 5, 10].find(x => span / (x * st) <= n) * st, out = [];
  for (let v = Math.ceil(a / m) * m; v <= b + 1e-9 * span; v += m) out.push(+v.toPrecision(12));
  return out;
}
function niceLog(a, b) {  // decades in [a, b] (log10 units); with 1, 2, 5 when they are few
  const out = []; for (let d = Math.ceil(a); d <= Math.floor(b); d++) out.push(d);
  if (out.length < 3) for (let d = Math.floor(a); d <= Math.ceil(b); d++) for (const k of [2, 5]) { const u = d + Math.log10(k); if (u > a && u < b) out.push(u); }
  return out.sort((x, y) => x - y);
}
function fmtNum(v) { const a = Math.abs(v); return a === 0 ? '0' : a >= 1e4 || a < 1e-2 ? v.toExponential(0) : +v.toPrecision(3) + ''; }

class ImageView {
  constructor(el, opts = {}) {
    this.el = el; this.opts = opts; this.listeners = {};
    this.data = null; this.w = 0; this.h = 0; this.ds = 1; this.W = 0; this.H = 0; this.userRange = false;
    this.cmap = opts.cmap || 'gray'; this.log = !!opts.log; this.vmin = 0; this.vmax = 1;
    this.overlays = {}; this.target = null; this.tool = 'pan'; this.brush = opts.brush || 1.5;
    this.undo = []; this.poly = []; this.contours = null; this.markers = [];
    this.s = 1; this.ox = 0; this.oy = 0; this.fitted = false;
    el.classList.add('iv');
    el.innerHTML = `<div class="iv-bar"><b class="iv-title"></b>
      <select class="iv-cmap"></select><label title="invert the colour map"><input type="checkbox" class="iv-inv"> invert</label><label><input type="checkbox" class="iv-log"> log</label>
      <label>min <input class="iv-vmin" size="7"></label><label>max <input class="iv-vmax" size="7"></label>
      <button class="b sm iv-auto" title="range from the data: the 0.5 and 99.7 percentiles (log scale: 5 and 99.9 of the positive values, at most 4 decades; residuals: ± the largest value)">auto</button>
      <button class="b sm iv-fit" title="fit the image to the view">fit</button>
      <canvas class="iv-cbar" width="90" height="10"></canvas><span class="iv-read"></span></div>
      <div class="iv-tools" style="display:none"></div>
      <div class="iv-body"><div class="iv-wrap"><canvas class="iv-c"></canvas>
        <button class="b sm iv-maxb" title="expand this view to the window, with a colour bar to drag the range (back: ✕ close)">⤢</button></div>
        <div class="iv-cbx" title="drag the top or bottom handle: max / min; drag between them: shift the range; double-click: auto"><canvas class="iv-cbv"></canvas></div></div>`;
    this.$ = (c) => el.querySelector(c);
    this.canvas = this.$('.iv-c'); this.ctx = this.canvas.getContext('2d');
    this.$('.iv-title').textContent = opts.title || '';
    this.$('.iv-wrap').style.height = (opts.height || 380) + 'px';
    const cs = this.$('.iv-cmap');
    this.setCmaps(opts.cmaps || CM_IMG, this.cmap);
    cs.onchange = () => { this.cmap = cs.value; this.render(); this.emit('view'); };
    this.invert = !!opts.invert; this.$('.iv-inv').checked = this.invert;
    this.$('.iv-inv').onchange = (e) => { this.invert = e.target.checked; this.render(); };
    this.symmetric = !!opts.symmetric;
    this.$('.iv-log').checked = this.log;
    this.$('.iv-log').onchange = (e) => { this.log = e.target.checked; this.autoRange(); this.render(); };
    this.$('.iv-vmin').onchange = (e) => { this.vmin = +e.target.value; if (this.symmetric) { this.vmax = -this.vmin; this.$('.iv-vmax').value = +this.vmax.toPrecision(3); } this.userRange = true; this.render(); };
    this.$('.iv-vmax').onchange = (e) => { this.vmax = +e.target.value; if (this.symmetric) { this.vmin = -this.vmax; this.$('.iv-vmin').value = +this.vmin.toPrecision(3); } this.userRange = true; this.render(); };  // residuals stay balanced
    this.$('.iv-auto').onclick = () => { this.userRange = false; this.autoRange(); this.render(); };
    this.$('.iv-fit').onclick = () => { this.fit(); this.draw(); this.emit('transform'); };
    this.$('.iv-maxb').onclick = () => this.toggleMax();
    this.bindCbar();
    this.off = document.createElement('canvas'); this.ovc = document.createElement('canvas');
    this.bindMouse();
    new ResizeObserver(() => { this.resize(); }).observe(this.$('.iv-wrap'));
  }
  on(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
  emit(ev, x) { (this.listeners[ev] || []).forEach(f => f(x)); }
  setTitle(t, warn) { const e = this.$('.iv-title'); e.textContent = t; e.classList.toggle('warn', !!warn); }
  setCmaps(list, cmap) {  // the offered colour maps and the chosen one
    const cs = this.$('.iv-cmap'); cs.innerHTML = list.filter(n => CMAPS[n]).map(n => `<option>${n}</option>`).join('');
    this.cmap = list.includes(cmap) ? cmap : list[0]; cs.value = this.cmap;
  }

  setData(arr, w, h, o = {}) {  // o.ds: the data are a ds x ds downsampled preview (shown at the full size)
    const ds = o.ds || 1, same = this.W === w * ds && this.H === h * ds;
    this.data = arr; this.w = w; this.h = h; this.ds = ds; this.W = w * ds; this.H = h * ds; this.hist = null;
    this.off.width = w; this.off.height = h; this.ovc.width = w; this.ovc.height = h;
    if (!this.userRange || !same) this.autoRange();
    if (!o.keepView || !same || !this.fitted) this.fit();
    this.preview = ds > 1;
    this.render();
  }
  autoRange() {
    if (!this.data) return;
    if (this.symmetric) {  // residuals: +- max |x| (white / the middle colour at 0)
      let m = 0; for (const x of this.data) if (Number.isFinite(x) && Math.abs(x) > m) m = Math.abs(x);
      this.vmin = -(m || 1); this.vmax = m || 1;
    } else if (this.log) { const [a, b] = percentile(this.data, [5, 99.9], true); this.vmin = Math.max(a, b * 1e-4); this.vmax = b; }
    else { const [a, b] = percentile(this.data, [0.5, 99.7], false); this.vmin = a; this.vmax = b > a ? b : a + 1e-9; }
    this.$('.iv-vmin').value = +this.vmin.toPrecision(3); this.$('.iv-vmax').value = +this.vmax.toPrecision(3);
  }
  resize() {
    const r = this.$('.iv-wrap').getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.max(10, Math.round(r.width * dpr)); this.canvas.height = Math.max(10, Math.round(r.height * dpr));
    this.canvas.style.width = r.width + 'px'; this.canvas.style.height = r.height + 'px';
    if (!this.moved) this.fit();  // a view not zoomed / panned follows its box (e.g. a tab shown later)
    this.draw();
  }
  fit() {
    if (!this.w) return;
    const cw = this.canvas.width, ch = this.canvas.height;
    this.s = Math.min(cw / this.W, ch / this.H); this.ox = (cw - this.s * this.W) / 2; this.oy = (ch - this.s * this.H) / 2;
    this.fitted = true; this.moved = false;
  }
  render() {  // data -> off-screen RGBA at data resolution
    if (!this.data) return;
    let lut = CMAPS[this.cmap] || CMAPS.gray, n = this.w * this.h;
    if (this.invert) { const r = new Uint8Array(768); for (let k = 0; k < 256; k++) { r[3 * k] = lut[3 * (255 - k)]; r[3 * k + 1] = lut[3 * (255 - k) + 1]; r[3 * k + 2] = lut[3 * (255 - k) + 2]; } lut = r; }
    this.lut = lut;
    const lg = this.log, a = lg ? Math.log10(Math.max(this.vmin, 1e-12)) : this.vmin;
    const b = lg ? Math.log10(Math.max(this.vmax, 1e-12)) : this.vmax, sc = 255 / ((b - a) || 1e-12);
    if (!GLMAP.render(this.off, this.data instanceof Float32Array ? this.data : Float32Array.from(this.data), this.w, this.h, lut, a, sc, this.vmin, lg)) this.renderCPU(lut, a, sc, lg, n);
    const cb = this.$('.iv-cbar').getContext('2d'), cbi = cb.createImageData(90, 10); lut = this.lut;
    for (let x = 0; x < 90; x++) { const k = Math.round(x / 89 * 255) * 3; for (let y = 0; y < 10; y++) { const j = 4 * (y * 90 + x); cbi.data[j] = lut[k]; cbi.data[j + 1] = lut[k + 1]; cbi.data[j + 2] = lut[k + 2]; cbi.data[j + 3] = 255; } }
    cb.putImageData(cbi, 0, 0);
    this.renderOverlays();
    this.drawCbar();
  }
  renderCPU(lut, a, sc, lg, n) {  // the fallback without WebGL
    const img = this.off.getContext('2d').createImageData(this.w, this.h), px = img.data;
    for (let i = 0; i < n; i++) {
      let x = this.data[i];
      if (!Number.isFinite(x)) { px[4 * i] = 46; px[4 * i + 1] = 46; px[4 * i + 2] = 56; px[4 * i + 3] = 255; continue; }
      if (lg) x = Math.log10(Math.max(x, this.vmin, 1e-12));
      const k = Math.max(0, Math.min(255, Math.round((x - a) * sc))) * 3;
      px[4 * i] = lut[k]; px[4 * i + 1] = lut[k + 1]; px[4 * i + 2] = lut[k + 2]; px[4 * i + 3] = 255;
    }
    this.off.getContext('2d').putImageData(img, 0, 0);
  }
  setOverlay(name, mask, o = {}) {
    if (mask === null) { delete this.overlays[name]; } else { this.overlays[name] = {mask, color: o.color || [255, 60, 60], alpha: o.alpha ?? 0.35, visible: o.visible ?? true, outline: !!o.outline, z: o.z ?? 0}; }
    this.renderOverlays();
  }
  overlayVisible(name, v) { if (this.overlays[name]) { this.overlays[name].visible = v; this.renderOverlays(); } }
  renderOverlays() {  // overlays -> off-screen RGBA (fill + stronger boundary pixels; an outline overlay: the boundary
    // only), each blended over the ones before it, so that overlapping overlays all stay visible
    if (!this.w) return;
    const img = this.ovc.getContext('2d').createImageData(this.w, this.h), px = img.data, w = this.w, h = this.h;
    for (const ov of Object.values(this.overlays).sort((p, q) => p.z - q.z)) {  // z: the drawing order (stable)
      if (!ov.visible) continue;
      const m = ov.mask, [r, g, bb] = ov.color;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const i = y * w + x; if (!m[i]) continue;
        const edge = x === 0 || y === 0 || x === w - 1 || y === h - 1 || !m[i - 1] || !m[i + 1] || !m[i - w] || !m[i + w];
        if (ov.outline && !edge) continue;
        const a = edge ? Math.min(1, ov.alpha * 2.4) : ov.alpha, j = 4 * i, d = px[j + 3] / 255, o = a + d * (1 - a);
        px[j] = Math.round((r * a + px[j] * d * (1 - a)) / o); px[j + 1] = Math.round((g * a + px[j + 1] * d * (1 - a)) / o);
        px[j + 2] = Math.round((bb * a + px[j + 2] * d * (1 - a)) / o); px[j + 3] = Math.round(255 * o);
      }
    }
    this.ovc.getContext('2d').putImageData(img, 0, 0);
    this.draw();
  }
  draw() {
    const c = this.ctx; c.setTransform(1, 0, 0, 1, 0, 0);
    c.fillStyle = '#16181d'; c.fillRect(0, 0, this.canvas.width, this.canvas.height);
    if (!this.data) return;
    c.imageSmoothingEnabled = false;
    c.drawImage(this.off, this.ox, this.oy, this.s * this.W, this.s * this.H);
    c.drawImage(this.ovc, this.ox, this.oy, this.s * this.W, this.s * this.H);
    if (this.preview) { c.fillStyle = 'rgba(0,0,0,.55)'; c.fillRect(6, 6, 74, 18); c.fillStyle = '#fff'; c.font = '12px system-ui'; c.fillText('preview …', 12, 19); }
    const P = (x, y) => [this.ox + this.s * x, this.oy + this.s * y];
    for (const mk of this.markers) {  // crosshairs at data coordinates (pixel units)
      const [x, y] = P(mk.x, mk.y); c.strokeStyle = mk.color || '#00e5ff'; c.lineWidth = 1.5;
      c.beginPath(); c.moveTo(x - 12, y); c.lineTo(x + 12, y); c.moveTo(x, y - 12); c.lineTo(x, y + 12); c.stroke();
      if (mk.r) { c.beginPath(); c.arc(x, y, mk.r * this.s, 0, 2 * Math.PI); c.stroke(); }
    }
    if (this.poly.length) {
      c.strokeStyle = '#ffd400'; c.lineWidth = 1.5; c.beginPath();
      this.poly.forEach((p, i) => { const [x, y] = P(p[0], p[1]); i ? c.lineTo(x, y) : c.moveTo(x, y); });
      if (this.hover) { const [x, y] = P(this.hover[0], this.hover[1]); c.lineTo(x, y); }
      c.stroke();
    }
    if (this.contours && this.tool === 'contour') {
      c.strokeStyle = '#ffd400'; c.lineWidth = 1.5;
      for (const pg of this.contours) {
        c.beginPath(); pg.forEach((p, i) => { const [x, y] = P(p[0], p[1]); i ? c.lineTo(x, y) : c.moveTo(x, y); }); c.closePath(); c.stroke();
        c.fillStyle = '#ffd400'; for (const p of pg) { const [x, y] = P(p[0], p[1]); c.fillRect(x - 3, y - 3, 6, 6); }
      }
    }
    if (this.hover && this.tool.startsWith('brush')) { const [x, y] = P(this.hover[0], this.hover[1]); c.strokeStyle = this.tool === 'brush+' ? '#7CFC00' : '#ff5050'; c.beginPath(); c.arc(x, y, this.brush * this.s, 0, 2 * Math.PI); c.stroke(); }
  }
  toData(ev) {
    const r = this.canvas.getBoundingClientRect(), dpr = this.canvas.width / r.width;
    return [((ev.clientX - r.left) * dpr - this.ox) / this.s, ((ev.clientY - r.top) * dpr - this.oy) / this.s];
  }
  bindMouse() {
    const cv = this.canvas; let drag = null;
    cv.addEventListener('contextmenu', e => e.preventDefault());
    cv.addEventListener('wheel', (e) => {
      e.preventDefault(); if (!this.data) return;
      const r = cv.getBoundingClientRect(), dpr = cv.width / r.width, mx = (e.clientX - r.left) * dpr, my = (e.clientY - r.top) * dpr;
      const f = e.deltaY < 0 ? 1.25 : 0.8; this.ox = mx - f * (mx - this.ox); this.oy = my - f * (my - this.oy); this.s *= f; this.moved = true; this.draw(); this.emit('transform');
    }, {passive: false});
    cv.addEventListener('mousedown', (e) => {
      if (!this.data) return;
      const [x, y] = this.toData(e);
      if (e.button === 1 || e.button === 2 || this.tool === 'pan' || !this.target) { drag = {kind: 'pan', x: e.clientX, y: e.clientY, ox: this.ox, oy: this.oy}; return; }
      if (this.tool.startsWith('brush')) { this.pushUndo(); this.paint(x, y); drag = {kind: 'brush'}; return; }
      if (this.tool.startsWith('poly')) { this.poly.push([x, y]); this.draw(); return; }
      if (this.tool === 'contour' && this.contours) {
        let best = null, bd = 9 / this.s;
        this.contours.forEach((pg, a) => pg.forEach((p, b) => { const d = Math.hypot(p[0] - x, p[1] - y); if (d < bd) { bd = d; best = [a, b]; } }));
        if (best) { drag = {kind: 'vertex', a: best[0], b: best[1]}; } else { drag = {kind: 'pan', x: e.clientX, y: e.clientY, ox: this.ox, oy: this.oy}; }
      }
    });
    window.addEventListener('mousemove', (e) => {
      if (!this.data || (!drag && e.target !== cv)) return;  // only over this view or while dragging (every view listens)
      const [x, y] = this.toData(e);
      if (e.target === cv) {
        this.hover = [x, y];
        const i = Math.floor(y), j = Math.floor(x), ii = Math.floor(y / this.ds), jj = Math.floor(x / this.ds);
        const v = (ii >= 0 && jj >= 0 && ii < this.h && jj < this.w) ? this.data[ii * this.w + jj] : NaN;
        this.$('.iv-read').textContent = (ii >= 0 && jj >= 0 && ii < this.h && jj < this.w) ? `(${j}, ${i}) ${Number.isFinite(v) ? (+v.toPrecision(4)) : 'masked'}${this.ds > 1 ? ' (preview mean)' : ''}` : '';
        this.emit('hover', {x: j, y: i, v});
      }
      if (!drag) { if (e.target === cv && (this.tool.startsWith('brush') || this.poly.length)) this.draw(); return; }
      if (drag.kind === 'pan') { const dpr = cv.width / cv.getBoundingClientRect().width; this.ox = drag.ox + (e.clientX - drag.x) * dpr; this.oy = drag.oy + (e.clientY - drag.y) * dpr; this.moved = true; this.draw(); this.emit('transform'); }
      else if (drag.kind === 'brush') this.paint(x, y);
      else if (drag.kind === 'vertex') { this.contours[drag.a][drag.b] = [x, y]; this.draw(); }
    });
    window.addEventListener('mouseup', () => { if (drag && (drag.kind === 'brush')) this.emit('edit', this.target); drag = null; });
    cv.addEventListener('dblclick', (e) => {
      const [x, y] = this.toData(e);
      if (this.tool.startsWith('poly') && this.poly.length >= 3) { this.closePoly(); return; }
      if (this.tool === 'contour' && this.contours) {  // insert a vertex on the nearest edge
        let best = null, bd = 9 / this.s;
        this.contours.forEach((pg, a) => pg.forEach((p, b) => { const q = pg[(b + 1) % pg.length]; const d = segDist([x, y], p, q); if (d < bd) { bd = d; best = [a, b]; } }));
        if (best) { this.contours[best[0]].splice(best[1] + 1, 0, [x, y]); this.draw(); }
      }
    });
    window.addEventListener('keydown', (e) => {
      if (!this.el.matches(':hover') && !this.maxed) return;  // (an expanded view takes its keys anywhere)
      // Backspace removes the last vertex of a polygon being drawn (not Esc: it also ends a browser's full screen); no
      // key closes the expanded view: only its ✕ close button
      if (e.key === 'Backspace' && this.poly.length && !['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement?.tagName)) {
        this.poly.pop(); this.draw(); e.preventDefault();
      }
      if (e.key === 'Enter' && this.poly.length >= 3) this.closePoly();
      if ((e.ctrlKey || e.metaKey) && e.key === 'z') { this.doUndo(); e.preventDefault(); }
    });
  }
  // ---- editing
  enableEditing(names) {  // names: [{name, label}]
    const t = this.$('.iv-tools'); t.style.display = '';
    t.innerHTML = (names.length > 1 ? `edit <select class="iv-target">${names.map(n => `<option value="${n.name}">${n.label}</option>`).join('')}</select>` : `<b>edit ${names[0].label}:</b>`) + `
      <span class="seg">${[['pan', 'pan / zoom'], ['brush+', 'brush +'], ['brush-', 'brush −'], ['poly+', 'polygon +'], ['poly-', 'polygon −'], ['contour', 'contour']]
        .map(([k, l]) => `<button class="b sm iv-tool" data-t="${k}">${l}</button>`).join('')}</span>
      <label>brush size <input type="range" class="iv-bs" min="0.5" max="12" step="0.5" value="${this.brush}"></label>
      <button class="b sm iv-apply" style="display:none">apply contour</button><button class="b sm iv-undo">undo</button>
      <span class="seg" title="expand or shrink the whole region (its contour) by this many pixels"><button class="b sm iv-grow">grow</button><button class="b sm iv-shrink">shrink</button>
      <span class="mute">by</span><input class="iv-mr" value="1" style="width:34px"><span class="mute">px</span></span>
      <span class="mute iv-hint"></span>`;
    this.target = names[0].name;
    if (this.$('.iv-target')) this.$('.iv-target').onchange = (e) => { this.target = e.target.value; this.contours = null; if (this.tool === 'contour') this.loadContours(); };
    t.querySelectorAll('.iv-tool').forEach(b => b.onclick = () => this.setTool(b.dataset.t));
    this.$('.iv-bs').oninput = (e) => { this.brush = +e.target.value; };
    this.$('.iv-apply').onclick = () => this.applyContours();
    this.$('.iv-undo').onclick = () => this.doUndo();
    this.$('.iv-grow').onclick = () => this.morph(+this.$('.iv-mr').value || 1);
    this.$('.iv-shrink').onclick = () => this.morph(-(+this.$('.iv-mr').value || 1));
    this.setTool('pan');
  }
  setTool(t) {
    this.tool = t; this.poly = [];
    this.el.querySelectorAll('.iv-tool').forEach(b => b.classList.toggle('on', b.dataset.t === t));
    const hints = {pan: 'drag to pan, wheel to zoom', 'brush+': 'paint to add pixels (right-drag pans)', 'brush-': 'paint to remove pixels (right-drag pans)',
      'poly+': 'click the vertices, double-click / Enter to add the polygon, Backspace removes the last vertex', 'poly-': 'click the vertices, double-click / Enter to remove the polygon, Backspace removes the last vertex',
      contour: 'drag the vertices; double-click an edge to insert a vertex; then "apply contour"'};
    const h = this.$('.iv-hint'); if (h) h.textContent = hints[t] || '';
    const ap = this.$('.iv-apply'); if (ap) ap.style.display = t === 'contour' ? '' : 'none';
    this.canvas.style.cursor = t === 'pan' ? 'grab' : 'crosshair';
    if (t === 'contour') this.loadContours(); else this.contours = null;
    this.draw();
  }
  async loadContours() {
    const ov = this.overlays[this.target]; if (!ov) return;
    const r = await post('/api/contours', {mask: u8ToB64(ov.mask, [this.h, this.w]), tol: 0.6});
    this.contours = (r.polygons || []).map(pg => pg.map(([x, y]) => [x + 0.5, y + 0.5]));
    this.draw();
  }
  applyContours() {
    if (!this.contours) return;
    const ov = this.overlays[this.target]; this.pushUndo();
    ov.mask.set(rasterize(this.contours, this.w, this.h));
    this.renderOverlays(); this.emit('edit', this.target); this.loadContours();
  }
  paint(x, y) {
    const ov = this.overlays[this.target]; if (!ov) return;
    const r = this.brush, v = this.tool === 'brush+' ? 1 : 0;
    for (let i = Math.floor(y - r); i <= Math.ceil(y + r); i++) for (let j = Math.floor(x - r); j <= Math.ceil(x + r); j++) {
      if (i < 0 || j < 0 || i >= this.h || j >= this.w) continue;
      if ((j + 0.5 - x) ** 2 + (i + 0.5 - y) ** 2 <= r * r) ov.mask[i * this.w + j] = v;
    }
    this.renderOverlays();
  }
  closePoly() {
    const ov = this.overlays[this.target]; if (!ov) return;
    this.pushUndo();
    const m = rasterize([this.poly], this.w, this.h), v = this.tool === 'poly+' ? 1 : 0;
    for (let i = 0; i < m.length; i++) if (m[i]) ov.mask[i] = v;
    this.poly = []; this.renderOverlays(); this.emit('edit', this.target);
  }
  morph(r) {  // dilation (r > 0) or erosion (r < 0) of the edited region by a disc of radius |r| pixels
    const ov = this.overlays[this.target]; if (!ov || !r) return;
    this.pushUndo();
    const w = this.w, h = this.h, m = ov.mask, out = new Uint8Array(m.length), R = Math.abs(r), v = r > 0 ? 1 : 0;
    const offs = []; for (let dy = -Math.ceil(R); dy <= Math.ceil(R); dy++) for (let dx = -Math.ceil(R); dx <= Math.ceil(R); dx++) if (dx * dx + dy * dy <= R * R + 1e-9) offs.push([dx, dy]);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let hit = r < 0;  // erosion: kept if all neighbours inside; dilation: set if any neighbour inside
      for (const [dx, dy] of offs) {
        const xx = x + dx, yy = y + dy, inside = xx >= 0 && yy >= 0 && xx < w && yy < h && m[yy * w + xx];
        if (r > 0 && inside) { hit = true; break; }
        if (r < 0 && !inside) { hit = false; break; }
      }
      out[y * w + x] = hit ? 1 : 0;
    }
    m.set(out); this.renderOverlays(); this.emit('edit', this.target);
    if (this.tool === 'contour') this.loadContours();
  }
  // ---- the expanded view: this view over the window (the same view: its edits, tools and undo stay), with a colour
  // bar of value ticks and the data's histogram, to drag the range; the zoom keeps the point at the centre
  toggleMax(on = !this.maxed) {
    if (on === !!this.maxed) return;
    const wrap = this.$('.iv-wrap'), cw = this.canvas.width, ch = this.canvas.height;
    const cx = (cw / 2 - this.ox) / this.s, cy = (ch / 2 - this.oy) / this.s, m0 = Math.min(cw, ch);
    if (on) { this._h = wrap.style.height; wrap.style.height = ''; } else wrap.style.height = this._h || '';
    this.maxed = on; this.el.classList.toggle('iv-max', on); document.body.classList.toggle('iv-maxed', on);
    const b = this.$('.iv-maxb'); b.textContent = on ? '✕ close' : '⤢'; b.classList.toggle('on', on);
    b.title = on ? 'back to the normal size' : 'expand this view to the window, with a colour bar to drag the range (back: ✕ close)';
    this.resize();
    if (this.moved && this.w) {  // zoomed / panned: the same point at the centre, the zoom scaled with the view
      const k = Math.min(this.canvas.width, this.canvas.height) / Math.max(1, m0);
      this.s *= k; this.ox = this.canvas.width / 2 - cx * this.s; this.oy = this.canvas.height / 2 - cy * this.s; this.draw();
    }
    this.drawCbar();
    if (!on) this.emit('transform');  // a linked view follows again
  }
  cbAxis() {  // the colour bar's axis: the data's range in display units (log10 on a log scale; residuals ± max)
    if (!this.data) return null;
    const f = (x) => (this.log ? Math.log10(Math.max(x, 1e-12)) : x);
    if (!this.hist) {
      let lo = Infinity, hi = -Infinity;
      for (const x of this.data) if (Number.isFinite(x) && (!this.log || x > 0)) { if (x < lo) lo = x; if (x > hi) hi = x; }
      if (!(hi > lo)) { lo = this.log ? 1e-3 : 0; hi = this.log ? 1 : 1; }
      if (this.symmetric) { const m = Math.max(Math.abs(lo), Math.abs(hi)); lo = -m; hi = m; }
      const a = f(lo), z = f(hi), n = 120, cnt = new Float64Array(n), step = Math.max(1, Math.floor(this.data.length / 200000));
      for (let i = 0; i < this.data.length; i += step) {
        const x = this.data[i]; if (!Number.isFinite(x) || (this.log && x <= 0)) continue;
        cnt[Math.max(0, Math.min(n - 1, Math.floor((f(x) - a) / ((z - a) || 1) * n)))]++;
      }
      this.hist = {a, z, cnt: cnt.map(c => Math.log1p(c)), log: this.log};
    }
    if (this.hist.log !== this.log) { this.hist = null; return this.cbAxis(); }
    const a = Math.min(this.hist.a, f(this.vmin)), z = Math.max(this.hist.z, f(this.vmax));
    return {a, z, f, inv: (u) => (this.log ? 10 ** u : u)};
  }
  drawCbar() {
    if (!this.maxed) return;
    const cv = this.$('.iv-cbv'), box = this.$('.iv-cbx').getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    cv.width = Math.max(10, Math.round(box.width * dpr)); cv.height = Math.max(10, Math.round(box.height * dpr));
    cv.style.width = box.width + 'px'; cv.style.height = box.height + 'px';
    const c = cv.getContext('2d'), W = cv.width, H = cv.height, ax = this.cbAxis(); c.clearRect(0, 0, W, H);
    if (!ax || !this.lut) return;
    const pad = 12 * dpr, x0 = 6 * dpr, bw = 22 * dpr, yOf = (u) => H - pad - (u - ax.a) / ((ax.z - ax.a) || 1) * (H - 2 * pad);
    const u0 = ax.f(this.vmin), u1 = ax.f(this.vmax), y0 = yOf(u0), y1 = yOf(u1), lut = this.lut;
    for (let y = Math.floor(pad); y <= H - pad; y++) {  // the colours: the map between the handles, its ends beyond them
      const t = Math.max(0, Math.min(1, (y0 - y) / ((y0 - y1) || 1))), k = Math.round(t * 255) * 3;
      c.fillStyle = `rgb(${lut[k]},${lut[k + 1]},${lut[k + 2]})`; c.fillRect(x0, y, bw, 1.5);
    }
    if (this.hist) {  // the data's histogram (log counts) beside the bar
      const n = this.hist.cnt.length, mx = Math.max(...this.hist.cnt) || 1; c.fillStyle = 'rgba(100,116,139,.55)';
      for (let i = 0; i < n; i++) {
        const ua = this.hist.a + (this.hist.z - this.hist.a) * i / n, ub = this.hist.a + (this.hist.z - this.hist.a) * (i + 1) / n;
        const ya = yOf(ua), yb = yOf(ub); c.fillRect(x0 + bw + 2 * dpr, yb, (this.hist.cnt[i] / mx) * 26 * dpr, Math.max(1, ya - yb));
      }
    }
    c.strokeStyle = '#0f172a'; c.lineWidth = 2 * dpr;  // the handles
    for (const y of [y0, y1]) { c.beginPath(); c.moveTo(x0 - 4 * dpr, y); c.lineTo(x0 + bw + 30 * dpr, y); c.stroke(); }
    c.fillStyle = '#334155'; c.font = `${11 * dpr}px sans-serif`; c.textBaseline = 'middle';  // the ticks
    const ticks = this.log ? niceLog(ax.a, ax.z) : niceLin(ax.a, ax.z), tx = x0 + bw + 32 * dpr;
    for (const u of ticks) { const y = yOf(u); c.fillRect(x0 + bw, y, 4 * dpr, 1 * dpr); c.fillText(this.log ? fmtNum(10 ** u) : fmtNum(u), tx, y); }
    this._cb = {yOf, ax, pad, H, dpr};
  }
  bindCbar() {
    const cv = this.$('.iv-cbv'); let drag = null;
    const uAt = (e) => { const r = cv.getBoundingClientRect(), b = this._cb; const y = (e.clientY - r.top) * b.dpr;
      return b.ax.a + (b.H - b.pad - y) / ((b.H - 2 * b.pad) || 1) * (b.ax.z - b.ax.a); };
    const set = (u0, u1) => {
      const ax = this._cb.ax; if (!(u1 > u0)) return;
      this.vmin = ax.inv(u0); this.vmax = ax.inv(u1);
      if (this.symmetric) { const m = Math.max(Math.abs(this.vmin), Math.abs(this.vmax)); this.vmin = -m; this.vmax = m; }
      this.userRange = true; this.$('.iv-vmin').value = +this.vmin.toPrecision(3); this.$('.iv-vmax').value = +this.vmax.toPrecision(3); this.render();
    };
    cv.addEventListener('mousedown', (e) => {
      if (!this._cb) return; e.preventDefault();
      const u = uAt(e), ax = this._cb.ax, u0 = ax.f(this.vmin), u1 = ax.f(this.vmax), tol = (ax.z - ax.a) * 0.03;
      drag = {kind: Math.abs(u - u1) < tol ? 'max' : Math.abs(u - u0) < tol ? 'min' : u > u0 && u < u1 ? 'shift' : u >= u1 ? 'max' : 'min', u, u0, u1};
      if (drag.kind === 'max' && Math.abs(u - u1) >= tol) set(u0, u); else if (drag.kind === 'min' && Math.abs(u - u0) >= tol) set(u, u1);
    });
    window.addEventListener('mousemove', (e) => {
      if (!drag) return; const u = uAt(e), d = u - drag.u;
      if (drag.kind === 'max') set(this._cb.ax.f(this.vmin), Math.max(u, this._cb.ax.f(this.vmin) + 1e-9));
      else if (drag.kind === 'min') set(Math.min(u, this._cb.ax.f(this.vmax) - 1e-9), this._cb.ax.f(this.vmax));
      else set(drag.u0 + d, drag.u1 + d);
    });
    window.addEventListener('mouseup', () => { drag = null; });
    cv.addEventListener('dblclick', () => { this.userRange = false; this.autoRange(); this.render(); });
  }
  copyView(o) {  // the same zoom / pan as another view of the same size (linked views)
    if (!this.W || this.W !== o.W || this.H !== o.H || this.maxed || o.maxed) return;
    const k = this.canvas.width / Math.max(1, o.canvas.width);
    this.s = o.s * k; this.ox = o.ox * k; this.oy = o.oy * k; this.moved = o.moved; this.draw();
  }
  pushUndo() { const ov = this.overlays[this.target]; if (ov) { this.undo.push([this.target, ov.mask.slice()]); if (this.undo.length > 30) this.undo.shift(); } }
  doUndo() { const u = this.undo.pop(); if (!u) return; const ov = this.overlays[u[0]]; if (ov) { ov.mask.set(u[1]); this.renderOverlays(); this.emit('edit', u[0]); if (this.tool === 'contour') this.loadContours(); } }
}

function segDist(p, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], l = dx * dx + dy * dy;
  let t = l ? ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l : 0; t = Math.max(0, Math.min(1, t));
  return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy);
}

function rasterize(polys, w, h) {  // even-odd fill at the pixel centres
  const c = document.createElement('canvas'); c.width = w; c.height = h; const g = c.getContext('2d');
  g.fillStyle = '#fff'; g.beginPath();
  for (const pg of polys) { pg.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])); g.closePath(); }
  g.fill('evenodd');
  const d = g.getImageData(0, 0, w, h).data, m = new Uint8Array(w * h);
  for (let i = 0; i < m.length; i++) m[i] = d[4 * i + 3] >= 128 ? 1 : 0;
  return m;
}

function thumbCanvas(arr, w, h, size, cmap) {  // a small client-side rendering (trials)
  const c = document.createElement('canvas'); c.width = w; c.height = h; c.style.width = size + 'px'; c.style.height = size + 'px'; c.style.imageRendering = 'pixelated';
  const lut = CMAPS[cmap || 'gray'], img = c.getContext('2d').createImageData(w, h);
  let mx = 0; for (const x of arr) if (Number.isFinite(x) && x > mx) mx = x;
  for (let i = 0; i < w * h; i++) { const k = Math.max(0, Math.min(255, Math.round((Math.max(arr[i], 0) / (mx || 1)) * 255))) * 3; img.data[4 * i] = lut[k]; img.data[4 * i + 1] = lut[k + 1]; img.data[4 * i + 2] = lut[k + 2]; img.data[4 * i + 3] = 255; }
  c.getContext('2d').putImageData(img, 0, 0); return c;
}
