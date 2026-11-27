/* DeconstruX · fourier — page interactions and transforms, from scratch in JS */

(() => {
  "use strict";

  const DATA = window.FOURIER_DATA;
  if (!DATA) return;

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  const C = {
    amber: "#f2b544",
    amberDim: "rgba(242,181,68,.55)",
    sky: "#7dd3fc",
    skyDim: "rgba(125,211,252,.6)",
    rose: "#fb7185",
    green: "#34d399",
    ink: "#ece9e2",
    muted: "#98a2b3",
    dim: "#6b7280",
    grid: "rgba(255,255,255,.06)",
    gridStrong: "rgba(255,255,255,.12)",
    panel: "#090c11",
  };

  const MONO = '10px "SFMono-Regular", Menlo, Consolas, monospace';
  const MONO_SM = '9px "SFMono-Regular", Menlo, Consolas, monospace';
  const SANS = '11px -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif';
  const SERIF = '13px "Iowan Old Style", "Songti SC", Georgia, serif';

  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const fmt = (v, d = 2) => Number(v).toFixed(d);
  const fmtInt = (v) => Math.round(v).toLocaleString("en-US");
  const fmtHz = (v) => (Math.abs(v) >= 1000 ? `${fmt(v / 1000, 2)} kHz` : `${fmt(v, 1)} Hz`);

  // ───────────────────────────── base64 / arrays ─────────────────────────────

  function b64Bytes(s) {
    const bin = atob(s);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function decodeF32(s) {
    const bytes = b64Bytes(s);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const out = new Float64Array(bytes.length / 4);
    for (let i = 0; i < out.length; i++) out[i] = view.getFloat32(i * 4, true);
    return out;
  }

  function decodeI16(s) {
    const bytes = b64Bytes(s);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const out = new Float64Array(bytes.length / 2);
    for (let i = 0; i < out.length; i++) out[i] = view.getInt16(i * 2, true);
    return out;
  }

  function mulberry32(a) {
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // ───────────────────────────── transforms ─────────────────────────────

  /** In-place iterative radix-2 FFT. Complex input in two arrays. */
  function fft(re, im) {
    const n = re.length;
    if (!n || (n & (n - 1)) !== 0) throw new Error("FFT length must be a power of two");

    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }

    for (let len = 2; len <= n; len <<= 1) {
      const half = len >> 1;
      const ang = (-2 * Math.PI) / len;
      const wr = Math.cos(ang);
      const wi = Math.sin(ang);
      for (let start = 0; start < n; start += len) {
        let cr = 1;
        let ci = 0;
        for (let k = 0; k < half; k++) {
          const i0 = start + k;
          const i1 = i0 + half;
          const xr = re[i1] * cr - im[i1] * ci;
          const xi = re[i1] * ci + im[i1] * cr;
          const ur = re[i0];
          const ui = im[i0];
          re[i0] = ur + xr;
          im[i0] = ui + xi;
          re[i1] = ur - xr;
          im[i1] = ui - xi;
          const ncr = cr * wr - ci * wi;
          ci = cr * wi + ci * wr;
          cr = ncr;
        }
      }
    }
  }

  /** In-place inverse with the 1/N convention. */
  function ifft(re, im) {
    const n = re.length;
    for (let i = 0; i < n; i++) im[i] = -im[i];
    fft(re, im);
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] = -im[i] / n;
    }
  }

  function dftNaive(re, im) {
    const n = re.length;
    const outR = new Float64Array(n);
    const outI = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      let sr = 0;
      let si = 0;
      for (let t = 0; t < n; t++) {
        const a = (-2 * Math.PI * k * t) / n;
        const c = Math.cos(a);
        const s = Math.sin(a);
        sr += re[t] * c - im[t] * s;
        si += re[t] * s + im[t] * c;
      }
      outR[k] = sr;
      outI[k] = si;
    }
    return { re: outR, im: outI };
  }

  function fft2(re, im, n) {
    const tr = new Float64Array(n);
    const ti = new Float64Array(n);
    for (let y = 0; y < n; y++) {
      const off = y * n;
      for (let x = 0; x < n; x++) { tr[x] = re[off + x]; ti[x] = im[off + x]; }
      fft(tr, ti);
      for (let x = 0; x < n; x++) { re[off + x] = tr[x]; im[off + x] = ti[x]; }
    }
    for (let x = 0; x < n; x++) {
      for (let y = 0; y < n; y++) { tr[y] = re[y * n + x]; ti[y] = im[y * n + x]; }
      fft(tr, ti);
      for (let y = 0; y < n; y++) { re[y * n + x] = tr[y]; im[y * n + x] = ti[y]; }
    }
  }

  function ifft2(re, im, n) {
    const tr = new Float64Array(n);
    const ti = new Float64Array(n);
    for (let y = 0; y < n; y++) {
      const off = y * n;
      for (let x = 0; x < n; x++) { tr[x] = re[off + x]; ti[x] = im[off + x]; }
      ifft(tr, ti);
      for (let x = 0; x < n; x++) { re[off + x] = tr[x]; im[off + x] = ti[x]; }
    }
    for (let x = 0; x < n; x++) {
      for (let y = 0; y < n; y++) { tr[y] = re[y * n + x]; ti[y] = im[y * n + x]; }
      ifft(tr, ti);
      for (let y = 0; y < n; y++) { re[y * n + x] = tr[y]; im[y * n + x] = ti[y]; }
    }
  }

  function hannPeriodic(n) {
    const w = new Float64Array(n);
    for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n);
    return w;
  }

  function rectWindow(n) {
    return new Float64Array(n).fill(1);
  }

  // ───────────────────────────── canvas helpers ─────────────────────────────

  function cssWidth(canvas) {
    const rect = canvas.getBoundingClientRect();
    let w = rect.width;
    if (!w || w < 2) {
      const parent = canvas.parentElement;
      w = parent ? parent.clientWidth : 600;
    }
    return Math.max(200, Math.floor(w));
  }

  function fit(canvas, height) {
    const w = cssWidth(canvas);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.height = `${height}px`;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h: height };
  }

  function fitSquare(canvas) {
    const w = cssWidth(canvas);
    return fit(canvas, w);
  }

  function bg(ctx, w, h) {
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = C.panel;
    ctx.fillRect(0, 0, w, h);
  }

  function line(ctx, x1, y1, x2, y2, color, width = 1, dash = null) {
    ctx.save();
    ctx.beginPath();
    if (dash) ctx.setLineDash(dash);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.restore();
  }

  function label(ctx, text, x, y, color = C.dim, align = "left", font = MONO_SM) {
    ctx.save();
    ctx.font = font;
    ctx.fillStyle = color;
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.fillText(text, x, y);
    ctx.restore();
  }

  function grid(ctx, x0, y0, x1, y1, cols, rows) {
    ctx.save();
    ctx.strokeStyle = C.grid;
    ctx.lineWidth = 1;
    for (let i = 0; i <= cols; i++) {
      const x = x0 + ((x1 - x0) * i) / cols;
      ctx.beginPath();
      ctx.moveTo(x, y0);
      ctx.lineTo(x, y1);
      ctx.stroke();
    }
    for (let j = 0; j <= rows; j++) {
      const y = y0 + ((y1 - y0) * j) / rows;
      ctx.beginPath();
      ctx.moveTo(x0, y);
      ctx.lineTo(x1, y);
      ctx.stroke();
    }
    ctx.restore();
  }

  function colormap(t) {
    const stops = [
      [0.0, [10, 12, 17]],
      [0.22, [17, 40, 58]],
      [0.45, [27, 93, 120]],
      [0.62, [57, 168, 196]],
      [0.78, [125, 211, 252]],
      [0.9, [242, 181, 68]],
      [1.0, [255, 246, 214]],
    ];
    const v = clamp(t, 0, 1);
    for (let i = 1; i < stops.length; i++) {
      if (v <= stops[i][0]) {
        const [a, ca] = stops[i - 1];
        const [b, cb] = stops[i];
        const f = (v - a) / (b - a || 1);
        return [
          Math.round(ca[0] + (cb[0] - ca[0]) * f),
          Math.round(ca[1] + (cb[1] - ca[1]) * f),
          Math.round(ca[2] + (cb[2] - ca[2]) * f),
        ];
      }
    }
    return stops[stops.length - 1][1];
  }

  // ───────────────────────────── hero ─────────────────────────────

  function drawHero() {
    const canvas = $("#heroCanvas");
    const width = cssWidth(canvas);
    const { ctx, w, h } = fit(canvas, width < 520 ? 320 : 380);
    bg(ctx, w, h);

    const padL = 26;
    const padR = 22;
    const plotW = w - padL - padR;

    // time wave
    const topY = 24;
    const timeH = h * 0.44;
    const midY = topY + timeH / 2;
    const freqs = [2.0, 3.5, 6.0];
    const amps = [0.55, 0.34, 0.22];
    const phases = [0, 0.6, -1.1];
    const dur = 2.4;
    const samples = 600;

    label(ctx, "时域 · x(t)", padL, 11, C.amber, "left", MONO);
    grid(ctx, padL, topY, padL + plotW, topY + timeH, 8, 4);
    line(ctx, padL, midY, padL + plotW, midY, C.gridStrong, 1);

    ctx.beginPath();
    for (let i = 0; i <= samples; i++) {
      const t = (i / samples) * dur;
      let v = 0;
      for (let k = 0; k < 3; k++) v += amps[k] * Math.sin(2 * Math.PI * freqs[k] * t + phases[k]);
      const x = padL + (i / samples) * plotW;
      const y = midY - v * (timeH * 0.3);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = C.amber;
    ctx.lineWidth = 1.7;
    ctx.stroke();

    // spectrum
    const specY = h * 0.62;
    const specH = h - specY - 24;
    const baseY = specY + specH - 12;
    label(ctx, "频域 · |X(f)|", padL, specY - 8, C.sky, "left", MONO);
    line(ctx, padL, baseY, padL + plotW, baseY, C.gridStrong, 1);

    for (let k = 0; k < 3; k++) {
      const x = padL + (freqs[k] / 8) * plotW;
      const barH = amps[k] * specH * 0.82;
      ctx.save();
      ctx.fillStyle = "rgba(125,211,252,.18)";
      ctx.fillRect(x - 4, baseY - barH, 8, barH);
      ctx.fillStyle = C.sky;
      ctx.fillRect(x - 1.5, baseY - barH, 3, barH);
      ctx.beginPath();
      ctx.arc(x, baseY - barH - 4, 2.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      label(ctx, `${freqs[k]} Hz`, x, baseY + 9, C.dim, "center", MONO_SM);
    }

    // frequency axis ticks
    for (let f = 0; f <= 8; f += 2) {
      const x = padL + (f / 8) * plotW;
      line(ctx, x, baseY, x, baseY + 4, C.gridStrong, 1);
    }
    label(ctx, "0", padL, baseY + 9, C.dim, "center", MONO_SM);
    label(ctx, "Hz", padL + plotW, baseY + 9, C.dim, "right", MONO_SM);

    label(ctx, "x(t) = Σ Aₖ sin(2πfₖt + φₖ)", padL + plotW, h - 8, C.dim, "right", MONO_SM);
  }

  // ───────────────────────────── 00 intro ─────────────────────────────

  function drawIntro() {
    const fs = 256;
    const N = 512;
    const freqs = [2.5, 4, 7];
    const amps = [0.6, 0.35, 0.25];
    const x = new Float64Array(N);
    for (let n = 0; n < N; n++) {
      const t = n / fs;
      for (let k = 0; k < 3; k++) x[n] += amps[k] * Math.sin(2 * Math.PI * freqs[k] * t);
    }
    const re = new Float64Array(x);
    const im = new Float64Array(N);
    fft(re, im);

    const tCanvas = $("#introTime");
    const tView = fit(tCanvas, 170);
    const tctx = tView.ctx;
    const tw = tView.w;
    const th = tView.h;
    bg(tctx, tw, th);
    const pl = 28;
    const pr = 12;
    const pt = 16;
    const pb = 20;
    const pw = tw - pl - pr;
    const ph = th - pt - pb;
    grid(tctx, pl, pt, pl + pw, pt + ph, 4, 4);
    const mid = pt + ph / 2;
    line(tctx, pl, mid, pl + pw, mid, C.gridStrong, 1);
    tctx.beginPath();
    for (let n = 0; n < N; n++) {
      const px = pl + (n / (N - 1)) * pw;
      const py = mid - (x[n] / 1.4) * (ph * 0.45);
      if (n === 0) tctx.moveTo(px, py);
      else tctx.lineTo(px, py);
    }
    tctx.strokeStyle = C.amber;
    tctx.lineWidth = 1.5;
    tctx.stroke();
    for (let s = 0; s <= 2; s++) {
      const px = pl + (s / 2) * pw;
      label(tctx, `${s}s`, px, th - 8, C.dim, s === 0 ? "left" : s === 2 ? "right" : "center", MONO_SM);
    }

    const sCanvas = $("#introSpec");
    const sView = fit(sCanvas, 170);
    const sctx = sView.ctx;
    const sw = sView.w;
    const sh = sView.h;
    bg(sctx, sw, sh);
    const spl = 28;
    const spr = 12;
    const spt = 16;
    const spb = 22;
    const spw = sw - spl - spr;
    const sph = sh - spt - spb;
    const base = spt + sph;
    grid(sctx, spl, spt, spl + spw, base, 4, 4);
    line(sctx, spl, base, spl + spw, base, C.gridStrong, 1);
    const maxA = 0.7;
    for (let k = 1; k <= N / 2; k++) {
      const f = (k * fs) / N;
      if (f > 8) break;
      const amp = (2 * Math.hypot(re[k], im[k])) / N;
      if (amp < 0.02) continue;
      const px = spl + (f / 8) * spw;
      const bh = (amp / maxA) * sph * 0.8;
      line(sctx, px, base, px, base - bh, C.sky, 1.6);
      sctx.beginPath();
      sctx.arc(px, base - bh, 2, 0, Math.PI * 2);
      sctx.fillStyle = C.sky;
      sctx.fill();
    }
    for (let f = 0; f <= 8; f += 2) {
      const px = spl + (f / 8) * spw;
      label(sctx, `${f}`, px, sh - 8, C.dim, "center", MONO_SM);
    }
    label(sctx, "Hz", spl + spw, sh - 8, C.dim, "right", MONO_SM);
  }

  // ───────────────────────────── 01 harmonics ─────────────────────────────

  const harm = { x: null, N: 512, fs: 256 };

  function readHarmState() {
    return {
      amps: [1, 2, 3].map((i) => Number($(`#hA${i}`).value)),
      freqs: [1, 2, 3].map((i) => Number($(`#hF${i}`).value)),
      phases: [1, 2, 3].map((i) => (Number($(`#hP${i}`).value) * Math.PI) / 180),
      noise: Number($("#hNoise").value),
    };
  }

  function drawHarmonics() {
    const st = readHarmState();
    const { N, fs } = harm;
    const x = new Float64Array(N);
    const rng = mulberry32(20261128);
    const comps = [new Float64Array(N), new Float64Array(N), new Float64Array(N)];

    for (let n = 0; n < N; n++) {
      const t = n / fs;
      for (let k = 0; k < 3; k++) {
        const v = st.amps[k] * Math.sin(2 * Math.PI * st.freqs[k] * t + st.phases[k]);
        comps[k][n] = v;
        x[n] += v;
      }
      x[n] += st.noise * (rng() * 2 - 1);
    }

    // outputs
    for (let i = 1; i <= 3; i++) {
      $(`#hA${i}o`).textContent = fmt(st.amps[i - 1], 2);
      $(`#hF${i}o`).textContent = fmt(st.freqs[i - 1], 1);
      $(`#hP${i}o`).textContent = `${Math.round((st.phases[i - 1] * 180) / Math.PI)}°`;
    }
    $("#hNoiseo").textContent = fmt(st.noise, 2);

    let sq = 0;
    let peak = 0;
    for (let n = 0; n < N; n++) {
      sq += x[n] * x[n];
      peak = Math.max(peak, Math.abs(x[n]));
    }
    const rms = Math.sqrt(sq / N);
    $("#harmRms").innerHTML = `RMS <b>${fmt(rms, 3)}</b> · 峰值 <b>${fmt(peak, 3)}</b>`;

    const terms = [];
    for (let k = 0; k < 3; k++) {
      const ph = st.phases[k];
      const sign = ph < 0 ? "−" : "+";
      terms.push(`${fmt(st.amps[k], 2)}·sin(2π·${fmt(st.freqs[k], 1)}t ${sign} ${fmt(Math.abs(ph), 2)})`);
    }
    let text = "x(t) = " + terms[0];
    for (let k = 1; k < 3; k++) text += "\n     + " + terms[k];
    if (st.noise > 0) text += `\n     + ${fmt(st.noise, 2)}·noise(t)`;
    $("#harmFormula").textContent = text;

    // time plot
    const tv = fit($("#harmTime"), 220);
    const { ctx, w, h } = tv;
    bg(ctx, w, h);
    const pl = 34;
    const pr = 12;
    const pt = 16;
    const pb = 22;
    const pw = w - pl - pr;
    const ph = h - pt - pb;
    grid(ctx, pl, pt, pl + pw, pt + ph, 8, 4);
    const mid = pt + ph / 2;
    line(ctx, pl, mid, pl + pw, mid, C.gridStrong, 1);
    label(ctx, "时域 · 2 s", pl, 8, C.dim, "left", MONO_SM);

    const colors = [C.sky, C.rose, C.green];
    for (let k = 0; k < 3; k++) {
      ctx.beginPath();
      for (let n = 0; n < N; n++) {
        const px = pl + (n / (N - 1)) * pw;
        const py = mid - (comps[k][n] / 2.2) * (ph / 2);
        if (n === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = colors[k];
      ctx.globalAlpha = 0.32;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.beginPath();
    for (let n = 0; n < N; n++) {
      const px = pl + (n / (N - 1)) * pw;
      const py = mid - (x[n] / 2.2) * (ph / 2);
      if (n === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = C.amber;
    ctx.lineWidth = 1.6;
    ctx.stroke();

    for (const s of [0, 0.5, 1, 1.5, 2]) {
      const px = pl + (s / 2) * pw;
      label(ctx, `${s}s`, px, h - 8, C.dim, s === 0 ? "left" : s === 2 ? "right" : "center", MONO_SM);
    }

    // spectrum
    const re = new Float64Array(x);
    const im = new Float64Array(N);
    fft(re, im);
    let rawMax = 0;
    const ampsSpec = [];
    for (let k = 1; k <= 20; k++) {
      const a = (2 * Math.hypot(re[k], im[k])) / N;
      ampsSpec.push(a);
      rawMax = Math.max(rawMax, a);
    }
    const maxA = Math.max(0.8, rawMax * 1.12);

    const sv = fit($("#harmSpec"), 190);
    const sctx = sv.ctx;
    const sw = sv.w;
    const sh = sv.h;
    bg(sctx, sw, sh);
    const spl = 34;
    const spr = 12;
    const spt = 16;
    const spb = 24;
    const spw = sw - spl - spr;
    const sph = sh - spt - spb;
    const base = spt + sph;
    grid(sctx, spl, spt, spl + spw, base, 5, 4);
    line(sctx, spl, base, spl + spw, base, C.gridStrong, 1);
    label(sctx, "幅度谱", spl, 8, C.dim, "left", MONO_SM);

    const bw = (spw / 20) * 0.62;
    ampsSpec.forEach((a, i) => {
      const px = spl + ((i + 0.5) / 20) * spw;
      const bh = (a / maxA) * sph;
      sctx.fillStyle = "rgba(242,181,68,.7)";
      sctx.fillRect(px - bw / 2, base - bh, bw, bh);
    });
    line(sctx, spl, base, spl + spw, base, C.amberDim, 1);
    for (let f = 0; f <= 8; f += 2) {
      const px = spl + (f / 10) * spw;
      label(sctx, `${f}`, px, sh - 8, C.dim, f === 0 ? "left" : "center", MONO_SM);
    }
    label(sctx, "Hz", spl + spw, sh - 8, C.dim, "right", MONO_SM);
    label(sctx, `最高 ${fmt(rawMax, 2)}`, spl + spw, 8, C.dim, "right", MONO_SM);
  }

  // ───────────────────────────── 02 square wave ─────────────────────────────

  function drawSquare() {
    const m = Number($("#sqHarm").value);
    $("#sqHarmo").textContent = String(m);
    const fs = 512;
    const N = 512;
    const f0 = 2;
    const target = new Float64Array(N);
    const sum = new Float64Array(N);
    for (let n = 0; n < N; n++) {
      const t = n / fs;
      const s = Math.sin(2 * Math.PI * f0 * t);
      target[n] = s >= 0 ? 1 : -1;
    }
    for (let k = 1; k <= 2 * m - 1; k += 2) {
      for (let n = 0; n < N; n++) {
        sum[n] += ((4 / Math.PI) * Math.sin((2 * Math.PI * k * n) / N)) / k;
      }
    }
    let err = 0;
    let over = 0;
    for (let n = 0; n < N; n++) {
      err += (sum[n] - target[n]) ** 2;
      over = Math.max(over, sum[n] - 1);
    }
    err = Math.sqrt(err / N);
    $("#sqErr").innerHTML = `RMS 误差 <b>${fmt(err, 3)}</b> · 过冲 <b>${fmt(over * 100, 1)}%</b>`;

    const { ctx, w, h } = fit($("#squareTime"), 250);
    bg(ctx, w, h);
    const pl = 36;
    const pr = 12;
    const pt = 18;
    const pb = 24;
    const pw = w - pl - pr;
    const ph = h - pt - pb;
    const mid = pt + ph / 2;
    grid(ctx, pl, pt, pl + pw, pt + ph, 8, 4);
    line(ctx, pl, mid, pl + pw, mid, C.gridStrong, 1);

    const yv = (v) => mid - (v / 1.45) * (ph / 2);

    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = C.muted;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let n = 0; n < N; n++) {
      const px = pl + (n / (N - 1)) * pw;
      const py = yv(target[n]);
      if (n === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    ctx.beginPath();
    for (let n = 0; n < N; n++) {
      const px = pl + (n / (N - 1)) * pw;
      const py = yv(sum[n]);
      if (n === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = C.amber;
    ctx.lineWidth = 1.7;
    ctx.stroke();

    for (let s = 0; s <= 1; s += 0.5) {
      const px = pl + s * pw;
      label(ctx, `${s}s`, px, h - 9, C.dim, s === 0 ? "left" : s === 1 ? "right" : "center", MONO_SM);
    }
    label(ctx, `1 … ${2 * m - 1} 次谐波`, pl + pw, 9, C.dim, "right", MONO_SM);
    label(ctx, "+1", pl - 5, yv(1), C.dim, "right", MONO_SM);
    label(ctx, "−1", pl - 5, yv(-1), C.dim, "right", MONO_SM);
  }

  // ───────────────────────────── 03 pulse pair ─────────────────────────────

  function drawPulse() {
    const tau = Number($("#pulseTau").value);
    $("#pulseTauo").textContent = `${fmt(tau, 2)} s`;
    $("#pulseZero").innerHTML = `τ = <b>${fmt(tau, 2)} s</b> · 第一零点 <b>${fmt(1 / tau, 2)} Hz</b> · 主瓣宽 <b>${fmt(2 / tau, 2)} Hz</b>`;

    {
      const { ctx, w, h } = fit($("#pulseTime"), 200);
      bg(ctx, w, h);
      const pl = 30;
      const pr = 12;
      const pt = 18;
      const pb = 22;
      const pw = w - pl - pr;
      const ph = h - pt - pb;
      const xmin = -1.6;
      const xmax = 1.6;
      const ymin = -0.15;
      const ymax = 1.25;
      const xp = (t) => pl + ((t - xmin) / (xmax - xmin)) * pw;
      const yp = (v) => pt + ((ymax - v) / (ymax - ymin)) * ph;
      grid(ctx, pl, pt, pl + pw, pt + ph, 4, 4);
      line(ctx, pl, yp(0), pl + pw, yp(0), C.gridStrong, 1);

      ctx.beginPath();
      ctx.moveTo(xp(xmin), yp(0));
      ctx.lineTo(xp(-tau / 2), yp(0));
      ctx.lineTo(xp(-tau / 2), yp(1));
      ctx.lineTo(xp(tau / 2), yp(1));
      ctx.lineTo(xp(tau / 2), yp(0));
      ctx.lineTo(xp(xmax), yp(0));
      ctx.strokeStyle = C.amber;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      ctx.save();
      ctx.fillStyle = "rgba(242,181,68,.1)";
      ctx.beginPath();
      ctx.moveTo(xp(-tau / 2), yp(0));
      ctx.lineTo(xp(-tau / 2), yp(1));
      ctx.lineTo(xp(tau / 2), yp(1));
      ctx.lineTo(xp(tau / 2), yp(0));
      ctx.closePath();
      ctx.fill();
      ctx.restore();

      label(ctx, "x(t)", pl, 9, C.dim, "left", MONO_SM);
      for (const t of [-1, 0, 1]) label(ctx, `${t}`, xp(t), h - 8, C.dim, "center", MONO_SM);
      label(ctx, "t / s", pl + pw, h - 8, C.dim, "right", MONO_SM);
    }

    {
      const { ctx, w, h } = fit($("#pulseSpec"), 200);
      bg(ctx, w, h);
      const pl = 34;
      const pr = 12;
      const pt = 18;
      const pb = 22;
      const pw = w - pl - pr;
      const ph = h - pt - pb;
      const xmin = -5;
      const xmax = 5;
      const ymax = Math.max(0.4, tau * 1.15);
      const xp = (f) => pl + ((f - xmin) / (xmax - xmin)) * pw;
      const yp = (v) => pt + ((ymax - v) / (2 * ymax)) * ph;
      grid(ctx, pl, pt, pl + pw, pt + ph, 5, 4);
      line(ctx, pl, yp(0), pl + pw, yp(0), C.gridStrong, 1);

      const zero = 1 / tau;
      if (zero <= 5) {
        for (const s of [-1, 1]) {
          line(ctx, xp(s * zero), pt, xp(s * zero), pt + ph, "rgba(251,113,133,.4)", 1, [3, 3]);
        }
      }

      ctx.beginPath();
      const steps = 700;
      for (let i = 0; i <= steps; i++) {
        const f = xmin + (i / steps) * (xmax - xmin);
        const v = Math.abs(f) < 1e-9 ? tau : (tau * Math.sin(Math.PI * f * tau)) / (Math.PI * f * tau);
        const py = yp(v);
        if (i === 0) ctx.moveTo(xp(f), py);
        else ctx.lineTo(xp(f), py);
      }
      ctx.strokeStyle = C.sky;
      ctx.lineWidth = 1.6;
      ctx.stroke();

      label(ctx, "X(f)", pl, 9, C.dim, "left", MONO_SM);
      for (const f of [-4, -2, 0, 2, 4]) label(ctx, `${f}`, xp(f), h - 8, C.dim, "center", MONO_SM);
      label(ctx, "Hz", pl + pw, h - 8, C.dim, "right", MONO_SM);
      if (zero <= 5) label(ctx, "1/τ", xp(zero), pt + 6, C.rose, "center", MONO_SM);
    }
  }

  // ───────────────────────────── 04 aliasing ─────────────────────────────

  const alias = { fs: 16 };

  function drawAlias() {
    const f0 = Number($("#aliasFreq").value);
    const fs = alias.fs;
    const nyq = fs / 2;
    const signed = f0 - fs * Math.round(f0 / fs);
    const apparent = Math.abs(signed);
    const isAlias = f0 >= nyq;
    $("#aliasFreqo").textContent = `${fmt(f0, 1)} Hz`;
    $("#aliasReadout").innerHTML = `f₀ <b>${fmt(f0, 1)}</b> · fs <b>${fs}</b> · Nyquist <b>${fmt(nyq, 1)}</b> · 表观 <b>${fmt(apparent, 1)} Hz</b>`;
    const stateEl = $("#aliasState");
    stateEl.textContent = isAlias
      ? `超过 Nyquist：采样后看起来是 ${fmt(apparent, 1)} Hz。采样点本身没错，是它们无法区分这两个频率。`
      : `低于 Nyquist：这些采样点能唯一还原 ${fmt(f0, 1)} Hz。`;
    stateEl.style.color = isAlias ? C.rose : C.green;

    const { ctx, w, h } = fit($("#aliasCanvas"), 250);
    bg(ctx, w, h);
    const pl = 30;
    const pr = 12;
    const pt = 30;
    const pb = 24;
    const pw = w - pl - pr;
    const ph = h - pt - pb;
    const mid = pt + ph / 2;
    const dur = 1;
    const xp = (t) => pl + (t / dur) * pw;
    const yp = (v) => mid - v * (ph * 0.42);

    grid(ctx, pl, pt, pl + pw, pt + ph, 8, 4);
    line(ctx, pl, mid, pl + pw, mid, C.gridStrong, 1);

    // alias wave first (behind)
    ctx.beginPath();
    for (let i = 0; i <= 400; i++) {
      const t = (i / 400) * dur;
      const v = Math.sin(2 * Math.PI * signed * t);
      if (i === 0) ctx.moveTo(xp(t), yp(v));
      else ctx.lineTo(xp(t), yp(v));
    }
    ctx.strokeStyle = C.rose;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    // true wave
    ctx.beginPath();
    for (let i = 0; i <= 600; i++) {
      const t = (i / 600) * dur;
      const v = Math.sin(2 * Math.PI * f0 * t);
      if (i === 0) ctx.moveTo(xp(t), yp(v));
      else ctx.lineTo(xp(t), yp(v));
    }
    ctx.strokeStyle = C.amber;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // samples
    for (let n = 0; n <= fs; n++) {
      const t = n / fs;
      const v = Math.sin(2 * Math.PI * f0 * t);
      line(ctx, xp(t), mid, xp(t), yp(v), "rgba(125,211,252,.45)", 1);
      ctx.beginPath();
      ctx.arc(xp(t), yp(v), 2.2, 0, Math.PI * 2);
      ctx.fillStyle = C.sky;
      ctx.fill();
    }

    // legend
    const lx = pl + 4;
    let ly = pt + 6;
    const legend = [
      [C.amber, `真实 ${fmt(f0, 1)} Hz`],
      [C.sky, `采样点 ${fs}/s`],
      [C.rose, `表观 ${fmt(apparent, 1)} Hz`],
    ];
    for (const [color, text] of legend) {
      ctx.fillStyle = color;
      ctx.fillRect(lx, ly - 1.5, 10, 2);
      label(ctx, text, lx + 15, ly, C.muted, "left", MONO_SM);
      ly += 12;
    }

    for (const t of [0, 0.25, 0.5, 0.75, 1]) {
      label(ctx, `${t}s`, xp(t), h - 8, C.dim, t === 0 ? "left" : t === 1 ? "right" : "center", MONO_SM);
    }
  }

  // ───────────────────────────── 05 DFT explorer ─────────────────────────────

  const dft = {
    N: 256,
    win: "rect",
    freq: 30.4,
    pad: false,
    neg: true,
    selK: null,
    lay: null,
  };

  function drawDFT() {
    const fs = 256;
    const N = dft.N;
    const M = dft.pad ? N * 4 : N;
    const w = dft.win === "hann" ? hannPeriodic(N) : rectWindow(N);
    let sumW = 0;
    for (let n = 0; n < N; n++) sumW += w[n];

    const re = new Float64Array(M);
    const im = new Float64Array(M);
    for (let n = 0; n < N; n++) {
      re[n] = Math.cos((2 * Math.PI * dft.freq * n) / fs + 0.25) * w[n];
    }
    fft(re, im);

    const amp = new Float64Array(M);
    const db = new Float64Array(M);
    const ph = new Float64Array(M);
    for (let k = 0; k < M; k++) {
      let a = (2 * Math.hypot(re[k], im[k])) / sumW;
      if (k === 0 || k === M / 2) a /= 2;
      amp[k] = a;
      db[k] = clamp(20 * Math.log10(Math.max(a, 1e-7)), -95, 8);
      ph[k] = Math.atan2(im[k], re[k]);
    }

    // Look for the peak in the positive-frequency half only. The negative
    // twin has the same magnitude for real input, and choosing it would put
    // the leakage window on the wrong side of the spectrum.
    let peakK = 1;
    for (let k = 1; k < M / 2; k++) if (amp[k] > amp[peakK]) peakK = k;
    const signedBin = (k) => (dft.neg && k >= M / 2 ? k - M : k);
    const freqOf = (k) => (signedBin(k) * fs) / M;
    const selK = dft.selK != null && dft.selK < M ? dft.selK : peakK;

    $("#dftFreqo").textContent = `${fmt(dft.freq, 1)} Hz`;
    $("#dftPeak").innerHTML = `峰值 bin <b>${signedBin(peakK)}</b> · <b>${fmt(freqOf(peakK), 2)} Hz</b> · <b>${fmt(db[peakK], 1)} dB</b>`;

    const selAmp = amp[selK];
    $("#dftReadout").innerHTML =
      `选中 k=<b>${signedBin(selK)}</b> · f=<b>${fmt(freqOf(selK), 2)} Hz</b>` +
      ` · |X|=<b>${fmt(selAmp, 3)}</b> · φ=<b>${fmt((ph[selK] * 180) / Math.PI, 1)}°</b>`;

    // leakage: energy outside +/-2 original bins of the peak, positive half only
    const rad = Math.round((2 * M) / N);
    let halfE = 0;
    let mainE = 0;
    for (let k = 1; k <= M / 2; k++) {
      const e = re[k] * re[k] + im[k] * im[k];
      halfE += e;
      if (Math.abs(k - peakK) <= rad) mainE += e;
    }
    const leak = halfE > 0 ? (1 - mainE / halfE) * 100 : 0;
    $("#dftLeak").innerHTML =
      `泄漏：主瓣外 <b>${fmt(leak, 1)}%</b> 的能量 · 原始 bin 间隔 <b>${fmt(fs / N, 2)} Hz</b> · 网格 <b>${fmt(fs / M, 3)} Hz</b>`;

    // display bins
    let bins;
    if (dft.neg) {
      bins = [];
      for (let k = M / 2; k < M; k++) bins.push(k);
      for (let k = 0; k < M / 2; k++) bins.push(k);
    } else {
      bins = [];
      for (let k = 0; k <= M / 2; k++) bins.push(k);
    }
    const fmin = freqOf(bins[0]);
    const fmax = freqOf(bins[bins.length - 1]);

    const { ctx, w: cw, h: ch } = fit($("#dftCanvas"), 330);
    bg(ctx, cw, ch);
    const pl = 44;
    const pr = 14;
    const pt = 16;
    const pb = 22;
    const plotW = cw - pl - pr;
    const phaseH = 70;
    const magH = ch - pt - pb - phaseH - 14;
    const magTop = pt;
    const magBot = pt + magH;
    const phaseTop = magBot + 18;
    const phaseBot = ch - pb;

    const xp = (f) => pl + ((f - fmin) / (fmax - fmin)) * plotW;
    const ydb = (d) => magTop + ((8 - d) / 103) * magH;

    // grid
    ctx.save();
    ctx.strokeStyle = C.grid;
    for (let d = 0; d >= -80; d -= 20) {
      const y = ydb(d);
      ctx.beginPath();
      ctx.moveTo(pl, y);
      ctx.lineTo(pl + plotW, y);
      ctx.stroke();
      label(ctx, `${d}`, pl - 5, y, C.dim, "right", MONO_SM);
    }
    ctx.restore();

    let ticks;
    if (dft.neg) ticks = [-128, -64, 0, 64, 128];
    else ticks = [0, 32, 64, 96, 128];
    for (const f of ticks) {
      if (f < fmin - 0.01 || f > fmax + 0.01) continue;
      const x = xp(f);
      line(ctx, x, magTop, x, phaseBot, C.grid, 1);
      label(ctx, `${f}`, x, phaseBot + 9, C.dim, "center", MONO_SM);
    }
    label(ctx, "Hz", pl + plotW, phaseBot + 9, C.dim, "right", MONO_SM);
    label(ctx, "幅度 dB", pl, 7, C.dim, "left", MONO_SM);
    label(ctx, "相位", pl + plotW, phaseTop - 7, C.dim, "right", MONO_SM);

    // magnitude fill + line
    ctx.beginPath();
    for (let i = 0; i < bins.length; i++) {
      const k = bins[i];
      const x = xp(freqOf(k));
      const y = ydb(db[k]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = C.amber;
    ctx.lineWidth = 1.4;
    ctx.stroke();

    ctx.save();
    ctx.lineTo(xp(freqOf(bins[bins.length - 1])), magBot);
    ctx.lineTo(xp(freqOf(bins[0])), magBot);
    ctx.closePath();
    const grad = ctx.createLinearGradient(0, magTop, 0, magBot);
    grad.addColorStop(0, "rgba(242,181,68,.20)");
    grad.addColorStop(1, "rgba(242,181,68,0)");
    ctx.fillStyle = grad;
    ctx.fill();
    ctx.restore();

    // phase dots, only where the coefficient is strong enough to be meaningful
    const phMid = (phaseTop + phaseBot) / 2;
    line(ctx, pl, phMid, pl + plotW, phMid, C.gridStrong, 1);
    const halfPh = (phaseBot - phaseTop) / 2 - 4;
    ctx.save();
    ctx.fillStyle = C.sky;
    for (const k of bins) {
      if (db[k] < -20) continue;
      const x = xp(freqOf(k));
      const y = phMid - (ph[k] / Math.PI) * halfPh;
      ctx.beginPath();
      ctx.arc(x, y, 1.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
    label(ctx, "+180°", pl - 5, phaseTop + 2, C.dim, "right", MONO_SM);
    label(ctx, "−180°", pl - 5, phaseBot - 2, C.dim, "right", MONO_SM);

    // selected marker
    const sx = xp(freqOf(selK));
    line(ctx, sx, magTop, sx, phaseBot, "rgba(125,211,252,.35)", 1, [3, 3]);
    ctx.beginPath();
    ctx.arc(sx, ydb(db[selK]), 3, 0, Math.PI * 2);
    ctx.fillStyle = C.sky;
    ctx.fill();

    dft.lay = { bins, fmin, fmax, plotW, pl, M, freqOf };
  }

  function bindDFT() {
    $$("#dftN button").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#dftN button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        dft.N = Number(btn.dataset.n);
        dft.selK = null;
        drawDFT();
      });
    });
    $$("#dftWin button").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#dftWin button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        dft.win = btn.dataset.win;
        dft.selK = null;
        drawDFT();
      });
    });
    $("#dftFreq").addEventListener("input", (e) => {
      dft.freq = Number(e.target.value);
      dft.selK = null;
      drawDFT();
    });
    $("#dftPad").addEventListener("change", (e) => {
      dft.pad = e.target.checked;
      dft.selK = null;
      drawDFT();
    });
    $("#dftNeg").addEventListener("change", (e) => {
      dft.neg = e.target.checked;
      dft.selK = null;
      drawDFT();
    });
    const canvas = $("#dftCanvas");
    const pick = (ev) => {
      if (!dft.lay) return;
      const rect = canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      if (x < dft.lay.pl || x > dft.lay.pl + dft.lay.plotW) return;
      const f = dft.lay.fmin + ((x - dft.lay.pl) / dft.lay.plotW) * (dft.lay.fmax - dft.lay.fmin);
      let best = null;
      let bestD = Infinity;
      for (const k of dft.lay.bins) {
        const fk = dft.lay.freqOf(k);
        const d = Math.abs(fk - f);
        if (d < bestD) { bestD = d; best = k; }
      }
      if (best != null) {
        dft.selK = best;
        drawDFT();
      }
    };
    canvas.addEventListener("pointerdown", pick);
    canvas.addEventListener("pointermove", (ev) => { if (ev.buttons) pick(ev); });
  }

  // ───────────────────────────── 06 FFT complexity ─────────────────────────────

  const complexity = {
    Ns: [],
    ops2: [],
    opsF: [],
    ms: [],
    hover: null,
    lay: null,
  };

  function benchFFT(n) {
    const re0 = new Float64Array(n);
    const im0 = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      re0[i] = Math.sin(i * 0.37) + 0.2 * Math.cos(i * 0.11);
      im0[i] = Math.cos(i * 0.21);
    }
    const runs = 7;
    let total = 0;
    for (let r = 0; r < runs; r++) {
      const re = new Float64Array(re0);
      const im = new Float64Array(im0);
      const t0 = performance.now();
      fft(re, im);
      total += performance.now() - t0;
    }
    return total / runs;
  }

  function initComplexity() {
    for (let p = 3; p <= 12; p++) complexity.Ns.push(2 ** p);
    complexity.ops2 = complexity.Ns.map((n) => n * n);
    complexity.opsF = complexity.Ns.map((n) => n * Math.log2(n));
    complexity.ms = complexity.Ns.map((n) => benchFFT(n));
  }

  function drawComplexity() {
    const { ctx, w: cw, h: ch } = fit($("#fftChart"), 300);
    bg(ctx, cw, ch);
    const pl = 52;
    const pr = 16;
    const pt = 18;
    const pb = 30;
    const pw = cw - pl - pr;
    const ph = ch - pt - pb;

    const xmin = 3;
    const xmax = 12;
    const ymin = 0;
    const ymax = 8;
    const xp = (n) => pl + ((Math.log2(n) - xmin) / (xmax - xmin)) * pw;
    const yp = (v) => pt + ((ymax - Math.log10(Math.max(v, 1))) / (ymax - ymin)) * ph;

    // y grid
    for (let e = 0; e <= 8; e++) {
      const y = yp(10 ** e);
      line(ctx, pl, y, pl + pw, y, C.grid, 1);
      const names = ["1", "10", "100", "1k", "10k", "100k", "1M", "10M", "100M"];
      label(ctx, names[e], pl - 6, y, C.dim, "right", MONO_SM);
    }
    for (const n of [8, 64, 512, 4096]) {
      const x = xp(n);
      line(ctx, x, pt, x, pt + ph, C.grid, 1);
      label(ctx, String(n), x, ch - 12, C.dim, "center", MONO_SM);
    }
    label(ctx, "运算量（复数乘加）", pl, 8, C.dim, "left", MONO_SM);

    const drawSeries = (ops, color) => {
      ctx.beginPath();
      ops.forEach((v, i) => {
        const x = xp(complexity.Ns[i]);
        const y = yp(v);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.stroke();
      ops.forEach((v, i) => {
        const x = xp(complexity.Ns[i]);
        const y = yp(v);
        ctx.beginPath();
        ctx.arc(x, y, 2.4, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
      });
    };

    drawSeries(complexity.ops2, C.amber);
    drawSeries(complexity.opsF, C.sky);

    // hover
    if (complexity.hover != null) {
      const i = complexity.hover;
      const n = complexity.Ns[i];
      const x = xp(n);
      line(ctx, x, pt, x, pt + ph, "rgba(255,255,255,.3)", 1, [3, 3]);
      const y2 = yp(complexity.ops2[i]);
      const yf = yp(complexity.opsF[i]);
      ctx.beginPath();
      ctx.arc(x, y2, 4, 0, Math.PI * 2);
      ctx.strokeStyle = C.ink;
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x, yf, 4, 0, Math.PI * 2);
      ctx.stroke();

      const lines = [
        `N = ${n}`,
        `N² = ${fmtInt(complexity.ops2[i])}`,
        `N log₂N = ${fmtInt(complexity.opsF[i])}`,
        `比值 ${fmt(complexity.ops2[i] / complexity.opsF[i], 1)}×`,
        `实测 ${fmt(complexity.ms[i], 3)} ms`,
      ];
      ctx.font = MONO_SM;
      let tw = 0;
      for (const s of lines) tw = Math.max(tw, ctx.measureText(s).width);
      const bw = tw + 16;
      const bh = lines.length * 12 + 10;
      let bx = x + 10;
      if (bx + bw > cw - 4) bx = x - bw - 10;
      let by = yp(complexity.ops2[i]) - bh - 8;
      by = clamp(by, 4, ch - bh - 4);
      ctx.fillStyle = "rgba(8,10,14,.94)";
      ctx.strokeStyle = C.gridStrong;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, by, bw, bh, 6);
      ctx.fill();
      ctx.stroke();
      lines.forEach((s, j) => {
        label(ctx, s, bx + 8, by + 11 + j * 12, j === 0 ? C.ink : j === 4 ? C.green : C.muted, "left", MONO_SM);
      });
    }

    complexity.lay = { xp, pl, pw, xmin, xmax };
  }

  function bindComplexity() {
    const canvas = $("#fftChart");
    const move = (ev) => {
      const lay = complexity.lay;
      if (!lay) return;
      const rect = canvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      if (x < lay.pl || x > lay.pl + lay.pw) {
        if (complexity.hover != null) { complexity.hover = null; drawComplexity(); }
        return;
      }
      const lg = lay.xmin + ((x - lay.pl) / lay.pw) * (lay.xmax - lay.xmin);
      let best = 0;
      let bd = Infinity;
      complexity.Ns.forEach((n, i) => {
        const d = Math.abs(Math.log2(n) - lg);
        if (d < bd) { bd = d; best = i; }
      });
      if (complexity.hover !== best) {
        complexity.hover = best;
        drawComplexity();
      }
      const i = best;
      $("#fftReadout").innerHTML =
        `N=<b>${complexity.Ns[i]}</b> · N²=<b>${fmtInt(complexity.ops2[i])}</b>` +
        ` · N log₂N=<b>${fmtInt(complexity.opsF[i])}</b> · <b>${fmt(complexity.ops2[i] / complexity.opsF[i], 1)}×</b>` +
        ` · 实测 <b>${fmt(complexity.ms[i], 3)} ms</b>`;
    };
    canvas.addEventListener("pointermove", move);
    canvas.addEventListener("pointerdown", move);
    canvas.addEventListener("pointerleave", () => {
      if (complexity.hover != null) {
        complexity.hover = null;
        drawComplexity();
      }
    });
    $("#fftBench").addEventListener("click", () => {
      complexity.ms = complexity.Ns.map((n) => benchFFT(n));
      drawComplexity();
      const i = complexity.hover != null ? complexity.hover : 9;
      $("#fftReadout").innerHTML =
        `N=<b>${complexity.Ns[i]}</b> · 实测 <b>${fmt(complexity.ms[i], 3)} ms</b> · 本机单次运行，仅供量级参考`;
    });
  }

  // ───────────────────────────── 07 windows ─────────────────────────────

  const winState = { pad: 4 };
  const winMetricsCache = {};

  function windowMetrics(kind) {
    const key = kind;
    if (winMetricsCache[key]) return winMetricsCache[key];
    const N = 256;
    const M = 4096;
    const w = kind === "hann" ? hannPeriodic(N) : rectWindow(N);
    const re = new Float64Array(M);
    const im = new Float64Array(M);
    let sum = 0;
    let sq = 0;
    for (let i = 0; i < N; i++) {
      re[i] = w[i];
      sum += w[i];
      sq += w[i] * w[i];
    }
    fft(re, im);
    const mag = new Float64Array(M);
    for (let k = 0; k < M; k++) mag[k] = Math.hypot(re[k], im[k]);

    let q = 1;
    while (q < M / 2 - 1 && mag[q + 1] <= mag[q]) q++;
    const widthBins = (2 * q * N) / M;
    let side = 0;
    for (let k = q + 1; k < M / 2; k++) side = Math.max(side, mag[k]);
    const sideDb = 20 * Math.log10(side / mag[0]);
    const enbw = (N * sq) / (sum * sum);
    const out = { width: widthBins, side: sideDb, enbw };
    winMetricsCache[key] = out;
    return out;
  }

  function windowCurve(kind, M) {
    const N = 256;
    const fs = 256;
    const f0 = 30.4;
    const w = kind === "hann" ? hannPeriodic(N) : rectWindow(N);
    const re = new Float64Array(M);
    const im = new Float64Array(M);
    for (let n = 0; n < N; n++) {
      re[n] = Math.cos((2 * Math.PI * f0 * n) / fs + 0.2) * w[n];
    }
    fft(re, im);
    let peak = 0;
    for (let k = 1; k < M / 2; k++) peak = Math.max(peak, Math.hypot(re[k], im[k]));
    const pts = [];
    for (let k = 0; k <= M / 2; k++) {
      const f = (k * fs) / M;
      const off = f - 30;
      if (off < -8 || off > 8) continue;
      const mag = Math.hypot(re[k], im[k]) / (peak || 1);
      pts.push({ off, db: Math.max(-110, 20 * Math.log10(Math.max(mag, 1e-6))) });
    }
    return pts;
  }

  function drawWindows() {
    const pad = winState.pad;
    const M = 256 * pad;
    const rectPts = windowCurve("rect", M);
    const hannPts = windowCurve("hann", M);
    const rm = windowMetrics("rect");
    const hm = windowMetrics("hann");

    $("#winMetrics").innerHTML =
      `<div><b>${fmt(rm.width, 2)} / ${fmt(hm.width, 2)}</b><span>主瓣宽度（bin）矩形 / Hann</span></div>` +
      `<div><b>${fmt(rm.side, 1)} / ${fmt(hm.side, 1)}</b><span>最高旁瓣（dB）</span></div>` +
      `<div><b>${fmt(rm.enbw, 2)} / ${fmt(hm.enbw, 2)}</b><span>ENBW</span></div>`;
    $("#winPadNote").innerHTML = `补零 <b>${pad}×</b> · 每 Hz <b>${pad}</b> 点 · 主瓣仍 <b>${fmt(rm.width, 2)}</b> / <b>${fmt(hm.width, 2)}</b> bin`;

    const { ctx, w, h } = fit($("#windowCanvas"), 290);
    bg(ctx, w, h);
    const pl = 42;
    const pr = 14;
    const pt = 18;
    const pb = 28;
    const pw = w - pl - pr;
    const ph = h - pt - pb;
    const xmin = -8;
    const xmax = 8;
    const ymin = -105;
    const ymax = 5;
    const xp = (o) => pl + ((o - xmin) / (xmax - xmin)) * pw;
    const yp = (d) => pt + ((ymax - d) / (ymax - ymin)) * ph;

    for (let d = 0; d >= -100; d -= 20) {
      const y = yp(d);
      line(ctx, pl, y, pl + pw, y, C.grid, 1);
      label(ctx, `${d}`, pl - 5, y, C.dim, "right", MONO_SM);
    }
    for (let o = -8; o <= 8; o += 2) {
      const x = xp(o);
      line(ctx, x, pt, x, pt + ph, C.grid, 1);
      label(ctx, `${o > 0 ? "+" : ""}${o}`, x, h - 12, C.dim, "center", MONO_SM);
    }
    label(ctx, "相对 30 Hz 的 bin 偏移", pl + pw, h - 12, C.dim, "right", MONO_SM);
    label(ctx, "dB", pl, 8, C.dim, "left", MONO_SM);

    const plot = (pts, color, width) => {
      ctx.beginPath();
      pts.forEach((p, i) => {
        const x = xp(p.off);
        const y = yp(p.db);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
    };
    plot(rectPts, C.amber, 1.5);
    plot(hannPts, C.sky, 1.5);

    // legend
    let lx = pl + 8;
    let ly = pt + 10;
    for (const [color, text] of [[C.amber, "矩形窗"], [C.sky, "Hann 窗"]]) {
      ctx.fillStyle = color;
      ctx.fillRect(lx, ly - 1.5, 12, 2);
      label(ctx, text, lx + 17, ly, C.muted, "left", MONO_SM);
      ly += 13;
    }
  }

  function bindWindows() {
    $$("#winPad button").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#winPad button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        winState.pad = Number(btn.dataset.pad);
        drawWindows();
      });
    });
  }

  // ───────────────────────────── 08 phase + spectrogram ─────────────────────────────

  function drawPhase() {
    const deg = Number($("#phaseShift").value);
    $("#phaseShifto").textContent = `${deg}°`;
    const phi = (deg * Math.PI) / 180;
    const A = 0.5;
    const f = 3;
    const fs = 512;
    const N = 512;
    const a = new Float64Array(N);
    const b = new Float64Array(N);
    const sum = new Float64Array(N);
    let peak = 0;
    for (let n = 0; n < N; n++) {
      const t = n / fs;
      a[n] = A * Math.sin(2 * Math.PI * f * t);
      b[n] = A * Math.sin(2 * Math.PI * f * t + phi);
      sum[n] = a[n] + b[n];
      peak = Math.max(peak, Math.abs(sum[n]));
    }
    const theory = 2 * A * Math.abs(Math.cos(phi / 2));
    $("#phaseReadout").innerHTML = `合成峰值 <b>${fmt(peak, 3)}</b> · 理论 <b>${fmt(theory, 3)}</b> · 2A|cos(φ/2)|`;

    const { ctx, w, h } = fit($("#phaseCanvas"), 230);
    bg(ctx, w, h);
    const pl = 32;
    const pr = 12;
    const pt = 18;
    const pb = 22;
    const pw = w - pl - pr;
    const ph = h - pt - pb;
    const mid = pt + ph / 2;
    grid(ctx, pl, pt, pl + pw, pt + ph, 8, 4);
    line(ctx, pl, mid, pl + pw, mid, C.gridStrong, 1);
    const yp = (v) => mid - v * (ph / 2 / 1.2);

    for (const [arr, color] of [[a, C.sky], [b, C.rose]]) {
      ctx.beginPath();
      for (let n = 0; n < N; n++) {
        const x = pl + (n / (N - 1)) * pw;
        if (n === 0) ctx.moveTo(x, yp(arr[n]));
        else ctx.lineTo(x, yp(arr[n]));
      }
      ctx.globalAlpha = 0.4;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.beginPath();
    for (let n = 0; n < N; n++) {
      const x = pl + (n / (N - 1)) * pw;
      if (n === 0) ctx.moveTo(x, yp(sum[n]));
      else ctx.lineTo(x, yp(sum[n]));
    }
    ctx.strokeStyle = C.amber;
    ctx.lineWidth = 1.7;
    ctx.stroke();

    for (const s of [0, 0.25, 0.5, 0.75, 1]) {
      label(ctx, `${s}s`, pl + s * pw, h - 8, C.dim, s === 0 ? "left" : s === 1 ? "right" : "center", MONO_SM);
    }
  }

  const chirp = {
    samples: null,
    spec: null,
    bytes: null,
    image: null,
    playing: false,
    audio: null,
  };

  function initChirp() {
    if (chirp.samples) return;
    chirp.samples = decodeI16(DATA.chirp.samples).map((v) => v / 32767);
    chirp.spec = DATA.chirp.spectrogram;
    chirp.bytes = b64Bytes(chirp.spec.mag);

    const W = chirp.spec.frames;
    const H = chirp.spec.bins;
    const off = document.createElement("canvas");
    off.width = W;
    off.height = H;
    const octx = off.getContext("2d");
    const img = octx.createImageData(W, H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const bin = H - 1 - y;
        const q = chirp.bytes[bin * W + x] / 255;
        const [r, g, b] = colormap(q);
        const i = (y * W + x) * 4;
        img.data[i] = r;
        img.data[i + 1] = g;
        img.data[i + 2] = b;
        img.data[i + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    chirp.image = off;
  }

  function drawChirpWave() {
    const { ctx, w, h } = fit($("#chirpWave"), 90);
    bg(ctx, w, h);
    const pl = 10;
    const pr = 10;
    const pt = 10;
    const pb = 10;
    const pw = w - pl - pr;
    const ph = h - pt - pb;
    const mid = pt + ph / 2;
    const data = chirp.samples.slice(0, Math.floor(DATA.chirp.fs * 0.25));
    const cols = Math.max(60, Math.floor(pw));
    line(ctx, pl, mid, pl + pw, mid, C.grid, 1);
    ctx.strokeStyle = "rgba(125,211,252,.75)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < cols; i++) {
      const i0 = Math.floor((i / cols) * data.length);
      const i1 = Math.max(i0 + 1, Math.floor(((i + 1) / cols) * data.length));
      let lo = 1;
      let hi = -1;
      for (let j = i0; j < i1; j++) {
        lo = Math.min(lo, data[j]);
        hi = Math.max(hi, data[j]);
      }
      const x = pl + i + 0.5;
      ctx.moveTo(x, mid - hi * (ph / 2));
      ctx.lineTo(x, mid - lo * (ph / 2));
    }
    ctx.stroke();
    label(ctx, "时域 · 前 0.25 s", pl + 2, 8, C.dim, "left", MONO_SM);
  }

  function drawSpectrogram() {
    initChirp();
    const { ctx, w, h } = fit($("#specCanvas"), 280);
    bg(ctx, w, h);
    const pl = 46;
    const pr = 56;
    const pt = 22;
    const pb = 26;
    const pw = w - pl - pr;
    const ph = h - pt - pb;

    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(chirp.image, pl, pt, pw, ph);
    ctx.restore();

    const fs = DATA.chirp.fs;
    const nyq = fs / 2;
    for (let f = 0; f <= nyq; f += 1000) {
      const y = pt + ph - (f / nyq) * ph;
      line(ctx, pl - 3, y, pl, y, C.gridStrong, 1);
      label(ctx, `${f}`, pl - 6, y, C.dim, "right", MONO_SM);
    }
    label(ctx, "Hz", pl - 6, 8, C.dim, "right", MONO_SM);
    for (let s = 0; s <= 2; s += 0.5) {
      const x = pl + (s / 2) * pw;
      line(ctx, x, pt + ph, x, pt + ph + 3, C.gridStrong, 1);
      label(ctx, `${s}s`, x, h - 10, C.dim, s === 0 ? "left" : s === 2 ? "right" : "center", MONO_SM);
    }

    // compact colour bar in the right margin
    const bx = pl + pw + 10;
    const bw = 8;
    for (let i = 0; i < 64; i++) {
      const t = 1 - i / 63;
      const [r, g, b] = colormap(t);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(bx, pt + (i / 64) * ph, bw, ph / 64 + 1);
    }
    ctx.strokeStyle = C.gridStrong;
    ctx.strokeRect(bx, pt, bw, ph);
    label(ctx, `${chirp.spec.dbMax}`, bx + bw + 4, pt, C.dim, "left", MONO_SM);
    label(ctx, `${chirp.spec.dbMin}`, bx + bw + 4, pt + ph, C.dim, "left", MONO_SM);
    label(ctx, "dB", bx + bw + 4, pt + ph / 2, C.dim, "left", MONO_SM);

    chirp.lay = { pl, pt, pw, ph };
  }

  function bindSpectrogram() {
    const canvas = $("#specCanvas");
    canvas.addEventListener("pointermove", (ev) => {
      if (!chirp.image) return;
      const rect = canvas.getBoundingClientRect();
      const lay = chirp.lay;
      if (!lay) return;
      const x = (ev.clientX - rect.left - lay.pl) / lay.pw;
      const y = (ev.clientY - rect.top - lay.pt) / lay.ph;
      if (x < 0 || x > 1 || y < 0 || y > 1) return;
      const frame = clamp(Math.floor(x * chirp.spec.frames), 0, chirp.spec.frames - 1);
      const bin = clamp(Math.floor((1 - y) * chirp.spec.bins), 0, chirp.spec.bins - 1);
      const q = chirp.bytes[bin * chirp.spec.frames + frame];
      const db = chirp.spec.dbMin + (q / 255) * (chirp.spec.dbMax - chirp.spec.dbMin);
      const t = (frame * chirp.spec.hop) / DATA.chirp.fs;
      const f = (bin * DATA.chirp.fs) / chirp.spec.frame;
      $("#specReadout").innerHTML =
        `t=<b>${fmt(t, 2)} s</b> · f=<b>${fmt(f, 0)} Hz</b> · <b>${fmt(db, 1)} dB</b> · 帧 <b>${frame + 1}</b>/${chirp.spec.frames}`;
    });

    $("#playChirp").addEventListener("click", () => {
      if (chirp.playing) return;
      const AC = window.AudioContext || window.webkitAudioContext;
      const btn = $("#playChirp");
      if (!AC) {
        $("#specReadout").textContent = "这个浏览器不支持 WebAudio，无法播放。";
        return;
      }
      chirp.audio = chirp.audio || new AC();
      const actx = chirp.audio;
      if (actx.state === "suspended") actx.resume();
      const t0 = actx.currentTime + 0.05;
      const dur = DATA.chirp.duration;
      const osc = actx.createOscillator();
      const gain = actx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(DATA.chirp.f0, t0);
      osc.frequency.exponentialRampToValueAtTime(DATA.chirp.f1, t0 + dur);
      gain.gain.setValueAtTime(0.0001, t0);
      gain.gain.linearRampToValueAtTime(0.16, t0 + 0.03);
      gain.gain.setValueAtTime(0.16, t0 + dur - 0.04);
      gain.gain.linearRampToValueAtTime(0.0001, t0 + dur);
      osc.connect(gain);
      gain.connect(actx.destination);
      osc.start(t0);
      osc.stop(t0 + dur + 0.05);
      chirp.playing = true;
      btn.disabled = true;
      btn.textContent = "播放中…";
      setTimeout(() => {
        chirp.playing = false;
        btn.disabled = false;
        btn.textContent = "播放 2 秒扫频";
      }, (dur + 0.15) * 1000);
    });
  }

  // ───────────────────────────── 09 image FFT ─────────────────────────────

  const img = {
    n: 64,
    pixels: null,
    fre: null,
    fim: null,
    baseLog: null,
    energy: 0,
    mask: null,
    kind: "low",
    R: 8,
    painting: false,
    erase: false,
    recon: null,
    srcCanvas: null,
    specCanvas: null,
    stats: null,
  };

  function imgIndex(cx, cy) {
    return (((cy % 64) + 64) % 64) * 64 + (((cx % 64) + 64) % 64);
  }

  function initImage() {
    if (img.pixels) return;
    const n = DATA.image.size;
    img.n = n;
    img.pixels = b64Bytes(DATA.image.pixels);
    img.fre = new Float64Array(n * n);
    img.fim = new Float64Array(n * n);
    for (let i = 0; i < n * n; i++) img.fre[i] = img.pixels[i];
    fft2(img.fre, img.fim, n);

    img.baseLog = new Float64Array(n * n);
    let logMax = 0;
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const cx = x - 32;
        const cy = y - 32;
        const idx = imgIndex(cx, cy);
        const v = Math.log1p(Math.hypot(img.fre[idx], img.fim[idx]));
        img.baseLog[y * n + x] = v;
        logMax = Math.max(logMax, v);
      }
    }
    for (let i = 0; i < img.baseLog.length; i++) {
      img.baseLog[i] = Math.pow(img.baseLog[i] / (logMax || 1), 2.2);
    }

    let e = 0;
    for (let i = 0; i < n * n; i++) e += img.fre[i] ** 2 + img.fim[i] ** 2;
    img.energy = e;
    img.mask = new Uint8Array(n * n);
    img.recon = new Float64Array(n * n);

    // source canvas
    const src = document.createElement("canvas");
    src.width = n;
    src.height = n;
    const sctx = src.getContext("2d");
    const simg = sctx.createImageData(n, n);
    for (let i = 0; i < n * n; i++) {
      const v = img.pixels[i];
      simg.data[i * 4] = v;
      simg.data[i * 4 + 1] = v;
      simg.data[i * 4 + 2] = v;
      simg.data[i * 4 + 3] = 255;
    }
    sctx.putImageData(simg, 0, 0);
    img.srcCanvas = src;

    const spec = document.createElement("canvas");
    spec.width = n;
    spec.height = n;
    img.specCanvas = spec;

    applyMask("low", 8, false);
    updateRecon();
  }

  function applyMask(kind, R, redraw = true) {
    img.mask.fill(0);
    img.kind = kind;
    if (kind === "clear") {
      if (redraw) { updateRecon(); }
      return;
    }
    if (kind === "all") {
      img.mask.fill(1);
      if (redraw) { updateRecon(); }
      return;
    }
    for (let cy = -32; cy < 32; cy++) {
      for (let cx = -32; cx < 32; cx++) {
        const r = Math.hypot(cx, cy);
        let keep = false;
        if (kind === "low") keep = r <= R;
        else if (kind === "high") keep = r > R;
        else if (kind === "band") keep = r > R * 0.55 && r <= R;
        if (keep) img.mask[imgIndex(cx, cy)] = 1;
      }
    }
    if (redraw) updateRecon();
  }

  function paintBrush(cx, cy, erase) {
    const rad = 2.4;
    for (let dy = -3; dy <= 3; dy++) {
      for (let dx = -3; dx <= 3; dx++) {
        if (dx * dx + dy * dy > rad * rad) continue;
        const px = cx + dx;
        const py = cy + dy;
        const v = erase ? 0 : 1;
        img.mask[imgIndex(px, py)] = v;
        img.mask[imgIndex(-px, -py)] = v;
      }
    }
  }

  function updateRecon() {
    const n = img.n;
    const re = new Float64Array(n * n);
    const im = new Float64Array(n * n);
    let kept = 0;
    let e = 0;
    for (let i = 0; i < n * n; i++) {
      if (img.mask[i]) {
        re[i] = img.fre[i];
        im[i] = img.fim[i];
        kept++;
        e += img.fre[i] ** 2 + img.fim[i] ** 2;
      }
    }
    ifft2(re, im, n);
    let se = 0;
    for (let i = 0; i < n * n; i++) {
      img.recon[i] = re[i];
      se += (re[i] - img.pixels[i]) ** 2;
    }
    const rmse = Math.sqrt(se / (n * n));
    img.stats = {
      energy: img.energy > 0 ? (e / img.energy) * 100 : 0,
      kept,
      rmse,
    };
    $("#imgStats").innerHTML =
      `保留能量 <b>${fmt(img.stats.energy, 1)}%</b> · 系数 <b>${img.stats.kept}</b>/4096 · RMSE <b>${fmt(img.stats.rmse, 2)}</b>`;

    drawImageViews();
  }

  function drawImageViews() {
    const n = img.n;

    // original
    {
      const { ctx, w, h } = fitSquare($("#imgSrc"));
      ctx.clearRect(0, 0, w, h);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(img.srcCanvas, 0, 0, w, h);
    }

    // spectrum with mask dimming
    {
      const { ctx, w, h } = fitSquare($("#imgSpec"));
      ctx.clearRect(0, 0, w, h);
      const spec = img.specCanvas;
      const sctx = spec.getContext("2d");
      const data = sctx.createImageData(n, n);
      for (let y = 0; y < n; y++) {
        for (let x = 0; x < n; x++) {
          const cx = x - 32;
          const cy = y - 32;
          const idx = imgIndex(cx, cy);
          const base = img.baseLog[y * n + x];
          const keep = img.mask[idx] === 1;
          const q = keep ? base : base * 0.4;
          const [r, g, b] = colormap(q);
          const i = (y * n + x) * 4;
          data.data[i] = r;
          data.data[i + 1] = g;
          data.data[i + 2] = b;
          data.data[i + 3] = 255;
        }
      }
      sctx.putImageData(data, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(spec, 0, 0, w, h);
      // centre crosshair
      ctx.strokeStyle = "rgba(255,255,255,.22)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(w / 2 - 5, h / 2);
      ctx.lineTo(w / 2 + 5, h / 2);
      ctx.moveTo(w / 2, h / 2 - 5);
      ctx.lineTo(w / 2, h / 2 + 5);
      ctx.stroke();
    }

    // inverse
    {
      const { ctx, w, h } = fitSquare($("#imgOut"));
      ctx.clearRect(0, 0, w, h);
      const off = document.createElement("canvas");
      off.width = n;
      off.height = n;
      const octx = off.getContext("2d");
      const data = octx.createImageData(n, n);
      for (let i = 0; i < n * n; i++) {
        const v = clamp(Math.round(img.recon[i]), 0, 255);
        data.data[i * 4] = v;
        data.data[i * 4 + 1] = v;
        data.data[i * 4 + 2] = v;
        data.data[i * 4 + 3] = 255;
      }
      octx.putImageData(data, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(off, 0, 0, w, h);
    }
  }

  function bindImage() {
    $$("#imgMask button").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#imgMask button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const kind = btn.dataset.mask;
        img.kind = kind;
        applyMask(kind, img.R);
      });
    });
    $("#imgR").addEventListener("input", (e) => {
      img.R = Number(e.target.value);
      $("#imgRo").textContent = String(img.R);
      if (img.kind !== "brush" && img.kind !== "clear" && img.kind !== "all") {
        applyMask(img.kind, img.R, false);
        updateRecon();
      }
    });
    $("#imgErase").addEventListener("change", (e) => {
      img.erase = e.target.checked;
    });

    const canvas = $("#imgSpec");
    const paintAt = (ev) => {
      const rect = canvas.getBoundingClientRect();
      const x = ((ev.clientX - rect.left) / rect.width) * 64;
      const y = ((ev.clientY - rect.top) / rect.height) * 64;
      if (x < 0 || x >= 64 || y < 0 || y >= 64) return;
      const cx = Math.floor(x) - 32;
      const cy = Math.floor(y) - 32;
      paintBrush(cx, cy, img.erase);
      img.kind = "brush";
      $$("#imgMask button").forEach((b) => b.classList.remove("active"));
      updateRecon();
    };
    canvas.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      img.painting = true;
      canvas.setPointerCapture(ev.pointerId);
      paintAt(ev);
    });
    canvas.addEventListener("pointermove", (ev) => {
      if (!img.painting) return;
      ev.preventDefault();
      paintAt(ev);
    });
    const stop = () => { img.painting = false; };
    canvas.addEventListener("pointerup", stop);
    canvas.addEventListener("pointercancel", stop);
    canvas.addEventListener("pointerleave", stop);
  }

  // ───────────────────────────── 10 convolution ─────────────────────────────

  const conv = { N: 256, P: 512, x: null };

  function convSignal() {
    const N = conv.N;
    const x = new Float64Array(N);
    for (let n = 0; n < N; n++) {
      x[n] =
        0.55 * Math.sin((2 * Math.PI * 5 * n) / N) +
        0.28 * Math.sin((2 * Math.PI * 23 * n) / N + 0.7) +
        0.12 * Math.sin((2 * Math.PI * 61 * n) / N);
    }
    x[70] += 0.5;
    x[150] -= 0.4;
    return x;
  }

  function drawConvolution() {
    if (!conv.x) conv.x = convSignal();
    const x = conv.x;
    const N = conv.N;
    const P = conv.P;
    const K = Number($("#convK").value);
    $("#convKo").textContent = String(K);
    const h = new Float64Array(K).fill(1 / K);

    // direct convolution, zero outside
    const direct = new Float64Array(N);
    for (let n = 0; n < N; n++) {
      let s = 0;
      for (let m = 0; m < K; m++) {
        const idx = n - m;
        if (idx >= 0 && idx < N) s += h[m] * x[idx];
      }
      direct[n] = s;
    }

    // FFT-based linear convolution
    const reX = new Float64Array(P);
    const imX = new Float64Array(P);
    const reH = new Float64Array(P);
    const imH = new Float64Array(P);
    for (let i = 0; i < N; i++) reX[i] = x[i];
    for (let i = 0; i < K; i++) reH[i] = h[i];
    fft(reX, imX);
    fft(reH, imH);
    for (let i = 0; i < P; i++) {
      const r = reX[i] * reH[i] - imX[i] * imH[i];
      const im = reX[i] * imH[i] + imX[i] * reH[i];
      reX[i] = r;
      imX[i] = im;
    }
    ifft(reX, imX);

    let err = 0;
    for (let i = 0; i < N; i++) err = Math.max(err, Math.abs(direct[i] - reX[i]));
    $("#convReadout").innerHTML =
      `K=<b>${K}</b> · 直接 <b>${fmtInt(N * K)}</b> 次乘加 · 最大误差 <b>${err.toExponential(1)}</b>`;

    const { ctx, w, h: ch } = fit($("#convCanvas"), 270);
    bg(ctx, w, ch);
    const pl = 34;
    const pr = 12;
    const pt = 18;
    const pb = 24;
    const pw = w - pl - pr;
    const ph = ch - pt - pb;
    const mid = pt + ph / 2;
    let maxY = 0.8;
    for (let i = 0; i < N; i++) {
      maxY = Math.max(maxY, Math.abs(x[i]), Math.abs(direct[i]));
    }
    maxY *= 1.12;
    const xp = (i) => pl + (i / (N - 1)) * pw;
    const yp = (v) => mid - (v / maxY) * (ph / 2);

    grid(ctx, pl, pt, pl + pw, pt + ph, 8, 4);
    line(ctx, pl, mid, pl + pw, mid, C.gridStrong, 1);

    ctx.beginPath();
    for (let i = 0; i < N; i++) {
      if (i === 0) ctx.moveTo(xp(i), yp(x[i]));
      else ctx.lineTo(xp(i), yp(x[i]));
    }
    ctx.strokeStyle = "rgba(152,162,179,.42)";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.beginPath();
    for (let i = 0; i < N; i++) {
      if (i === 0) ctx.moveTo(xp(i), yp(direct[i]));
      else ctx.lineTo(xp(i), yp(direct[i]));
    }
    ctx.strokeStyle = C.amber;
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.beginPath();
    for (let i = 0; i < N; i++) {
      if (i === 0) ctx.moveTo(xp(i), yp(reX[i]));
      else ctx.lineTo(xp(i), yp(reX[i]));
    }
    ctx.strokeStyle = C.sky;
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.setLineDash([]);

    label(ctx, "灰：原信号", pl, 8, C.dim, "left", MONO_SM);
    label(ctx, "琥珀：直接卷积", pl + pw, 8, C.amber, "right", MONO_SM);
    label(ctx, "青虚线：FFT 卷积", pl + pw, 20, C.sky, "right", MONO_SM);

    for (const i of [0, 64, 128, 192, 255]) {
      label(ctx, String(i), xp(i), ch - 9, C.dim, i === 0 ? "left" : i === 255 ? "right" : "center", MONO_SM);
    }
    label(ctx, "n", pl + pw, ch - 9, C.dim, "right", MONO_SM);
  }

  // ───────────────────────────── verification hook ─────────────────────────────

  function crossCheck() {
    const check = DATA.fftCheck;
    const n = check.n;
    const sig = decodeF32(check.signal);
    const refR = decodeF32(check.re);
    const refI = decodeF32(check.im);
    const re = new Float64Array(sig);
    const im = new Float64Array(n);
    fft(re, im);
    let err = 0;
    let norm = 0;
    for (let i = 0; i < n; i++) {
      err = Math.max(err, Math.hypot(re[i] - refR[i], im[i] - refI[i]));
      norm = Math.max(norm, Math.hypot(refR[i], refI[i]));
    }
    return { n, maxAbsError: err, relative: err / Math.max(norm, 1e-12) };
  }

  window.FOURIER = {
    fft,
    ifft,
    fft2,
    ifft2,
    dftNaive,
    hannPeriodic,
    crossCheck,
    data: DATA,
  };

  // ───────────────────────────── boot ─────────────────────────────

  function setupNav() {
    const links = $$(".topnav a");
    if (!links.length || !("IntersectionObserver" in window)) return;
    const map = new Map();
    links.forEach((a) => {
      const el = $(a.getAttribute("href"));
      if (el) map.set(el, a);
    });
    const obs = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          if (e.isIntersecting) {
            links.forEach((a) => a.classList.remove("active"));
            const a = map.get(e.target);
            if (a) a.classList.add("active");
          }
        }
      },
      { rootMargin: "-20% 0px -65% 0px", threshold: 0 }
    );
    map.forEach((_, el) => obs.observe(el));
  }

  function bindHarmonics() {
    const ids = [];
    for (let i = 1; i <= 3; i++) ids.push(`#hA${i}`, `#hF${i}`, `#hP${i}`);
    ids.push("#hNoise");
    ids.forEach((id) => {
      $(id).addEventListener("input", drawHarmonics);
    });
  }

  function bindAlias() {
    $("#aliasFreq").addEventListener("input", drawAlias);
    $$("#aliasFs button").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#aliasFs button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        alias.fs = Number(btn.dataset.fs);
        drawAlias();
      });
    });
  }

  function bindSquare() {
    $("#sqHarm").addEventListener("input", drawSquare);
  }

  function bindPulse() {
    $("#pulseTau").addEventListener("input", drawPulse);
  }

  function bindPhase() {
    $("#phaseShift").addEventListener("input", drawPhase);
  }

  function bindConv() {
    $("#convK").addEventListener("input", drawConvolution);
  }

  const drawers = [];

  function boot() {
    initChirp();
    initComplexity();
    initImage();

    drawers.push(
      drawHero, drawIntro, drawHarmonics, drawSquare, drawPulse, drawAlias,
      drawDFT, drawComplexity, drawWindows, drawPhase, drawChirpWave,
      drawSpectrogram, drawImageViews, drawConvolution
    );

    bindHarmonics();
    bindSquare();
    bindPulse();
    bindAlias();
    bindDFT();
    bindComplexity();
    bindWindows();
    bindPhase();
    bindSpectrogram();
    bindImage();
    bindConv();
    setupNav();

    requestAnimationFrame(() => {
      drawHero();
      drawIntro();
      drawHarmonics();
      drawSquare();
      drawPulse();
      drawAlias();
      drawDFT();
      drawComplexity();
      drawWindows();
      drawPhase();
      drawChirpWave();
      drawSpectrogram();
      // image canvases were painted in initImage; repaint after layout
      drawImageViews();
      drawConvolution();
      $("#dftFreqo").textContent = `${fmt(dft.freq, 1)} Hz`;
    });

    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        for (const fn of drawers) fn();
      }, 140);
    });
  }

  boot();
})();
