// A 3D waterfall of stick spectra on a plain 2D canvas: m/z across, one row
// per spectrum going back, intensity up. No WebGL and no library: points are
// projected with a simple perspective camera and drawn back to front.
//
//   const view = new Waterfall3D(canvas, { zoom: true, onHover });
//   view.setSeries([{ label: "0001", color: "--series-1", peaks: [[mz, rel], ...] }, ...]);
//   view.setLinks([{ a: [0, i], b: [1, j] }]);   // e.g. matched peaks in Compare

const reducedMotion = globalThis.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

export class Waterfall3D {
  constructor(canvas, { autoRotate = !reducedMotion, zoom = false, onHover = null, grow = !reducedMotion } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.series = [];
    this.links = [];
    this.yaw = -0.55;
    this.pitch = 0.42;
    this.distance = 4.2;
    this.autoRotate = autoRotate;
    this.onHover = onHover;
    this.lastTouch = -1e9;
    this.growStart = grow ? performance.now() : -1e9;
    this.hover = null;
    this.visible = true;
    this.running = false;
    this.dirty = true;
    this._bind(zoom);
    this._resize();
    this.resizeObserver = new ResizeObserver(() => { this._resize(); this.dirty = true; this._kick(); });
    this.resizeObserver.observe(canvas);
    this.intersection = new IntersectionObserver(([entry]) => { this.visible = entry.isIntersecting; if (this.visible) this._kick(); });
    this.intersection.observe(canvas);
  }

  setSeries(series) {
    this.series = series.filter((s) => s.peaks?.length);
    const all = this.series.flatMap((s) => s.peaks.map((p) => p[0]));
    const lo = all.length ? Math.min(...all) : 0, hi = all.length ? Math.max(...all) : 1;
    const pad = Math.max(5, (hi - lo) * 0.05);
    this.mzLo = Math.max(0, lo - pad);
    this.mzHi = hi + pad;
    this.tops = this.series.map((s) => Math.max(...s.peaks.map((p) => p[1]), 1e-9));
    this.dirty = true;
    this._kick();
  }

  setLinks(links) { this.links = links || []; this.dirty = true; this._kick(); }

  replay() { if (!reducedMotion) this.growStart = performance.now(); this.dirty = true; this._kick(); }

  resetView() { this.yaw = -0.55; this.pitch = 0.42; this.distance = 4.2; this.dirty = true; this._kick(); }

  destroy() {
    this.resizeObserver.disconnect();
    this.intersection.disconnect();
    this.running = false;
    this.destroyed = true;
  }

  // ------------------------------------------------------------ geometry

  _rowZ(i) {
    const n = this.series.length;
    const depth = Math.min(1.6, 0.32 * Math.max(1, n - 1));
    return n <= 1 ? 0 : -depth / 2 + (depth * i) / (n - 1);
  }

  _x(mz) { return -1.15 + (2.3 * (mz - this.mzLo)) / (this.mzHi - this.mzLo || 1); }

  _project(x, y, z) {
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const x1 = cy * x + sy * z, z1 = -sy * x + cy * z;
    const y2 = cp * y - sp * z1, z2 = sp * y + cp * z1;
    const depth = z2 + this.distance;
    const f = (Math.min(this.w, this.h * 1.6) * 1.22) / depth;
    return [this.w / 2 + x1 * f, this.h * 0.58 - (y2 - 0.25) * f, depth];
  }

  // ------------------------------------------------------------ drawing

  _resize() {
    const r = this.canvas.getBoundingClientRect();
    const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
    this.w = Math.max(1, r.width);
    this.h = Math.max(1, r.height);
    this.canvas.width = Math.round(this.w * dpr);
    this.canvas.height = Math.round(this.h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  _color(token) {
    if (!token?.startsWith("--")) return token;
    return getComputedStyle(this.canvas).getPropertyValue(token).trim() || "#888";
  }

  draw(now = performance.now()) {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.w, this.h);
    if (!this.series.length) return;
    const grow = Math.min(1, (now - this.growStart) / 1100);
    const ease = 1 - (1 - grow) ** 3;
    const grid = this._color("--plot-grid"), ink = this._color("--plot-ink"), muted = this._color("--plot-muted");
    const H = 1.0; // world height of the tallest peak

    // Floor: one baseline per row, plus m/z tick lines running back.
    const z0 = this._rowZ(0) - 0.12, z1 = this._rowZ(this.series.length - 1) + 0.12;
    ctx.lineWidth = 1;
    ctx.font = "11px ui-monospace, SFMono-Regular, Consolas, monospace";
    const ticks = niceTicks(this.mzLo, this.mzHi, 6);
    for (const t of ticks) {
      const x = this._x(t);
      const [ax, ay] = this._project(x, 0, z0), [bx, by] = this._project(x, 0, z1);
      ctx.strokeStyle = grid;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      const front = this._project(x, 0, this.yaw > 0 ? z1 + 0.08 : z0 - 0.08);
      ctx.fillStyle = muted;
      ctx.textAlign = "center";
      ctx.fillText(String(t), front[0], front[1] + 14);
    }
    // Intensity scale on the back-left corner.
    const backZ = this.yaw > 0 ? z0 : z1;
    const [vx0, vy0] = this._project(-1.15, 0, backZ), [vx1, vy1] = this._project(-1.15, H, backZ);
    ctx.strokeStyle = grid;
    ctx.beginPath(); ctx.moveTo(vx0, vy0); ctx.lineTo(vx1, vy1); ctx.stroke();
    ctx.fillStyle = muted;
    ctx.textAlign = "right";
    ctx.fillText("100%", vx1 - 6, vy1 + 4);
    const label = this._project(1.15, 0, this.yaw > 0 ? z1 + 0.25 : z0 - 0.25);
    ctx.textAlign = "center";
    ctx.fillText("m/z", label[0], label[1] + 14);

    // Everything with depth goes in one list, drawn far to near.
    const items = [];
    this.series.forEach((s, row) => {
      const z = this._rowZ(row);
      const color = this._color(s.color || "--series-1");
      items.push({ kind: "base", depth: this._project(0, 0, z)[2] + 0.5, row, z, color });
      s.peaks.forEach(([mz, inten], i) => {
        const x = this._x(mz);
        const top = (inten / this.tops[row]) * H * ease;
        const p0 = this._project(x, 0, z), p1 = this._project(x, Math.max(top, 0.004), z);
        const mutedPeak = s.muted?.has?.(i);
        items.push({ kind: "stick", depth: (p0[2] + p1[2]) / 2, p0, p1, row, i, mz, inten: inten / this.tops[row],
          color: mutedPeak ? muted : color, faded: mutedPeak });
      });
    });
    for (const link of this.links) {
      const [ra, ia] = link.a, [rb, ib] = link.b;
      const pa = this.series[ra]?.peaks[ia], pb = this.series[rb]?.peaks[ib];
      if (!pa || !pb) continue;
      const a = this._project(this._x(pa[0]), 0, this._rowZ(ra)), b = this._project(this._x(pb[0]), 0, this._rowZ(rb));
      items.push({ kind: "link", depth: (a[2] + b[2]) / 2 + 0.01, a, b });
    }
    items.sort((p, q) => q.depth - p.depth);

    const nearest = Math.min(...items.map((it) => it.depth)), farthest = Math.max(...items.map((it) => it.depth));
    const fade = (d) => 0.45 + 0.55 * (1 - (d - nearest) / (farthest - nearest || 1));
    for (const it of items) {
      ctx.globalAlpha = fade(it.depth);
      if (it.kind === "base") {
        const [ax, ay] = this._project(-1.15, 0, it.z), [bx, by] = this._project(1.15, 0, it.z);
        ctx.strokeStyle = ink;
        ctx.globalAlpha *= 0.55;
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
        const s = this.series[it.row];
        if (s.label && this.series.length > 1) {
          ctx.globalAlpha = fade(it.depth);
          ctx.fillStyle = ink;
          ctx.textAlign = this.yaw > 0 ? "left" : "right";
          const [lx, ly] = this._project(this.yaw > 0 ? 1.2 : -1.2, 0, it.z);
          ctx.fillText(s.label, lx + (this.yaw > 0 ? 6 : -6), ly + 4);
        }
      } else if (it.kind === "link") {
        ctx.strokeStyle = ink;
        ctx.globalAlpha *= 0.35;
        ctx.setLineDash([3, 3]);
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(it.a[0], it.a[1]); ctx.lineTo(it.b[0], it.b[1]); ctx.stroke();
        ctx.setLineDash([]);
      } else {
        const hovered = this.hover && this.hover.row === it.row && this.hover.i === it.i;
        ctx.strokeStyle = it.color;
        ctx.lineWidth = hovered ? 4 : 2;
        ctx.lineCap = "round";
        if (it.faded) ctx.globalAlpha *= 0.6;
        ctx.beginPath(); ctx.moveTo(it.p0[0], it.p0[1]); ctx.lineTo(it.p1[0], it.p1[1]); ctx.stroke();
        it.screenTop = it.p1;
      }
    }
    ctx.globalAlpha = 1;
    this.items = items;
    if (grow < 1) this.dirty = true;
  }

  // ------------------------------------------------------------ interaction

  _bind(zoom) {
    const c = this.canvas;
    let drag = null;
    c.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch };
      c.setPointerCapture(e.pointerId);
      c.classList.add("grabbing");
      this.lastTouch = performance.now();
    });
    c.addEventListener("pointermove", (e) => {
      if (drag) {
        this.yaw = drag.yaw + (e.clientX - drag.x) * 0.008;
        this.pitch = clamp(drag.pitch + (e.clientY - drag.y) * 0.006, 0.05, 1.25);
        this.lastTouch = performance.now();
        this.dirty = true;
        this._kick();
        return;
      }
      this._pick(e);
    });
    const end = () => { drag = null; c.classList.remove("grabbing"); };
    c.addEventListener("pointerup", end);
    c.addEventListener("pointercancel", end);
    c.addEventListener("pointerleave", () => { if (this.hover) { this.hover = null; this.onHover?.(null); this.dirty = true; this._kick(); } });
    c.addEventListener("dblclick", () => { this.resetView(); this.lastTouch = performance.now(); });
    if (zoom) {
      c.addEventListener("wheel", (e) => {
        e.preventDefault();
        this.distance = clamp(this.distance * (1 + Math.sign(e.deltaY) * 0.08), 2.4, 8);
        this.lastTouch = performance.now();
        this.dirty = true;
        this._kick();
      }, { passive: false });
    }
    c.addEventListener("keydown", (e) => {
      const step = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, -0.08], ArrowDown: [0, 0.08] }[e.key];
      if (step) {
        e.preventDefault();
        this.yaw += step[0];
        this.pitch = clamp(this.pitch + step[1], 0.05, 1.25);
      } else if (zoom && (e.key === "+" || e.key === "=")) this.distance = clamp(this.distance * 0.92, 2.4, 8);
      else if (zoom && e.key === "-") this.distance = clamp(this.distance * 1.08, 2.4, 8);
      else return;
      this.lastTouch = performance.now();
      this.dirty = true;
      this._kick();
    });
  }

  _pick(e) {
    if (!this.items) return;
    const r = this.canvas.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    let best = null, bestD = 12;
    for (const it of this.items) {
      if (it.kind !== "stick" || !it.screenTop) continue;
      // Distance to the stick's segment, so the whole stick is a target.
      const d = segmentDistance(x, y, it.p0[0], it.p0[1], it.screenTop[0], it.screenTop[1]);
      if (d < bestD || (d === bestD && best && it.depth < best.depth)) { best = it; bestD = d; }
    }
    const changed = (best?.row ?? -1) !== (this.hover?.row ?? -1) || (best?.i ?? -1) !== (this.hover?.i ?? -1);
    this.hover = best ? { row: best.row, i: best.i } : null;
    if (changed) {
      this.dirty = true;
      this._kick();
    }
    this.onHover?.(best ? { series: this.series[best.row], mz: best.mz, intensity: best.inten, x: e.clientX, y: e.clientY } : null);
  }

  _kick() {
    if (this.running || this.destroyed) return;
    this.running = true;
    const tick = (now) => {
      if (this.destroyed || !this.canvas.isConnected) { this.running = false; return; }
      const idle = now - this.lastTouch > 4000;
      if (this.autoRotate && idle && this.visible) {
        this.yaw = -0.55 + Math.sin(now / 5200) * 0.5;
        this.dirty = true;
      }
      if (this.dirty && this.visible) { this.dirty = false; this.draw(now); }
      if (this.dirty || (this.autoRotate && this.visible)) requestAnimationFrame(tick);
      else this.running = false;
    };
    requestAnimationFrame(tick);
  }
}

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function segmentDistance(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay;
  const t = clamp(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy || 1), 0, 1);
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

function niceTicks(min, max, count) {
  const span = max - min || 1, raw = span / count, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
  const out = [];
  for (let t = Math.ceil(min / step) * step; t <= max + 1e-9; t += step) out.push(+t.toFixed(4));
  return out;
}
