// 2D charts as SVG strings. Hover text lives in data-tip; main.js shows it.
import { niceTicks } from "./spectra.js";

export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
export const fmt = (x, d = 4) => (x === null || x === undefined || Number.isNaN(+x) ? "–" : Number(x).toFixed(d));

/**
 * Stick spectrum. A series with `down: true` is drawn below the axis (mirror
 * plot). Per-peak styling: series.marks[i] = { cls, label, tip }.
 */
export function stickChart(series, { height = 260, labelTop = 5, selected = null } = {}) {
  const W = 900, H = height, m = { l: 48, r: 18, t: 22, b: 34 };
  const all = series.flatMap((s) => s.peaks.map((p) => p[0]));
  if (!all.length) return `<p class="muted">No peaks.</p>`;
  let lo = Math.min(...all), hi = Math.max(...all);
  const padX = Math.max(5, (hi - lo) * 0.04);
  lo = Math.max(0, lo - padX); hi += padX;
  const mirror = series.some((s) => s.down);
  const x = (v) => m.l + ((v - lo) / (hi - lo)) * (W - m.l - m.r);
  const zero = mirror ? m.t + (H - m.t - m.b) / 2 : H - m.b;
  const half = mirror ? (H - m.t - m.b) / 2 : H - m.t - m.b;
  const name = series.map((s) => s.name).join(" versus ");

  let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Stick spectrum: ${esc(name)}">`;
  for (const g of mirror ? [-1, -0.5, 0.5, 1] : [0.25, 0.5, 0.75, 1]) {
    const y = zero - g * half;
    svg += `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${y}" y2="${y}"/>`;
    svg += `<text x="${m.l - 8}" y="${y + 4}" text-anchor="end">${Math.abs(g * 100)}%</text>`;
  }
  for (const t of niceTicks(lo, hi)) svg += `<text x="${x(t)}" y="${H - m.b + 19}" text-anchor="middle">${t}</text>`;
  svg += `<text x="${W - m.r}" y="${H - 4}" text-anchor="end">m/z</text>`;

  for (const s of series) {
    const max = Math.max(...s.peaks.map((p) => p[1]), 1e-9);
    const sign = s.down ? -1 : 1;
    const order = s.peaks.map((_, i) => i).sort((a, b) => s.peaks[b][1] - s.peaks[a][1]);
    // A mark's label replaces the m/z; `label: null` means no label at all.
    const top = order.filter((i) => s.marks?.[i]?.label !== null).slice(0, labelTop);
    s.peaks.forEach(([mz, inten], i) => {
      const rel = inten / max;
      const y = zero - sign * Math.max(rel * half, 1.5);
      const mark = s.marks?.[i];
      const tip = `<b>${esc(s.name)}</b><br>m/z ${fmt(mz)}<br>${fmt(rel * 100, 1)}% intensity${mark?.tip ? `<br>${mark.tip}` : ""}`;
      const sel = selected !== null && selected === i && !s.down ? " sel" : "";
      svg += `<line class="hit" data-peak="${i}" x1="${x(mz)}" x2="${x(mz)}" y1="${zero}" y2="${y}" data-tip="${esc(tip)}"/>`;
      svg += `<line class="${mark?.cls || s.cls}${sel}" x1="${x(mz)}" x2="${x(mz)}" y1="${zero}" y2="${y}"/>`;
    });
    for (const i of top) {
      const [mz, inten] = s.peaks[i];
      const y = zero - sign * ((inten / max) * half + 7);
      const text = s.marks?.[i]?.label ?? mz.toFixed(2);
      svg += `<text class="lbl" x="${x(mz)}" y="${s.down ? y + 10 : y}" text-anchor="middle">${esc(text)}</text>`;
    }
  }
  svg += `<line class="axisline" x1="${m.l}" x2="${W - m.r}" y1="${zero}" y2="${zero}"/>`;
  return svg + `</svg>`;
}

export function legend(items) {
  return `<div class="legend">${items
    .map(([label, color]) => `<span><i class="swatch" style="background:var(${color})"></i>${esc(label)}</span>`)
    .join("")}</div>`;
}
