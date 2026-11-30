// Pure spectrum logic: comparison and export formats. No DOM, so the same
// code runs in the browser and under `node --test tests/js/*.mjs`.

/**
 * Matched-peak cosine between two peak lists of [m/z, intensity].
 * Peaks pair one-to-one within `tolerance` Da, largest intensity product
 * first; square-root intensities by default, as usual for MS/MS.
 */
export function compareSpectra(aIn, bIn, tolerance = 0.1, sqrtIntensity = true) {
  if (!(tolerance > 0) || !Number.isFinite(tolerance)) throw new Error("tolerance must be a positive number");
  const a = [...aIn].map((p) => [+p[0], +p[1]]).sort((x, y) => x[0] - y[0]);
  const b = [...bIn].map((p) => [+p[0], +p[1]]).sort((x, y) => x[0] - y[0]);
  const wa = weights(a, sqrtIntensity), wb = weights(b, sqrtIntensity);

  const candidates = [];
  let j0 = 0;
  for (let i = 0; i < a.length; i++) {
    while (j0 < b.length && b[j0][0] < a[i][0] - tolerance) j0++;
    for (let j = j0; j < b.length && b[j][0] <= a[i][0] + tolerance; j++) candidates.push([wa[i] * wb[j], i, j]);
  }
  candidates.sort((x, y) => y[0] - x[0] || x[1] - y[1] || x[2] - y[2]);

  const usedA = new Set(), usedB = new Set(), pairs = [];
  for (const [, i, j] of candidates) {
    if (usedA.has(i) || usedB.has(j)) continue;
    usedA.add(i); usedB.add(j); pairs.push([i, j]);
  }
  const norm = Math.hypot(...wa) * Math.hypot(...wb);
  const score = norm ? pairs.reduce((s, [i, j]) => s + wa[i] * wb[j], 0) / norm : 0;
  pairs.sort((p, q) => a[p[0]][0] - a[q[0]][0]);
  return {
    score: Math.min(1, Math.round(score * 10000) / 10000),
    tolerance,
    matched: pairs.length,
    a, b,
    pairs: pairs.map(([i, j]) => ({ i, j, mzA: a[i][0], mzB: b[j][0], delta: b[j][0] - a[i][0], intA: a[i][1], intB: b[j][1] })),
    onlyA: a.map((_, i) => i).filter((i) => !usedA.has(i)),
    onlyB: b.map((_, j) => j).filter((j) => !usedB.has(j)),
  };
}

function weights(peaks, sqrtIntensity) {
  const top = Math.max(0, ...peaks.map((p) => p[1])) || 1;
  return peaks.map((p) => (sqrtIntensity ? Math.sqrt(Math.max(p[1], 0) / top) : Math.max(p[1], 0) / top));
}

export function verdict(score) {
  if (score >= 0.9) return "Very similar: likely the same compound";
  if (score >= 0.7) return "Similar: related compounds, or the same one measured differently";
  if (score >= 0.4) return "Some shared fragments";
  return "Different";
}

// ---------------------------------------------------------------- exports
// Each record: { id, image, metadata: {PEPMASS, ...}, peaks: [[mz, rel]], quality: {score, grade, issues} }

const MGF_ORDER = ["PEPMASS", "CHARGE", "IONMODE", "ADDUCT", "COLLISION_ENERGY", "INSTRUMENT"];
const MSP_FIELDS = [
  ["PEPMASS", "PrecursorMZ"], ["ADDUCT", "Precursor_type"], ["IONMODE", "Ion_mode"],
  ["COLLISION_ENERGY", "Collision_energy"], ["INSTRUMENT", "Instrument_type"], ["FORMULA", "Formula"], ["CHARGE", "Charge"],
];

export const FORMATS = {
  mgf: { label: "MGF", file: "spectra.mgf", mime: "text/plain", hint: "GNPS, MZmine, matchms" },
  msp: { label: "MSP", file: "spectra.msp", mime: "text/plain", hint: "NIST MS Search, MS-DIAL" },
  csv: { label: "CSV", file: "peaks.csv", mime: "text/csv", hint: "One row per peak" },
  report: { label: "QC report", file: "quality_report.csv", mime: "text/csv", hint: "One row per spectrum" },
};

export function toFormat(kind, records) {
  const writer = { mgf: toMgf, msp: toMsp, csv: toCsv, report: toReport }[kind];
  if (!writer) throw new Error(`unknown export format ${kind}`);
  return writer(records);
}

const oneLine = (v) => String(v ?? "").split(/\s+/).filter(Boolean).join(" ");
const n4 = (x) => Number(x).toFixed(4);

export function toMgf(records) {
  return records.map((r) => {
    const meta = Object.fromEntries(Object.entries(r.metadata || {}).filter(([k]) => k !== "TITLE"));
    const keys = [...MGF_ORDER.filter((k) => k in meta), ...Object.keys(meta).filter((k) => !MGF_ORDER.includes(k)).sort()];
    return ["BEGIN IONS", `TITLE=${oneLine(r.id)}`, ...keys.map((k) => `${k}=${oneLine(meta[k])}`),
      ...(r.peaks || []).map(([mz, i]) => `${n4(mz)} ${n4(i)}`), "END IONS"].join("\n");
  }).join("\n\n") + (records.length ? "\n" : "");
}

export function toMsp(records) {
  return records.map((r) => {
    const meta = r.metadata || {};
    const lines = [`Name: ${oneLine(r.id)}`];
    for (const [field, msp] of MSP_FIELDS) {
      let value = meta[field] || "";
      if (field === "PEPMASS") value = String(value).split(/\s+/)[0] || "";
      if (value) lines.push(`${msp}: ${oneLine(value)}`);
    }
    if (r.image) lines.push(`Comments: "extracted from figure ${oneLine(r.image)} with PeakLift"`);
    const peaks = r.peaks || [];
    const top = Math.max(0, ...peaks.map((p) => p[1])) || 1;
    lines.push(`Num Peaks: ${peaks.length}`, ...peaks.map(([mz, i]) => `${n4(mz)} ${Math.round((999 * i) / top)}`));
    return lines.join("\n");
  }).join("\n\n") + (records.length ? "\n" : "");
}

/** A CSV cell, quoted when needed and never readable as a spreadsheet formula. */
export function csvCell(value) {
  let text = oneLine(value);
  if (/^[=+\-@]/.test(text)) text = "'" + text;
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

export function toCsv(records) {
  const rows = ["spectrum_id,image,mz,relative_intensity"];
  for (const r of records) for (const [mz, i] of r.peaks || []) rows.push([csvCell(r.id), csvCell(r.image), n4(mz), n4(i)].join(","));
  return rows.join("\n") + "\n";
}

export function toReport(records) {
  const rows = ["spectrum_id,image,quality_score,quality_grade,peaks,precursor_mz,adduct,formula,issues"];
  for (const r of records) {
    const q = r.quality || {}, meta = r.metadata || {};
    rows.push([
      csvCell(r.id), csvCell(r.image), q.score ?? "", q.grade ?? "", (r.peaks || []).length,
      csvCell(String(meta.PEPMASS || "").split(/\s+/)[0]), csvCell(meta.ADDUCT || ""), csvCell(meta.FORMULA || ""),
      csvCell((q.issues || []).map((x) => x.reason).join(" | ")),
    ].join(","));
  }
  return rows.join("\n") + "\n";
}

// ---------------------------------------------------------------- helpers

export function niceTicks(min, max, count = 6) {
  const span = max - min || 1;
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
  const ticks = [];
  for (let t = Math.ceil(min / step) * step; t <= max + 1e-9; t += step) ticks.push(+t.toFixed(6));
  return ticks;
}

export function precursorOf(metadata) {
  const value = parseFloat(String(metadata?.PEPMASS || "").split(/\s+/)[0]);
  return Number.isFinite(value) ? value : null;
}
