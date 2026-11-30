"use strict";

// Storage can be blocked (privacy modes, embedded frames); never let that stop the page.
const store = {
  get(key) { try { return localStorage.getItem(key); } catch { return null; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch { /* not persisted */ } },
};

// =====================================================================
// State and small utilities
// =====================================================================

const state = {
  source: store.get("source") || "data",
  tab: "overview",
  images: [],
  image: null,        // selected image name
  trace: null,        // /api/trace result for it
  spectrumId: null,   // selected spectrum within it
  identify: null,     // /api/identify result
  hitIndex: 0,        // selected library hit for the mirror plot
  status: null,
  identifyTimer: null,
  statusTimer: null,
  loadTimer: null,
  selectTimer: null,
  spy: null,
  prefetched: new Set(),
};

const DEMO = { source: "example", image: "0004.png" }; // invented data, safe on screen
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (x, d = 4) => (x === null || x === undefined || Number.isNaN(+x) ? "–" : Number(x).toFixed(d));
const pct = (a, b) => (b ? `${Math.round((100 * a) / b)}%` : "–");
const num = (n) => Number(n).toLocaleString();

// Confidence tiers: status colours, always shown with a word and a shape so colour is never alone.
const TIER = {
  high: { label: "High", color: "--good", icon: "●" },
  medium: { label: "Medium", color: "--warn", icon: "◐" },
  low: { label: "Low", color: "--bad", icon: "○" },
  none: { label: "No answer", color: "--text-tertiary", icon: "–" },
};
function tierBadge(name, measured) {
  const t = TIER[name] || TIER.none;
  const tip = measured && measured.n ? ` data-tip="${esc(`<b>${t.label} confidence</b><br>right ${pct(measured.correct, measured.n)} of the time<br>in ${measured.n} held-out trials`)}"` : "";
  return `<span class="tier" style="--tier:var(${t.color})"${tip}><i aria-hidden="true">${t.icon}</i>${t.label}</span>`;
}

async function api(path, params = {}) {
  const query = new URLSearchParams({ source: state.source, ...params });
  const response = await fetch(`${path}?${query}`);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || response.statusText);
  return body;
}

function countUp(el, target, suffix = "") {
  if (!el) return;
  if (reducedMotion || !Number.isFinite(target)) { el.innerHTML = num(target) + suffix; return; }
  const start = performance.now(), dur = 750;
  let done = false;
  const finish = () => { done = true; el.innerHTML = num(target) + suffix; };
  const tick = (now) => {
    if (done) return;
    const t = Math.min(1, (now - start) / dur);
    if (t >= 1) return finish();
    el.innerHTML = num(Math.round(target * (1 - (1 - t) ** 3))) + suffix;
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  setTimeout(finish, dur + 120); // final value even if frames are throttled; stops the animation
}

// =====================================================================
// Tooltip
// =====================================================================

const tooltip = $("#tooltip");
document.addEventListener("mousemove", (event) => {
  const target = event.target.closest?.("[data-tip]");
  if (!target) { tooltip.hidden = true; return; }
  tooltip.innerHTML = target.getAttribute("data-tip");
  tooltip.hidden = false;
  const pad = 14, box = tooltip.getBoundingClientRect();
  let x = event.clientX + pad, y = event.clientY + pad;
  if (x + box.width > innerWidth - 8) x = event.clientX - box.width - pad;
  if (y + box.height > innerHeight - 8) y = event.clientY - box.height - pad;
  tooltip.style.left = `${x}px`;
  tooltip.style.top = `${y}px`;
});
addEventListener("scroll", () => (tooltip.hidden = true), { passive: true });

// =====================================================================
// Charts (SVG, no library)
// =====================================================================

function niceTicks(min, max, count = 6) {
  const span = max - min || 1;
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
  const ticks = [];
  for (let t = Math.ceil(min / step) * step; t <= max + 1e-9; t += step) ticks.push(+t.toFixed(6));
  return ticks;
}

/** Stick spectrum; a series with `down` is drawn below the axis (mirror plot). */
function stickChart(series, { height = 230, labelTop = 5 } = {}) {
  const W = 880, H = height, m = { l: 46, r: 16, t: 20, b: 32 };
  const all = series.flatMap((s) => s.peaks.map((p) => p[0]));
  if (!all.length) return `<p class="hint">No peaks.</p>`;
  let lo = Math.min(...all), hi = Math.max(...all);
  const padX = Math.max(5, (hi - lo) * 0.04);
  lo = Math.max(0, lo - padX); hi += padX;
  const mirror = series.some((s) => s.down);
  const x = (v) => m.l + ((v - lo) / (hi - lo)) * (W - m.l - m.r);
  const zero = mirror ? m.t + (H - m.t - m.b) / 2 : H - m.b;
  const half = mirror ? (H - m.t - m.b) / 2 : H - m.t - m.b;
  const name = series.map((s) => s.name).join(" vs ");

  let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Stick spectrum: ${esc(name)}">`;
  for (const g of mirror ? [-1, -0.5, 0.5, 1] : [0.25, 0.5, 0.75, 1]) {
    const y = zero - g * half;
    svg += `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${y}" y2="${y}"/>`;
    svg += `<text x="${m.l - 8}" y="${y + 4}" text-anchor="end">${Math.abs(g * 100)}%</text>`;
  }
  for (const t of niceTicks(lo, hi)) svg += `<text x="${x(t)}" y="${H - m.b + 18}" text-anchor="middle">${t}</text>`;
  svg += `<text x="${W - m.r}" y="${H - 3}" text-anchor="end">m/z</text>`;

  for (const s of series) {
    const max = Math.max(...s.peaks.map((p) => p[1]), 1e-9);
    const sign = s.down ? -1 : 1;
    // Optional per-peak styling: s.marks[i] = { cls, label, tip }.
    const order = s.peaks.map((p, i) => i).sort((a, b) => s.peaks[b][1] - s.peaks[a][1]);
    const top = s.marks ? order.filter((i) => s.marks[i]?.label).slice(0, labelTop) : order.slice(0, labelTop);
    s.peaks.forEach(([mz, inten], i) => {
      const rel = inten / max;
      const y = zero - sign * Math.max(rel * half, 1.5);
      const mark = s.marks?.[i];
      const tip = `<b>${esc(s.name)}</b><br>m/z ${fmt(mz)}<br>intensity ${fmt(rel * 100, 1)}%${mark?.tip ? `<br>${mark.tip}` : ""}`;
      svg += `<line class="hit" x1="${x(mz)}" x2="${x(mz)}" y1="${zero}" y2="${y}" data-tip="${esc(tip)}"/>`;
      svg += `<line class="${mark?.cls || s.cls}" x1="${x(mz)}" x2="${x(mz)}" y1="${zero}" y2="${y}"/>`;
    });
    for (const i of top) {
      const [mz, inten] = s.peaks[i];
      const y = zero - sign * ((inten / max) * half + 6);
      const text = s.marks?.[i]?.label ?? mz.toFixed(2);
      svg += `<text class="lbl" x="${x(mz)}" y="${s.down ? y + 10 : y}" text-anchor="middle">${esc(text)}</text>`;
    }
  }
  svg += `<line class="axisline" x1="${m.l}" x2="${W - m.r}" y1="${zero}" y2="${zero}"/>`;
  return svg + `</svg>`;
}

function legend(items) {
  return `<div class="legend">${items
    .map(([label, color]) => `<span><i class="swatch" style="background:var(${color})"></i>${esc(label)}</span>`)
    .join("")}</div>`;
}

function barChart(rows, total) {
  if (!rows.length) return `<p class="hint">No header fields were read.</p>`;
  const W = 560, rowH = 30, labelW = 150, H = rows.length * rowH + 4;
  const max = Math.max(...rows.map((r) => r.count));
  let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Header fields read, by count">`;
  rows.forEach((r, i) => {
    const y = i * rowH + 2;
    const w = Math.max(3, ((W - labelW - 90) * r.count) / max);
    const tip = `<b>${esc(r.field)}</b><br>${num(r.count)} of ${num(total)} spectra (${pct(r.count, total)})`;
    svg += `<text x="${labelW - 10}" y="${y + 18}" text-anchor="end">${esc(r.field)}</text>`;
    svg += `<rect class="bar" x="${labelW}" y="${y + 7}" width="${w}" height="15" rx="4" data-tip="${esc(tip)}"/>`;
    svg += `<text class="lbl" x="${labelW + w + 8}" y="${y + 18}">${num(r.count)} · ${pct(r.count, total)}</text>`;
  });
  return svg + `</svg>`;
}

// =====================================================================
// System status
// =====================================================================

async function refreshStatus() {
  const pill = $("#status-pill");
  clearTimeout(state.statusTimer);
  try {
    const s = await (await fetch("/api/status")).json();
    state.status = s;
    const ref = s.reference, deps = s.dependencies;
    const live = deps.cv2 && deps["tesseract binary"];
    if (ref.state === "ready" && live) { pill.className = "pill ok"; pill.textContent = "Live · every stage"; }
    else if (ref.state === "loading") { pill.className = "pill busy"; pill.textContent = "Loading library…"; }
    else { pill.className = "pill err"; pill.textContent = live ? "Live extraction · saved answers" : "Saved results mode"; }
    pill.title = ref.message;

    const select = $("#source");
    if (!select.options.length) {
      for (const [key, info] of Object.entries(s.sources)) {
        const opt = new Option(info.label + (info.available ? "" : " (missing)"), key);
        opt.disabled = !info.available;
        select.add(opt);
      }
      if (!s.sources[state.source]?.available) state.source = Object.keys(s.sources).find((k) => s.sources[k].available) || "example";
      select.value = state.source;
    }

    const rows = Object.entries(deps)
      .map(([k, ok]) => `<span>${esc(k)}</span><span class="${ok ? "yes" : "no"}">${ok ? "available" : "missing"}</span>`)
      .join("");
    $("#deps").innerHTML =
      `<div class="deps">${rows}<span>reference library</span><span class="${ref.state === "ready" ? "yes" : "no"}">${esc(ref.state)}</span></div>` +
      `<p class="hint">${esc(ref.message)}</p>` +
      (deps["tesseract binary"] ? "" : `<div class="banner warn"><div>Tesseract isn't installed, so live extraction can't run. The explorer shows the spectra already in <code>spectra.mgf</code>.</div></div>`);

    // Keep checking while not ready, so a restarted server shows up without a reload.
    if (ref.state !== "ready") state.statusTimer = setTimeout(refreshStatus, ref.state === "loading" ? 3000 : 30000);
    return s;
  } catch {
    pill.className = "pill err";
    pill.textContent = "Backend offline";
    state.statusTimer = setTimeout(refreshStatus, 10000);
  }
}

// =====================================================================
// Overview
// =====================================================================

const PHASES = [
  {
    title: "Read the images", out: "→ spectra.mgf",
    steps: [
      ["Straighten", "darkness map from the minimum colour channel; scans deskewed by the x-axis slope"],
      ["Find panels", "long lines with evenly spaced ticks are x-axes; stacked plots split into a, b, c"],
      ["Calibrate m/z", "OCR the tick numbers, fit a robust line, then refine it with printed peak labels"],
      ["Measure sticks", "columns standing on the axis; fused blobs split where the ink per row drops"],
      ["Read the header", "precursor, charge, adduct, energy, instrument: only what is printed"],
    ],
  },
  {
    title: "Name the molecules", out: "→ structures.csv",
    steps: [
      ["Library search", "binned cosine shortlist over 156k reference spectra, then greedy peak matching"],
      ["Analogues", "peaks shifted by the precursor difference find relatives, not just exact matches"],
      ["Candidate fallback", "fragment 1,500 structures in silico and keep the one that explains most intensity"],
      ["Printed formula", "when the figure shows one, it narrows both searches"],
    ],
  },
  {
    title: "Find the binders", out: "→ targets.csv · poses/",
    steps: [
      ["Prepare pockets", "parse the five receptors and build scoring grids around each binding box"],
      ["Dock", "Vina-style scoring re-implemented in NumPy; every identified molecule into every pocket"],
      ["Rank", "affinity plus selectivity across the five proteins; top three per target"],
      ["Write poses", "rank-1 pose in the PDB's own coordinate frame"],
    ],
  },
];

async function renderOverview() {
  $("#phases").innerHTML = PHASES.map((p, i) => `
    <article class="phase">
      <div class="phase-head"><span class="phase-num">${i + 1}</span><h3>${p.title}</h3></div>
      <p class="out">${p.out}</p>
      <ol>${p.steps.map(([b, s]) => `<li><span><b>${b}.</b> ${s}</span></li>`).join("")}</ol>
    </article>`).join("");

  try {
    const o = await api("/api/overview");
    const steps = [
      { label: "Input", value: o.images, what: "spectrum pictures", note: `${num(o.jpeg)} JPEG · ${num(o.stacked_images)} with stacked panels`, go: ["explorer", "Open the explorer"] },
      { label: "Stage 1", value: o.spectra, what: "spectra read", note: `${pct(o.with_peaks, o.spectra)} with peaks · median ${o.median_peaks} each`, go: ["explorer", "See one being read"] },
      { label: "Stage 2", value: o.structures_named, what: "molecules named", note: `of ${num(o.structures_rows)} spectra (${pct(o.structures_named, o.structures_rows)})`, go: ["explorer", "See how one is named"] },
      { label: "Stage 3", value: o.targets_covered, suffix: "<small>/ 5</small>", what: "proteins matched", note: `${o.target_guesses} ranked guesses in targets.csv`, go: ["binders", "See the binders"], final: true },
    ];
    $("#funnel").innerHTML = steps.map((s, i) => `
      <li class="${s.final ? "final" : ""}">
        <span class="step-label">${s.label}</span>
        <span class="big" data-count="${i}">0</span>
        <span class="what">${s.what}</span>
        <span class="note">${esc(s.note)}</span>
        <button class="go" type="button" data-tab-link="${s.go[0]}">${s.go[1]} →</button>
      </li>`).join("");
    steps.forEach((s, i) => countUp($(`[data-count="${i}"]`), s.value, s.suffix || ""));
    $("#field-chart").innerHTML = barChart(o.fields, o.spectra);
    $("#confidence-body").innerHTML = confidenceSummary(o.confidence, o.structures_rows);
  } catch (error) {
    $("#funnel").innerHTML = `<li class="banner err">${esc(error.message)}</li>`;
  }
}

/** How many answers sit in each tier, and how often each tier was right when tested. */
function confidenceSummary(c, total) {
  if (!c || !c.recorded) {
    return `<p class="hint">No confidence tiers recorded for this source. <code>uv run biohack-identify</code> writes them to <code>outputs/identifications.csv</code>; <code>--calibrate</code> measures each tier.</p>`;
  }
  const measured = c.tiers?.tiers || {};
  const order = ["high", "medium", "low", "none"];
  const max = Math.max(...order.map((k) => c.counts[k] || 0), 1);
  let expected = 0, covered = 0;
  const rows = order.map((k) => {
    const count = c.counts[k] || 0, m = measured[k], t = TIER[k];
    if (m && m.n && count) { expected += count * m.accuracy; covered += count; }
    const w = Math.max(count ? 1.5 : 0, (100 * count) / max);
    const tip = `<b>${t.label}</b>: ${num(count)} of ${num(total)} answers${m && m.n ? `<br>right ${pct(m.correct, m.n)} of the time in ${m.n} held-out trials` : ""}`;
    return `<div class="conf-row" data-tip="${esc(tip)}">
      ${tierBadge(k)}
      <span class="conf-track"><span class="conf-bar" style="width:${w}%;background:var(${t.color})"></span></span>
      <span class="conf-count">${num(count)}</span>
      <span class="conf-acc">${m && m.n && k !== "none" ? `right <b>${pct(m.correct, m.n)}</b> <small>of ${m.n} tests</small>` : k === "none" ? "" : `<small>not measured</small>`}</span>
    </div>`;
  }).join("");
  const text = order.filter((k) => k !== "none").map((k) => `<dt>${tierBadge(k)}</dt><dd>${esc(c.text[k])}</dd>`).join("");
  const f = c.formula;
  return `<div class="conf-rows" role="table" aria-label="Answers by confidence tier">${rows}</div>
    ${covered ? `<p class="conf-expected">Weighting each tier by how often it was right suggests about <b>${num(Math.round(expected))}</b> of the ${num(c.recorded)} answers are correct. That's an estimate, not a score.</p>` : ""}
    <dl class="tier-key">${text}</dl>
    <p class="hint">Measured with <code>biohack-identify --calibrate</code>: library spectra the search can't see, degraded the way our images degrade a spectrum, each tested with and without a printed precursor. The candidate route was right 13–31% of the time whatever it scored, so no candidate answer ranks above Low.</p>
    ${f ? `<div class="banner ok"><div><b>No database at all:</b> from the precursor mass and fragments alone, the true molecular formula ranks first for <b>${pct(f.top1 * f.spectra, f.spectra)}</b> of ${f.spectra} held-out library spectra, and in the top five for ${pct(f.top5 * f.spectra, f.spectra)}. See stage 5 of any spectrum.</div></div>` : ""}`;
}

// =====================================================================
// Explorer: image list
// =====================================================================

async function loadImages() {
  try {
    state.images = (await api("/api/images")).images;
  } catch {
    state.images = [];
  }
  renderImageList();
  if (!state.image) renderEmptyExplorer();
}

function visibleImages() {
  const filter = $("#filter").value.trim().toLowerCase();
  const tier = $("#tier-filter").value;
  return state.images.filter((im) => im.name.toLowerCase().includes(filter) && (!tier || (im.tiers || []).includes(tier)));
}

/** The image's weakest answer decides its marker: one shaky panel makes the image shaky. */
function imageTier(im) {
  const tiers = (im.tiers || []).filter(Boolean);
  return ["none", "low", "medium", "high"].find((k) => tiers.includes(k)) || "";
}

function renderImageList() {
  const shown = visibleImages();
  $("#image-count").textContent = `${num(shown.length)} of ${num(state.images.length)} images`;
  $("#image-list").innerHTML = shown
    .slice(0, 2000)
    .map((im) => {
      const tag = im.ids.length > 1 ? `<span class="tag">${im.ids.length} panels</span>` : im.ids.length ? "" : `<span class="tag">no MGF</span>`;
      const sel = im.name === state.image;
      const tier = imageTier(im), t = TIER[tier];
      const mark = t ? `<i class="tier-dot" style="--tier:var(${t.color})" title="${esc(t.label)} confidence" aria-label="${esc(t.label)} confidence">${t.icon}</i>` : "";
      return `<button type="button" role="option" aria-selected="${sel}" data-name="${esc(im.name)}" tabindex="${sel ? 0 : -1}">${mark}${esc(im.name)}${tag}</button>`;
    })
    .join("");
  $(`#image-list [aria-selected="true"]`)?.scrollIntoView({ block: "nearest" });
}

function renderEmptyExplorer() {
  $("#stage-nav").hidden = true;
  $("#stages").innerHTML = `
    <div class="card empty-state">
      <svg viewBox="0 0 64 64" aria-hidden="true"><path d="M8 52h48M16 52V36M26 52V14M36 52V28M46 52V40"/><circle cx="26" cy="12" r="3"/></svg>
      <h2>Pick an image to watch the pipeline read it</h2>
      <p>The extractor runs live on your choice. You'll see the axes, sticks and labels it found, the m/z calibration, the spectrum it wrote, and how the molecule was named.</p>
      <button class="btn primary" type="button" data-demo>
        <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M7 5l8 5-8 5z" class="fill"/></svg>Run the example
      </button>
    </div>`;
}

function stepImage(delta) {
  const shown = visibleImages();
  if (!shown.length) return;
  const i = shown.findIndex((im) => im.name === state.image);
  const next = shown[Math.max(0, Math.min(shown.length - 1, (i < 0 ? -1 : i) + delta))];
  if (!next || next.name === state.image) return;
  state.image = next.name;
  renderImageList();
  // Debounce: holding an arrow key should not start an OCR run per image.
  clearTimeout(state.selectTimer);
  state.selectTimer = setTimeout(() => selectImage(next.name), 280);
}

// =====================================================================
// Explorer: stages
// =====================================================================

async function selectImage(name) {
  state.image = name;
  state.trace = null;
  state.spectrumId = null;
  renderImageList();
  history.replaceState(null, "", `#${state.source}/${encodeURIComponent(name)}`);
  showLoading(name);
  try {
    const trace = await api("/api/trace", { name });
    if (state.image !== name) return;
    state.trace = trace;
    const ids = trace.live ? trace.spectra.map((s) => s.id) : Object.keys(trace.submitted);
    state.spectrumId = ids[0] || null;
    renderStages();
    prefetchNeighbours(name);
  } catch (error) {
    if (state.image === name) $("#stages").innerHTML = `<div class="card"><div class="banner err"><div>${esc(error.message)}</div></div></div>`;
  } finally {
    if (state.image === name) clearInterval(state.loadTimer);
  }
}

const EXTRACT_STEPS = ["straighten", "find panels & axes", "read tick numbers", "measure sticks", "read labels & header", "write MGF"];

function showLoading(name) {
  clearInterval(state.loadTimer);
  state.spy?.disconnect();
  $("#stage-nav").hidden = false;
  $("#stage-nav-title").textContent = name;
  $$("#stage-nav a").forEach((a) => a.classList.toggle("active", a.dataset.stage === "1"));
  const started = performance.now();
  const url = `/api/image?${new URLSearchParams({ source: state.source, name })}`;
  // The figure is on screen immediately; only the overlay waits for OCR.
  $("#stages").innerHTML = `
    <section class="card stage" id="stage-1">
      ${stageHead(1, "Image, panels and sticks", `<span id="elapsed">0.0 s</span>`)}
      <p class="stage-sub">Reading the figure. The overlay appears as soon as the extractor finishes.</p>
      <div class="image-stage">
        <div class="loading-steps" aria-hidden="true">${EXTRACT_STEPS.map((s) => `<span>${esc(s)}</span>`).join("")}</div>
        <div class="image-wrap scanning"><img src="${url}" alt="Spectrum figure ${esc(name)}"><div class="scanline"></div></div>
      </div>
    </section>
    <div class="card"><div class="skeleton" style="height:20px;width:35%;margin-bottom:14px"></div><div class="skeleton" style="height:120px"></div></div>`;
  state.loadTimer = setInterval(() => {
    const el = $("#elapsed");
    if (el) el.textContent = `${((performance.now() - started) / 1000).toFixed(1)} s`;
  }, 100);
}

/** Warm the server's cache for the images either side, so stepping is instant. */
function prefetchNeighbours(name) {
  const shown = visibleImages();
  const i = shown.findIndex((im) => im.name === name);
  if (i < 0) return;
  for (const next of [shown[i + 1], shown[i - 1]]) {
    if (!next || state.prefetched.has(state.source + next.name)) continue;
    state.prefetched.add(state.source + next.name);
    const query = new URLSearchParams({ source: state.source, name: next.name });
    fetch(`/api/trace?${query}`).catch(() => {});
  }
}

// ---------------------------------------------------------------------
// Upload: the viewer's user drops in a figure of their own, and it goes
// through exactly the same pipeline as the challenge images.
// ---------------------------------------------------------------------

async function uploadFiles(files) {
  const images = [...files].filter((f) => /\.(png|jpe?g)$/i.test(f.name));
  if (!images.length) {
    setUploadNote("Only PNG and JPEG figures can be read.", true);
    return;
  }
  setUploadNote(`Uploading ${images.length} image${images.length > 1 ? "" : ""}…`);
  let first = null;
  for (const file of images) {
    try {
      const response = await fetch(`/api/upload?name=${encodeURIComponent(file.name)}`, { method: "POST", body: file });
      const body = await response.json();
      if (!response.ok) throw new Error(body.error || response.statusText);
      first = first || body.name;
    } catch (error) {
      setUploadNote(error.message, true);
      return;
    }
  }
  setUploadNote("");
  if (state.source !== "upload") setSource("upload", { quiet: true });
  await loadImages();
  if (first) selectImage(first);
}

function setUploadNote(text, bad = false) {
  const note = $("#upload-note");
  if (!note) return;
  note.textContent = text;
  note.classList.toggle("bad", bad);
}

function stageHead(n, title, meta = "") {
  return `<div class="stage-head"><span class="stage-num">${n}</span><h2>${title}</h2><span class="meta">${meta}</span></div>`;
}

function renderStages() {
  const t = state.trace;
  $("#stage-nav-title").textContent = t.name;
  let html = "";

  if (!t.live) {
    html += `<div class="banner warn"><div><b>Showing saved results.</b> Live extraction couldn't run on this machine, so these stages show what the pipeline already wrote to <code>spectra.mgf</code>.<pre>${esc(t.error)}</pre></div></div>`;
  }

  // Stage 1: image and overlay
  html += `<section class="card stage" id="stage-1">${stageHead(1, "Image, panels and sticks", t.live ? `${t.panels.length} panel${t.panels.length === 1 ? "" : "s"} · ${t.seconds}s` : "")}
    <p class="stage-sub">${t.live ? "Everything the extractor found, drawn over the figure. Hover any mark for its values." : "The figure as received."}</p>
    <div class="image-stage">`;
  if (t.live) {
    html += `<div class="toggles" role="group" aria-label="Overlay layers">
      ${[["panels", "--series-3", "Panels & axis"], ["ticks", "--text-secondary", "Ticks read"], ["sticks", "--series-1", "Sticks found"], ["labels", "--series-2", "Labels matched"]]
        .map(([k, c, l]) => `<label class="toggle"><input type="checkbox" data-layer="${k}" checked><i class="swatch" style="background:var(${c})"></i>${esc(l)}</label>`).join("")}
    </div>`;
  }
  html += `<div class="image-wrap"><img src="/api/image?${new URLSearchParams({ source: state.source, name: t.name })}" alt="Spectrum figure ${esc(t.name)}">${t.live ? overlaySvg(t) : ""}</div>`;
  html += `</div></section>`;

  if (t.live) html += calibrationCard(t);
  html += peaksCard(t);
  html += `<section class="card stage" id="stage-4">${stageHead(4, "Identification", "")}
    <p class="stage-sub">Library search first; candidate structures if nothing in the library convinces.</p>
    <div id="identify-body"><div class="skeleton" style="height:180px"></div></div></section>`;
  html += `<section class="card stage" id="stage-5">${stageHead(5, "Without any database", "formula first")}
    <p class="stage-sub">What this spectrum says with no library and no candidate list: the molecular formula from the precursor, checked against the fragments. This is the first step for a molecule nobody has measured before.</p>
    <div id="denovo-body"><div class="skeleton" style="height:160px"></div></div></section>`;

  $("#stages").innerHTML = html;
  setupScrollSpy();
  loadIdentification();
  loadDenovo();
}

function overlaySvg(t) {
  const [W, H] = t.image_size;
  const ns = `vector-effect="non-scaling-stroke"`;
  const dot = Math.max(5, W / 140); // markers stay visible when a big image is shown small
  let svg = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true"><g data-layer="panels">`;
  t.panels.forEach((p, i) => {
    const b = p.box;
    const tip = `<b>Panel ${esc(p.spectrum_id ?? i)}</b><br>rows ${b.top}–${b.baseline_bottom}, columns ${b.left}–${b.right}<br>${b.boxed ? "framed" : "open"} axes`;
    svg += `<rect x="${b.left}" y="${b.top}" width="${b.right - b.left}" height="${b.baseline_top - b.top}" fill="var(--series-3)" fill-opacity="0.05" stroke="var(--series-3)" stroke-width="2" ${ns} data-tip="${esc(tip)}"/>`;
    svg += `<line x1="${b.left}" x2="${b.right}" y1="${p.baseline}" y2="${p.baseline}" stroke="var(--series-3)" stroke-width="2" ${ns}/>`;
  });
  svg += `</g><g data-layer="ticks">`;
  const last = t.panels[t.panels.length - 1]?.box;
  if (last) {
    const read = new Map(t.tick_readings.map((r) => [r.x, r.value]));
    for (const x of t.ticks) {
      const value = read.get(x);
      const tip = value !== undefined ? `Tick at column ${fmt(x, 1)}<br>OCR read <b>${value}</b>` : `Tick at column ${fmt(x, 1)}<br>number not read`;
      svg += `<circle cx="${x}" cy="${last.baseline_bottom + dot}" r="${dot}" fill="${value !== undefined ? "#6b7280" : "none"}" stroke="#6b7280" stroke-width="1.5" ${ns} data-tip="${esc(tip)}"/>`;
    }
  }
  svg += `</g><g data-layer="sticks">`;
  const cal = t.calibration;
  for (const p of t.panels) {
    for (const s of p.sticks) {
      const mz = cal ? cal.slope * s.x + cal.intercept : null;
      const tip = `<b>Stick</b> in ${esc(p.spectrum_id)}<br>column ${fmt(s.x, 2)} · height ${fmt(s.height, 1)} px${mz !== null ? `<br>≈ m/z ${fmt(mz)}` : ""}`;
      svg += `<line x1="${s.x}" x2="${s.x}" y1="${p.baseline}" y2="${s.top_row}" stroke="var(--series-1)" stroke-width="2.5" stroke-opacity="0.9" ${ns}/>`;
      svg += `<line x1="${s.x}" x2="${s.x}" y1="${p.baseline}" y2="${s.top_row}" stroke="transparent" stroke-width="12" ${ns} data-tip="${esc(tip)}"/>`;
    }
  }
  svg += `</g><g data-layer="labels">`;
  for (const p of t.panels) {
    for (const l of p.labels) {
      if (l.stick_x === undefined) continue;
      const tip = `<b>Label ${l.value}</b>${l.adduct ? ` ${esc(l.adduct)}` : ""}<br>on stick at column ${fmt(l.stick_x, 2)}<br>residual ${fmt(l.residual_da, 4)} Da`;
      svg += `<circle cx="${l.stick_x}" cy="${l.stick_top}" r="${dot * 1.1}" fill="var(--series-2)" stroke="#fff" stroke-width="2" ${ns} data-tip="${esc(tip)}"/>`;
    }
  }
  return svg + `</g></svg>`;
}

function calibrationCard(t) {
  const eq = (c) => (c ? `m/z = ${fmt(c.slope, 6)} × col ${c.intercept >= 0 ? "+" : "−"} ${fmt(Math.abs(c.intercept), 3)}` : "–");
  const labels = t.panels.flatMap((p) => p.labels.map((l) => ({ ...l, panel: p.spectrum_id })));
  const matched = labels.filter((l) => l.residual_da !== undefined);
  const rms = matched.length ? Math.sqrt(matched.reduce((a, l) => a + l.residual_da ** 2, 0) / matched.length) : null;
  return `<section class="card stage" id="stage-2">${stageHead(2, "Axis calibration", `from ${esc(t.calibration_source ?? "nothing")}`)}
    <p class="stage-sub">Tick numbers give a rough pixel-to-m/z line; printed peak labels, read to 3–5 decimals, sharpen it.</p>
    ${t.calibration ? "" : `<div class="banner err"><div>No calibration could be fitted, so no peaks were written for this image.</div></div>`}
    <div class="stat-row">
      <div class="stat"><div class="k">Ticks read</div><div class="v">${t.tick_readings.length} / ${t.ticks.length}</div></div>
      <div class="stat"><div class="k">Labels on sticks</div><div class="v">${matched.length} / ${labels.length}</div></div>
      <div class="stat"><div class="k">RMS label residual</div><div class="v">${rms !== null ? fmt(rms, 3) + " Da" : "–"}</div></div>
      <div class="stat"><div class="k">Pixel width</div><div class="v">${t.calibration ? fmt(t.calibration.slope, 3) + " Da" : "–"}</div></div>
    </div>
    <dl class="kv" style="margin-bottom:14px">
      <dt>Rough, from ticks</dt><dd>${eq(t.rough_calibration)}</dd>
      <dt>Refined, from labels</dt><dd>${eq(t.calibration)}</dd>
    </dl>
    <div class="grid2">
      <div><h3 style="margin-top:0">Tick numbers</h3>
        <div class="scroll"><table><thead><tr><th class="num">column</th><th class="num">read</th><th class="num">fit error px</th></tr></thead><tbody>
        ${t.tick_readings.map((r) => {
          const c = t.rough_calibration;
          const err = c ? (c.slope * r.x + c.intercept - r.value) / c.slope : null;
          return `<tr><td class="num">${fmt(r.x, 1)}</td><td class="num">${r.value}</td><td class="num">${fmt(err, 2)}</td></tr>`;
        }).join("") || `<tr><td colspan="3" class="hint">No tick numbers read.</td></tr>`}
        </tbody></table></div></div>
      <div><h3 style="margin-top:0">Peak labels</h3>
        <div class="scroll"><table><thead><tr><th>panel</th><th class="num">label</th><th>adduct</th><th class="num">residual Da</th></tr></thead><tbody>
        ${labels.map((l) => `<tr><td>${esc(l.panel)}</td><td class="num">${l.value}</td><td>${esc(l.adduct ?? "")}</td><td class="num">${l.residual_da === undefined ? "no stick" : fmt(l.residual_da, 4)}</td></tr>`).join("") || `<tr><td colspan="4" class="hint">No labels printed or read.</td></tr>`}
        </tbody></table></div></div>
    </div></section>`;
}

function currentSpectra(t) {
  if (t.live) return t.spectra;
  return Object.entries(t.submitted).map(([id, s]) => ({ id, metadata: s.metadata, peaks: s.peaks, mgf: null }));
}

function spectrumTabs(spectra) {
  if (spectra.length < 2) return "";
  return `<div class="seg" role="group" aria-label="Panel">${spectra
    .map((s) => `<button type="button" data-spectrum="${esc(s.id)}" aria-pressed="${s.id === state.spectrumId}">${esc(s.id)}</button>`)
    .join("")}</div>`;
}

function peaksCard(t) {
  const spectra = currentSpectra(t);
  const s = spectra.find((x) => x.id === state.spectrumId) || spectra[0];
  let html = `<section class="card stage" id="stage-3">${stageHead(3, "Peaks and header → spectra.mgf", s ? `${s.peaks.length} peaks` : "")}
    <p class="stage-sub">Labelled sticks take the printed m/z; unlabelled ones take it from the calibration. Heights become relative intensity.</p>`;
  if (!s) return html + `<p class="hint">No spectrum for this image.</p></section>`;
  html += spectrumTabs(spectra);
  const panel = t.live ? t.panels.find((p) => p.spectrum_id === s.id) : null;
  const meta = Object.entries(s.metadata).filter(([k]) => k !== "TITLE");
  const mgf = s.mgf ?? ["BEGIN IONS", `TITLE=${s.id}`, ...meta.map(([k, v]) => `${k}=${v}`), ...s.peaks.map(([a, b]) => `${a.toFixed(4)} ${b.toFixed(4)}`), "END IONS"].join("\n");
  html += legend([[`Extracted peaks · ${s.id}`, "--series-1"]]);
  html += stickChart([{ peaks: s.peaks, cls: "stick-q", name: s.id }]);
  html += `<div class="grid2" style="margin-top:14px"><div>
      <h3 style="margin-top:0">Header read off the figure</h3>
      ${meta.length ? `<dl class="kv">${meta.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>` : `<p class="hint">No header fields printed (or none read). Nothing is guessed.</p>`}
      ${panel && panel.other_text.length ? `<h3>Other text OCR'd</h3><div class="ocr-text">${panel.other_text.map(esc).join("<br>")}</div>` : ""}
    </div><div>
      <h3 style="margin-top:0">MGF block <button class="copy" type="button" data-copy>Copy</button></h3>
      <pre class="mgf" id="mgf-block">${esc(mgf)}</pre>
    </div></div></section>`;
  return html;
}

function setupScrollSpy() {
  state.spy?.disconnect();
  const links = $$("#stage-nav a");
  links.forEach((a) => (a.hidden = !document.getElementById(`stage-${a.dataset.stage}`)));
  state.spy = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      const n = e.target.id.split("-")[1];
      links.forEach((a) => a.classList.toggle("active", a.dataset.stage === n));
    }
  }, { rootMargin: "-140px 0px -55% 0px" });
  $$(".stage").forEach((el) => state.spy.observe(el));
  if (!links.some((a) => a.classList.contains("active"))) links[0]?.classList.add("active");
}

// =====================================================================
// Explorer: identification
// =====================================================================

async function loadIdentification() {
  clearTimeout(state.identifyTimer);
  const id = state.spectrumId;
  const body = $("#identify-body");
  if (!body) return;
  if (!id) { body.innerHTML = `<p class="hint">No spectrum to identify.</p>`; return; }
  try {
    const r = await api("/api/identify", { id });
    if (state.spectrumId !== id || !$("#identify-body")) return;
    state.identify = r;
    state.hitIndex = Math.max(0, (r.library_hits || []).findIndex((h) => h.chosen));
    renderIdentification();
    if (r.reference.state === "loading") state.identifyTimer = setTimeout(loadIdentification, 4000);
  } catch (error) {
    body.innerHTML = `<div class="banner err"><div>${esc(error.message)}</div></div>`;
  }
}

function molBox(svg, label = "No structure drawn") {
  return svg ? `<div class="mol">${svg}</div>` : `<div class="mol-empty">${esc(label)}</div>`;
}

function renderIdentification() {
  const r = state.identify;
  let html = spectrumTabs(currentSpectra(state.trace));
  if (r.error) html += `<div class="banner err"><div>${esc(r.error)}</div></div>`;

  if (!r.decision) {
    const ref = r.reference;
    html += `<div class="banner ${ref.state === "loading" ? "warn" : "err"}"><div>Live search ${ref.state === "loading" ? "starts when the library finishes loading" : "isn't available on this machine"}. ${esc(ref.message)}</div></div>`;
    html += `<h3>Saved answer · structures.csv</h3>${submittedRow(r)}`;
    $("#identify-body").innerHTML = html;
    return;
  }

  const q = r.query, th = r.thresholds, d = r.decision;
  const hits = r.library_hits || [];
  const best = hits.find((h) => h.chosen);
  const cand = (r.candidate_hits || [])[0];
  const strong = best && best.score >= th.strong_library && !best.shifted;
  const libSoft = !best || best.shifted;
  const candWins = cand && cand.score >= th.min_candidate && libSoft;

  html += `<ol class="timeline">
    <li class="pass"><span class="dot">1</span><div class="body">Precursor <b>${fmt(q.precursor)}</b> ${q.precursor_stated ? "printed on the figure" : "inferred from the heaviest peak"} ·
      ${q.positive === null ? "ion mode unknown" : q.positive ? "positive mode" : "negative mode"} · window ±${th.precursor_window} Da${q.formula ? ` · printed formula <b>${esc(q.formula)}</b> narrows both searches` : ""}. ${num(r.library_considered)} library spectra re-scored.</div></li>
    <li class="${strong ? "pass" : "fail"}"><span class="dot">${strong ? "✓" : "✗"}</span><div class="body">A strong library match needs cosine ≥ ${th.strong_library} at the same precursor. Best compound: ${best ? `<b>${fmt(best.score, 3)}</b>${best.shifted ? " (analogue at a shifted precursor)" : ""}` : "none"}.</div></li>
    ${strong ? "" : `<li class="${candWins ? "pass" : "fail"}"><span class="dot">${candWins ? "✓" : "✗"}</span><div class="body">${num(r.candidates_in_mass_window)} candidate structures fit the mass${q.formula ? " and formula" : ""}. The best explains <b>${cand ? fmt(cand.score * 100, 1) + "%" : "–"}</b> of the intensity (needs ≥ ${th.min_candidate * 100}%${libSoft ? "" : "; a candidate can only win when the library has no exact-precursor hit, and here it has one"}).</div></li>`}
    <li class="final"><span class="dot">→</span><div class="body">Answer <span class="badge ${esc(d.source)}">${esc(d.source)}</span> · score ${fmt(d.score, 3)}${d.note ? ` · <span class="smiles">${esc(d.note)}</span>` : ""}</div></li>
  </ol>`;

  if (r.confidence) {
    const c = r.confidence, m = c.measured;
    html += `<div class="conf-callout" style="--tier:var(${(TIER[c.tier] || TIER.none).color})">
      ${tierBadge(c.tier, m)}<div><b>${esc(c.text)}.</b> ${m && m.n ? `Answers like this were right <b>${pct(m.correct, m.n)}</b> of the time in ${m.n} held-out tests.` : "Run <code>biohack-identify --calibrate</code> to measure this tier."}</div>
    </div>`;
  }

  html += `<div class="result-row"><div>${molBox(r.decision_svg, "No call")}
      <p class="smiles" style="margin:8px 0 2px">${esc(d.smiles) || "no call"}</p>
      <p class="smiles" style="margin:0">InChIKey14 ${esc(d.inchikey14) || "–"}</p>
      ${r.submitted && r.submitted.inchikey14 && d.inchikey14 && r.submitted.inchikey14 !== d.inchikey14 ? `<div class="banner warn" style="margin-top:10px"><div>structures.csv holds a different answer (${esc(r.submitted.inchikey14)}). Re-run <code>biohack-identify</code> to update it.</div></div>` : ""}
    </div><div>
      <h3 style="margin-top:0">Mirror plot · extracted above, library below</h3>
      <div id="mirror"></div>
    </div></div>`;

  html += `<h3>Library hits · click a row to compare</h3><div class="scroll"><table>
    <thead><tr><th>#</th><th class="num">score</th><th>match</th><th class="num">precursor</th><th>adduct</th><th>formula</th><th>library entry</th></tr></thead><tbody>
    ${hits.map((h, i) => `<tr class="clickable ${i === state.hitIndex ? "selected" : ""}" data-hit="${i}" tabindex="0">
        <td>${i + 1}${h.chosen ? " ★" : ""}</td><td class="num">${fmt(h.score, 3)}</td><td>${h.shifted ? "analogue" : "exact"}</td>
        <td class="num">${fmt(h.precursor)}</td><td>${esc(h.adduct)}</td><td>${esc(h.formula)}</td><td class="smiles">${esc(h.title)}</td></tr>`).join("") ||
      `<tr><td colspan="7" class="hint">No library spectra within the precursor window.</td></tr>`}
  </tbody></table></div>`;

  if ((r.candidate_hits || []).length) {
    html += `<h3>Candidate structures that fit the mass</h3><div class="scroll"><table>
      <thead><tr><th>candidate</th><th class="num">explained</th><th>as</th><th class="num">mass</th><th>SMILES</th></tr></thead><tbody>
      ${r.candidate_hits.map((c) => `<tr><td>${esc(c.id)}</td><td class="num">${fmt(c.score * 100, 1)}%</td><td>${esc(c.adduct)}</td><td class="num">${fmt(c.mass)}</td><td class="smiles">${esc(c.smiles)}</td></tr>`).join("")}
    </tbody></table></div>`;
  }

  html += explanationSection(r);

  $("#identify-body").innerHTML = html;
  renderMirror();
}

/** Which fragments of the chosen structure account for which peaks. */
function explanationSection(r) {
  const e = r.explanation;
  if (!e) return "";
  if (e.error) return `<h3>Why this structure</h3><div class="banner err"><div>${esc(e.error)}</div></div>`;
  const peaks = e.peaks.map((p) => [p.mz, p.intensity]);
  const marks = e.peaks.map((p) => p.explained
    ? {
        cls: "stick-q",
        label: p.kind === "precursor" ? "precursor" : p.ion || p.mz.toFixed(2),
        tip: p.kind === "precursor" ? "the unbroken precursor" : `<b>${esc(p.ion)}</b> predicted ${fmt(p.predicted_mz)}<br>${p.bonds_broken} bond${p.bonds_broken > 1 ? "s" : ""} broken${p.hydrogen_shift ? `, ${p.hydrogen_shift > 0 ? "+" : ""}${p.hydrogen_shift} H moved` : ""}<br><span class="smiles">${esc(p.fragment)}</span>`,
      }
    : { cls: "stick-u", label: null, tip: "no predicted fragment within ±" + e.tolerance_da + " Da" });
  const rows = e.peaks
    .map((p, i) => ({ ...p, i }))
    .filter((p) => p.kind === "fragment")
    .sort((a, b) => b.intensity - a.intensity)
    .slice(0, 12);
  const n = e.peaks.filter((p) => p.explained).length;
  return `<h3>Why this structure · its fragments against the peaks</h3>
    <p class="hint">The answer's structure is broken one or two bonds at a time (${num(e.fragments_predicted)} distinct fragments), and each peak is matched to a fragment within ±${e.tolerance_da} Da, the same rule the candidate score uses. Matched peaks are labelled with the fragment ion's formula; hover for the bonds broken.</p>
    <div class="stat-row">
      <div class="stat"><div class="k">Intensity explained</div><div class="v">${fmt(e.explained_fraction * 100, 0)}%</div></div>
      <div class="stat"><div class="k">Peaks explained</div><div class="v">${n} / ${e.peaks.length}</div></div>
      <div class="stat"><div class="k">Fragments predicted</div><div class="v">${num(e.fragments_predicted)}</div></div>
    </div>
    ${legend([["Explained by a fragment of the answer", "--series-1"], ["Not explained", "--text-tertiary"]])}
    ${stickChart([{ peaks, cls: "stick-q", name: "extracted", marks }], { height: 260, labelTop: 6 })}
    ${rows.length ? `<div class="scroll" style="margin-top:12px"><table>
      <thead><tr><th class="num">m/z</th><th class="num">intensity</th><th>fragment ion</th><th class="num">error Da</th><th class="num">bonds</th><th class="num">H moved</th><th>fragment</th></tr></thead><tbody>
      ${rows.map((p) => `<tr><td class="num">${fmt(p.mz)}</td><td class="num">${fmt(p.intensity * 100, 1)}%</td><td>${esc(p.ion)}</td><td class="num">${fmt(p.error_da, 3)}</td><td class="num">${p.bonds_broken}</td><td class="num">${p.hydrogen_shift}</td><td class="smiles">${esc(p.fragment)}</td></tr>`).join("")}
    </tbody></table></div>` : ""}
    <p class="hint" style="margin-top:10px">This shows the peaks are <i>consistent</i> with the structure. It can't say the structure would give these intensities: cutting bonds predicts which fragments may appear, not how strongly, and misses rearrangements.</p>`;
}

// =====================================================================
// Explorer: stage 5, no database
// =====================================================================

async function loadDenovo() {
  const id = state.spectrumId;
  const body = $("#denovo-body");
  if (!body) return;
  if (!id) { body.innerHTML = `<p class="hint">No spectrum.</p>`; return; }
  body.innerHTML = `<div class="skeleton" style="height:160px"></div>`;
  try {
    const r = await api("/api/denovo", { id });
    if (state.spectrumId !== id || !$("#denovo-body")) return;
    $("#denovo-body").innerHTML = denovoSection(r);
  } catch (error) {
    body.innerHTML = `<div class="banner err"><div>${esc(error.message)}</div></div>`;
  }
}

function denovoSection(r) {
  if (r.error) return `<div class="banner warn"><div>${esc(r.error)}</div></div>`;
  const ev = r.evaluation;
  const best = r.formulas[0];
  let html = `<ol class="timeline">
    <li class="pass"><span class="dot">1</span><div class="body">${r.anchored_on_printed_formula
      ? `No precursor printed, but the figure prints <b>${esc(r.printed_formula)}</b>, so that formula is the anchor.`
      : `Precursor <b>${fmt(r.precursor)}</b> ${r.precursor_stated ? "as printed" : "<b>guessed</b> from the heaviest peak, so treat these formulas loosely"}, ±${fmt(r.tolerance_da * 1000, 1)} mDa, as ${r.adducts_tried.map(esc).join(" or ")}.`}
      <b>${num(r.formulas_considered)}</b> compositions of C, H, N, O, P, S, F, Cl, Br fit and pass the chemistry rules (whole number of rings plus double bonds; element ratios seen in real molecules).</div></li>
    <li class="pass"><span class="dot">2</span><div class="body">Each formula is scored by how much fragment intensity it can explain as sub-formulas, using ${r.peaks_used} peaks (${esc(r.fragments_from)}), with a small penalty for rare elements and for the second adduct.</div></li>
    ${r.printed_formula && !r.anchored_on_printed_formula ? `<li class="${r.printed_formula_rank === 1 ? "pass" : "fail"}"><span class="dot">${r.printed_formula_rank === 1 ? "✓" : "?"}</span><div class="body">The figure prints <b>${esc(r.printed_formula)}</b>: ${r.printed_formula_rank ? `ranked <b>#${r.printed_formula_rank}</b> here, without being told` : "not in the shortlist"}.</div></li>` : ""}
    <li class="final"><span class="dot">→</span><div class="body">${best ? `Best formula <b>${esc(best.formula)}</b> as ${esc(best.adduct)} · ${fmt(best.explained * 100, 0)}% of fragment intensity explained` : "No formula fits."}</div></li>
  </ol>`;

  if (r.formulas.length) {
    html += `<div class="grid2"><div><h3 style="margin-top:0">Formula shortlist</h3><div class="scroll"><table>
      <thead><tr><th>#</th><th>formula</th><th>ion</th><th class="num">error ppm</th><th class="num">RDBE</th><th class="num">explained</th></tr></thead><tbody>
      ${r.formulas.map((f, i) => `<tr${r.printed_formula_rank === i + 1 ? ` class="selected"` : ""}><td>${i + 1}</td><td>${esc(f.formula)}</td><td>${esc(f.adduct)}</td><td class="num">${fmt(f.error_ppm, 1)}</td><td class="num">${fmt(f.rdbe, 0)}</td><td class="num">${fmt(f.explained * 100, 0)}%</td></tr>`).join("")}
      </tbody></table></div></div>`;
    const t = r.tree;
    const nodes = (t?.nodes || []).filter((n) => n.mz !== null);
    html += `<div><h3 style="margin-top:0">Fragments of ${esc(best.formula)}</h3><div class="scroll"><table>
      <thead><tr><th class="num">m/z</th><th>ion formula</th><th>lost from precursor</th></tr></thead><tbody>
      ${nodes.map((n) => `<tr><td class="num">${fmt(n.mz)}${n.exact ? "" : " <small>±px</small>"}</td><td>${n.formula ? esc(n.formula) : `<span class="hint">no sub-formula</span>`}</td><td>${n.loss ? `${esc(n.loss)}${n.loss_name ? ` <small>(${esc(n.loss_name)})</small>` : ""}` : ""}</td></tr>`).join("")}
      </tbody></table></div></div></div>`;
    if (t && t.edges.length) {
      html += `<h3>Named losses linking the fragments</h3><div class="chips">${t.edges.map((e) => `<span class="chip">${e.from === null ? "precursor" : fmt(e.from, 2)} → ${fmt(e.to, 2)} · −${esc(e.loss)} <small>${esc(e.name)}</small></span>`).join("")}</div>`;
    }
  }
  html += `<p class="hint" style="margin-top:12px">${ev ? `Tested on ${ev.spectra} held-out library spectra: the true formula ranked first ${pct(ev.top1 * ev.spectra, ev.spectra)} of the time, in the top five ${pct(ev.top5 * ev.spectra, ev.spectra)}. ` : ""}Formulas need exact masses: a printed label is good to under a millidalton, a peak measured from pixels only to tenths, so ${r.fragments_from === "printed labels only" ? "only printed labels were used here" : r.peaks_from === "live" ? "pixel-measured peaks count for less than they seem" : "which peaks were printed is only known from a live extractor run; open stage 1 to run it"}. The M+1/M+2 isotope pattern that would confirm Cl, Br or S isn't on MS/MS figures. Next would come substructures from the losses, then candidate structures built to fit, then a check that they fit the binding pocket.</p>`;
  return html;
}

function renderMirror() {
  const r = state.identify;
  const hit = (r.library_hits || [])[state.hitIndex];
  const box = $("#mirror");
  if (!box) return;
  if (!hit) { box.innerHTML = stickChart([{ peaks: r.query.peaks, cls: "stick-q", name: "extracted" }]); return; }
  box.innerHTML =
    legend([["Extracted from the image", "--series-1"], [`Library hit #${state.hitIndex + 1} · score ${fmt(hit.score, 3)}`, "--series-2"]]) +
    stickChart([
      { peaks: r.query.peaks, cls: "stick-q", name: "extracted" },
      { peaks: hit.peaks, cls: "stick-r", name: `library #${state.hitIndex + 1}`, down: true },
    ], { height: 300, labelTop: 4 }) +
    `<div class="mirror-mol">${molBox(hit.svg)}<div class="smiles">${esc(hit.smiles)}</div></div>`;
}

function submittedRow(r) {
  const s = r.submitted || {};
  if (!s.smiles && !s.inchikey14) return `<p class="hint">No call in structures.csv for ${esc(r.id)}.</p>`;
  return `<div class="result-row"><div>${molBox(r.submitted_svg, "Structure drawing needs RDKit")}</div><div>
    <dl class="kv"><dt>spectrum</dt><dd>${esc(r.id)}</dd><dt>SMILES</dt><dd>${esc(s.smiles) || "–"}</dd><dt>InChIKey14</dt><dd>${esc(s.inchikey14) || "–"}</dd></dl></div></div>`;
}

// =====================================================================
// Binders
// =====================================================================

const RANK_COLOR = { 1: "--series-1", 2: "--series-2", 3: "--series-3" }; // validated all-pairs slots
const viewers = new Map(); // target id -> PoseViewer

async function renderBinders() {
  const box = $("#binder-cards");
  viewers.forEach((v) => v.destroy());
  viewers.clear();
  box.innerHTML = [1, 2, 3].map(() => `<div class="card"><div class="skeleton" style="height:320px"></div></div>`).join("");
  try {
    const [{ targets }, poseData] = await Promise.all([
      api("/api/binders"),
      api("/api/poses").catch(() => ({ targets: [] })),
    ]);
    $("#poses-hint").innerHTML = poseData.missing
      ? `<div class="banner warn"><div>${poseData.missing} of the ranked guesses have no pose on this machine yet. ${esc(poseData.hint || "")}</div></div>`
      : "";
    if (!targets.length) {
      box.innerHTML = `<div class="card empty-state"><h2>No targets yet</h2><p><code>targets.csv</code> is empty and no pockets were found for this source.</p></div>`;
      return;
    }
    const scenes = new Map(poseData.targets.map((s) => [s.target_id, s]));
    box.innerHTML = targets.map((t) => binderCard(t, scenes.get(t.target_id))).join("");
    for (const t of targets) {
      const scene = scenes.get(t.target_id);
      const canvas = $(`#viewer-${CSS.escape(t.target_id)}`);
      if (scene && canvas && scene.poses.some((p) => p.atoms)) viewers.set(t.target_id, new PoseViewer(canvas, scene));
    }
  } catch (error) {
    box.innerHTML = `<div class="card"><div class="banner err"><div>${esc(error.message)}</div></div></div>`;
  }
}

function binderCard(t, scene) {
  const p = t.pocket;
  const chips = p
    ? `<div class="chips"><span class="chip">pocket centre ${fmt(+p.centre_x, 1)}, ${fmt(+p.centre_y, 1)}, ${fmt(+p.centre_z, 1)} Å</span><span class="chip">box ${esc(p.size_x)} × ${esc(p.size_y)} × ${esc(p.size_z)} Å</span></div>`
    : "";
  const poseBy = new Map((scene?.poses || []).map((x) => [String(x.rank), x]));
  const hasPoses = scene && scene.poses.some((x) => x.atoms);
  const viewer = hasPoses
    ? `<div class="viewer" data-target="${esc(t.target_id)}">
        <canvas id="viewer-${esc(t.target_id)}" tabindex="0" role="img"
          aria-label="Target ${esc(t.target_id)}: docked poses of the top guesses in the binding pocket. Drag or use arrow keys to rotate, scroll to zoom."></canvas>
        <div class="viewer-tools">
          <button type="button" class="icon-btn sm" data-viewer-act="spin" aria-pressed="true" aria-label="Toggle rotation" title="Toggle rotation">
            <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M15.5 8A6 6 0 1 0 16 12"/><path d="M16 4v4h-4"/></svg></button>
          <button type="button" class="icon-btn sm" data-viewer-act="reset" aria-label="Reset view" title="Reset view">
            <svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="2.5"/><path d="M10 2v3M10 15v3M2 10h3M15 10h3"/></svg></button>
          <button type="button" class="icon-btn sm" data-viewer-act="expand" aria-label="Open large view" title="Open large view">
            <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M12 3h5v5M8 17H3v-5M17 3l-6 6M3 17l6-6"/></svg></button>
        </div>
        <div class="viewer-hint">drag to rotate · scroll to zoom</div>
      </div>`
    : `<div class="viewer viewer-empty"><div>No docked pose to show yet${p ? "" : " (no pocket for this source)"}.</div></div>`;

  const rows = t.guesses.length
    ? t.guesses.map((g) => {
        const pose = poseBy.get(String(g.rank));
        const color = RANK_COLOR[g.rank] || "--text-tertiary";
        const aff = pose && pose.affinity != null ? `${fmt(pose.affinity, 1)} kcal/mol` : "";
        let origin = pose?.atoms ? (pose.origin === "submitted pose" ? "submitted pose" : "re-docked") : "no pose";
        // Spectra that share a structure dock to the same pose and overlap in the view.
        const twin = g.smiles && t.guesses.find((o) => +o.rank < +g.rank && o.smiles === g.smiles);
        if (twin) origin = `same molecule as #${twin.rank}`;
        return `<div class="guess-row ${g.rank == 1 ? "first" : ""}" data-focus-rank="${esc(g.rank)}" data-target="${esc(t.target_id)}" tabindex="0"
            aria-label="Rank ${esc(g.rank)}, spectrum ${esc(g.spectrum_id)}. Highlight in the 3D view.">
          <span class="rank-dot" style="background:var(${color})"></span>
          <span class="r">#${esc(g.rank)}</span>
          ${molBox(g.svg, "–")}
          <div class="guess-main">
            <a href="#" data-goto="${esc(g.spectrum_id)}">${esc(g.spectrum_id)}</a>
            <div class="smiles">${esc((g.smiles || "").slice(0, 64)) || "structure not identified"}</div>
          </div>
          <div class="guess-meta">${aff ? `<b>${aff}</b>` : ""}<span>${origin}</span></div>
        </div>`;
      }).join("")
    : `<div class="banner warn"><div>No guesses yet. Docking fills this in.</div></div>`;

  return `<article class="card binder">
    <div class="binder-head"><h2>Target ${esc(t.target_id)}</h2>${t.pose_file ? `<span class="chip ok pose" title="${esc(t.pose_file)}">rank-1 pose ✓</span>` : ""}</div>
    ${chips}${viewer}<div class="guess-list">${rows}</div></article>`;
}

// ---------------------------------------------------------------------
// PoseViewer: a small canvas renderer for one pocket. No WebGL, no library,
// no network. Primitives are depth-sorted and drawn back to front, with
// distance fading for depth.
// ---------------------------------------------------------------------

const ELEMENT_TINT = { O: "#e0605a", N: "#6c8df0", S: "#e2b93b", P: "#e08a3b", F: "#5fc77a", CL: "#5fc77a", BR: "#b0603b", I: "#9a5fc7" };

class PoseViewer {
  constructor(canvas, scene, { spin = !reducedMotion } = {}) {
    this.canvas = canvas;
    this.scene = scene;
    this.ctx = canvas.getContext("2d");
    this.focus = null;     // rank to highlight, or null for all
    this.hidden = new Set();
    this.spin = spin;
    this.lastTouch = 0;
    this.zoom = 1;

    this.ligands = scene.poses.filter((p) => p.atoms).map((p) => {
      const keep = p.atoms.map((a, i) => (a[0] !== "H" ? i : -1)).filter((i) => i >= 0);
      const remap = new Map(keep.map((i, j) => [i, j]));
      return {
        rank: p.rank, spectrum: p.spectrum_id, affinity: p.affinity,
        atoms: keep.map((i) => p.atoms[i]),
        bonds: p.bonds.filter(([a, b]) => remap.has(a) && remap.has(b)).map(([a, b, o]) => [remap.get(a), remap.get(b), o]),
      };
    });
    const heavy = this.ligands.flatMap((l) => l.atoms);
    const pts = heavy.length ? heavy.map((a) => a.slice(1)) : scene.pocket ? [scene.pocket.centre] : [[0, 0, 0]];
    this.centre = [0, 1, 2].map((k) => pts.reduce((s, p) => s + p[k], 0) / pts.length);
    const far = scene.residues.atoms.map((a) => Math.hypot(a[1] - this.centre[0], a[2] - this.centre[1], a[3] - this.centre[2]));
    this.radius = Math.min(16, Math.max(8, ...(far.length ? far : [10])));

    // Backbone segments near the pocket only, so the trace frames the site.
    const reach = this.radius * 2.1;
    this.backbone = [];
    for (const trace of scene.backbone) {
      for (let i = 1; i < trace.length; i++) {
        const a = trace[i - 1], b = trace[i];
        if (this.dist(a) < reach && this.dist(b) < reach) this.backbone.push([a, b]);
      }
    }
    this.box = scene.pocket ? this.boxEdges(scene.pocket) : [];
    this.reset();

    this.onResize = () => this.resize();
    this.observer = new ResizeObserver(this.onResize);
    this.observer.observe(canvas);
    this.bind();
    this.resize();
    PoseViewer.all.add(this);
    PoseViewer.loop();
  }

  dist(p) { return Math.hypot(p[0] - this.centre[0], p[1] - this.centre[1], p[2] - this.centre[2]); }

  boxEdges({ centre, size }) {
    const h = size.map((s) => s / 2);
    const corner = (i) => [0, 1, 2].map((k) => centre[k] + ((i >> k) & 1 ? h[k] : -h[k]));
    const edges = [];
    for (let i = 0; i < 8; i++) for (let k = 0; k < 3; k++) { const j = i ^ (1 << k); if (j > i) edges.push([corner(i), corner(j)]); }
    return edges;
  }

  reset() {
    // A slight tilt reads as 3D straight away.
    const a = -0.35, b = 0.5;
    const rx = [1, 0, 0, 0, Math.cos(a), -Math.sin(a), 0, Math.sin(a), Math.cos(a)];
    const ry = [Math.cos(b), 0, Math.sin(b), 0, 1, 0, -Math.sin(b), 0, Math.cos(b)];
    this.rot = PoseViewer.mul(rx, ry);
    this.zoom = 1;
    this.dirty = true;
  }

  static mul(a, b) {
    const r = new Array(9);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
    return r;
  }

  rotate(dx, dy) {
    const cy = Math.cos(dx), sy = Math.sin(dx), cx = Math.cos(dy), sx = Math.sin(dy);
    const ry = [cy, 0, sy, 0, 1, 0, -sy, 0, cy];
    const rx = [1, 0, 0, 0, cx, -sx, 0, sx, cx];
    this.rot = PoseViewer.mul(PoseViewer.mul(rx, ry), this.rot);
    this.dirty = true;
  }

  resize() {
    const dpr = Math.min(2, devicePixelRatio || 1);
    const { width, height } = this.canvas.getBoundingClientRect();
    if (!width || !height) return;
    this.w = width; this.h = height;
    this.canvas.width = Math.round(width * dpr);
    this.canvas.height = Math.round(height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.dirty = true;
    this.draw();
  }

  project(p) {
    const x = p[0] - this.centre[0], y = p[1] - this.centre[1], z = p[2] - this.centre[2];
    const r = this.rot;
    const vx = r[0] * x + r[1] * y + r[2] * z, vy = r[3] * x + r[4] * y + r[5] * z, vz = r[6] * x + r[7] * y + r[8] * z;
    const D = this.radius * 4.5;
    const f = D / (D - vz);
    const s = (Math.min(this.w, this.h) / (1.75 * this.radius)) * this.zoom * f;
    return [this.w / 2 + vx * s, this.h / 2 - vy * s, vz];
  }

  draw() {
    if (!this.w) return;
    const css = getComputedStyle(document.documentElement);
    const col = (v) => css.getPropertyValue(v).trim();
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.w, this.h);
    const prims = [];
    const R = this.radius;
    const fade = (z) => Math.max(0.12, Math.min(1, 0.55 + z / (2.2 * R)));

    const grey = col("--text-tertiary");
    for (const [a, b] of this.backbone) {
      const pa = this.project(a), pb = this.project(b), z = (pa[2] + pb[2]) / 2;
      prims.push([z, () => { ctx.globalAlpha = 0.22 * fade(z); ctx.strokeStyle = grey; ctx.lineWidth = 2.2; line(pa, pb); }]);
    }
    for (const [a, b] of this.box) {
      const pa = this.project(a), pb = this.project(b), z = (pa[2] + pb[2]) / 2;
      prims.push([z, () => { ctx.globalAlpha = 0.35; ctx.setLineDash([4, 4]); ctx.strokeStyle = grey; ctx.lineWidth = 1; line(pa, pb); ctx.setLineDash([]); }]);
    }
    const res = this.scene.residues;
    const resP = res.atoms.map((a) => this.project(a.slice(1, 4)));
    const resCol = col("--text-secondary");
    for (const [i, j] of res.bonds) {
      const pa = resP[i], pb = resP[j], mid = [(pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2], z = (pa[2] + pb[2]) / 2;
      const ea = ELEMENT_TINT[res.atoms[i][0]] || resCol, eb = ELEMENT_TINT[res.atoms[j][0]] || resCol;
      prims.push([z, () => {
        ctx.globalAlpha = 0.42 * fade(z); ctx.lineWidth = 1.4;
        ctx.strokeStyle = ea; line(pa, mid); ctx.strokeStyle = eb; line(mid, pb);
      }]);
    }
    this.hit = res.atoms.map((a, i) => ({ p: resP[i], tip: `<b>${esc(a[4])}</b><br>atom ${esc(a[5])} · ${esc(a[0])}` }));

    const surface = col("--surface-1");
    for (const lig of this.ligands) {
      if (this.hidden.has(lig.rank)) continue;
      const color = col(RANK_COLOR[lig.rank] || "--text-primary");
      const dim = this.focus != null && this.focus !== lig.rank;
      const P = lig.atoms.map((a) => this.project(a.slice(1)));
      for (const [i, j, order] of lig.bonds) {
        const pa = P[i], pb = P[j], z = (pa[2] + pb[2]) / 2 + 0.01;
        prims.push([z, () => {
          ctx.globalAlpha = dim ? 0.14 : Math.max(0.55, fade(z));
          ctx.strokeStyle = surface; ctx.lineWidth = order === 2 ? 8.5 : 7; line(pa, pb);
          ctx.strokeStyle = color; ctx.lineWidth = order === 2 ? 5 : 3.8; line(pa, pb);
        }]);
      }
      lig.atoms.forEach((a, i) => {
        const tint = ELEMENT_TINT[a[0]];
        const label = `<b>Rank ${lig.rank} · ${esc(lig.spectrum)}</b><br>${esc(a[0])} atom${lig.affinity != null ? `<br>${fmt(lig.affinity, 1)} kcal/mol` : ""}`;
        if (!dim) this.hit.push({ p: P[i], tip: label, prio: 1 });
        if (!tint) return;
        const p = P[i];
        prims.push([p[2] + 0.02, () => {
          ctx.globalAlpha = dim ? 0.14 : 1;
          ctx.fillStyle = tint; ctx.strokeStyle = surface; ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.arc(p[0], p[1], 3.6, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        }]);
      });
    }

    prims.sort((a, b) => a[0] - b[0]);
    ctx.lineCap = "round";
    for (const [, paint] of prims) paint();
    ctx.globalAlpha = 1;
    this.dirty = false;

    function line(a, b) { ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }
  }

  bind() {
    const c = this.canvas;
    let drag = null;
    this.handlers = {
      down: (e) => { drag = [e.clientX, e.clientY]; c.setPointerCapture(e.pointerId); this.lastTouch = performance.now(); c.classList.add("grabbing"); },
      move: (e) => {
        if (drag) {
          this.rotate((e.clientX - drag[0]) * 0.01, (e.clientY - drag[1]) * 0.01);
          drag = [e.clientX, e.clientY];
          this.lastTouch = performance.now();
          this.draw();
          c.removeAttribute("data-tip");
          return;
        }
        const r = c.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
        let best = null, bestD = 81;
        for (const h of this.hit || []) {
          const d = (h.p[0] - x) ** 2 + (h.p[1] - y) ** 2 - (h.prio ? 30 : 0);
          if (d < bestD) { bestD = d; best = h; }
        }
        if (best) c.setAttribute("data-tip", best.tip); else c.removeAttribute("data-tip");
      },
      up: () => { drag = null; c.classList.remove("grabbing"); },
      wheel: (e) => {
        e.preventDefault();
        this.zoom = Math.max(0.5, Math.min(4, this.zoom * Math.exp(-e.deltaY * 0.0015)));
        this.lastTouch = performance.now();
        this.draw();
      },
      key: (e) => {
        const step = 0.12, keys = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
        if (keys[e.key]) { e.preventDefault(); e.stopPropagation(); this.rotate(...keys[e.key]); this.lastTouch = performance.now(); this.draw(); }
        if (e.key === "+" || e.key === "=") { this.zoom = Math.min(4, this.zoom * 1.15); this.draw(); }
        if (e.key === "-") { this.zoom = Math.max(0.5, this.zoom / 1.15); this.draw(); }
      },
      dbl: () => { this.reset(); this.draw(); },
    };
    c.addEventListener("pointerdown", this.handlers.down);
    c.addEventListener("pointermove", this.handlers.move);
    c.addEventListener("pointerup", this.handlers.up);
    c.addEventListener("pointercancel", this.handlers.up);
    c.addEventListener("wheel", this.handlers.wheel, { passive: false });
    c.addEventListener("keydown", this.handlers.key);
    c.addEventListener("dblclick", this.handlers.dbl);
  }

  setFocus(rank) { this.focus = this.focus === rank ? null : rank; this.draw(); return this.focus; }

  destroy() { this.observer.disconnect(); PoseViewer.all.delete(this); }

  static loop() {
    if (PoseViewer.running) return;
    PoseViewer.running = true;
    const tick = () => {
      const now = performance.now();
      for (const v of PoseViewer.all) {
        if (!v.canvas.isConnected) { v.destroy(); continue; }
        const visible = v.canvas.offsetParent !== null;
        if (v.spin && visible && now - v.lastTouch > 3500) { v.rotate(0.0045, 0); v.draw(); }
        else if (v.dirty && visible) v.draw();
      }
      if (PoseViewer.all.size) requestAnimationFrame(tick); else PoseViewer.running = false;
    };
    requestAnimationFrame(tick);
  }
}
PoseViewer.all = new Set();
PoseViewer.running = false;

function openPoseDialog(targetId) {
  const small = viewers.get(targetId);
  if (!small) return;
  const dialog = $("#pose-dialog");
  $("#pose-dialog-title").textContent = `Target ${targetId} · docked guesses`;
  const legendItems = small.ligands.map((l) => [`#${l.rank} ${l.spectrum}${l.affinity != null ? ` · ${fmt(l.affinity, 1)} kcal/mol` : ""}`, RANK_COLOR[l.rank]]);
  $("#pose-dialog-legend").innerHTML = legend(legendItems);
  dialog.showModal();
  const canvas = $("#pose-dialog-canvas");
  state.bigViewer?.destroy();
  state.bigViewer = new PoseViewer(canvas, small.scene, { spin: false });
  state.bigViewer.rot = small.rot.slice();
  state.bigViewer.focus = small.focus;
  state.bigViewer.draw();
}

// =====================================================================
// Navigation and wiring
// =====================================================================

function showTab(tab, { focus = false } = {}) {
  state.tab = tab;
  $$(".tabs [role=tab]").forEach((b) => {
    const on = b.dataset.tab === tab;
    b.setAttribute("aria-selected", on);
    b.tabIndex = on ? 0 : -1;
    if (on && focus) b.focus();
  });
  $$(".tab").forEach((s) => s.classList.toggle("active", s.id === `tab-${tab}`));
  if (tab === "overview") { renderOverview(); refreshStatus(); history.replaceState(null, "", location.pathname); }
  if (tab === "binders") { renderBinders(); history.replaceState(null, "", "#binders"); }
  if (tab === "explorer") {
    if (!state.images.length) loadImages();
    else if (!state.image) renderEmptyExplorer();
  }
  scrollTo({ top: 0, behavior: reducedMotion ? "auto" : "smooth" });
}

async function runDemo() {
  const available = state.status?.sources?.[DEMO.source]?.available;
  if (available && state.source !== DEMO.source) setSource(DEMO.source, { quiet: true });
  showTab("explorer");
  if (!state.images.length) await loadImages();
  const pick = state.images.find((i) => i.name === DEMO.image) || state.images[0];
  if (pick) selectImage(pick.name);
}

function setSource(src, { quiet = false } = {}) {
  state.source = src;
  $("#source").value = src;
  store.set("source", src);
  state.images = [];
  state.image = null;
  state.trace = null;
  if (!quiet) showTab(state.tab);
}

function gotoSpectrum(id) {
  const stem = id.replace(/[a-z]$/, "");
  showTab("explorer");
  const open = async () => {
    const im = state.images.find((i) => i.name.startsWith(stem + "."));
    if (!im) return;
    await selectImage(im.name);
    if (state.trace && id !== state.spectrumId) $(`[data-spectrum="${id}"]`)?.click();
  };
  state.images.length ? open() : loadImages().then(open);
}

document.addEventListener("click", (event) => {
  const t = event.target;
  const tabButton = t.closest(".tabs [role=tab]");
  if (tabButton) return showTab(tabButton.dataset.tab);

  const tabLink = t.closest("[data-tab-link]");
  if (tabLink) { event.preventDefault(); return showTab(tabLink.dataset.tabLink); }

  if (t.closest("[data-demo]")) return runDemo();

  if (t.closest("#status-pill")) {
    showTab("overview");
    setTimeout(() => $("#system-card")?.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "center" }), 60);
    return;
  }

  const item = t.closest("#image-list [data-name]");
  if (item) { clearTimeout(state.selectTimer); return selectImage(item.dataset.name); }

  const spec = t.closest("[data-spectrum]");
  if (spec) {
    state.spectrumId = spec.dataset.spectrum;
    $("#stage-3").outerHTML = peaksCard(state.trace);
    setupScrollSpy();
    $("#identify-body").innerHTML = `<div class="skeleton" style="height:180px"></div>`;
    loadDenovo();
    return loadIdentification();
  }

  const row = t.closest("[data-hit]");
  if (row) {
    state.hitIndex = +row.dataset.hit;
    $$("[data-hit]").forEach((r) => r.classList.toggle("selected", r === row));
    return renderMirror();
  }

  const go = t.closest("[data-goto]");
  if (go) { event.preventDefault(); return gotoSpectrum(go.dataset.goto); }

  const act = t.closest("[data-viewer-act]");
  if (act) {
    const id = act.closest(".viewer").dataset.target, v = viewers.get(id);
    if (!v) return;
    if (act.dataset.viewerAct === "spin") { v.spin = !v.spin; act.setAttribute("aria-pressed", v.spin); v.lastTouch = 0; }
    if (act.dataset.viewerAct === "reset") { v.reset(); v.draw(); }
    if (act.dataset.viewerAct === "expand") openPoseDialog(id);
    return;
  }

  const guess = t.closest("[data-focus-rank]");
  if (guess) {
    const v = viewers.get(guess.dataset.target);
    if (!v) return;
    const focus = v.setFocus(+guess.dataset.focusRank);
    $$(`[data-focus-rank][data-target="${CSS.escape(guess.dataset.target)}"]`).forEach((r) => r.classList.toggle("focused", focus !== null && +r.dataset.focusRank === focus));
    return;
  }

  if (t.closest("[data-close-dialog]")) { $("#pose-dialog").close(); return; }

  const copy = t.closest("[data-copy]");
  if (copy) {
    navigator.clipboard?.writeText($("#mgf-block").textContent).then(() => {
      copy.textContent = "Copied";
      setTimeout(() => (copy.textContent = "Copy"), 1400);
    });
    return;
  }

  const navLink = t.closest("#stage-nav a");
  if (navLink) {
    event.preventDefault();
    document.getElementById(`stage-${navLink.dataset.stage}`)?.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth" });
  }
});

document.addEventListener("keydown", (event) => {
  // Tabs: arrow keys move between them (WAI-ARIA tabs pattern).
  const tab = event.target.closest?.(".tabs [role=tab]");
  if (tab && (event.key === "ArrowRight" || event.key === "ArrowLeft")) {
    const tabs = $$(".tabs [role=tab]");
    const i = tabs.indexOf(tab) + (event.key === "ArrowRight" ? 1 : -1);
    showTab(tabs[(i + tabs.length) % tabs.length].dataset.tab, { focus: true });
    event.preventDefault();
    return;
  }
  // Explorer: up/down steps through images, unless focus is in another control.
  if (state.tab === "explorer" && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
    if (event.target.matches?.("input:not(#filter), select, textarea, .scroll, .scroll *")) return;
    event.preventDefault();
    stepImage(event.key === "ArrowDown" ? 1 : -1);
    return;
  }
  const row = event.target.closest?.("[data-hit], [data-focus-rank]");
  if (row && event.target === row && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); row.click(); }
});

document.addEventListener("change", (event) => {
  const layer = event.target.dataset?.layer;
  if (layer) $$(`g[data-layer="${layer}"]`).forEach((g) => (g.style.display = event.target.checked ? "" : "none"));
});

$("#filter").addEventListener("input", renderImageList);
$("#upload-btn").addEventListener("click", () => $("#upload-input").click());
$("#upload-input").addEventListener("change", (event) => {
  uploadFiles(event.target.files);
  event.target.value = "";
});
// Drop a figure anywhere on the explorer.
const explorer = $("#tab-explorer");
for (const type of ["dragenter", "dragover"]) {
  explorer.addEventListener(type, (event) => {
    if (![...event.dataTransfer.types].includes("Files")) return;
    event.preventDefault();
    explorer.classList.add("dropping");
  });
}
for (const type of ["dragleave", "drop"]) {
  explorer.addEventListener(type, (event) => {
    if (type === "dragleave" && explorer.contains(event.relatedTarget)) return;
    explorer.classList.remove("dropping");
  });
}
explorer.addEventListener("drop", (event) => {
  if (!event.dataTransfer.files.length) return;
  event.preventDefault();
  uploadFiles(event.dataTransfer.files);
});
$("#tier-filter").addEventListener("change", renderImageList);
$("#pose-dialog").addEventListener("close", () => { state.bigViewer?.destroy(); state.bigViewer = null; });
$("#pose-dialog").addEventListener("click", (event) => { if (event.target.id === "pose-dialog") event.target.close(); });
$("#source").addEventListener("change", (event) => setSource(event.target.value));
$("#theme").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  store.set("theme", next);
  PoseViewer.all.forEach((v) => v.draw()); // colours come from CSS variables
});

(async function init() {
  const theme = store.get("theme") || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
  document.documentElement.dataset.theme = theme;
  await refreshStatus();
  const hash = location.hash.slice(1);
  const [src, name] = hash.split("/");
  if (src && name) {
    setSource(src, { quiet: true });
    showTab("explorer");
    await loadImages();
    selectImage(decodeURIComponent(name));
  } else if (hash === "binders") {
    showTab("binders");
  } else {
    showTab("overview");
  }
})();
