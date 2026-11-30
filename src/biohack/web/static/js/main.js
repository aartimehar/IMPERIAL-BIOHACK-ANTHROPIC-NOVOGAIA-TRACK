// PeakLift front end. Plain ES modules, no build step: the folder this file
// lives in is the whole website, ready for any static host (Vercel).
import { stickChart, legend, esc, fmt } from "./charts.js";
import { Waterfall3D } from "./plot3d.js";
import { compareSpectra, verdict, toFormat, FORMATS, precursorOf } from "./spectra.js";
import { store } from "./store.js";

const API = String(globalThis.PEAKLIFT_CONFIG?.apiBase || "").replace(/\/+$/, "");
const MAX_MB = 25;
const SERIES = ["--series-1", "--series-2", "--series-3", "--series-4", "--series-5", "--series-6", "--series-7", "--series-8"];
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const num = (n) => Number(n).toLocaleString();
const plural = (n, word, many = `${word}s`) => `${num(n)} ${n === 1 ? word : many}`;

const state = {
  route: "home",
  figures: [],          // { id, name, origin, blob|src, status, result, error, note, addedAt, formulas }
  figureId: null,
  spectrumIdx: 0,
  view: "overlay",       // overlay | rebuilt | side | slider
  filter: "",
  reader: "checking",    // checking | online | waking | offline
  working: 0,
  compare: { a: null, b: null, tolerance: 0.1, mode: "2d" },
  tips: new Set(),       // demo checklist items done
  views3d: new Map(),
  demo: null,
};

// ===================================================================== utilities

function toast(text, kind = "") {
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = text;
  $("#toasts").append(el);
  setTimeout(() => el.classList.add("out"), 4200);
  setTimeout(() => el.remove(), 4700);
}

const tooltip = $("#tooltip");
function showTip(html, x, y) {
  if (!html) { tooltip.hidden = true; return; }
  tooltip.innerHTML = html;
  tooltip.hidden = false;
  const pad = 14, box = tooltip.getBoundingClientRect();
  let left = x + pad, top = y + pad;
  if (left + box.width > innerWidth - 8) left = x - box.width - pad;
  if (top + box.height > innerHeight - 8) top = y - box.height - pad;
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
}
document.addEventListener("mousemove", (e) => {
  const target = e.target.closest?.("[data-tip]");
  if (target) showTip(target.getAttribute("data-tip"), e.clientX, e.clientY);
  else if (!e.target.closest?.("canvas")) showTip(null);
});
addEventListener("scroll", () => (tooltip.hidden = true), { passive: true });

function imageUrl(fig) {
  if (fig.src) return fig.src;
  fig.url ??= URL.createObjectURL(fig.blob);
  return fig.url;
}

function spectraOf(fig) { return fig.result?.spectra || []; }
function allSpectra() {
  return state.figures.flatMap((fig) => spectraOf(fig).map((s, i) => ({ key: `${fig.id}:${i}`, fig, s, i })));
}
function spectrumByKey(key) { return allSpectra().find((x) => x.key === key) || null; }

function download(name, text, mime) {
  const url = URL.createObjectURL(new Blob([text], { type: `${mime};charset=utf-8` }));
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

function exportFigures(kind, figs) {
  const records = figs.flatMap((fig) => spectraOf(fig).map((s) => ({
    id: s.id, image: fig.name, metadata: s.metadata, peaks: s.peaks, quality: fig.result.quality,
  })));
  if (!records.length) { toast("Nothing to export yet: no figure has been read.", "bad"); return; }
  const f = FORMATS[kind];
  const name = figs.length === 1 ? `${figs[0].name.replace(/\.[^.]+$/, "")}.${f.file.split(".").pop()}` : f.file;
  download(name, toFormat(kind, records), f.mime);
  tick("export");
}

// ===================================================================== reader (API)

async function checkReader() {
  setReader("checking");
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 9000);
  try {
    const r = await fetch(`${API}/api/health`, { signal: controller.signal });
    const body = await r.json();
    setReader(body.ok ? "online" : "offline");
  } catch (error) {
    // A sleeping free-tier container answers slowly the first time.
    setReader(error.name === "AbortError" ? "waking" : "offline");
    setTimeout(checkReader, error.name === "AbortError" ? 4000 : 30000);
  } finally {
    clearTimeout(timer);
  }
}

function setReader(value) {
  state.reader = value;
  const el = $("#reader");
  el.dataset.state = value;
  el.querySelector("span").textContent = {
    checking: "Connecting…", online: "Reader online", waking: "Reader waking up…", offline: "Demo only",
  }[value];
  el.title = {
    online: "Upload figures to read them.",
    waking: "The free server sleeps when idle; it takes up to a minute to start.",
    offline: "The figure reader can't be reached right now. The demo still works.",
    checking: "",
  }[value] || "";
  if (value === "online") processQueue();
}

async function post(path, body, { json = false, name = "" } = {}) {
  const query = name ? `?${new URLSearchParams({ name })}` : "";
  const r = await fetch(`${API}${path}${query}`, {
    method: "POST",
    body: json ? JSON.stringify(body) : body,
    headers: json ? { "Content-Type": "application/json" } : { "Content-Type": "application/octet-stream" },
  });
  let payload;
  try { payload = await r.json(); } catch { payload = {}; }
  if (!r.ok) throw new Error(payload.error || `The reader answered ${r.status}.`);
  return payload;
}

// ===================================================================== workspace

function newFigure(fields) {
  return { id: crypto.randomUUID(), addedAt: Date.now() + Math.random(), status: "queued", formulas: {}, ...fields };
}

async function addFiles(fileList) {
  const files = [...fileList].filter((f) => /\.(png|jpe?g|pdf)$/i.test(f.name) || /^(image\/(png|jpeg)|application\/pdf)$/.test(f.type));
  if (!files.length) { toast("PeakLift reads PNG and JPEG images and PDFs.", "bad"); return; }
  const big = files.find((f) => f.size > MAX_MB * 1024 * 1024);
  if (big) { toast(`${big.name} is larger than ${MAX_MB} MB.`, "bad"); return; }
  go("#/app");
  let added = 0;
  for (const file of files) {
    if (/\.pdf$/i.test(file.name) || file.type === "application/pdf") {
      added += await addPdf(file);
    } else {
      const fig = newFigure({ name: file.name, origin: "upload", blob: file });
      state.figures.push(fig);
      store.put(fig);
      added++;
    }
  }
  render();
  if (added) processQueue();
  if (added === 1 && files.length === 1 && !/\.pdf$/i.test(files[0].name)) go(`#/app/${state.figures.at(-1).id}`);
}

async function addPdf(file) {
  if (state.reader !== "online") await checkReader();
  if (state.reader !== "online") { toast(`Can't search ${file.name}: the reader is offline. Try again in a minute.`, "bad"); return 0; }
  state.working++;
  renderReaderBusy();
  toast(`Searching ${file.name} for spectra…`);
  try {
    const result = await post("/api/pdf", file, { name: file.name });
    if (!result.figures.length) {
      toast(`No spectrum figures found in ${file.name} (${plural(result.pages, "page")} searched). Figures need a numbered x-axis with tick marks.`, "bad");
      return 0;
    }
    for (const f of result.figures) {
      const blob = await (await fetch(f.png)).blob();
      const fig = newFigure({ name: f.name, origin: "upload", blob, note: `From page ${f.page} of ${file.name}` });
      state.figures.push(fig);
      store.put(fig);
    }
    toast(`Found ${plural(result.figures.length, "spectrum figure")} on ${plural(result.pages, "page")}.`, "good");
    return result.figures.length;
  } catch (error) {
    toast(`${file.name}: ${error.message}`, "bad");
    return 0;
  } finally {
    state.working--;
    renderReaderBusy();
  }
}

let queueActive = 0;
async function processQueue() {
  if (state.reader !== "online") return;
  while (queueActive < 2) {
    const fig = state.figures.find((f) => f.status === "queued");
    if (!fig) return;
    queueActive++;
    fig.status = "reading";
    render();
    (async () => {
      try {
        fig.result = await post("/api/read", fig.blob, { name: fig.name });
        fig.status = "done";
        fig.error = null;
      } catch (error) {
        fig.status = "error";
        fig.error = error.message === "Failed to fetch" ? "The reader couldn't be reached." : error.message;
      }
      store.put(fig);
      queueActive--;
      render();
      processQueue();
    })();
  }
}

function renderReaderBusy() {
  $("#reader").classList.toggle("busy", state.working > 0 || queueActive > 0);
}

async function loadDemoData() {
  state.demo ??= fetch("/demo/demo.json").then((r) => r.json());
  return state.demo;
}

async function loadDemo({ open = true, target = "" } = {}) {
  const demo = await loadDemoData();
  let first = null;
  for (const result of demo.figures) {
    let fig = state.figures.find((f) => f.origin === "demo" && f.name === result.name);
    if (!fig) {
      fig = newFigure({ name: result.name, origin: "demo", src: `/demo/${result.name}`, status: "done", result, note: result.note });
      state.figures.push(fig);
      store.put(fig);
    }
    first ??= fig;
  }
  state.tips.add("demo");
  if (target === "all") go("#/app");
  else if (target === "compare") go("#/compare");
  else if (open) go(`#/app/${first.id}`);
  else render();
}

async function removeFigure(id) {
  const i = state.figures.findIndex((f) => f.id === id);
  if (i < 0) return;
  const [fig] = state.figures.splice(i, 1);
  if (fig.url) URL.revokeObjectURL(fig.url);
  await store.remove(id);
  go("#/app");
}

async function clearWorkspace() {
  if (!confirm("Remove every figure from this workspace? This can't be undone.")) return;
  state.figures.forEach((f) => f.url && URL.revokeObjectURL(f.url));
  state.figures = [];
  await store.clear();
  state.compare.a = state.compare.b = null;
  go("#/app");
}

// ===================================================================== routing

function go(hash) {
  if (location.hash === hash) render();
  else location.hash = hash;
}

function parseRoute() {
  const [, view = "", id = ""] = (location.hash || "#/").split("/");
  // `#/demo` is a shareable link that opens the demo workspace.
  // `#/demo/all` opens the overview and `#/demo/compare` the comparison.
  if (view === "demo") { state.route = "app"; loadDemo({ target: id }); return; }
  state.route = view === "app" ? "app" : view === "compare" ? "compare" : "home";
  if (state.route === "app" && id !== state.figureId) { state.figureId = id || null; state.spectrumIdx = 0; }
}

addEventListener("hashchange", () => { parseRoute(); render(); scrollTo({ top: 0, behavior: "instant" }); });

function render() {
  for (const v of $$(".view")) v.hidden = v.dataset.view !== state.route;
  document.body.dataset.route = state.route;
  $$("[data-route]").forEach((a) => a.classList.toggle("active", a.dataset.route === state.route));
  renderReaderBusy();
  if (state.route === "home") renderHome();
  if (state.route === "app") renderApp();
  if (state.route === "compare") renderCompare();
}

// ===================================================================== home

let homeReady = false;
async function renderHome() {
  if (homeReady) return;
  homeReady = true;
  const demo = await loadDemoData();
  const canvas = $("#hero-canvas");
  const hero = new Waterfall3D(canvas, { onHover: hover3d });
  hero.setSeries(demo.figures.flatMap((f) => f.spectra).slice(0, 6).map((s, i) => ({ label: s.id, color: SERIES[i], peaks: s.peaks })));
  state.views3d.set("hero", hero);

  // Before/after: the figure over the same spectrum redrawn on its own axes.
  const first = demo.figures[0];
  $("#reveal-data").innerHTML = rebuiltSvg(first, { dark: true });
  $("#reveal").style.aspectRatio = `${first.image_size[0]} / ${first.image_size[1]}`;
  const range = $("#reveal-range");
  const setReveal = () => {
    $("#reveal-img").style.clipPath = `inset(0 ${100 - range.value}% 0 0)`;
    $("#reveal-handle").style.left = `${range.value}%`;
  };
  range.addEventListener("input", setReveal);
  setReveal();

  // Feature cards lean towards the pointer.
  if (!reducedMotion) {
    for (const card of $$(".tilt")) {
      card.addEventListener("pointermove", (e) => {
        const r = card.getBoundingClientRect();
        card.style.setProperty("--rx", `${((e.clientY - r.top) / r.height - 0.5) * -8}deg`);
        card.style.setProperty("--ry", `${((e.clientX - r.left) / r.width - 0.5) * 10}deg`);
      });
      card.addEventListener("pointerleave", () => { card.style.setProperty("--rx", "0deg"); card.style.setProperty("--ry", "0deg"); });
    }
  }
}

function hover3d(info) {
  if (!info) { showTip(null); return; }
  showTip(`<b>${esc(info.series.label)}</b><br>m/z ${fmt(info.mz)}<br>${fmt(info.intensity * 100, 1)}% intensity`, info.x, info.y);
  tick("hover3d");
}

// ===================================================================== workspace view

const QUALITY = {
  good: { label: "Good", color: "--good", icon: "●" },
  check: { label: "Check", color: "--warn", icon: "◐" },
  poor: { label: "Poor", color: "--bad", icon: "○" },
  unknown: { label: "Unknown", color: "--text-3", icon: "–" },
};

function qualityBadge(fig) {
  if (fig.status === "reading") return `<span class="badge busy"><i class="spin"></i>Reading</span>`;
  if (fig.status === "queued") return `<span class="badge muted">${state.reader === "online" ? "Queued" : "Waiting for reader"}</span>`;
  if (fig.status === "error") return `<span class="badge" style="--tone:var(--bad)"><i>!</i>Failed</span>`;
  const q = fig.result?.quality || {};
  const g = QUALITY[q.grade] || QUALITY.unknown;
  return `<span class="badge" style="--tone:var(${g.color})"><i>${g.icon}</i>${g.label}${q.score != null ? ` · ${q.score}` : ""}</span>`;
}

function renderApp() {
  renderList();
  const fig = state.figures.find((f) => f.id === state.figureId);
  if (state.figureId && !fig) { state.figureId = null; }
  if (fig) renderFigure(fig);
  else if (state.figures.length) renderOverview();
  else renderEmpty();
}

function visibleFigures() {
  const q = state.filter.trim().toLowerCase();
  return state.figures.filter((f) => f.name.toLowerCase().includes(q));
}

function renderList() {
  $("#fig-count").textContent = state.figures.length;
  $("#all-link").classList.toggle("active", !state.figureId);
  const list = visibleFigures();
  $("#fig-list").innerHTML = list.map((f) => {
    const q = f.result?.quality, g = q && QUALITY[q.grade];
    const dot = f.status === "reading" ? `<i class="spin"></i>` : f.status === "error" ? `<i class="dot" style="--tone:var(--bad)">!</i>`
      : g ? `<i class="dot" style="--tone:var(${g.color})" aria-label="${g.label} reading">${g.icon}</i>` : `<i class="dot" style="--tone:var(--text-3)">·</i>`;
    const sel = f.id === state.figureId;
    return `<a class="fig-item" role="option" aria-selected="${sel}" href="#/app/${f.id}">
      <img src="${esc(imageUrl(f))}" alt="" loading="lazy"><span class="nm">${esc(f.name)}</span>${dot}</a>`;
  }).join("") || (state.figures.length ? `<p class="muted pad">No figures match.</p>` : "");
}

function renderEmpty() {
  destroy3d("workspace");
  $("#pane").innerHTML = `
    <div class="empty">
      <div class="empty-art" aria-hidden="true"><span></span><span></span><span></span><span></span><span></span></div>
      <h1>Your workspace is empty</h1>
      <p>Add spectrum figures (PNG or JPEG) or a PDF, and every spectrum in them is read, checked and ready to export. Or explore the demo: six invented figures, already read.</p>
      <div class="cta-row center">
        <button class="btn primary lg" type="button" data-demo>Load the demo</button>
        <button class="btn ghost lg" type="button" data-upload>Add your own</button>
      </div>
      <p class="muted small">Your figures stay in this browser. The reader keeps nothing after it replies.</p>
    </div>`;
}

function renderOverview() {
  const figs = state.figures;
  const done = figs.filter((f) => f.status === "done");
  const grades = { good: 0, check: 0, poor: 0 };
  for (const f of done) if (f.result.quality?.grade in grades) grades[f.result.quality.grade]++;
  const spectra = allSpectra();
  const pending = figs.filter((f) => f.status === "queued" || f.status === "reading").length;

  const existing = state.views3d.get("workspace");
  const signature = spectra.map((x) => x.key).join("|");
  const keep3d = existing && existing.signature === signature && $("#ws-canvas");

  const html = `
    <header class="pane-head">
      <div>
        <p class="eyebrow">Workspace</p>
        <h1>All figures</h1>
        <div class="chips">
          <span class="chip">${plural(figs.length, "figure")}</span><span class="chip">${plural(spectra.length, "spectrum", "spectra")}</span>
          ${grades.good ? `<span class="chip" style="--tone:var(--good)">● ${grades.good} good</span>` : ""}
          ${grades.check ? `<span class="chip" style="--tone:var(--warn)">◐ ${grades.check} to check</span>` : ""}
          ${grades.poor ? `<span class="chip" style="--tone:var(--bad)">○ ${grades.poor} poor</span>` : ""}
          ${pending ? `<span class="chip"><i class="spin"></i>${pending} reading</span>` : ""}
        </div>
      </div>
      <div class="head-actions">
        ${exportMenu("all")}
        <button class="btn ghost danger" type="button" data-clear>Clear</button>
      </div>
    </header>
    ${state.reader !== "online" && figs.some((f) => f.status === "queued") ? `<div class="notice warn">The reader is ${state.reader === "waking" ? "waking up (free servers sleep when idle). Your figures will be read as soon as it's ready." : "offline right now, so new figures are waiting. The demo works without it."}</div>` : ""}
    ${spectra.length ? `<section class="card card-3d">
      <div class="card-head"><h2>All spectra in 3D</h2><span class="muted small">drag to rotate · scroll to zoom · hover a peak</span>
        <div class="card-tools"><button class="icon-btn sm" type="button" data-3d="reset" title="Reset view" aria-label="Reset view"><svg viewBox="0 0 20 20"><circle cx="10" cy="10" r="2.5"/><path d="M10 2v3M10 15v3M2 10h3M15 10h3"/></svg></button></div></div>
      <div class="stage3d flat"><canvas id="ws-canvas" tabindex="0" role="img" aria-label="Every extracted spectrum drawn as a 3D waterfall. Drag or use arrow keys to rotate."></canvas></div>
      ${spectra.length > 8 ? `<p class="muted small">Showing the first 24 spectra; each row is labelled.</p>` : ""}
    </section>` : ""}
    <section class="card">
      <div class="table-wrap"><table class="fig-table">
        <thead><tr><th>Figure</th><th class="num">Spectra</th><th class="num">Peaks</th><th class="num">Precursor</th><th>Reading</th><th></th></tr></thead>
        <tbody>${figs.map((f) => {
          const sp = spectraOf(f);
          const pre = sp.map((s) => precursorOf(s.metadata)).find((x) => x !== null);
          return `<tr class="clickable" data-open="${f.id}" tabindex="0">
            <td><div class="fig-cell"><img src="${esc(imageUrl(f))}" alt="" loading="lazy"><div><b>${esc(f.name)}</b>${f.status === "error" ? `<span class="err small">${esc(f.error)}</span>` : f.note ? `<span class="muted small">${esc(f.note)}</span>` : ""}</div></div></td>
            <td class="num">${f.status === "done" ? sp.length : "–"}</td>
            <td class="num">${f.status === "done" ? sp.reduce((a, s) => a + s.peaks.length, 0) : "–"}</td>
            <td class="num">${pre !== undefined && pre !== null ? fmt(pre) : "–"}</td>
            <td>${qualityBadge(f)}</td>
            <td class="end">${f.status === "error" ? `<button class="btn xs" type="button" data-retry="${f.id}">Retry</button>` : `<span class="open">Open →</span>`}</td></tr>`;
        }).join("")}</tbody></table></div>
    </section>`;

  if (keep3d) {
    // Don't rebuild the canvas (and restart its animation) on every queue tick.
    const canvas = $("#ws-canvas");
    const holder = canvas.parentElement;
    $("#pane").innerHTML = html;
    $("#ws-canvas").parentElement.replaceWith(holder);
    return;
  }
  $("#pane").innerHTML = html;
  destroy3d("workspace");
  const canvas = $("#ws-canvas");
  if (canvas) {
    const view = new Waterfall3D(canvas, { zoom: true, autoRotate: false, onHover: hover3d });
    view.setSeries(spectra.slice(0, 24).map((x, i) => ({
      label: x.s.id, color: spectra.length <= 8 ? SERIES[i] : "--series-1", peaks: x.s.peaks,
    })));
    view.signature = signature;
    state.views3d.set("workspace", view);
  }
}

function destroy3d(key) {
  state.views3d.get(key)?.destroy();
  state.views3d.delete(key);
}

function exportMenu(scope) {
  return `<div class="menu"><button class="btn" type="button" data-menu aria-haspopup="true" aria-expanded="false">
      <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 4v9M6.5 9.5 10 13l3.5-3.5M4 16h12"/></svg>Export</button>
    <div class="menu-list" role="menu">${Object.entries(FORMATS).map(([k, f]) =>
      `<button type="button" role="menuitem" data-export="${k}" data-scope="${scope}"><b>${f.label}</b><span>${f.hint}</span></button>`).join("")}</div></div>`;
}

// ---------------------------------------------------------------------- one figure

function renderFigure(fig) {
  destroy3d("workspace");
  const idx = state.figures.indexOf(fig);
  const prev = state.figures[idx - 1], next = state.figures[idx + 1];
  let html = `<header class="pane-head">
      <div>
        <a class="back" href="#/app">← All figures</a>
        <h1 class="fig-title">${esc(fig.name)}</h1>
        <div class="chips">${qualityBadge(fig)}${fig.origin === "demo" ? `<span class="chip">Demo · invented data</span>` : ""}${fig.note ? `<span class="chip">${esc(fig.note)}</span>` : ""}</div>
      </div>
      <div class="head-actions">
        <a class="icon-btn" ${prev ? `href="#/app/${prev.id}"` : `aria-disabled="true"`} aria-label="Previous figure" title="Previous (↑)"><svg viewBox="0 0 20 20"><path d="m12 5-5 5 5 5"/></svg></a>
        <a class="icon-btn" ${next ? `href="#/app/${next.id}"` : `aria-disabled="true"`} aria-label="Next figure" title="Next (↓)"><svg viewBox="0 0 20 20"><path d="m8 5 5 5-5 5"/></svg></a>
        ${fig.status === "done" ? exportMenu(fig.id) : ""}
        <button class="btn ghost danger" type="button" data-remove="${fig.id}">Remove</button>
      </div>
    </header>`;

  if (fig.origin === "demo") html += demoTips();

  if (fig.status !== "done") {
    html += `<section class="card waiting">
      <div class="scan"><img src="${esc(imageUrl(fig))}" alt="${esc(fig.name)}"><div class="scanline"></div></div>
      <div>${fig.status === "error"
        ? `<h2>This figure couldn't be read</h2><p class="err">${esc(fig.error)}</p><button class="btn primary" type="button" data-retry="${fig.id}">Try again</button>`
        : `<h2>${fig.status === "reading" ? "Reading the figure…" : state.reader === "online" ? "Queued" : "Waiting for the reader"}</h2>
           <p class="muted">${fig.status === "reading" ? "Finding the axes, reading tick numbers and labels, measuring every stick. On the free server this takes 20–40 seconds per figure." : state.reader === "waking" ? "The free server sleeps when idle and takes up to a minute to wake." : state.reader === "online" ? "It'll start in a moment." : "The reader is offline. The figure will be read when it's back."}</p>`}</div>
    </section>`;
    $("#pane").innerHTML = html;
    return;
  }

  const t = fig.result;
  const spectra = t.spectra;
  state.spectrumIdx = Math.min(state.spectrumIdx, Math.max(0, spectra.length - 1));
  const s = spectra[state.spectrumIdx];

  html += `<div class="detail-grid">
    <section class="card fig-card">
      <div class="card-head"><h2>Figure</h2>
        <div class="seg" role="group" aria-label="View">${[["overlay", "What was found"], ["rebuilt", "Redrawn"], ["side", "Side by side"], ["slider", "Slider"]]
          .map(([k, l]) => `<button type="button" data-view="${k}" aria-pressed="${state.view === k}">${l}</button>`).join("")}</div></div>
      <div id="figure-view">${figureView(fig)}</div>
      ${state.view === "overlay" ? `<div class="toggles" role="group" aria-label="Layers">${[["sticks", "--series-1", "Peaks found"], ["labels", "--series-2", "Labels read"], ["panels", "--series-3", "Axes"], ["missed", "--warn", "Possibly missed"]]
        .map(([k, c, l]) => `<label class="toggle"><input type="checkbox" data-layer="${k}" checked><i class="swatch" style="background:var(${c})"></i>${l}</label>`).join("")}</div>` : ""}
    </section>
    ${qualityCard(t.quality)}
  </div>`;

  html += `<section class="card" id="spectrum-card">
    <div class="card-head"><h2>Spectrum</h2>
      ${spectra.length > 1 ? `<div class="seg" role="group" aria-label="Panel">${spectra.map((x, i) => `<button type="button" data-spectrum="${i}" aria-pressed="${i === state.spectrumIdx}">${esc(x.id)}</button>`).join("")}</div>` : ""}
      <div class="card-tools">${s?.peaks.length ? `<button class="btn sm" type="button" data-compare-with="${fig.id}:${state.spectrumIdx}">Compare with…</button>` : ""}</div></div>
    ${s ? spectrumBody(fig, s) : `<p class="muted">No spectrum was read from this figure.</p>`}
  </section>`;

  if (s?.peaks.length) {
    html += `<section class="card" id="formula-card"><div class="card-head"><h2>Molecular formula</h2><span class="muted small">from the masses alone, no database</span></div>
      <div id="formula-body">${formulaBody(fig, s)}</div></section>`;
  }
  html += calibrationDetails(t);
  $("#pane").innerHTML = html;
}

function demoTips() {
  const items = [
    ["view", "Switch the figure to <b>Redrawn</b> or <b>Slider</b> to check the reading by eye"],
    ["peak", "Hover a peak in the spectrum: it lights up on the figure"],
    ["hover3d", "Rotate the 3D view on the <a href=\"#/app\">All figures</a> page and hover a peak"],
    ["compare", "Press <b>Compare with…</b> and score two spectra against each other"],
    ["export", "Export the spectra as MGF, MSP or CSV"],
  ];
  const done = items.filter(([k]) => state.tips.has(k)).length;
  return `<section class="tips" aria-label="Demo checklist">
    <div class="tips-head"><b>Demo tour</b><span class="muted small">${done} of ${items.length} done</span>
      <div class="progress"><span style="width:${(100 * done) / items.length}%"></span></div></div>
    <ul>${items.map(([k, text]) => `<li class="${state.tips.has(k) ? "done" : ""}"><i aria-hidden="true">${state.tips.has(k) ? "✓" : ""}</i><span>${text}</span></li>`).join("")}</ul>
  </section>`;
}

function tick(key) {
  if (state.tips.has(key) || !state.tips.has("demo")) return;
  state.tips.add(key);
  const box = $(".tips");
  if (box) box.outerHTML = demoTips();
}

function qualityCard(q) {
  const g = QUALITY[q?.grade] || QUALITY.unknown;
  const r = 30, c = 2 * Math.PI * r, frac = Math.max(0, Math.min(1, (q?.score ?? 0) / 100));
  const headline = {
    good: "Reads cleanly. Spot-check the peaks you rely on.",
    check: "Mostly read. Check the points below against the figure.",
    poor: "Don't rely on this reading without checking it.",
    unknown: "The check couldn't run on this figure.",
  }[q?.grade] || "";
  return `<section class="card quality" style="--tone:var(${g.color})">
    <div class="card-head"><h2>Reading quality</h2></div>
    <div class="q-top">
      <svg class="ring" viewBox="0 0 72 72" role="img" aria-label="Reading quality ${q?.score ?? "unknown"} out of 100">
        <circle cx="36" cy="36" r="${r}" class="ring-bg"/><circle cx="36" cy="36" r="${r}" class="ring-fg" stroke-dasharray="${c}" stroke-dashoffset="${c * (1 - frac)}" transform="rotate(-90 36 36)"/>
        <text x="36" y="42" text-anchor="middle">${q?.score ?? "–"}</text></svg>
      <div><span class="badge" style="--tone:var(${g.color})"><i>${g.icon}</i>${g.label}</span><p>${esc(headline)}</p></div>
    </div>
    ${q?.issues?.length ? `<ul class="issues">${q.issues.map((i) => `<li><span class="pts">−${i.points}</span>${esc(i.reason)}</li>`).join("")}</ul>`
      : `<p class="muted small">No problems found: every peak-shaped mark on the axis was read, and the axis fit agrees with the printed labels.</p>`}
    <p class="muted small">A check of the reading against the figure, to show where to look. It isn't a measured accuracy.</p>
  </section>`;
}

function figureView(fig) {
  const t = fig.result;
  const [W, H] = t.image_size;
  const img = `<img src="${esc(imageUrl(fig))}" alt="Spectrum figure ${esc(fig.name)}">`;
  const box = (inner, cls = "") => `<div class="figure ${cls}" style="aspect-ratio:${W} / ${H}">${inner}</div>`;
  if (state.view === "rebuilt") return box(rebuiltSvg(t));
  if (state.view === "side") return `<div class="side"><figure>${box(img + overlaySvg(t))}<figcaption>Original</figcaption></figure><figure>${box(rebuiltSvg(t))}<figcaption>Redrawn from the extracted peaks</figcaption></figure></div>`;
  if (state.view === "slider") {
    return `<div class="reveal small" style="aspect-ratio:${W} / ${H}">
      <div class="reveal-layer">${rebuiltSvg(t)}</div>
      <div class="reveal-layer reveal-img" id="fig-reveal-img" style="clip-path:inset(0 50% 0 0)">${img}</div>
      <input class="reveal-range" type="range" min="0" max="100" value="50" data-reveal aria-label="Move the divider between the original and the redrawn spectrum">
      <div class="reveal-handle" style="left:50%" aria-hidden="true"><span></span></div>
      <span class="reveal-tag left">Original</span><span class="reveal-tag right">Redrawn</span></div>`;
  }
  return box(img + overlaySvg(t));
}

/** The extracted spectra drawn back onto each panel's own axes, at the figure's size. */
function rebuiltSvg(t, { dark = false } = {}) {
  const [W, H] = t.image_size;
  const cal = t.calibration;
  let svg = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="The extracted peaks redrawn on the figure's axes">`;
  svg += `<rect width="${W}" height="${H}" class="${dark ? "rebuilt-bg dark" : "rebuilt-bg"}"/>`;
  for (const p of t.panels) {
    const b = p.box;
    svg += `<line x1="${b.left}" x2="${b.right}" y1="${p.baseline}" y2="${p.baseline}" class="rebuilt-axis" vector-effect="non-scaling-stroke"/>`;
    const s = t.spectra.find((x) => x.id === p.spectrum_id);
    if (!s || !cal) continue;
    const tallest = Math.max(...p.sticks.map((k) => k.height), 1);
    s.peaks.forEach(([mz, rel], i) => {
      const x = (mz - cal.intercept) / cal.slope;
      if (x < b.left - 2 || x > b.right + 2) return;
      const y = p.baseline - Math.max(1.5, rel * tallest);
      svg += `<line x1="${x}" x2="${x}" y1="${p.baseline}" y2="${y}" class="rebuilt-stick${s.printed?.[i] ? " printed" : ""}" vector-effect="non-scaling-stroke" data-tip="${esc(`m/z ${fmt(mz)}<br>${fmt(rel * 100, 1)}%${s.printed?.[i] ? "<br>printed label" : ""}`)}"/>`;
    });
  }
  return svg + `</svg>`;
}

function overlaySvg(t) {
  const [W, H] = t.image_size;
  const ns = `vector-effect="non-scaling-stroke"`;
  const dot = Math.max(5, W / 140);
  const cal = t.calibration;
  let svg = `<svg class="overlay" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true"><g data-layer="panels">`;
  for (const p of t.panels) {
    const b = p.box;
    svg += `<rect x="${b.left}" y="${b.top}" width="${b.right - b.left}" height="${b.baseline_top - b.top}" class="ov-panel" ${ns}/>`;
    svg += `<line x1="${b.left}" x2="${b.right}" y1="${p.baseline}" y2="${p.baseline}" class="ov-axis" ${ns}/>`;
  }
  svg += `</g><g data-layer="sticks">`;
  for (const p of t.panels) {
    for (const s of p.sticks) {
      const mz = cal ? cal.slope * s.x + cal.intercept : null;
      svg += `<line x1="${s.x}" x2="${s.x}" y1="${p.baseline}" y2="${s.top_row}" class="ov-stick" ${ns}/>`;
      svg += `<line x1="${s.x}" x2="${s.x}" y1="${p.baseline}" y2="${s.top_row}" class="ov-hit" ${ns} data-tip="${esc(`<b>Peak</b> in ${esc(p.spectrum_id)}${mz !== null ? `<br>≈ m/z ${fmt(mz)}` : ""}<br>${fmt(s.height, 0)} px tall`)}"/>`;
    }
  }
  svg += `</g><g data-layer="labels">`;
  for (const p of t.panels) for (const l of p.labels) {
    if (l.stick_x === undefined) continue;
    svg += `<circle cx="${l.stick_x}" cy="${l.stick_top}" r="${dot}" class="ov-label" ${ns} data-tip="${esc(`<b>Label ${l.value}</b>${l.adduct ? ` ${esc(l.adduct)}` : ""}<br>read off the figure`)}"/>`;
  }
  svg += `</g><g data-layer="missed">`;
  for (const p of t.panels) for (const m of p.missed || []) {
    const mz = cal ? cal.slope * m.x + cal.intercept : null;
    svg += `<rect x="${m.x - dot}" y="${m.top_row - dot}" width="${2 * dot}" height="${m.height + 2 * dot}" class="ov-missed" ${ns} data-tip="${esc(`<b>Possibly missed peak</b>${mz !== null ? `<br>≈ m/z ${fmt(mz, 2)}` : ""}<br>drawn, but not in the spectrum`)}"/>`;
  }
  svg += `</g><g class="ov-focus" id="ov-focus"></g></svg>`;
  return svg;
}

function spectrumBody(fig, s) {
  const meta = Object.entries(s.metadata || {}).filter(([k]) => k !== "TITLE");
  const pre = precursorOf(s.metadata);
  const printedCount = (s.printed || []).filter(Boolean).length;
  const order = s.peaks.map((p, i) => i).sort((a, b) => s.peaks[b][1] - s.peaks[a][1]);
  return `<div class="stats">
      <div><span>Peaks</span><b>${s.peaks.length}</b></div>
      <div><span>From printed labels</span><b>${printedCount}</b></div>
      <div><span>Precursor</span><b>${pre !== null ? fmt(pre) : "not printed"}</b></div>
      <div><span>Ion mode</span><b>${esc(s.metadata?.IONMODE || "–")}</b></div>
    </div>
    ${legend([["Peak from a printed label (exact)", "--series-1"], ["Peak placed from pixels (±0.1 Da)", "--series-3"]])}
    <div class="chart-wrap" id="spectrum-chart">${stickChart([{ peaks: s.peaks, cls: "stick-q", name: s.id, marks: s.peaks.map((_, i) => (s.printed?.[i] ? { cls: "stick-q" } : { cls: "stick-p" })) }], { height: 280 })}</div>
    <div class="grid2">
      <div><h3>Peaks <span class="muted small">largest first</span></h3>
        <div class="table-wrap short"><table><thead><tr><th class="num">m/z</th><th class="num">Intensity</th><th>Source</th></tr></thead><tbody>
        ${order.map((i) => `<tr data-row-peak="${i}"><td class="num">${fmt(s.peaks[i][0])}</td><td class="num">${fmt(s.peaks[i][1] * 100, 1)}%</td><td>${s.printed?.[i] ? "printed label" : "pixels"}</td></tr>`).join("")}
        </tbody></table></div></div>
      <div><h3>Read off the figure</h3>
        ${meta.length ? `<dl class="kv">${meta.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>` : `<p class="muted">No header fields were printed. Nothing is guessed.</p>`}
        <h3>MGF <button class="link-btn" type="button" data-copy>Copy</button></h3>
        <pre class="code" id="mgf">${esc(s.mgf || "")}</pre></div>
    </div>`;
}

function formulaBody(fig, s) {
  const key = s.id;
  const r = s.formula || fig.formulas?.[key];
  if (r === undefined || r === null) {
    if (fig.formulaLoading === key) return `<div class="skeleton" style="height:120px"></div>`;
    return `<p class="muted">Find molecular formulas that fit the precursor mass, ranked by how much of the fragment intensity they explain.</p>
      <button class="btn primary" type="button" data-formula>Work out the formula</button>`;
  }
  if (r.error) return `<div class="notice">${esc(r.error)}</div>`;
  const best = r.formulas[0];
  let html = `<div class="stats">
    <div><span>Best fit</span><b class="formula">${best ? formulaHtml(best.formula) : "none"}</b></div>
    <div><span>Ion</span><b>${esc(best?.adduct || "–")}</b></div>
    <div><span>Mass error</span><b>${best ? `${fmt(best.error_ppm, 1)} ppm` : "–"}</b></div>
    <div><span>Fragment intensity explained</span><b>${best ? `${fmt(best.explained * 100, 0)}%` : "–"}</b></div></div>
    <p class="muted small">Precursor ${fmt(r.precursor)} ${r.precursor_stated ? "as printed" : "<b>estimated</b> from the heaviest peak, so treat these loosely"}, ±${fmt(r.tolerance_da * 1000, 1)} mDa · ${num(r.formulas_considered)} formulas of C, H, N, O, P, S, F, Cl and Br passed the chemistry rules${r.printed_formula ? ` · the figure prints ${formulaHtml(r.printed_formula)}${r.printed_formula_rank ? `, ranked #${r.printed_formula_rank} here without being told` : ""}` : ""}.</p>`;
  if (r.formulas.length) {
    html += `<div class="table-wrap short"><table><thead><tr><th>#</th><th>Formula</th><th>Ion</th><th class="num">Error ppm</th><th class="num">Rings + double bonds</th><th class="num">Explained</th></tr></thead><tbody>
      ${r.formulas.map((f, i) => `<tr><td>${i + 1}</td><td class="formula">${formulaHtml(f.formula)}</td><td>${esc(f.adduct)}</td><td class="num">${fmt(f.error_ppm, 1)}</td><td class="num">${fmt(f.rdbe, 0)}</td><td class="num">${fmt(f.explained * 100, 0)}%</td></tr>`).join("")}
      </tbody></table></div>`;
    const edges = r.tree?.edges || [];
    if (edges.length) html += `<h3>Losses between fragments</h3><div class="chips">${edges.slice(0, 16).map((e) => `<span class="chip">${e.from === null ? "precursor" : fmt(e.from, 2)} → ${fmt(e.to, 2)} · −${esc(e.loss)}${e.name ? ` <small>${esc(e.name)}</small>` : ""}</span>`).join("")}</div>`;
  }
  html += `<p class="muted small">Formulas need exact masses: printed labels are good to under a millidalton; peaks placed from pixels count for less. To name the compound, export the MGF and search it in a spectral library such as GNPS.</p>`;
  return html;
}

function formulaHtml(f) { return esc(f).replace(/(\d+)/g, "<sub>$1</sub>"); }

async function runFormula(fig) {
  const s = spectraOf(fig)[state.spectrumIdx];
  if (!s) return;
  if (state.reader !== "online") { toast("The formula search needs the reader, which is offline right now.", "bad"); return; }
  fig.formulaLoading = s.id;
  $("#formula-body").innerHTML = formulaBody(fig, s);
  try {
    fig.formulas[s.id] = await post("/api/formula", { metadata: s.metadata, peaks: s.peaks, printed: s.printed }, { json: true });
  } catch (error) {
    fig.formulas[s.id] = { error: error.message };
  }
  fig.formulaLoading = null;
  store.put(fig);
  if ($("#formula-body") && state.figureId === fig.id) $("#formula-body").innerHTML = formulaBody(fig, spectraOf(fig)[state.spectrumIdx]);
}

function calibrationDetails(t) {
  const eq = (c) => (c ? `m/z = ${fmt(c.slope, 6)} × column ${c.intercept >= 0 ? "+" : "−"} ${fmt(Math.abs(c.intercept), 3)}` : "–");
  const labels = t.panels.flatMap((p) => p.labels.map((l) => ({ ...l, panel: p.spectrum_id })));
  return `<details class="card details"><summary><h2>How the axis was calibrated</h2><span class="muted small">${t.tick_readings.length} of ${t.ticks.length} tick numbers read · ${labels.filter((l) => l.residual_da !== undefined).length} labels on peaks · ${t.seconds ?? "–"} s</span></summary>
    <dl class="kv"><dt>From tick numbers</dt><dd>${eq(t.rough_calibration)}</dd><dt>Refined with printed labels</dt><dd>${eq(t.calibration)}</dd></dl>
    <div class="grid2">
      <div><h3>Tick numbers</h3><div class="table-wrap short"><table><thead><tr><th class="num">Column</th><th class="num">Read as</th></tr></thead><tbody>
        ${t.tick_readings.map((r) => `<tr><td class="num">${fmt(r.x, 1)}</td><td class="num">${r.value}</td></tr>`).join("") || `<tr><td colspan="2" class="muted">None read.</td></tr>`}</tbody></table></div></div>
      <div><h3>Peak labels</h3><div class="table-wrap short"><table><thead><tr><th>Panel</th><th class="num">Label</th><th class="num">Off the axis fit (Da)</th></tr></thead><tbody>
        ${labels.map((l) => `<tr><td>${esc(l.panel)}</td><td class="num">${l.value}${l.adduct ? ` ${esc(l.adduct)}` : ""}</td><td class="num">${l.residual_da === undefined ? "no peak" : fmt(l.residual_da, 4)}</td></tr>`).join("") || `<tr><td colspan="3" class="muted">No labels printed.</td></tr>`}</tbody></table></div></div>
    </div></details>`;
}

/** Light up a spectrum peak on the figure: a band at its m/z within its panel. */
function focusPeak(i) {
  const fig = state.figures.find((f) => f.id === state.figureId);
  const g = $("#ov-focus");
  $$("[data-row-peak]").forEach((r) => r.classList.toggle("hl", +r.dataset.rowPeak === i));
  if (!fig || !g) return;
  if (i === null) { g.innerHTML = ""; return; }
  const t = fig.result, s = t.spectra[state.spectrumIdx], cal = t.calibration;
  const panel = t.panels.find((p) => p.spectrum_id === s.id);
  if (!panel || !cal) return;
  const x = (s.peaks[i][0] - cal.intercept) / cal.slope;
  const b = panel.box, w = Math.max(6, t.image_size[0] / 120);
  g.innerHTML = `<rect x="${x - w / 2}" y="${b.top}" width="${w}" height="${panel.baseline - b.top}" class="ov-band"/>`;
  tick("peak");
}

// ===================================================================== compare

function renderCompare(full = true) {
  const spectra = allSpectra().filter((x) => x.s.peaks.length);
  const box = $("#compare");
  if (spectra.length < 2) {
    destroy3d("compare");
    box.innerHTML = `<div class="empty"><h1>Compare two spectra</h1>
      <p>Score how alike two spectra are: a supplier's figure against your reference, or one batch against the last. You need at least two spectra in your workspace.</p>
      <div class="cta-row center"><button class="btn primary lg" type="button" data-demo-compare>Try it with the demo</button><button class="btn ghost lg" type="button" data-upload>Add your own figures</button></div></div>`;
    return;
  }
  const c = state.compare;
  if (!spectrumByKey(c.a)) {
    // First visit: open on the most alike pair in the workspace.
    const pair = closestPair(spectra);
    c.a = pair[0]; c.b = pair[1];
  }
  if (!spectrumByKey(c.b) || c.b === c.a) c.b = closestTo(c.a, spectra) || spectra.find((x) => x.key !== c.a).key;
  const A = spectrumByKey(c.a), B = spectrumByKey(c.b);
  const r = compareSpectra(A.s.peaks, B.s.peaks, c.tolerance);
  tick("compare");

  const option = (x, sel) => `<option value="${x.key}"${x.key === sel ? " selected" : ""}>${esc(x.s.id)} · ${esc(x.fig.name)}</option>`;
  const tone = r.score >= 0.9 ? "--good" : r.score >= 0.7 ? "--series-1" : r.score >= 0.4 ? "--warn" : "--bad";
  const pA = precursorOf(A.s.metadata), pB = precursorOf(B.s.metadata);
  const slider = Math.round(100 * (Math.log10(c.tolerance) + 2.3) / 2.3); // 0.005 .. 1 Da

  const controls = `
    <header class="section-head left"><p class="eyebrow">Compare</p><h1>Are these the same compound?</h1>
      <p class="lede small">Peaks pair up within the tolerance and are scored with the matched-peak cosine used in spectral library search. Move the tolerance and watch the score change.</p></header>
    <section class="card cmp-controls">
      <div class="picks">
        <label class="pick a"><span><i class="swatch" style="background:var(--series-1)"></i>Spectrum A</span><select data-pick="a">${spectra.map((x) => option(x, c.a)).join("")}</select></label>
        <button class="icon-btn" type="button" data-swap aria-label="Swap A and B" title="Swap"><svg viewBox="0 0 20 20"><path d="M5 7h11l-3-3M15 13H4l3 3"/></svg></button>
        <label class="pick b"><span><i class="swatch" style="background:var(--series-2)"></i>Spectrum B
          <button class="link-btn" type="button" data-closest title="Pick the spectrum in your workspace most like A">Find closest match to A</button></span>
          <select data-pick="b">${spectra.map((x) => option(x, c.b)).join("")}</select></label>
      </div>
      <div class="tol">
        <label for="tol-range">Tolerance <b id="tol-value">± ${c.tolerance < 0.1 ? c.tolerance.toFixed(3) : c.tolerance.toFixed(2)} Da</b></label>
        <input id="tol-range" type="range" min="0" max="100" value="${slider}" data-tol>
        <div class="tol-presets">${[0.01, 0.1, 0.5].map((v) => `<button type="button" class="chip-btn${Math.abs(v - c.tolerance) < 1e-9 ? " on" : ""}" data-tol-preset="${v}">±${v}</button>`).join("")}
          <span class="muted small">0.01 when both figures print labels; 0.1–0.5 for peaks placed from pixels</span></div>
      </div>
    </section>`;
  const results = `
    <section class="card">
      <div class="score-row">
        <div class="score" style="--tone:var(${tone})"><span>Similarity</span><b>${fmt(r.score, 3)}</b><em>${esc(verdict(r.score))}</em>
          <div class="meter"><i style="width:${r.score * 100}%"></i></div></div>
        <div class="stats">
          <div><span>Peaks paired</span><b>${r.matched} <small>of ${r.a.length} · ${r.b.length}</small></b></div>
          <div><span>Precursor A → B</span><b>${pA !== null ? fmt(pA) : "–"} → ${pB !== null ? fmt(pB) : "–"}</b></div>
          <div><span>Precursor difference</span><b>${pA !== null && pB !== null ? `${pB - pA >= 0 ? "+" : ""}${fmt(pB - pA, 4)} Da` : "not printed"}</b></div>
        </div>
      </div>
      <div class="card-head"><div class="seg" role="group" aria-label="Plot">${[["2d", "Mirror plot"], ["3d", "3D"]].map(([k, l]) => `<button type="button" data-cmp-mode="${k}" aria-pressed="${c.mode === k}">${l}</button>`).join("")}</div>
        ${legend([[`A · ${A.s.id}`, "--series-1"], [`B · ${B.s.id}`, "--series-2"], ["no partner within the tolerance", "--text-3"]])}</div>
      ${c.mode === "3d"
        ? `<div class="stage3d flat"><canvas id="cmp-canvas" tabindex="0" role="img" aria-label="Spectra A and B in 3D, with dashed lines between paired peaks. Drag to rotate."></canvas></div>`
        : `<div class="chart-wrap">${stickChart([
            { peaks: r.a, cls: "stick-q", name: `A ${A.s.id}`, marks: r.a.map((_, i) => (r.onlyA.includes(i) ? { cls: "stick-u", tip: "no partner in B" } : { cls: "stick-q" })) },
            { peaks: r.b, cls: "stick-r", name: `B ${B.s.id}`, marks: r.b.map((_, i) => (r.onlyB.includes(i) ? { cls: "stick-u", tip: "no partner in A" } : { cls: "stick-r" })), down: true },
          ], { height: 360, labelTop: 0 })}</div>`}
    </section>
    <div class="grid2">
      <section class="card"><h2>Paired peaks</h2><div class="table-wrap short"><table><thead><tr><th class="num">m/z A</th><th class="num">m/z B</th><th class="num">Δ Da</th><th class="num">A</th><th class="num">B</th></tr></thead><tbody>
        ${r.pairs.map((p) => `<tr><td class="num">${fmt(p.mzA)}</td><td class="num">${fmt(p.mzB)}</td><td class="num">${fmt(p.delta, 4)}</td><td class="num">${fmt(p.intA * 100, 0)}%</td><td class="num">${fmt(p.intB * 100, 0)}%</td></tr>`).join("") || `<tr><td colspan="5" class="muted">No peaks paired.</td></tr>`}
      </tbody></table></div></section>
      <section class="card"><h2>Unpaired peaks</h2>
        <h3>Only in A</h3><div class="chips">${onlyChips(r.a, r.onlyA)}</div>
        <h3>Only in B</h3><div class="chips">${onlyChips(r.b, r.onlyB)}</div>
        <p class="muted small">Above 0.9 is usually the same compound; 0.7–0.9 related compounds, or the same one on a different instrument or collision energy.</p></section>
    </div>`;

  // While the tolerance slider moves, only the results are redrawn, so the
  // slider itself keeps its drag.
  if (full || !$("#cmp-results")) box.innerHTML = controls + `<div id="cmp-results">${results}</div>`;
  else {
    $("#cmp-results").innerHTML = results;
    $$("[data-tol-preset]").forEach((b) => b.classList.toggle("on", Math.abs(+b.dataset.tolPreset - c.tolerance) < 1e-9));
  }

  destroy3d("compare");
  if (c.mode === "3d") {
    const view = new Waterfall3D($("#cmp-canvas"), { zoom: true, autoRotate: false, onHover: hover3d });
    view.setSeries([
      { label: `A ${A.s.id}`, color: "--series-1", peaks: r.a, muted: new Set(r.onlyA) },
      { label: `B ${B.s.id}`, color: "--series-2", peaks: r.b, muted: new Set(r.onlyB) },
    ]);
    view.setLinks(r.pairs.map((p) => ({ a: [0, p.i], b: [1, p.j] })));
    state.views3d.set("compare", view);
  }
}

/** The spectrum in the workspace most like `key`'s, at the current tolerance. */
function closestTo(key, spectra = allSpectra().filter((x) => x.s.peaks.length)) {
  const a = spectrumByKey(key);
  if (!a) return null;
  let best = null, bestScore = -1;
  for (const x of spectra) {
    if (x.key === key) continue;
    const score = compareSpectra(a.s.peaks, x.s.peaks, state.compare.tolerance).score;
    if (score > bestScore) { best = x.key; bestScore = score; }
  }
  return best;
}

function closestPair(spectra) {
  const pool = spectra.slice(0, 60); // every pair of 60 is still instant
  let best = [pool[0].key, pool[1].key], bestScore = -1;
  for (let i = 0; i < pool.length; i++) {
    for (let j = i + 1; j < pool.length; j++) {
      const score = compareSpectra(pool[i].s.peaks, pool[j].s.peaks, state.compare.tolerance).score;
      if (score > bestScore) { best = [pool[i].key, pool[j].key]; bestScore = score; }
    }
  }
  return best;
}

function onlyChips(peaks, idx) {
  return idx.map((i) => peaks[i]).sort((x, y) => y[1] - x[1]).slice(0, 16)
    .map(([mz, it]) => `<span class="chip">${fmt(mz, 2)} <small>${fmt(it * 100, 0)}%</small></span>`).join("") || `<span class="muted small">none</span>`;
}

// ===================================================================== events

document.addEventListener("click", async (e) => {
  const t = e.target;
  if (!t.closest(".menu")) $$(".menu.open").forEach((m) => { m.classList.remove("open"); m.querySelector("[data-menu]")?.setAttribute("aria-expanded", "false"); });

  if (t.closest("[data-demo]")) return loadDemo();
  if (t.closest("[data-demo-compare]")) { await loadDemo({ open: false }); return go("#/compare"); }
  if (t.closest("[data-upload]")) return $("#file-input").click();
  if (t.closest("[data-clear]")) return clearWorkspace();

  const menu = t.closest("[data-menu]");
  if (menu) { const m = menu.parentElement; m.classList.toggle("open"); menu.setAttribute("aria-expanded", m.classList.contains("open")); return; }

  const exp = t.closest("[data-export]");
  if (exp) {
    const scope = exp.dataset.scope;
    const figs = scope === "all" ? state.figures.filter((f) => f.status === "done") : state.figures.filter((f) => f.id === scope);
    return exportFigures(exp.dataset.export, figs);
  }

  const open = t.closest("[data-open]");
  if (open && !t.closest("button")) return go(`#/app/${open.dataset.open}`);

  const retry = t.closest("[data-retry]");
  if (retry) {
    const fig = state.figures.find((f) => f.id === retry.dataset.retry);
    if (fig) { fig.status = "queued"; fig.error = null; render(); if (state.reader !== "online") await checkReader(); processQueue(); }
    return;
  }
  const remove = t.closest("[data-remove]");
  if (remove) return removeFigure(remove.dataset.remove);

  const view = t.closest("[data-view]");
  if (view) { state.view = view.dataset.view; if (state.view !== "overlay") tick("view"); return render(); }

  const spec = t.closest("[data-spectrum]");
  if (spec) { state.spectrumIdx = +spec.dataset.spectrum; return render(); }

  if (t.closest("[data-formula]")) return runFormula(state.figures.find((f) => f.id === state.figureId));

  const cw = t.closest("[data-compare-with]");
  if (cw) {
    state.compare.a = cw.dataset.compareWith;
    state.compare.b = closestTo(state.compare.a);
    return go("#/compare");
  }

  if (t.closest("[data-closest]")) {
    e.preventDefault();
    const best = closestTo(state.compare.a);
    if (best) { state.compare.b = best; renderCompare(); toast(`Closest match: ${spectrumByKey(best).s.id}.`, "good"); }
    return;
  }
  if (t.closest("[data-swap]")) { [state.compare.a, state.compare.b] = [state.compare.b, state.compare.a]; return renderCompare(); }
  const preset = t.closest("[data-tol-preset]");
  if (preset) { state.compare.tolerance = +preset.dataset.tolPreset; return renderCompare(); }
  const mode = t.closest("[data-cmp-mode]");
  if (mode) { state.compare.mode = mode.dataset.cmpMode; return renderCompare(); }

  const tool = t.closest("[data-3d]");
  if (tool) { state.views3d.get("workspace")?.resetView(); return; }

  if (t.closest("[data-copy]")) {
    navigator.clipboard?.writeText($("#mgf").textContent).then(() => toast("MGF copied.", "good"));
  }
});

document.addEventListener("input", (e) => {
  const t = e.target;
  if (t.id === "filter") { state.filter = t.value; renderList(); }
  if (t.matches("[data-tol]")) {
    state.compare.tolerance = +(10 ** ((t.value / 100) * 2.3 - 2.3)).toPrecision(2);
    clearTimeout(t._timer);
    $("#tol-value").textContent = `± ${state.compare.tolerance < 0.1 ? state.compare.tolerance.toFixed(3) : state.compare.tolerance.toFixed(2)} Da`;
    t._timer = setTimeout(() => renderCompare(false), 40);
  }
  if (t.matches("[data-reveal]")) {
    const wrap = t.closest(".reveal");
    wrap.querySelector(".reveal-img").style.clipPath = `inset(0 ${100 - t.value}% 0 0)`;
    wrap.querySelector(".reveal-handle").style.left = `${t.value}%`;
  }
});

document.addEventListener("change", (e) => {
  const d = e.target.dataset || {};
  if (d.layer) $$(`g[data-layer="${d.layer}"]`).forEach((g) => (g.style.display = e.target.checked ? "" : "none"));
  if (d.pick) { state.compare[d.pick] = e.target.value; renderCompare(); }
});

document.addEventListener("mouseover", (e) => {
  const hit = e.target.closest?.("#spectrum-chart [data-peak]");
  const row = e.target.closest?.("[data-row-peak]");
  if (hit) focusPeak(+hit.dataset.peak);
  else if (row) focusPeak(+row.dataset.rowPeak);
});
document.addEventListener("mouseout", (e) => {
  if (e.target.closest?.("#spectrum-chart [data-peak], [data-row-peak]")) focusPeak(null);
});

document.addEventListener("keydown", (e) => {
  if (state.route === "app" && (e.key === "ArrowDown" || e.key === "ArrowUp") && !e.target.matches("input, select, textarea, canvas")) {
    const list = visibleFigures();
    if (!list.length) return;
    e.preventDefault();
    const i = list.findIndex((f) => f.id === state.figureId);
    const next = list[Math.max(0, Math.min(list.length - 1, (i < 0 ? -1 : i) + (e.key === "ArrowDown" ? 1 : -1)))];
    if (next) go(`#/app/${next.id}`);
  }
  if (e.key === "Enter" && e.target.matches("[data-open]")) go(`#/app/${e.target.dataset.open}`);
  if (e.key === "Escape") $$(".menu.open").forEach((m) => m.classList.remove("open"));
});

$("#file-input").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });

// Drop files anywhere.
let dragDepth = 0;
addEventListener("dragenter", (e) => { if ([...e.dataTransfer.types].includes("Files")) { dragDepth++; document.body.classList.add("dropping"); } });
addEventListener("dragleave", () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) document.body.classList.remove("dropping"); });
addEventListener("dragover", (e) => { if ([...e.dataTransfer.types].includes("Files")) e.preventDefault(); });
addEventListener("drop", (e) => {
  dragDepth = 0;
  document.body.classList.remove("dropping");
  if (!e.dataTransfer.files.length) return;
  e.preventDefault();
  addFiles(e.dataTransfer.files);
});

$("#theme").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch { /* not persisted */ }
  for (const v of state.views3d.values()) { v.dirty = true; v._kick(); }
});

// ===================================================================== start

(async function start() {
  let theme = null;
  try { theme = localStorage.getItem("theme"); } catch { /* blocked */ }
  document.documentElement.dataset.theme = theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  parseRoute();
  render();
  checkReader();
  // The saved workspace arrives after the first paint.
  const saved = await store.all();
  if (saved.length) {
    const known = new Set(state.figures.map((f) => f.id));
    state.figures = [...saved.filter((f) => !known.has(f.id)), ...state.figures];
    // A workspace with the demo in it keeps the demo tour.
    if (state.figures.some((f) => f.origin === "demo")) state.tips.add("demo");
    render();
    processQueue(); // figures left waiting on an earlier visit
  }
})();
