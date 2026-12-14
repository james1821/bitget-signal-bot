"""Self-contained dashboard HTML.

No CDN, no build step, no external assets: the page must render correctly on an
air-gapped machine, and a dashboard that silently depends on a third-party script
is a dashboard that breaks quietly.

The state is embedded server-side so the first paint needs no fetch, and a
refresh button re-pulls /api/state without inventing anything client-side.
"""

from __future__ import annotations

import json
from typing import Any

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>bitget-signal-bot</title>
<style>
:root{--bg:#0e1116;--panel:#161b22;--panel2:#1c2129;--line:#2a313c;--txt:#e6edf3;
--dim:#8b949e;--ok:#3fb950;--bad:#f85149;--warn:#d29922;--accent:#58a6ff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);
font:14px/1.5 ui-sans-serif,-apple-system,Segoe UI,Roboto,sans-serif}
header{display:flex;align-items:center;gap:12px;flex-wrap:wrap;
padding:16px 24px;border-bottom:1px solid var(--line);background:var(--panel);
position:sticky;top:0;z-index:10}
h1{font-size:16px;margin:0;font-weight:600;letter-spacing:-.01em}
.badge{font-size:11px;padding:2px 8px;border-radius:999px;border:1px solid var(--line);
color:var(--dim);text-transform:uppercase;letter-spacing:.04em}
.badge.warn{border-color:var(--warn);color:var(--warn)}
.spacer{flex:1}
button{background:var(--panel2);color:var(--txt);border:1px solid var(--line);
padding:5px 12px;border-radius:6px;cursor:pointer;font-size:13px}
button:hover{border-color:var(--accent);color:var(--accent)}
main{padding:24px;max-width:1500px;margin:0 auto}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:24px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px}
.card .k{font-size:11px;color:var(--dim);text-transform:uppercase;letter-spacing:.05em}
.card .v{font-size:24px;font-weight:600;font-variant-numeric:tabular-nums;margin-top:2px}
section{background:var(--panel);border:1px solid var(--line);border-radius:8px;
margin-bottom:20px;overflow:hidden}
section>h2{font-size:13px;margin:0;padding:12px 16px;border-bottom:1px solid var(--line);
font-weight:600;color:var(--dim);text-transform:uppercase;letter-spacing:.05em;
display:flex;align-items:center;gap:8px}
.pad{padding:16px}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:8px 12px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--dim);font-weight:500;font-size:11px;text-transform:uppercase;letter-spacing:.04em}
tbody tr:last-child td{border-bottom:none}
tbody tr:hover{background:var(--panel2)}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.pill{font-size:11px;padding:1px 7px;border-radius:999px;border:1px solid transparent}
.pill.pass{background:rgba(63,185,80,.15);color:var(--ok);border-color:rgba(63,185,80,.4)}
.pill.fail{background:rgba(248,81,73,.15);color:var(--bad);border-color:rgba(248,81,73,.4)}
.pill.low{background:rgba(210,153,34,.15);color:var(--warn);border-color:rgba(210,153,34,.4)}
.pill.mut{background:var(--panel2);color:var(--dim);border-color:var(--line)}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:0}
.metric{padding:10px 16px;border-bottom:1px solid var(--line);border-right:1px solid var(--line);
display:flex;justify-content:space-between;gap:12px;font-size:13px}
.metric .mk{color:var(--dim)}
.metric .mv{font-variant-numeric:tabular-nums}
.muted{color:var(--dim)}
.empty{padding:24px 16px;color:var(--dim);text-align:center}
.note{margin:0;padding:12px 16px;background:rgba(210,153,34,.08);
border-top:1px solid rgba(210,153,34,.25);color:var(--warn);font-size:13px}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
.chart{width:100%;height:120px;display:block}
.chart-lg{width:100%;height:180px;display:block}
.chartwrap{position:relative;padding:0 0 4px}
.chartwrap svg{display:block;width:100%;height:180px}
.tip{position:absolute;pointer-events:none;background:#0d1117;border:1px solid var(--line2);
  border-radius:6px;padding:6px 10px;font:12px ui-monospace,monospace;color:var(--txt);
  white-space:nowrap;transform:translate(-50%,-100%);opacity:0;transition:opacity .1s;
  box-shadow:0 4px 14px rgba(0,0,0,.5);z-index:5}
.tip.on{opacity:1}
.tip .tv{font-weight:650;font-size:13px}
.tip .td{color:var(--dim);font-size:11px}
.axis{display:flex;justify-content:space-between;font:10.5px ui-monospace,monospace;
  color:var(--dimmer,var(--dim));padding:2px 4px 0}
.ctrl{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;
padding:16px;border-bottom:1px solid var(--line)}
.field{display:flex;flex-direction:column;gap:4px}
.field label{font-size:10.5px;color:var(--dim);text-transform:uppercase;letter-spacing:.05em}
.field input,.field select{background:var(--bg);border:1px solid var(--line);color:var(--txt);
padding:6px 8px;border-radius:5px;font:13px ui-monospace,monospace;width:100%}
.field input:focus,.field select:focus{outline:none;border-color:var(--accent)}
.runbar{display:flex;gap:10px;align-items:center;padding:14px 16px;flex-wrap:wrap}
.btn{background:var(--accent);color:#04121f;border:none;padding:8px 20px;border-radius:6px;
font-weight:650;font-size:13px;cursor:pointer}
.btn:hover{filter:brightness(1.1)}
.btn:disabled{opacity:.5;cursor:wait}
.datepicker{position:absolute;z-index:60;width:260px;background:var(--panel);
border:1px solid var(--line);border-radius:8px;padding:10px 12px;
box-shadow:0 10px 28px rgba(0,0,0,.45)}
.dp-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:6px}
.dp-title{font-weight:650;font-size:13px}
.dp-nav{background:var(--panel2);color:var(--txt);border:1px solid var(--line);
border-radius:5px;width:28px;height:28px;cursor:pointer;font-size:16px;line-height:1}
.dp-nav:hover{border-color:var(--accent);color:var(--accent)}
.dp-grid{display:grid;grid-template-columns:repeat(7,1fr);gap:2px}
.dp-dow{color:var(--dim);font-size:10.5px;text-align:center;margin-bottom:2px}
.dp-day{background:transparent;color:var(--txt);border:1px solid transparent;
border-radius:5px;padding:5px 0;font:12px ui-monospace,monospace;cursor:pointer}
.dp-day:hover:not([disabled]){border-color:var(--accent);color:var(--accent)}
.dp-day.sel{background:var(--accent);color:#04121f;font-weight:700}
.dp-day.today{border-color:var(--warn)}
.dp-day:disabled{opacity:.3;cursor:default}
.dp-empty{display:block}
.dp-foot{display:flex;justify-content:space-between;margin-top:8px}
.dp-clear,.dp-today{background:var(--panel2);color:var(--txt);border:1px solid var(--line);
border-radius:5px;padding:4px 10px;font-size:12px;cursor:pointer}
.dp-clear:hover,.dp-today:hover{border-color:var(--accent);color:var(--accent)}
.status{font-size:12.5px;color:var(--dim);font-family:ui-monospace,monospace}
.status.err{color:var(--bad)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:0}
.kpi{padding:12px 16px;border-bottom:1px solid var(--line);border-right:1px solid var(--line)}
.kpi .k{font-size:10.5px;color:var(--dim);text-transform:uppercase;letter-spacing:.05em;
margin-bottom:3px}
.kpi .v{font-size:20px;font-weight:650;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.kpi .s{font-size:11.5px;color:var(--dimmer,var(--dim));font-family:ui-monospace,monospace;
margin-top:1px}
.kpi.pos .v{color:var(--ok)}
.kpi.neg .v{color:var(--bad)}
.kpi.warn .v{color:var(--warn)}
footer{padding:16px 24px 40px;color:var(--dim);font-size:12px;text-align:center;
max-width:1500px;margin:0 auto}
</style>
</head>
<body>
<header>
  <h1>bitget-signal-bot</h1>
  <span class="badge warn">notify-only</span>
  <span class="badge">never places orders</span>
  <span class="spacer"></span>
  <a href="/tour" target="_blank" style="font-size:13px">How it works →</a>
  <span class="muted" id="generated"></span>
  <button id="refresh">Refresh</button>
</header>
<main id="app"></main>
<footer>
  Every figure is a historical out-of-sample estimate, not a guarantee.
  Past performance does not predict future results.
</footer>
<script id="initial-state" type="application/json">__STATE__</script>
<script>
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, c =>
  ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

function pill(status, isLive){
  if (!isLive && status === "approved") return '<span class="pill mut">expired</span>';
  const map = {approved:["pass","approved"], pass:["pass","pass"], fail:["fail","fail"],
               low_confidence:["low","low conf"], expired:["mut","expired"],
               disabled:["mut","disabled"]};
  const [cls,label] = map[status] || ["mut", status];
  return `<span class="pill ${cls}">${esc(label)}</span>`;
}

function verdictClass(v){ return /^refus|fail/i.test(v) ? "fail"
  : /^approv|pass/i.test(v) ? "pass" : "retry"; }

// Cumulative-R sparkline for the latest validation run. Interactive: hovering
// shows the running R total at that trade, using the same hit-band technique as
// the tester chart so the two behave consistently.
function sparkline(points){
  if (!points || points.length < 2) return "";

  const w = 1000, h = 120, min = Math.min(...points, 0), max = Math.max(...points, 0);
  const span = (max - min) || 1;
  const x = i => (i / (points.length - 1)) * w;
  const y = v => h - ((v - min) / span) * (h - 16) - 8;
  const path = points.map((v,i) => `${i?"L":"M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const zero = y(0).toFixed(1);
  const last = points[points.length-1];
  const colour = last >= 0 ? "var(--ok)" : "var(--bad)";
  const step = w / (points.length - 1);

  // Value gridlines so the shape has a scale even without hovering.
  const marks = [max, (max+min)/2, min].map(v =>
    `<line x1="0" y1="${y(v).toFixed(1)}" x2="${w}" y2="${y(v).toFixed(1)}"
       stroke="var(--line)" stroke-dasharray="2 6" opacity=".45"/>
     <text x="4" y="${(y(v)-3).toFixed(1)}" fill="var(--dim)" font-size="10"
       font-family="ui-monospace,monospace">${Number(v).toFixed(2)}R</text>`).join("");

  const bands = points.map((v,i) =>
    `<rect x="${(x(i) - step/2).toFixed(1)}" y="0" width="${step.toFixed(1)}" height="${h}"
       fill="transparent" data-i="${i}" data-v="${v}" data-y="${y(v).toFixed(2)}"
       class="hit s-hit"/>`).join("");

  return `<div class="chartwrap">
    <svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" id="spark-chart" class="chart">
      ${marks}
      <line x1="0" y1="${zero}" x2="${w}" y2="${zero}" stroke="var(--line)" stroke-dasharray="4 4"/>
      <path d="${path}" fill="none" stroke="${colour}" stroke-width="2"
        vector-effect="non-scaling-stroke"/>
      <line id="spark-cursor" x1="0" y1="0" x2="0" y2="${h}" stroke="var(--acc)"
        stroke-width="1" opacity="0"/>
      <circle id="spark-dot" r="4" fill="${colour}" opacity="0"/>
      ${bands}
    </svg>
    <div class="tip" id="spark-tip"></div>
    <div class="axis"><span>trade 0</span><span>${points.length-1} trades</span></div>
  </div>`;
}

// Hover handler for the validation sparkline. Wired after the section renders,
// because render() replaces #app wholesale and listeners must be re-attached.
function wireSparkHover(){
  const svg = document.getElementById("spark-chart");
  const tip = document.getElementById("spark-tip");
  const cursor = document.getElementById("spark-cursor");
  const dot = document.getElementById("spark-dot");
  if (!svg || !tip || !cursor || !dot) return;

  const hits = [...svg.querySelectorAll(".s-hit")];
  if (!hits.length) return;

  const vb = svg.viewBox.baseVal;
  const last = hits.length - 1;

  const show = (hit) => {
    const i = Number(hit.dataset.i);
    const v = Number(hit.dataset.v);
    const cy = Number(hit.dataset.y);
    const cx = Number(hit.getAttribute("x")) + Number(hit.getAttribute("width")) / 2;

    cursor.setAttribute("x1", cx);
    cursor.setAttribute("x2", cx);
    cursor.setAttribute("opacity", "1");
    dot.setAttribute("cx", cx);
    dot.setAttribute("cy", isFinite(cy) ? cy : 0);
    dot.setAttribute("opacity", "1");

    const rect = svg.getBoundingClientRect();
    const sign = v > 0 ? "+" : "";
    tip.innerHTML = `<div class="tv">${sign}${v.toFixed(3)}R</div>
      <div class="td">after trade ${i} of ${last}</div>`;
    tip.style.left = ((cx / vb.width) * rect.width) + "px";
    tip.style.top = Math.max((cy / vb.height) * rect.height - 10, 26) + "px";
    tip.classList.add("on");
  };

  const hide = () => {
    tip.classList.remove("on");
    cursor.setAttribute("opacity", "0");
    dot.setAttribute("opacity", "0");
  };

  hits.forEach(hit => {
    hit.addEventListener("mouseenter", () => show(hit));
    hit.addEventListener("mousemove", () => show(hit));
  });
  svg.addEventListener("mouseleave", hide);
}

function optionsFor(values, selected){
  return values.map(v => `<option value="${esc(v)}"${v===selected?" selected":""}>${esc(v)}</option>`).join("");
}

function populateYearOptions(){
  const sel = document.getElementById("t-year");
  if (!sel || sel.dataset.filled) return;
  const now = new Date().getUTCFullYear();
  let opts = '<option value="all">All years</option>';
  for (let y = now; y >= 2017; y--) opts += `<option value="${y}">${y}</option>`;
  sel.innerHTML = opts;
  sel.dataset.filled = "1";
}

// Calendar date picker for the tester duration range. The native date inputs
// are invisible and easy to miss, so each gets a visible button that opens a
// small calendar popup in the page's own style: month navigation, weekday
// header, day grid, and a Clear button. Selecting a day writes YYYY-MM-DD
// into the hidden native input (which runBacktest reads) and closes.
// Wired on every render (see wireEvents), like every other control here.
function pad2(n){ return String(n).padStart(2, "0"); }
function ymd(d){ return d.getFullYear() + "-" + pad2(d.getMonth()+1) + "-" + pad2(d.getDate()); }
function parseYmd(s){
  const m = /^(\\d{4})-(\\d{2})-(\\d{2})$/.exec(s || "");
  return m ? new Date(Number(m[1]), Number(m[2])-1, Number(m[3])) : null;
}

let dpState = null;      // {inputId, viewYear, viewMonth}
let dpEl = null;         // popup DOM node

function closeDatePicker(){
  if (dpEl){ dpEl.remove(); dpEl = null; }
  dpState = null;
}

function renderDatePicker(){
  if (!dpEl || !dpState) return;
  const {inputId, viewYear, viewMonth} = dpState;
  const input = document.getElementById(inputId);
  const selected = input ? parseYmd(input.value) : null;
  const first = new Date(viewYear, viewMonth, 1);
  const startDay = (first.getDay() + 6) % 7;  // Monday-first grid
  const daysInMonth = new Date(viewYear, viewMonth + 1, 0).getDate();
  const monthName = first.toLocaleString(undefined, {month: "long"});
  const today = new Date(); today.setHours(0,0,0,0);

  let cells = "";
  for (let i = 0; i < startDay; i++) cells += '<span class="dp-empty"></span>';
  for (let d = 1; d <= daysInMonth; d++){
    const date = new Date(viewYear, viewMonth, d);
    const isSel = selected && date.getTime() === selected.getTime();
    const isToday = date.getTime() === today.getTime();
    const dis = date < new Date(2013, 0, 1) || date > new Date(2100, 11, 31);
    cells += `<button type="button" class="dp-day${isSel ? " sel" : ""}${isToday ? " today" : ""}" data-day="${d}"${dis ? " disabled" : ""}>${d}</button>`;
  }

  dpEl.innerHTML = `
    <div class="dp-head">
      <button type="button" class="dp-nav" data-nav="-1" aria-label="Previous month">&lt;</button>
      <span class="dp-title">${monthName} ${viewYear}</span>
      <button type="button" class="dp-nav" data-nav="1" aria-label="Next month">&gt;</button>
    </div>
    <div class="dp-grid dp-dow"><span>Mo</span><span>Tu</span><span>We</span><span>Th</span><span>Fr</span><span>Sa</span><span>Su</span></div>
    <div class="dp-grid">${cells}</div>
    <div class="dp-foot">
      <button type="button" class="dp-clear">Clear</button>
      <button type="button" class="dp-today">Today</button>
    </div>`;

  dpEl.querySelectorAll(".dp-nav").forEach(b => b.addEventListener("click", () => {
    const m = new Date(viewYear, viewMonth + Number(b.dataset.nav), 1);
    dpState.viewYear = m.getFullYear(); dpState.viewMonth = m.getMonth();
    renderDatePicker();
  }));
  dpEl.querySelectorAll(".dp-day:not([disabled])").forEach(b => b.addEventListener("click", () => {
    const inp = document.getElementById(dpState.inputId);
    if (inp){
      inp.value = ymd(new Date(viewYear, viewMonth, Number(b.dataset.day)));
      inp.dispatchEvent(new Event("change", {bubbles: true}));
    }
    closeDatePicker();
  }));
  const clearBtn = dpEl.querySelector(".dp-clear");
  if (clearBtn) clearBtn.addEventListener("click", () => {
    const inp = document.getElementById(dpState.inputId);
    if (inp){ inp.value = ""; inp.dispatchEvent(new Event("change", {bubbles: true})); }
    closeDatePicker();
  });
  const todayBtn = dpEl.querySelector(".dp-today");
  if (todayBtn) todayBtn.addEventListener("click", () => {
    const t = new Date();
    dpState.viewYear = t.getFullYear(); dpState.viewMonth = t.getMonth();
    renderDatePicker();
  });
}

function openDatePicker(inputId, anchor){
  if (dpState && dpState.inputId === inputId){ closeDatePicker(); return; }
  closeDatePicker();
  const input = document.getElementById(inputId);
  const base = (input && parseYmd(input.value)) || new Date();
  dpState = {inputId, viewYear: base.getFullYear(), viewMonth: base.getMonth()};

  dpEl = document.createElement("div");
  dpEl.className = "datepicker";
  document.body.appendChild(dpEl);
  const r = anchor.getBoundingClientRect();
  dpEl.style.left = Math.max(8, Math.min(r.left, window.innerWidth - 268)) + "px";
  dpEl.style.top = (r.bottom + window.scrollY + 6) + "px";
  renderDatePicker();
}

function wireDatePickers(){
  [["t-from", "t-pick-from"], ["t-to", "t-pick-to"]].forEach(([inputId, btnId]) => {
    const btn = document.getElementById(btnId);
    const input = document.getElementById(inputId);
    if (!btn || !input) return;
    btn.addEventListener("click", ev => {
      ev.preventDefault();
      openDatePicker(inputId, btn);
    });
    // Keep the two native inputs consistent: From cannot be after To.
    input.addEventListener("change", () => {
      const from = document.getElementById("t-from");
      const to = document.getElementById("t-to");
      if (from && to && from.value && to.value && from.value > to.value){
        to.value = from.value;
      }
    });
  });
  // Close on outside click / Escape. Attached per render; the popup node is
  // removed from the DOM when closed, so stale listeners cannot pile up on it.
  document.addEventListener("click", ev => {
    if (!dpEl) return;
    if (dpEl.contains(ev.target)) return;
    if (ev.target && ev.target.id && ev.target.id.startsWith("t-pick-")) return;
    closeDatePicker();
  });
  document.addEventListener("keydown", ev => {
    if (ev.key === "Escape") closeDatePicker();
  });
}

function populateTester(s){
  const mk = [...new Set(s.data.map(d => d.market))];
  const syms = [...new Set(s.data.map(d => d.symbol))];
  const tfs = [...new Set(s.data.map(d => d.interval))];
  const sets = {
    "t-market": [mk, "SPOT"],
    "t-symbol": [syms, syms.includes("BTCUSDT") ? "BTCUSDT" : syms[0]],
    "t-timeframe": [tfs, tfs.includes("1D") ? "1D" : tfs[0]],
  };
  for (const [id, [values, sel]] of Object.entries(sets)){
    const el = document.getElementById(id);
    if (!el || !values.length) continue;
    const current = el.value;
    el.innerHTML = optionsFor(values, values.includes(current) ? current : sel);
  }
  populateYearOptions();
  wireDatePickers();
  const strat = document.getElementById("t-strategy");
  if (strat){
    // Single strategies, then named combinations. Both lists come from the
    // server registry, so anything `bot backtest` can run is offered here too.
    // This used to be hard-coded, which is why strategies added later (the
    // LuxAlgo ports) were runnable from the CLI but missing from this dropdown.
    // The select is a NEW node after every re-render, so it is refilled each
    // time; a "filled once" flag would leave the fresh node empty.
    const singles = s.strategy_names || [];
    const combos = s.strategy_combos || [];
    const current = uiState.strategy || "";
    const singleSel = singles.includes(current)
      ? current : (singles.includes("ema_cross") ? "ema_cross" : (singles[0] || ""));
    strat.innerHTML =
      '<optgroup label="Single strategy">' +
      optionsFor(singles, singleSel) +
      '</optgroup>' +
      '<optgroup label="Combined strategies">' +
      optionsFor(combos, combos.includes(current) ? current : "") +
      '</optgroup>';
  }
}

// Remembered across re-renders, because render() replaces #app wholesale.
let lastCatalog = null;
const uiState = {query: "", market: "", asset_class: "", tf: "1D", days: "730", strategy: ""};
const FIELD_IDS = {"s-query": "query", "s-market": "market", "s-class": "asset_class",
                   "s-tf": "tf", "s-days": "days"};

function captureUiState(){
  for (const id of Object.keys(FIELD_IDS)){
    const el = document.getElementById(id);
    if (el) uiState[FIELD_IDS[id]] = el.value;
  }
}

function restoreUiState(){
  for (const id of Object.keys(FIELD_IDS)){
    const el = document.getElementById(id);
    if (el && uiState[FIELD_IDS[id]]) el.value = uiState[FIELD_IDS[id]];
  }
}

// Attached on EVERY render, not once at load: render() rebuilds #app's DOM, so
// listeners attached at DOMContentLoaded are lost on the first re-render.
function wireEvents(){
  const refresh = document.getElementById("refresh");
  if (refresh && !refresh.dataset.wired){
    refresh.dataset.wired = "1";
    refresh.addEventListener("click", async () => {
      const r = await fetch("/api/state", {cache:"no-store"});
      if (r.ok) render(await r.json());
    });
  }
  const run = document.getElementById("t-run");
  if (run) run.addEventListener("click", runBacktest);
  const strat = document.getElementById("t-strategy");
  if (strat) strat.addEventListener("change", () => { uiState.strategy = strat.value; });

  const search = document.getElementById("s-search");
  if (search) search.addEventListener("click", searchCatalog);
  const refreshCat = document.getElementById("s-refresh");
  if (refreshCat) refreshCat.addEventListener("click", refreshCatalog);
  const q = document.getElementById("s-query");
  if (q) q.addEventListener("keydown", e => { if (e.key === "Enter") searchCatalog(); });

  // Restore what the user was looking at before this re-render.
  restoreUiState();
  if (lastCatalog) renderCatalog(lastCatalog);

  wireChartHover();

  // Start the download poller once; it re-renders when a job finishes.
  if (!window.__jobPollerStarted){
    window.__jobPollerStarted = true;
    pollJobs();
  }
}

function render(s){
  document.getElementById("generated").textContent = "updated " + s.generated_at;
  const v = s.validation;
  const liveNote = s.counts.live === 0
    ? `<p class="note">No strategy is approved right now. That is the gate working as
       designed: nothing is alert-eligible unless every criterion passes.</p>` : "";

  const metrics = v ? Object.entries(v.metrics).map(([k,val]) =>
      `<div class="metric"><span class="mk">${esc(k)}</span>
       <span class="mv">${esc(val)}</span></div>`).join("") : "";

  const stratRows = s.strategies.length ? s.strategies.map(x => `<tr>
      <td>${esc(x.market)}</td><td>${esc(x.symbol)}</td><td>${esc(x.timeframe)}</td>
      <td>${esc(x.strategy)}</td>
      <td>${pill(x.status, x.is_live)}</td>
      <td class="num">${x.os_trades}</td>
      <td class="num">${(x.win_rate*100).toFixed(1)}%</td>
      <td class="num">${x.expectancy_r >= 0 ? "+" : ""}${x.expectancy_r.toFixed(3)}</td>
      <td class="num">${x.profit_factor.toFixed(2)}</td>
      <td class="num">${x.deflated_sharpe.toFixed(3)}</td>
      <td class="muted">${esc(x.valid_until)}</td></tr>`).join("")
    : `<tr><td colspan="11" class="empty">No strategies validated yet.</td></tr>`;

  const dataRows = s.data.length ? s.data.map(d => `<tr>
      <td>${esc(d.market)}</td><td>${esc(d.symbol)}</td><td>${esc(d.interval)}</td>
      <td class="num">${d.bars.toLocaleString()}</td>
      <td class="muted">${esc(d.first)}</td><td class="muted">${esc(d.last)}</td>
      <td class="num">${d.days.toFixed(0)}</td>
      <td class="num">${d.gaps}${d.session_gapped ? ' <span class="muted" title="session-based instrument">*</span>' : ""}</td>
      <td class="num">${d.missing}</td><td class="num">${d.dupes}</td>
      <td class="num">${d.outliers}</td></tr>`).join("")
    : `<tr><td colspan="11" class="empty">No data synced yet.</td></tr>`;

  const sigRows = s.signals.length ? s.signals.map(x => `<tr>
      <td class="muted">${esc(x.sent_at)}</td><td>${esc(x.symbol)}</td>
      <td>${esc(x.timeframe)}</td>
      <td><span class="pill ${x.side==="long"?"pass":"fail"}">${esc(x.side)}</span></td>
      <td class="num">${x.entry}</td><td class="num">${x.stop}</td><td class="num">${x.target}</td>
      <td>${x.dry_run?'<span class="pill mut">dry</span>':""}</td>
      <td>${esc(x.outcome)}</td></tr>`).join("")
    : `<tr><td colspan="9" class="empty">No signals logged. With the gate refusing,
       there is nothing to alert on.</td></tr>`;

  const repRows = s.reports.length ? s.reports.map(r => `<tr>
      <td>${r.kind === "html"
        ? `<a href="/reports/${encodeURIComponent(r.name)}" target="_blank">${esc(r.name)}</a>`
        : esc(r.name)}</td>
      <td class="muted">${esc(r.modified)}</td>
      <td class="num">${r.size_kb}</td></tr>`).join("")
    : `<tr><td colspan="3" class="empty">No reports generated yet.</td></tr>`;

  document.getElementById("app").innerHTML = `
       <section id="symbols">
      <h2>Symbols <span class="muted">(add coins or tokenised stocks)</span></h2>
      <div class="ctrl">
        <div class="field"><label>Search</label>
          <input id="s-query" type="text" placeholder="BTC, AAPL, TSLA…"></div>
        <div class="field"><label>Market</label>
          <select id="s-market">
            <option value="">All markets</option>
            <option value="SPOT">Spot</option>
            <option value="USDT-FUTURES">USDT futures</option>
          </select></div>
        <div class="field"><label>Asset class</label>
          <select id="s-class">
            <option value="">All classes</option>
            <option value="crypto">Crypto</option>
            <option value="tokenised_stock">Tokenised stock</option>
            <option value="etf">ETF</option>
            <option value="commodity">Commodity</option>
          </select></div>
        <div class="field"><label>Timeframe</label>
          <select id="s-tf">
            <option value="1D">1D</option>
            <option value="4H">4H</option>
            <option value="1H">1H</option>
            <option value="15m">15m</option>
          </select></div>
        <div class="field"><label>History (days)</label>
          <input id="s-days" type="number" value="730" min="1" max="3650" step="30"></div>
      </div>
      <div class="runbar">
        <button class="btn" id="s-search">Search listing</button>
        <button class="btn" id="s-refresh"
          style="background:var(--panel2);color:var(--txt);border:1px solid var(--line)">
          Refresh from exchange</button>
        <span class="status" id="s-status">Browse the exchange listing, then add what you want.</span>
      </div>
      <div id="s-results"></div>
      <div id="s-jobs"></div>
    </section>

    <section id="tester">
      <h2>Strategy tester <span class="muted">(public data, no account needed)</span></h2>
      <div class="ctrl" id="tester-controls">
        <div class="field"><label>Market</label>
          <select id="t-market"></select></div>
        <div class="field"><label>Symbol</label>
          <select id="t-symbol"></select></div>
        <div class="field"><label>Timeframe</label>
          <select id="t-timeframe"></select></div>
        <div class="field"><label>Strategy</label>
          <select id="t-strategy"></select></div>
        <div class="field"><label>Equity (USDT)</label>
          <input id="t-equity" type="number" value="1000" min="10" step="100"></div>
        <div class="field"><label>Risk / trade (%)</label>
          <input id="t-risk" type="number" value="1.0" min="0.01" max="20" step="0.25"></div>
        <div class="field"><label>Stop (ATR)</label>
          <input id="t-stop" type="number" value="2.0" min="0.1" step="0.5"></div>
        <div class="field"><label>Take-profit (ATR)</label>
          <input id="t-tp" type="number" value="4.0" min="0.1" step="0.5"></div>
        <div class="field"><label>Max hold (bars)</label>
          <input id="t-hold" type="number" value="48" min="1" step="1"></div>
        <div class="field"><label>Fee (bps/side)</label>
          <input id="t-fee" type="number" value="6" min="0" step="1"></div>
        <div class="field"><label>Slippage (bps/side)</label>
          <input id="t-slip" type="number" value="5" min="0" step="1"></div>
        <div class="field"><label>ATR period</label>
          <input id="t-atr" type="number" value="14" min="2" step="1"></div>
        <div class="field"><label>Year</label>
          <select id="t-year"><option value="all">All years</option></select></div>
        <div class="field"><label>From date</label>
          <div style="display:flex;gap:6px;align-items:center">
            <input id="t-from" type="date" style="flex:1;min-width:0">
            <button type="button" class="btn" id="t-pick-from" title="Pick from date">📅</button>
          </div></div>
        <div class="field"><label>To date</label>
          <div style="display:flex;gap:6px;align-items:center">
            <input id="t-to" type="date" style="flex:1;min-width:0">
            <button type="button" class="btn" id="t-pick-to" title="Pick to date">📅</button>
          </div></div>
        <div class="field"><label>Max trades</label>
          <select id="t-max-trades">
            <option value="all">All trades</option>
            <option value="20">First 20</option>
            <option value="50">First 50</option>
            <option value="100">First 100</option>
            <option value="200">First 200</option>
            <option value="500">First 500</option>
            <option value="1000">First 1000</option>
          </select></div>
      </div>
      <div class="runbar">
        <button class="btn" id="t-run">Run backtest</button>
        <span class="status" id="t-status">Ready. Uses local public data only.</span>
      </div>
      <div id="t-result"></div>
    </section>


    <div class="cards">
      <div class="card"><div class="k">Live strategies</div><div class="v">${s.counts.live}</div></div>
      <div class="card"><div class="k">Validated total</div><div class="v">${s.counts.total}</div></div>
      <div class="card"><div class="k">Signals logged</div><div class="v">${s.counts.signals}</div></div>
      <div class="card"><div class="k">Data series</div><div class="v">${s.counts.series}</div></div>
      <div class="card"><div class="k">Bars stored</div><div class="v">${s.counts.bars.toLocaleString()}</div></div>
    </div>

    <section>
      <h2>Latest validation${v ? ` <span class="pill mut">${esc(v.modified)}</span>` : ""}</h2>
      ${v ? `<div class="metrics">${metrics}</div>${sparkline(v.equity)}` : '<div class="empty">Run <code>bot validate</code> to populate this.</div>'}
      ${liveNote}
    </section>

    <section>
      <h2>Validated strategies <span class="muted">(gate output)</span></h2>
      <table><thead><tr>
        <th>market</th><th>symbol</th><th>tf</th><th>strategy</th><th>status</th>
        <th class="num">trades</th><th class="num">win%</th><th class="num">exp R</th>
        <th class="num">PF</th><th class="num">DSR</th><th>valid until</th>
      </tr></thead><tbody>${stratRows}</tbody></table>
    </section>

    <section>
      <h2>Data coverage</h2>
      <table><thead><tr>
        <th>market</th><th>symbol</th><th>tf</th><th class="num">bars</th>
        <th>first</th><th>last</th><th class="num">days</th><th class="num">gaps</th>
        <th class="num">missing</th><th class="num">dupes</th><th class="num">outliers</th>
      </tr></thead><tbody>${dataRows}</tbody></table>
      <p class="note" style="background:transparent;border:none;color:var(--dim);padding-top:0">
        * session-based instrument (tokenised stock): overnight and weekend gaps are the
        market calendar, not data loss.</p>
    </section>

    <section>
      <h2>Signal log</h2>
      <table><thead><tr>
        <th>sent</th><th>symbol</th><th>tf</th><th>side</th>
        <th class="num">entry</th><th class="num">stop</th><th class="num">target</th>
        <th>mode</th><th>outcome</th>
      </tr></thead><tbody>${sigRows}</tbody></table>
    </section>

    <section>
      <h2>Reports</h2>
      <table><thead><tr><th>file</th><th>modified</th><th class="num">KB</th></tr></thead>
      <tbody>${repRows}</tbody></table>
    </section>`;

  populateTester(s);
  wireEvents();
  // The validation sparkline is part of this same render, so wire it here as
  // well; a listener attached anywhere else would be lost on the next re-render.
  wireSparkHover();
}

function fmtNum(v, d = 2){
  if (v === null || v === undefined) return "-";
  return Number(v).toLocaleString(undefined, {minimumFractionDigits:d, maximumFractionDigits:d});
}

// "12 bars" is meaningless without the timeframe, so express it in wall-clock.
function fmtDuration(hours, bars){
  const b = (bars === null || bars === undefined) ? null : `${bars.toFixed(1)} bars`;
  if (!hours || hours <= 0) return b || "-";
  let text;
  if (hours < 1) text = `${(hours * 60).toFixed(0)} min`;
  else if (hours < 48) text = `${hours.toFixed(1)} h`;
  else if (hours < 24 * 60) text = `${(hours / 24).toFixed(1)} days`;
  else text = `${(hours / 24 / 30.44).toFixed(1)} months`;
  return b ? `${text} (${b})` : text;
}

function kpi(label, value, sub, cls){
  return `<div class="kpi ${cls||""}"><div class="k">${esc(label)}</div>
    <div class="v">${value}</div>${sub?`<div class="s">${esc(sub)}</div>`:""}</div>`;
}

function wireChartHover(){
  const svg = document.getElementById("eq-chart");
  const tip = document.getElementById("eq-tip");
  const cursor = document.getElementById("eq-cursor");
  const dot = document.getElementById("eq-dot");
  if (!svg || !tip || !cursor || !dot) return;

  const hits = [...svg.querySelectorAll(".hit")];
  if (!hits.length) return;

  const money = v => "$" + Number(v).toLocaleString(undefined,
    {maximumFractionDigits:2,minimumFractionDigits:2});

  // Geometry is expressed in viewBox units, so convert to pixels for placement
  // of the HTML tooltip only. The SVG cursor and dot stay in viewBox units.
  const vb = svg.viewBox.baseVal;
  const last = hits.length - 1;

  const show = (hit) => {
    const i = Number(hit.dataset.i);
    const v = Number(hit.dataset.v);
    const cx = Number(hit.getAttribute("x")) + Number(hit.getAttribute("width")) / 2;

    cursor.setAttribute("x1", cx);
    cursor.setAttribute("x2", cx);
    cursor.setAttribute("opacity", "1");

    // Place the dot on the actual curve. The curve y for this point is recovered
    // from the same transform used to draw it, kept on the element as data-y.
    const cy = Number(hit.dataset.y);
    dot.setAttribute("cx", cx);
    dot.setAttribute("cy", isFinite(cy) ? cy : 0);
    dot.setAttribute("opacity", "1");

    const rect = svg.getBoundingClientRect();
    const px = (cx / vb.width) * rect.width;
    const py = (isFinite(cy) ? cy : 0) / vb.height * rect.height;

    tip.innerHTML = `<div class="tv">${money(v)}</div>
      <div class="td">after trade ${i} of ${last}</div>`;
    tip.style.left = px + "px";
    tip.style.top = Math.max(py - 10, 26) + "px";
    tip.classList.add("on");
  };

  const hide = () => {
    tip.classList.remove("on");
    cursor.setAttribute("opacity", "0");
    dot.setAttribute("opacity", "0");
  };

  hits.forEach(hit => {
    hit.addEventListener("mouseenter", () => show(hit));
    hit.addEventListener("mousemove", () => show(hit));
  });
  svg.addEventListener("mouseleave", hide);
}

function renderResult(r){
  const pf = r.profit_factor === null ? "∞ (no losses)" : r.profit_factor.toFixed(2);
  const winCls = r.win_rate >= 0.5 ? "pos" : "neg";
  const expCls = r.expectancy_r > 0 ? "pos" : "neg";

  const levRows = r.leverage_table.map(row => {
    const cls = row.ruined ? 'style="color:var(--bad)"' : (row.profit > 0 ? 'style="color:var(--ok)"' : "");
    const sign = row.profit >= 0 ? "+" : "-";
    return `<tr ${cls}>
      <td class="num">${row.leverage}x</td>
      <td class="num"><strong>${sign}$${Math.abs(row.profit).toLocaleString(undefined,{maximumFractionDigits:2,minimumFractionDigits:2})}</strong></td>
      <td class="num">${row.total_return_pct > 0 ? "+" : ""}${row.total_return_pct.toFixed(2)}%</td>
      <td class="num">-$${row.max_drawdown_amount.toLocaleString(undefined,{maximumFractionDigits:2,minimumFractionDigits:2})}</td>
      <td class="num">${row.max_drawdown_pct.toFixed(1)}%</td>
      <td class="num">$${row.final_equity.toLocaleString(undefined,{maximumFractionDigits:2,minimumFractionDigits:2})}</td>
      <td>${row.ruined
        ? `<span class="pill fail">ruined @ trade ${row.ruin_trade}</span>`
        : '<span class="pill pass">survived</span>'}</td>
    </tr>`;
  }).join("");

  // Equity curve: interactive. Hover shows the exact value at that point, and the
  // axis is labelled so the chart reads without hover too.
  let spark = "";
  const curve = r.equity_curve || [];
  if (curve.length > 1){
    const w = 1000, h = 180, padTop = 10, padBot = 10;
    const min = Math.min(...curve, r.equity);
    const max = Math.max(...curve, r.equity);
    const span = (max - min) || 1;
    const x = i => (i / (curve.length - 1)) * w;
    const y = v => h - padBot - ((v - min) / span) * (h - padTop - padBot);
    const path = curve.map((v,i) => `${i?"L":"M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
    const startY = y(r.equity).toFixed(1);
    const finalCls = curve[curve.length-1] >= r.equity ? "var(--ok)" : "var(--bad)";
    const money = v => "$" + Number(v).toLocaleString(undefined,
      {maximumFractionDigits:2,minimumFractionDigits:2});

    // Label a few values on the plot itself so the shape has a scale.
    const marks = [max, (max+min)/2, min].map(v => {
      const yy = y(v).toFixed(1);
      return `<line x1="0" y1="${yy}" x2="${w}" y2="${yy}" stroke="var(--line)"
                stroke-dasharray="2 6" opacity=".5"/>
              <text x="4" y="${(y(v)-3).toFixed(1)}" fill="var(--dim)" font-size="11"
                font-family="ui-monospace,monospace">${money(v)}</text>`;
    }).join("");

    // Invisible hit rectangles make hover reliable across the whole width.
    const bands = curve.map((v,i) =>
      `<rect x="${(x(i) - w/(curve.length-1)/2).toFixed(1)}" y="0"
        width="${(w/(curve.length-1)).toFixed(1)}" height="${h}"
        fill="transparent" data-i="${i}" data-v="${v}" data-y="${y(v).toFixed(2)}"
        class="hit"/>`).join("");

    spark = `
    <div class="chartwrap">
      <svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" id="eq-chart">
        ${marks}
        <line x1="0" y1="${startY}" x2="${w}" y2="${startY}"
          stroke="var(--line)" stroke-dasharray="4 4"/>
        <path d="${path}" fill="none" stroke="${finalCls}" stroke-width="2"
          vector-effect="non-scaling-stroke"/>
        <line id="eq-cursor" x1="0" y1="0" x2="0" y2="${h}" stroke="var(--acc)"
          stroke-width="1" opacity="0"/>
        <circle id="eq-dot" r="4" fill="${finalCls}" opacity="0"/>
        ${bands}
      </svg>
      <div class="tip" id="eq-tip"></div>
      <div class="axis"><span>trade 0</span><span>start ${money(r.equity)}</span>
        <span>trade ${curve.length-1}</span></div>
    </div>`;
  }

  const notes = (r.notes || []).map(n => `<p class="note" style="margin:0;border-radius:0">${esc(n)}</p>`).join("");

  document.getElementById("t-result").innerHTML = `
    <div class="kpis">
      ${kpi("Win rate", (r.win_rate*100).toFixed(1) + "%",
             `${(r.win_rate_lower*100).toFixed(1)}-${(r.win_rate_upper*100).toFixed(1)}% (95% CI)`, winCls)}
      ${kpi("Trades", r.trades, `${r.bars.toLocaleString()} bars`)}
      ${kpi("Expectancy", (r.expectancy_r>0?"+":"") + r.expectancy_r.toFixed(4) + "R",
             "per trade, after costs", expCls)}
      ${kpi("Profit factor", pf, `avg win ${r.avg_win_r.toFixed(2)}R / loss ${r.avg_loss_r.toFixed(2)}R`,
             r.expectancy_r>0?"pos":"neg")}
      ${kpi("TP / SL ratio", r.tp_sl_ratio.toFixed(2) + " : 1",
             `${fmtNum(r.avg_stop_distance_pct*100,3)}% avg stop`)}
      ${kpi("Position size", fmtNum(r.avg_position_notional,0) + " USDT",
             `implied ${r.avg_implied_leverage.toFixed(2)}x (max ${r.max_implied_leverage.toFixed(1)}x)`)}
      ${kpi("Backtest period", `${fmtNum(r.period_days,0)} days`,
             `${r.period_start} to ${r.period_end}`)}
      ${kpi("Avg trade duration", fmtDuration(r.avg_holding_hours, r.avg_holding_bars),
             `median ${r.median_holding_bars.toFixed(1)} bars, max ${r.max_holding_bars.toFixed(0)}`)}
      ${kpi("Compute time", r.runtime_ms < 1000
               ? `${r.runtime_ms.toFixed(0)} ms`
               : `${(r.runtime_ms/1000).toFixed(2)} s`,
             `${fmtNum(r.trades / Math.max(r.runtime_ms/1000, 0.001), 0)} trades/sec`)}
      ${kpi("Max drawdown", "-$" + r.max_drawdown_amount.toLocaleString(undefined,
               {maximumFractionDigits:2,minimumFractionDigits:2}),
             `${r.max_drawdown_pct.toFixed(1)}% @1x, ${r.risk_pct*100}% risk/trade`,
             r.max_drawdown_pct>25?"neg":"")}
      ${kpi("Profit @1x",
             (r.profit>=0?"+":"-") + "$" + Math.abs(r.profit).toLocaleString(undefined,
               {maximumFractionDigits:2,minimumFractionDigits:2}),
             `on a $${fmtNum(r.equity,0)} fund  (${r.total_return_pct>0?"+":""}${r.total_return_pct.toFixed(1)}%)`,
             r.profit>0?"pos":"neg")}
      ${kpi("Final fund",
             "$" + r.final_equity.toLocaleString(undefined,
               {maximumFractionDigits:2,minimumFractionDigits:2}),
             `started with $${fmtNum(r.equity,0)}`)}
      ${kpi("Buy & hold final fund",
             "$" + (r.bh_final_equity||0).toLocaleString(undefined,
               {maximumFractionDigits:2,minimumFractionDigits:2}),
             `${r.bh_profit>=0?"+":"-"}$${Math.abs(r.bh_profit||0).toLocaleString(undefined,{maximumFractionDigits:2,minimumFractionDigits:2})} (${r.bh_return_pct>0?"+":""}${(r.bh_return_pct||0).toFixed(1)}%)`,
             (r.bh_profit||0)>0?"pos":"neg")}
      ${kpi("vs buy & hold",
             ((r.final_equity-(r.bh_final_equity||r.equity))>=0?"+":"-") +
               "$" + Math.abs(r.final_equity-(r.bh_final_equity||r.equity)).toLocaleString(undefined,
               {maximumFractionDigits:2,minimumFractionDigits:2}),
             `buy $${fmtNum(r.bh_start_price,2)} → $${fmtNum(r.bh_end_price,2)} over ${r.period_start} to ${r.period_end}`,
             r.final_equity>=(r.bh_final_equity||r.equity)?"pos":"neg")}
    </div>
    ${spark}
    ${r.compounding_warning
      ? `<p class="note" style="border-radius:0;background:rgba(210,153,34,.1)">
          <strong>Read this before the table:</strong> ${esc(r.compounding_warning)}</p>`
      : ""}
    <table>
      <thead><tr><th>Leverage</th><th class="num">Profit</th><th class="num">Return</th>
        <th class="num">Max DD ($)</th><th class="num">Max DD (%)</th>
        <th class="num">Final fund</th><th>Status</th></tr></thead>
      <tbody>${levRows}</tbody>
    </table>
    ${notes}
    <p class="note" style="background:rgba(88,166,255,.06);border-color:rgba(88,166,255,.3);
      color:var(--dim)">${esc(r.disclaimer)}</p>`;
}

// ---------------------------------------------------------- symbol manager

function setStatus(id, text, isError){
  const el = document.getElementById(id);
  if (!el) return;
  el.className = "status" + (isError ? " err" : "");
  el.textContent = text;
}

function renderCatalog(data){
  lastCatalog = data;
  const rows = data.entries || [];
  if (!rows.length){
    document.getElementById("s-results").innerHTML =
      '<div class="empty">No matches. Try a different search, or refresh the listing.</div>';
    return;
  }
  const body = rows.map(e => {
    const local = (e.timeframes_local || []);
    const has = local.length
      ? local.map(tf => `<span class="pill pass">${esc(tf)}</span>`).join(" ")
      : '<span class="muted">not downloaded</span>';
    const cls = e.asset_class === "tokenised_stock" ? "warn" : "";
    return `<tr>
      <td><strong>${esc(e.symbol)}</strong>
        <div class="muted" style="font-size:11.5px">${esc(e.full_name || e.base_coin)}</div></td>
      <td>${esc(e.market)}</td>
      <td><span class="pill ${e.asset_class==="tokenised_stock"?"low":"mut"}">${esc(e.asset_label)}</span></td>
      <td class="muted">${esc(e.market_region || "-")}</td>
      <td>${has}</td>
      <td style="text-align:right">
        <button class="btn" style="padding:4px 12px;font-size:12px"
          data-add="${esc(e.market)}" data-sym="${esc(e.symbol)}">Add</button></td>
    </tr>`;
  }).join("");

  document.getElementById("s-results").innerHTML = `
    <p class="status" style="padding:8px 16px">${data.returned} of ${data.total} instruments
      shown. Listing cached ${esc(data.fetched_at || "never")}.</p>
    <table>
      <thead><tr><th>Symbol</th><th>Market</th><th>Class</th><th>Region</th>
        <th>Local data</th><th></th></tr></thead>
      <tbody>${body}</tbody>
    </table>`;

  document.querySelectorAll("[data-add]").forEach(btn => {
    btn.addEventListener("click", () => addSymbol(btn.dataset.add, btn.dataset.sym, btn));
  });
}

function post(path, body){
  return fetch(path, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  }).then(async res => {
    const data = await res.json().catch(() => ({error: "invalid response"}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  });
}

function addSymbol(market, symbol, btn){
  const timeframe = document.getElementById("s-tf").value;
  const days = Number(document.getElementById("s-days").value) || 730;
  btn.disabled = true;
  btn.textContent = "…";
  setStatus("s-status", `Queued ${symbol} ${timeframe}. Downloading in the background…`);
  post("/api/sync", {market, symbol, timeframe, backfill_days: days})
    .then(d => {
      setStatus("s-status",
        `Queued ${symbol} ${timeframe} (job ${d.job.id}). ${d.pending} job(s) pending.`);
      pollJobs();
    })
    .catch(err => {
      setStatus("s-status", err.message, true);
      btn.disabled = false;
      btn.textContent = "Add";
    });
}

function renderJobs(data){
  const jobs = data.jobs || [];
  if (!jobs.length){ document.getElementById("s-jobs").innerHTML = ""; return; }
  const body = jobs.map(j => {
    const cls = j.status === "done" ? "pass" : j.status === "error" ? "fail" : "mut";
    return `<tr>
      <td>${esc(j.symbol)}</td><td>${esc(j.market)}</td><td>${esc(j.timeframe)}</td>
      <td><span class="pill ${cls}">${esc(j.status)}</span></td>
      <td class="num">${j.bars || "-"}</td>
      <td class="num">${j.pages || "-"}</td>
      <td class="muted">${esc(j.error || "")}${j.truncated ? " (truncated)" : ""}</td>
    </tr>`;
  }).join("");
  document.getElementById("s-jobs").innerHTML = `
    <h3 style="padding:0 16px">Downloads</h3>
    <table><thead><tr><th>Symbol</th><th>Market</th><th>TF</th><th>Status</th>
      <th class="num">Bars</th><th class="num">Pages</th><th>Note</th></tr></thead>
      <tbody>${body}</tbody></table>`;
}

let jobTimer = null;
function pollJobs(){
  fetch("/api/sync", {cache:"no-store"})
    .then(r => r.json())
    .then(d => {
      renderJobs(d);
      if (d.pending > 0){
        clearTimeout(jobTimer);
        jobTimer = setTimeout(pollJobs, 2500);
      } else {
        // A finished download changes the series list, so refresh the dashboard.
        fetch("/api/state", {cache:"no-store"}).then(r => r.ok ? r.json() : null).then(s => {
          if (s) render(s);
        });
      }
    })
    .catch(() => {});
}

function searchCatalog(){
  captureUiState();
  const q = document.getElementById("s-query").value.trim();
  const market = document.getElementById("s-market").value || null;
  const asset_class = document.getElementById("s-class").value || null;
  setStatus("s-status", "Searching the cached listing…");
  post("/api/catalog", {query: q, market, asset_class})
    .then(d => {
      renderCatalog(d);
      setStatus("s-status", `${d.returned} match(es) of ${d.total} instruments.`);
    })
    .catch(err => setStatus("s-status", err.message, true));
}

function refreshCatalog(){
  setStatus("s-status", "Fetching the listing from Bitget…");
  post("/api/catalog/refresh", {})
    .then(d => {
      setStatus("s-status", `Listing refreshed: ${d.total} instruments.`);
      searchCatalog();
    })
    .catch(err => setStatus("s-status", err.message, true));
}

function runBacktest(){
  const num = id => Number(document.getElementById(id).value);
  const body = {
    market: document.getElementById("t-market").value,
    symbol: document.getElementById("t-symbol").value,
    timeframe: document.getElementById("t-timeframe").value,
    strategy: document.getElementById("t-strategy").value,
    equity: num("t-equity"),
    risk_pct: num("t-risk") / 100,
    stop_atr: num("t-stop"),
    take_profit_atr: num("t-tp"),
    max_holding_bars: num("t-hold"),
    fee_bps: num("t-fee"),
    slippage_bps: num("t-slip"),
    atr_n: num("t-atr"),
    year: document.getElementById("t-year").value,
    date_from: document.getElementById("t-from").value || undefined,
    date_to: document.getElementById("t-to").value || undefined,
    max_trades: document.getElementById("t-max-trades").value,
  };
  const btn = document.getElementById("t-run");
  const status = document.getElementById("t-status");
  btn.disabled = true;
  status.className = "status";
  status.textContent = "Running backtest…";

  fetch("/api/backtest", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  })
    .then(async res => {
      const data = await res.json().catch(() => ({error: "invalid response"}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      return data;
    })
    .then(r => {
      renderResult(r);
      status.textContent = `Done: ${r.trades} trades on ${r.symbol} ${r.timeframe}.`;
    })
    .catch(err => {
      status.className = "status err";
      status.textContent = err.message;
      document.getElementById("t-result").innerHTML = "";
    })
    .finally(() => { btn.disabled = false; });
}

window.addEventListener("DOMContentLoaded", () => {
  // render() calls wireEvents(), so listeners are attached there and survive
  // every subsequent re-render (the download poller re-renders).
  render(JSON.parse(document.getElementById("initial-state").textContent));
});
</script>
</body>
</html>
"""


def render(state: dict[str, Any]) -> str:
    # json.dumps + "</" escaping so a symbol containing "</script>" cannot break
    # out of the JSON island.
    from bot.strategies import COMBOS, STRATEGIES

    payload_state = dict(state)
    # The tester's strategy list is generated from the registry, not written
    # into the page. Keep the keys separate from `strategies`, which holds the
    # approved-registry rows the tables render.
    payload_state.setdefault("strategy_names", list(STRATEGIES))
    payload_state.setdefault("strategy_combos", [f"combo:{name}" for name in COMBOS])
    payload = json.dumps(payload_state, default=str).replace("</", "<\\/")
    return PAGE.replace("__STATE__", payload)
