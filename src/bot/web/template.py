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
.trade-browser{padding:0 0 4px}
.trade-browser .tb-controls{display:flex;gap:10px;flex-wrap:wrap;padding:12px 16px;
border-bottom:1px solid var(--line);align-items:flex-end}
.trade-browser .tb-controls .field{min-width:120px}
.trade-browser .tb-count{padding:8px 16px;color:var(--dim);font-size:12px}
.trade-browser table tbody tr{cursor:pointer}
.trade-browser table tbody tr:hover{background:rgba(88,166,255,.08)}
.trade-browser .tb-scroll{max-height:360px;overflow:auto}
.pill.long{background:rgba(63,185,80,.15);color:var(--ok);border-color:rgba(63,185,80,.4)}
.pill.short{background:rgba(248,81,73,.15);color:var(--bad);border-color:rgba(248,81,73,.4)}
.modal{position:fixed;inset:0;z-index:100;background:rgba(0,0,0,.72);
display:flex;align-items:flex-start;justify-content:center;padding:24px;overflow:auto}
.modal[hidden]{display:none}
.modal-card{background:var(--panel);border:1px solid var(--line);border-radius:10px;
width:min(1400px,100%);box-shadow:0 20px 60px rgba(0,0,0,.55);overflow:hidden}
.modal-head{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:12px 16px;
border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--panel);z-index:2}
.modal-head h2{font-size:14px;margin:0;font-weight:650}
.modal-head .spacer{flex:1}
.modal-body{padding:0 0 16px}
.trade-layout{display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:0}
@media (max-width:1000px){.trade-layout{grid-template-columns:1fr}}
.trade-chart-panel{padding:12px 16px 4px;min-width:0;border-right:1px solid var(--line)}
.trade-details-panel{padding:12px 16px;min-width:0}
.trade-chart-wrap{position:relative}
.trade-chart-wrap svg{display:block;width:100%;height:auto;min-height:380px}
.trade-chart-tip{position:absolute;pointer-events:none;background:#0d1117;
border:1px solid var(--line);border-radius:6px;padding:7px 10px;
font:12px ui-monospace,monospace;color:var(--txt);white-space:nowrap;
transform:translate(-50%,-100%);opacity:0;transition:opacity .1s;z-index:5;
box-shadow:0 4px 14px rgba(0,0,0,.5)}
.trade-chart-tip.on{opacity:1}
.trade-legend{display:flex;gap:14px;flex-wrap:wrap;padding:8px 2px 0;
font-size:11.5px;color:var(--dim)}
.trade-legend span{display:inline-flex;align-items:center;gap:5px}
.trade-legend i{display:inline-block;width:14px;height:3px;border-radius:2px}
.trade-timeline{margin-bottom:10px}
.tl-wrap{position:relative;margin-top:8px}
.tl-wrap svg{display:block;width:100%;height:auto;min-height:380px}
.tl-status{font-size:12px;color:var(--dim);margin-top:4px}
.tl-legend{display:flex;gap:14px;flex-wrap:wrap;padding:6px 2px 0;
font-size:11.5px;color:var(--dim)}
.tl-legend span{display:inline-flex;align-items:center;gap:5px}
.tl-legend i{display:inline-block;width:14px;height:3px;border-radius:2px}
.detail-grid{display:grid;grid-template-columns:1fr;gap:0;border:1px solid var(--line);
border-radius:7px;overflow:hidden;font-size:12.5px}
.detail-row{display:flex;justify-content:space-between;gap:10px;padding:7px 10px;
border-bottom:1px solid var(--line)}
.detail-row:last-child{border-bottom:none}
.detail-row .dk{color:var(--dim)}
.detail-row .dv{text-align:right;font-variant-numeric:tabular-nums;word-break:break-word}
.detail-note{margin:10px 0 0;padding:9px 10px;border-radius:6px;font-size:12px;
background:rgba(210,153,34,.08);border:1px solid rgba(210,153,34,.25);color:var(--warn)}
.trade-chart-status{padding:24px 16px;color:var(--dim);text-align:center}
#tester-trades{border-top:1px solid var(--line)}
#tester-trades h2{font-size:13px;margin:0;padding:12px 16px;border-bottom:1px solid var(--line);
font-weight:600;color:var(--dim);text-transform:uppercase;letter-spacing:.05em;
display:flex;align-items:center;gap:8px}
.trade-browser .tb-empty{padding:20px 16px;color:var(--dim);text-align:center}
.catalog-toggle{display:inline-flex;align-items:center;gap:6px;font-size:12px;color:var(--dim)}
.catalog-row-off{opacity:.45}
.pill.approx{background:rgba(210,153,34,.15);color:var(--warn);border-color:rgba(210,153,34,.4)}
.bx-panel-title{padding:6px 2px 0;font-size:11.5px;color:var(--dim)}
.bx-panel-title strong{color:var(--txt)}
.trade-chart-wrap svg.bx-svg{min-height:0;height:auto;margin-top:2px}
.catalog-note{padding:10px 16px;color:var(--dim);font-size:12px;border-top:1px solid var(--line)}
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
<div id="trade-modal" class="modal" hidden>
  <div class="modal-card">
    <div class="modal-head">
      <h2 id="tm-title">Trade</h2>
      <span id="tm-pill"></span>
      <span class="spacer"></span>
      <button type="button" id="tm-prev">Previous</button>
      <button type="button" id="tm-next">Next</button>
      <button type="button" id="tm-close">Close</button>
    </div>
    <div class="modal-body" id="tm-body"></div>
  </div>
</div>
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
    const singles = (s.strategy_names || []).filter(n => !researchDisabled.has(n));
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
    uiState.strategy = strat.value;
    applyStrategyDefaults(strat.value);
  }
}

function applyStrategyDefaults(name){
  const entry = (lastState && lastState.strategy_catalog || []).find(e => e.name === name);
  if (!entry) return;
  const set = (id, value) => {
    const el = document.getElementById(id);
    if (el && value !== null && value !== undefined) el.value = value;
  };
  if (entry.default_risk_pct !== null && entry.default_risk_pct !== undefined){
    set("t-risk", String(Number((Number(entry.default_risk_pct) * 100).toFixed(2))));
  }
  const dr = entry.default_risk;
  if (dr){
    set("t-stop", dr.stop_atr);
    set("t-tp", dr.take_profit_atr);
    set("t-hold", dr.max_holding_bars);
    set("t-atr", dr.atr_n);
    set("t-daily-loss", dr.max_daily_loss_r);
  }
}

// Remembered across re-renders, because render() replaces #app wholesale.
let lastCatalog = null;
let lastState = null;
const uiState = {query: "", market: "", asset_class: "", tf: "1D", days: "730", strategy: ""};
const FIELD_IDS = {"s-query": "query", "s-market": "market", "s-class": "asset_class",
                   "s-tf": "tf", "s-days": "days"};
const RESEARCH_KEY = "bsb-research-disabled-v1";
let researchDisabled = new Set();
try {
  const stored = JSON.parse(localStorage.getItem(RESEARCH_KEY) || "[]");
  if (Array.isArray(stored)) researchDisabled = new Set(stored.map(String));
} catch (e) { researchDisabled = new Set(); }
function saveResearchDisabled(){
  try { localStorage.setItem(RESEARCH_KEY, JSON.stringify([...researchDisabled])); } catch (e) {}
}
function gateBadge(status, note){
  if (status === "approved") return '<span class="pill pass">passed gate</span>';
  if (status === "not_validated" || !status) return '<span class="pill mut">not validated</span>';
  if (status === "low_confidence") return `<span class="pill low" title="${esc(note || "")}">failed gate (low conf)</span>`;
  return `<span class="pill fail" title="${esc(note || "")}">failed gate</span>`;
}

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
  if (strat) strat.addEventListener("change", () => {
    uiState.strategy = strat.value;
    applyStrategyDefaults(strat.value);
  });
  document.querySelectorAll("[data-catalog-toggle]").forEach(cb => {
    cb.addEventListener("change", () => {
      const name = cb.dataset.catalogToggle;
      if (cb.checked) researchDisabled.delete(name);
      else researchDisabled.add(name);
      saveResearchDisabled();
      const row = cb.closest("tr");
      if (row) row.classList.toggle("catalog-row-off", !cb.checked);
      populateTester(lastState);
    });
  });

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

  const tbFields = {"tb-strategy": "strategy", "tb-symbol": "symbol",
    "tb-timeframe": "timeframe", "tb-side": "side", "tb-outcome": "outcome",
    "tb-exit": "exit_reason", "tb-sort": "sort"};
  for (const [id, key] of Object.entries(tbFields)) {
    const el = document.getElementById(id);
    if (!el) continue;
    el.addEventListener("change", () => {
      tradeFilters[key] = el.value;
      renderTradeBrowser();
    });
  }
  renderTradeBrowser();

  const tlReport = document.getElementById("tl-report");
  const tlStrategy = document.getElementById("tl-strategy");
  const tlBars = document.getElementById("tl-bars");
  if (tlReport) tlReport.addEventListener("change", loadTimeline);
  if (tlStrategy) tlStrategy.addEventListener("change", loadTimeline);
  if (tlBars) tlBars.addEventListener("change", loadTimeline);
  const tlDownload = document.getElementById("tl-download");
  if (tlDownload) tlDownload.addEventListener("click", downloadTimelineCsv);
  // Draw the overview as soon as the dashboard opens, so the chart is the first
  // thing on the page rather than something you have to ask for.
  if (tlReport && tlReport.value && !timelineView.data) loadTimeline();

  // Start the download poller once; it re-renders when a job finishes.
  if (!window.__jobPollerStarted){
    window.__jobPollerStarted = true;
    pollJobs();
  }
}

function render(s){
  lastState = s;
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

  const hist = s.trade_history || [];
  const uniq = key => [...new Set(hist.map(t => t[key]).filter(Boolean))].sort();
  // The continuous trade chart works one persisted report at a time, because a
  // report is the unit that carries its own market, symbol and timeframe.
  const timelineReports = [...new Set(hist.map(t => t.report).filter(Boolean))].sort();
  const timelineOptions = timelineReports.length
    ? timelineReports.map(r =>
        `<option value="${esc(r)}"${r === tradeFilters.timelineReport ? " selected" : ""}>${esc(r)}</option>`
      ).join("")
    : '<option value="">No persisted reports with trades</option>';
  const tradeOptions = (values, current, allLabel) => {
    let html = `<option value="">${esc(allLabel)}</option>`;
    for (const v of values) {
      html += `<option value="${esc(v)}"${current === v ? " selected" : ""}>${esc(v)}</option>`;
    }
    return html;
  };
  const sortDefs = [["recent", "Most recent"], ["winners", "Biggest winners"],
    ["losers", "Biggest losers"], ["r_high", "Highest R-multiple"],
    ["r_low", "Lowest R-multiple"]];
  const sortOpts = sortDefs.map(([v, l]) =>
    `<option value="${v}"${tradeFilters.sort === v ? " selected" : ""}>${esc(l)}</option>`).join("");

  const catalogEntries = s.strategy_catalog || [];
  const catalogRows = catalogEntries.length ? catalogEntries.map(e => {
    const off = researchDisabled.has(e.name);
    const indLabel = e.indicator_label || "";
    const approx = /approxim/i.test(indLabel);
    const indBadge = indLabel
      ? `<span class="pill ${approx ? "approx" : "mut"}">${esc(indLabel)}</span>`
      : '<span class="muted">—</span>';
    const riskPct = (e.default_risk_pct !== null && e.default_risk_pct !== undefined)
      ? `${String(Number((Number(e.default_risk_pct) * 100).toFixed(2)))}% default`
      : "1% gate default";
    const method = e.methodology || {};
    const provenance = method.provenance
      ? `<div class="muted" style="font-size:11.5px;white-space:normal;max-width:520px">${esc(method.provenance)}</div>`
      : "";
    return `<tr data-catalog-row="${esc(e.name)}" class="${off ? "catalog-row-off" : ""}">
      <td><label class="catalog-toggle">
        <input type="checkbox" data-catalog-toggle="${esc(e.name)}" ${off ? "" : "checked"}>
        <strong>${esc(e.display_name || e.name)}</strong></label>
        <div class="muted" style="font-size:11.5px">${esc(e.name)}</div></td>
      <td style="white-space:normal;max-width:560px">${esc(e.description || "")}${provenance}</td>
      <td>${indBadge}</td>
      <td>${gateBadge(e.gate_status, e.gate_note)}
        <div class="muted" style="font-size:11.5px">${e.trade_history_count || 0} persisted trade(s)</div></td>
      <td class="num">${e.grid_size}</td>
      <td class="num">${esc(riskPct)}</td>
    </tr>`;
  }).join("") : '<tr><td colspan="6" class="empty">No strategies registered.</td></tr>';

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
          <input id="t-tp" type="number" value="4.0" min="0" step="0.5"></div>
        <div class="field"><label>Max hold (bars)</label>
          <input id="t-hold" type="number" value="48" min="1" step="1"></div>
        <div class="field"><label>Max daily loss (R, 0=off)</label>
          <input id="t-daily-loss" type="number" value="0" min="0" step="0.5"></div>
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

    <section id="strategy-catalog">
      <h2>Strategy catalog <span class="muted">(research enable/disable · gate status · indicator provenance)</span></h2>
      <table><thead><tr>
        <th>Strategy</th><th>Description</th><th>Indicator</th>
        <th>Validation gate</th><th class="num">Grid</th><th class="num">Risk default</th>
      </tr></thead><tbody>${catalogRows}</tbody></table>
      <div class="catalog-note">Unchecking a strategy disables it for research in the tester dropdown only;
        it does not delete registry rows, change validation thresholds, or enable live execution.
        Gate status comes from the local validation registry; failed strategies remain visible here.</div>
    </section>

    <section class="trade-timeline" id="trade-timeline">
      <h2>All trades on one chart <span class="muted">(continuous candles, every entry and exit marked)</span></h2>
      <div class="tb-controls">
        <div class="field"><label>Report</label>
          <select id="tl-report">${timelineOptions}</select></div>
        <div class="field"><label>Strategy</label>
          <select id="tl-strategy"><option value="">All strategies in report</option></select></div>
        <div class="field"><label>Resolution</label>
          <select id="tl-bars">
            <option value="300">300 bars</option>
            <option value="600" selected>600 bars</option>
            <option value="1200">1200 bars</option>
            <option value="2000">2000 bars</option>
          </select></div>
        <div class="field"><label>&nbsp;</label>
          <button type="button" class="btn" id="tl-download" title="Save every trade in the selected report as a CSV">Download CSV</button></div>
      </div>
      <div class="tl-legend">
        <span><i style="background:var(--ok)"></i>Winning trade</span>
        <span><i style="background:var(--bad)"></i>Losing trade</span>
        <span><i style="background:var(--accent)"></i>Entry</span>
        <span><i style="background:var(--warn)"></i>Exit</span>
      </div>
      <div class="tl-status" id="tl-status">Pick a report to draw its trades on one continuous candle chart.</div>
      <div class="tl-wrap" id="tl-chart"><div class="trade-chart-tip" id="tl-tip"></div></div>
    </section>

    <section class="trade-browser" id="trade-history">
      <h2>Trade history <span class="muted">(all persisted backtest trades — click to inspect the chart)</span></h2>
      <div class="tb-controls">
        <div class="field"><label>Strategy</label>
          <select id="tb-strategy">${tradeOptions(uniq("strategy"), tradeFilters.strategy, "All strategies")}</select></div>
        <div class="field"><label>Symbol</label>
          <select id="tb-symbol">${tradeOptions(uniq("symbol"), tradeFilters.symbol, "All symbols")}</select></div>
        <div class="field"><label>Timeframe</label>
          <select id="tb-timeframe">${tradeOptions(uniq("timeframe"), tradeFilters.timeframe, "All timeframes")}</select></div>
        <div class="field"><label>Direction</label>
          <select id="tb-side">
            <option value="">All</option>
            <option value="long"${tradeFilters.side === "long" ? " selected" : ""}>LONG</option>
            <option value="short"${tradeFilters.side === "short" ? " selected" : ""}>SHORT</option>
          </select></div>
        <div class="field"><label>Outcome</label>
          <select id="tb-outcome">
            <option value="">All</option>
            <option value="win"${tradeFilters.outcome === "win" ? " selected" : ""}>Winning</option>
            <option value="loss"${tradeFilters.outcome === "loss" ? " selected" : ""}>Losing</option>
          </select></div>
        <div class="field"><label>Exit reason</label>
          <select id="tb-exit">${tradeOptions(uniq("exit_reason"), tradeFilters.exit_reason, "All reasons")}</select></div>
        <div class="field"><label>Sort</label>
          <select id="tb-sort">${sortOpts}</select></div>
      </div>
      <div class="tb-count" id="tb-count"></div>
      <div class="tb-scroll" id="tb-list"></div>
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

  const runRecords = r.trade_records || [];
  const runRows = runRecords.map((t, i) => `<tr data-run-i="${i}">
      <td class="num muted">${i + 1}</td>
      <td class="muted">${esc((t.entry_time || "").replace(" UTC", ""))}</td>
      <td><span class="pill ${t.side > 0 ? "long" : "short"}">${esc(t.direction)}</span></td>
      <td class="num">${fmtPrice(t.entry_price)}</td>
      <td class="num">${fmtPrice(t.exit_price)}</td>
      <td class="num" style="color:${t.r_multiple >= 0 ? "var(--ok)" : "var(--bad)"}">${t.r_multiple >= 0 ? "+" : ""}${Number(t.r_multiple).toFixed(3)}R</td>
      <td>${esc(t.exit_reason || "-")}</td>
    </tr>`).join("");
  const tradesHtml = runRecords.length ? `
    <div class="trade-browser" id="tester-trades">
      <h2>Trades <span class="muted">(click any trade to open its candlestick chart)</span></h2>
      <div class="tb-count">${runRecords.length} trade(s) from this exact run. Chart levels come from the recorded trade rows, not recalculated.</div>
      <div class="tb-scroll"><table><thead><tr>
        <th class="num">#</th><th>entry time (UTC)</th><th>dir</th>
        <th class="num">entry</th><th class="num">exit</th><th class="num">R</th>
        <th>exit reason</th></tr></thead>
        <tbody>${runRows}</tbody></table></div>
    </div>` : "";

  document.getElementById("t-result").innerHTML = `
    <div class="kpis">
      ${kpi("Win rate", (r.win_rate*100).toFixed(1) + "%",
             `${(r.win_rate_lower*100).toFixed(1)}-${(r.win_rate_upper*100).toFixed(1)}% (95% CI)`, winCls)}
      ${kpi("Trades", r.trades, `${r.bars.toLocaleString()} bars`)}
      ${kpi("Expectancy", (r.expectancy_r>0?"+":"") + r.expectancy_r.toFixed(4) + "R",
             "per trade, after costs", expCls)}
      ${kpi("Profit factor", pf, `avg win ${r.avg_win_r.toFixed(2)}R / loss ${r.avg_loss_r.toFixed(2)}R`,
             r.expectancy_r>0?"pos":"neg")}
      ${kpi("TP / SL ratio",
             (r.tp_sl_ratio === null || r.tp_sl_ratio === undefined)
               ? "No fixed TP" : r.tp_sl_ratio.toFixed(2) + " : 1",
             ((r.tp_sl_ratio === null || r.tp_sl_ratio === undefined)
               ? "signal-driven exit" : `${fmtNum(r.avg_stop_distance_pct*100,3)}% avg stop`)
               + (r.indicator_label ? ` · ${r.indicator_label}` : ""))}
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
    ${tradesHtml}
    ${notes}
    <p class="note" style="background:rgba(88,166,255,.06);border-color:rgba(88,166,255,.3);
      color:var(--dim)">${esc(r.disclaimer)}</p>`;

  lastRun = {runId: r.run_id || null, records: runRecords};
  document.querySelectorAll("#tester-trades tr[data-run-i]").forEach(tr => {
    tr.addEventListener("click", () => {
      if (!lastRun.runId) return;
      openTrade(lastRun.records, Number(tr.dataset.runI), "run", lastRun.runId);
    });
  });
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
    max_daily_loss_r: num("t-daily-loss"),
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

// ------------------------------------------------------- trade chart viewer

const tradeFilters = {strategy: "", symbol: "", timeframe: "", side: "",
  outcome: "", exit_reason: "", sort: "recent", timelineReport: ""};
let lastRun = null;
let tradeView = {list: [], pos: -1, source: "report", runId: null, token: 0, candles: []};
let timelineView = {report: "", token: 0, candles: [], data: null};

function fmtPrice(v){
  if (v === null || v === undefined || !isFinite(Number(v))) return "-";
  const n = Number(v);
  const abs = Math.abs(n);
  let d;
  if (abs >= 1000) d = 2;
  else if (abs >= 10) d = 3;
  else if (abs >= 1) d = 4;
  else d = Math.min(10, Math.max(2, Math.ceil(-Math.log10(abs || 1)) + 3));
  return n.toLocaleString(undefined, {minimumFractionDigits: d, maximumFractionDigits: d});
}

function fmtVol(v){
  if (v === null || v === undefined || !isFinite(Number(v))) return "-";
  const n = Number(v);
  if (Math.abs(n) >= 1e9) return (n / 1e9).toFixed(2) + "B";
  if (Math.abs(n) >= 1e6) return (n / 1e6).toFixed(2) + "M";
  if (Math.abs(n) >= 1e3) return (n / 1e3).toFixed(2) + "K";
  return n.toFixed(2);
}

function filterTrades(list){
  const f = tradeFilters;
  const out = list.filter(t => {
    if (f.strategy && t.strategy !== f.strategy) return false;
    if (f.symbol && t.symbol !== f.symbol) return false;
    if (f.timeframe && t.timeframe !== f.timeframe) return false;
    if (f.side === "long" && !(t.side > 0)) return false;
    if (f.side === "short" && !(t.side < 0)) return false;
    if (f.outcome === "win" && !t.is_win) return false;
    if (f.outcome === "loss" && !t.is_loss) return false;
    if (f.exit_reason && t.exit_reason !== f.exit_reason) return false;
    return true;
  });
  const num = v => (v === null || v === undefined || !isFinite(Number(v))) ? 0 : Number(v);
  const sorters = {
    recent: (a, b) => num(b.entry_ts) - num(a.entry_ts),
    winners: (a, b) => (num(b.realized_pnl) - num(a.realized_pnl)) || (num(b.r_multiple) - num(a.r_multiple)),
    losers: (a, b) => (num(a.realized_pnl) - num(b.realized_pnl)) || (num(a.r_multiple) - num(b.r_multiple)),
    r_high: (a, b) => num(b.r_multiple) - num(a.r_multiple),
    r_low: (a, b) => num(a.r_multiple) - num(b.r_multiple),
  };
  out.sort(sorters[f.sort] || sorters.recent);
  return out;
}

function renderTradeBrowser(){
  const listEl = document.getElementById("tb-list");
  const countEl = document.getElementById("tb-count");
  if (!listEl) return;
  const all = (lastState && lastState.trade_history) || [];
  const rows = filterTrades(all);
  tradeView.history = rows;
  if (countEl) countEl.textContent = all.length
    ? `${rows.length} of ${all.length} persisted trade(s) shown.` : "";
  if (!all.length){
    listEl.innerHTML = '<div class="tb-empty">No persisted validation trades yet. Run <code>bot validate</code> to generate report trades, or run a backtest in the tester above and click a trade there.</div>';
    return;
  }
  if (!rows.length){
    listEl.innerHTML = '<div class="tb-empty">No trades match these filters.</div>';
    return;
  }
  const body = rows.map((t, i) => `<tr data-trade-i="${i}">
    <td class="muted">${esc((t.entry_time || "").replace(" UTC", ""))}</td>
    <td>${esc(t.symbol)}</td>
    <td>${esc(t.timeframe)}</td>
    <td>${esc(t.strategy)}</td>
    <td><span class="pill ${t.side > 0 ? "long" : "short"}">${esc(t.direction)}</span></td>
    <td class="num">${fmtPrice(t.entry_price)}</td>
    <td class="num">${fmtPrice(t.exit_price)}</td>
    <td class="num" style="color:${t.r_multiple >= 0 ? "var(--ok)" : "var(--bad)"}">${t.r_multiple >= 0 ? "+" : ""}${Number(t.r_multiple).toFixed(3)}R</td>
    <td>${esc(t.exit_reason || "-")}</td>
    <td class="muted">${esc(t.report || "")}</td>
  </tr>`).join("");
  listEl.innerHTML = `<table><thead><tr>
    <th>entry time (UTC)</th><th>symbol</th><th>tf</th><th>strategy</th><th>dir</th>
    <th class="num">entry</th><th class="num">exit</th><th class="num">R</th>
    <th>exit reason</th><th>report</th></tr></thead><tbody>${body}</tbody></table>`;
  listEl.querySelectorAll("tr[data-trade-i]").forEach(tr => {
    tr.addEventListener("click", () => {
      openTrade(rows, Number(tr.dataset.tradeI), "report", null);
    });
  });
}

function openTrade(list, pos, source, runId){
  tradeView = {list: list || [], pos: pos, source: source,
    runId: runId || null, token: (tradeView.token || 0) + 1,
    candles: [], history: tradeView.history || []};
  const modal = document.getElementById("trade-modal");
  if (!modal) return;
  modal.hidden = false;
  document.body.style.overflow = "hidden";
  showTrade(pos);
}

function closeTrade(){
  const modal = document.getElementById("trade-modal");
  if (modal) modal.hidden = true;
  document.body.style.overflow = "";
  tradeView.token = (tradeView.token || 0) + 1;
  tradeView.pos = -1;
}

function showTrade(pos){
  const list = tradeView.list || [];
  if (!list.length) return;
  pos = Math.max(0, Math.min(list.length - 1, pos));
  tradeView.pos = pos;
  const rec = list[pos];
  const token = tradeView.token = (tradeView.token || 0) + 1;
  const title = document.getElementById("tm-title");
  const pillEl = document.getElementById("tm-pill");
  const prev = document.getElementById("tm-prev");
  const next = document.getElementById("tm-next");
  const body = document.getElementById("tm-body");
  if (title) title.textContent = `${rec.symbol} ${rec.timeframe} — trade ${pos + 1} of ${list.length}`;
  if (pillEl) pillEl.innerHTML = `<span class="pill ${rec.side > 0 ? "long" : "short"}">${esc(rec.direction || (rec.side > 0 ? "LONG" : "SHORT"))}</span>`;
  if (prev) prev.disabled = pos <= 0;
  if (next) next.disabled = pos >= list.length - 1;
  if (body) body.innerHTML = '<div class="trade-chart-status">Loading actual candles and recorded levels…</div>';
  const payload = {source: tradeView.source, trade_index: Number(rec.index), context_bars: 20};
  if (tradeView.source === "run") payload.run_id = tradeView.runId;
  else payload.report = rec.report;
  post("/api/trade-chart", payload)
    .then(data => {
      if (token !== tradeView.token) return;
      renderTradeModal(data, pos, list.length);
    })
    .catch(err => {
      if (token !== tradeView.token) return;
      if (body) body.innerHTML = `<div class="trade-chart-status" style="color:var(--bad)">${esc(err.message)}</div>`;
    });
}

function detailRow(k, v){
  return `<div class="detail-row"><span class="dk">${esc(k)}</span><span class="dv">${v}</span></div>`;
}

function fmtCost(r, amt){
  if (r === null || r === undefined || !isFinite(Number(r))) return '<span class="muted">not recorded</span>';
  const rText = Number(r).toFixed(4) + "R";
  if (amt === null || amt === undefined || !isFinite(Number(amt))) return rText;
  return `${rText} (${fmtNum(amt, 4)})`;
}

function finiteNum(v){
  if (v === null || v === undefined || v === "" || typeof v === "boolean") return null;
  const n = Number(v);
  return isFinite(n) ? n : null;
}

function tradeDetailsHtml(t, data){
  const entryPx = finiteNum(t.entry_price);
  const stopPx = finiteNum(t.initial_stop);
  const targetPx = finiteNum(t.initial_target);
  const hasTarget = t.has_fixed_target !== false && targetPx !== null;
  const rr = (hasTarget && entryPx !== null && stopPx !== null)
    ? Math.abs(targetPx - entryPx) / Math.max(Math.abs(entryPx - stopPx), 1e-12)
    : null;
  const rCls = t.r_multiple >= 0 ? "var(--ok)" : "var(--bad)";
  const sign = t.r_multiple >= 0 ? "+" : "";
  const norm = !!t.normalized_sizing;
  const pnlText = norm
    ? `${t.realized_pnl >= 0 ? "+" : ""}${fmtNum(t.realized_pnl, 3)}R (per 1R)`
    : `${t.realized_pnl >= 0 ? "+" : ""}${fmtNum(t.realized_pnl, 2)} USDT`;
  const ov = data.overlays || null;
  const emergencyStrategy = !hasTarget || t.strategy === "15_min_trade" || t.strategy === "15 Min Trade";
  const rows = [];
  rows.push(detailRow("Market / pair", `${esc(t.market)} · ${esc(t.symbol)}`));
  rows.push(detailRow("Timeframe", esc(t.timeframe)));
  rows.push(detailRow("Strategy", esc(t.strategy)));
  rows.push(detailRow("Configuration", esc(t.params_text || "default") || "default"));
  if (ov){
    const label = ov.indicator_label || "BX Trender Approximation";
    rows.push(detailRow("Indicator", `${esc(label)} <span class="pill approx">approximation</span>`));
  }
  rows.push(detailRow("Direction", `<span class="pill ${t.side > 0 ? "long" : "short"}">${esc(t.direction)}</span>`));
  rows.push(detailRow("Entry time", esc(t.entry_time)));
  rows.push(detailRow("Entry price", fmtPrice(t.entry_price)));
  rows.push(detailRow(emergencyStrategy ? "Emergency stop loss (risk control)" : "Initial stop loss",
    fmtPrice(t.initial_stop)));
  rows.push(detailRow("Initial take profit", hasTarget
    ? fmtPrice(t.initial_target)
    : "None — original strategy exits on opposing BX signal"));
  rows.push(detailRow("Initial risk / reward", hasTarget
    ? `${rr.toFixed(2)} : 1`
    : "No fixed TP (unbounded; signal-driven exit)"));
  rows.push(detailRow("Exit time", esc(t.exit_time)));
  rows.push(detailRow("Exit price", fmtPrice(t.exit_price)));
  rows.push(detailRow("Exit reason", esc(t.exit_reason || "-")));
  rows.push(detailRow("Holding duration", esc(fmtDuration(t.holding_hours, t.bars_held))));
  rows.push(detailRow("Position size", norm
    ? `${fmtNum(t.position_size, 6)} units per 1R`
    : `${fmtNum(t.position_size, 6)} units`));
  rows.push(detailRow("Position notional", norm
    ? `${fmtNum(t.position_notional, 4)} per 1R`
    : `${fmtNum(t.position_notional, 2)} USDT`));
  rows.push(detailRow("Risk amount", norm ? "1R (normalized)" : `${fmtNum(t.risk_amount, 2)} USDT`));
  rows.push(detailRow("Realized PnL", `<span style="color:${rCls}">${pnlText}</span>`));
  rows.push(detailRow("R-multiple", `<strong style="color:${rCls}">${sign}${Number(t.r_multiple).toFixed(3)}R</strong> (gross ${Number(t.gross_r).toFixed(3)}R)`));
  rows.push(detailRow("Fee cost", fmtCost(t.fees_r, norm ? null : t.fees_amount)));
  rows.push(detailRow("Slippage cost", fmtCost(t.slippage_r, norm ? null : t.slippage_amount)));
  rows.push(detailRow("Funding cost", fmtCost(t.funding_r, norm ? null : t.funding_amount)));
  rows.push(detailRow("Stop changes", t.trailing_used
    ? `${t.stop_changes} (trailing/breakeven used)` : `${t.stop_changes || 0}`));
  rows.push(detailRow("Target changes", hasTarget ? `${t.target_changes || 0}` : "0 (no fixed target)"));
  rows.push(detailRow("Same-candle SL & TP", !hasTarget
    ? "Not applicable (no fixed TP)"
    : (t.both_levels_touched ? "Yes — stop-first rule applied" : "No")));
  rows.push(detailRow("Gap-through exit", t.exit_gap
    ? "Yes — filled at bar open" : "No"));
  if (ov){
    const candles = data.candles || [];
    const pb = finiteNum(ov.pullback_index);
    const cf = finiteNum(ov.confirmation_index);
    const pbCandle = pb !== null ? candles[pb] : null;
    const cfCandle = cf !== null ? candles[cf] : null;
    const sideLong = (ov.pullback_side || "long") === "long";
    rows.push(detailRow("EMA 89 pullback candle", pbCandle
      ? `${esc(pbCandle.time)} (${sideLong ? "low touched EMA 89" : "high touched EMA 89"})`
      : "not found inside chart window"));
    rows.push(detailRow("Entry confirmation candle", cfCandle
      ? `${esc(cfCandle.time)} (close ${sideLong ? ">" : "<"} EMA ${sideLong ? "200" : "21"})`
      : "-"));
    const c = ov.entry_conditions || {};
    const check = (ok, text) => `<span style="color:${ok ? "var(--ok)" : "var(--bad)"}">${ok ? "✓" : "✗"} ${esc(text)}</span>`;
    const conds = [
      check(sideLong ? c.bull_align : c.bear_align, sideLong ? "EMA 21>89>200" : "EMA 200>89>21"),
      check(sideLong ? c.bx_bull_signal : c.bx_bear_signal, sideLong ? "BX bullish signal" : "BX bearish signal"),
      check(sideLong ? c.trend_green : c.trend_red, sideLong ? "trend green & >0" : "trend red & <0"),
      check(sideLong ? c.close_above_ema200 : c.close_below_ema21, sideLong ? "close > EMA 200" : "close < EMA 21"),
    ];
    rows.push(detailRow("Confirmation checks", `<div style="display:grid;gap:2px">${conds.join("")}</div>`));
  }
  if (t.fold !== null && t.fold !== undefined && t.fold !== ""){
    rows.push(detailRow("Walk-forward fold", esc(t.fold)));
  }
  if (t.regime) rows.push(detailRow("Regime", esc(t.regime)));
  rows.push(detailRow("Source", data.source === "run"
    ? "Current tester run (exact trade row)"
    : `Validation report ${esc(data.report || t.report || "")}`));
  let html = `<div class="detail-grid">${rows.join("")}</div>`;
  if (norm){
    html += '<p class="detail-note">This validation report stores R-multiples without account equity. Position size, risk and PnL are therefore expressed per 1R (risk amount = 1R), not for a specific account balance.</p>';
  }
  if (ov){
    html += `<p class="detail-note">${esc(ov.provenance || "BX Trender Approximation: not a verified bar-for-bar reproduction of TradingView.")}</p>`;
  }
  if (!hasTarget){
    html += '<p class="detail-note">The original 15 Min Trade strategy has no fixed take-profit. The emergency stop and maximum holding period are separate risk controls, not the original exit rule. The recorded exit reason above is the actual engine exit (an opposing BX signal fills at the next bar open).</p>';
  }
  if (!t.has_stop_path){
    html += '<p class="detail-note">This trade record has no persisted stop path (older report format). Only the initial SL/TP recorded in the trade row are shown; trailing movements were not stored.</p>';
  }
  if (t.both_levels_touched){
    html += '<p class="detail-note">Both the stop and target were inside this exit candle range. The engine applies the stop-first rule unless target-first priority is configured; the recorded exit reflects the engine rule.</p>';
  }
  if (t.exit_gap){
    html += '<p class="detail-note">Price gapped through the exit level; the fill is recorded at the candle open (pessimistic gap handling), not at the level price.</p>';
  }
  return html;
}

function timelineSvg(data){
  const candles = data.candles || [];
  const trades = data.trades || [];
  const n = candles.length;
  if (!n) return '<div class="trade-chart-status">No candles available for this report.</div>';
  const W = 1200, H = 520, L = 10, R = 96, T = 16, B = 72;
  const plotW = W - L - R, plotH = H - T - B;
  let lo = Infinity, hi = -Infinity;
  for (const c of candles){
    if (c.low < lo) lo = c.low;
    if (c.high > hi) hi = c.high;
  }
  if (!isFinite(lo) || !isFinite(hi) || hi <= lo){ lo = (hi || 1) - 1; hi = lo + 2; }
  const pad = (hi - lo) * 0.06;
  lo -= pad; hi += pad;
  const step = plotW / n;
  const x = i => L + (i + 0.5) * step;
  const y = p => T + (hi - p) / (hi - lo) * plotH;
  const parts = [];

  for (let g = 0; g <= 4; g++){
    const p = lo + (hi - lo) * (g / 4);
    const yy = y(p);
    parts.push(`<line x1="${L}" y1="${yy.toFixed(1)}" x2="${W - R}" y2="${yy.toFixed(1)}" stroke="var(--line)" stroke-dasharray="2 6" opacity=".4"/>`);
    parts.push(`<text x="${W - R + 6}" y="${(yy + 4).toFixed(1)}" fill="var(--dim)" font-size="11" font-family="ui-monospace,monospace">${fmtPrice(p)}</text>`);
  }

  // Candle bodies are sub-pixel at this zoom, so draw a wick plus a 1px body:
  // the high/low envelope stays exactly true to the source data.
  const bw = Math.max(0.8, step * 0.66);
  for (let i = 0; i < n; i++){
    const c = candles[i];
    const col = c.close >= c.open ? "var(--ok)" : "var(--bad)";
    const cx = x(i);
    const yo = y(c.open), yc = y(c.close);
    const top = Math.min(yo, yc);
    const h = Math.max(0.8, Math.abs(yo - yc));
    parts.push(`<line x1="${cx.toFixed(2)}" y1="${y(c.high).toFixed(1)}" x2="${cx.toFixed(2)}" y2="${y(c.low).toFixed(1)}" stroke="${col}" stroke-width=".9" opacity=".75"/>`);
    parts.push(`<rect x="${(cx - bw / 2).toFixed(2)}" y="${top.toFixed(1)}" width="${bw.toFixed(2)}" height="${h.toFixed(1)}" fill="${col}" opacity=".85"/>`);
  }

  // Every trade: a marker at entry and at exit. Winners and losers differ only
  // in colour; the tooltip carries the exact numbers.
  for (let k = 0; k < trades.length; k++){
    const t = trades[k];
    const ei = Math.max(0, Math.min(n - 1, Number(t.entry_index)));
    const xi = Math.max(ei, Math.min(n - 1, Number(t.exit_index)));
    const up = t.side > 0;
    const col = t.is_win ? "var(--ok)" : "var(--bad)";
    const ex = x(ei), xx = x(xi);
    const ep = finiteNum(t.entry_price), xp = finiteNum(t.exit_price);
    if (ep !== null && xp !== null){
      parts.push(`<line x1="${ex.toFixed(1)}" y1="${y(ep).toFixed(1)}" x2="${xx.toFixed(1)}" y2="${y(xp).toFixed(1)}" stroke="${col}" stroke-width="1" opacity=".55"/>`);
    }
    if (ep !== null){
      const ey = y(ep), s = 3.4;
      // Longs mark below the entry price, shorts above: the marker never hides
      // the candle body that produced the fill.
      const py = up ? ey + s : ey - s;
      parts.push(`<path d="M${ex.toFixed(1)},${py.toFixed(1)} l${(up ? s : -s).toFixed(1)},${(up ? -s : s).toFixed(1)} l${(up ? -s : s).toFixed(1)},${(up ? -s : s).toFixed(1)} z" fill="var(--accent)" stroke="#0e1116" stroke-width=".7"/>`);
    }
    if (xp !== null){
      parts.push(`<circle cx="${xx.toFixed(1)}" cy="${y(xp).toFixed(1)}" r="2.6" fill="${col}" stroke="#0e1116" stroke-width=".8"/>`);
    }
  }

  const ticks = [...new Set([0, Math.round((n - 1) / 5), Math.round(2 * (n - 1) / 5),
    Math.round(3 * (n - 1) / 5), Math.round(4 * (n - 1) / 5), n - 1])];
  for (const i of ticks){
    const c = candles[i];
    if (!c) continue;
    const label = (c.time || "").replace(" UTC", "");
    const anchor = i === 0 ? "start" : (i === n - 1 ? "end" : "middle");
    parts.push(`<text x="${x(i).toFixed(1)}" y="${H - B + 16}" fill="var(--dim)" font-size="10.5" font-family="ui-monospace,monospace" text-anchor="${anchor}">${esc(label.slice(0, 10))}</text>`);
  }

  // Trade density strip: one tick per trade, so clusters are visible even when
  // individual markers overlap.
  const stripY = H - B + 26, stripH = 30;
  parts.push(`<line x1="${L}" y1="${stripY + stripH}" x2="${W - R}" y2="${stripY + stripH}" stroke="var(--line)" opacity=".6"/>`);
  for (const t of trades){
    const ei = Math.max(0, Math.min(n - 1, Number(t.entry_index)));
    const h = t.is_win ? (stripY + stripH - 6) : stripY;
    const col = t.is_win ? "var(--ok)" : "var(--bad)";
    parts.push(`<line x1="${x(ei).toFixed(1)}" y1="${stripY}" x2="${x(ei).toFixed(1)}" y2="${(stripY + stripH).toFixed(1)}" stroke="${col}" stroke-width=".9" opacity=".7"/>`);
    void h;
  }
  parts.push(`<text x="${L}" y="${stripY - 4}" fill="var(--dim)" font-size="10">trade density (entry time, green = win)</text>`);

  for (let i = 0; i < n; i++){
    parts.push(`<rect x="${(x(i) - step / 2).toFixed(2)}" y="${T}" width="${step.toFixed(2)}" height="${plotH}" fill="transparent" class="tl-hit" data-i="${i}"/>`);
  }
  parts.push(`<line id="tl-cross" x1="0" y1="${T}" x2="0" y2="${T + plotH}" stroke="var(--dim)" stroke-dasharray="3 3" opacity="0"/>`);

  return `<svg id="tl-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">${parts.join("")}</svg>`;
}

function renderTimeline(data){
  const wrap = document.getElementById("tl-chart");
  const status = document.getElementById("tl-status");
  if (!wrap) return;
  timelineView.data = data;
  timelineView.candles = data.candles || [];
  const tip = '<div class="trade-chart-tip" id="tl-tip"></div>';
  wrap.innerHTML = timelineSvg(data) + tip;
  if (status){
    const bits = [
      `${data.trade_count} trade(s)`,
      `${data.wins}W / ${data.losses}L`,
      `${data.total_r >= 0 ? "+" : ""}${Number(data.total_r).toFixed(2)}R total`,
      `${data.bar_count} bars`,
    ];
    if (data.downsampled) bits.push(`from ${Number(data.source_bars).toLocaleString()} candles`);
    status.innerHTML = `<span class="muted">${esc(data.market)} · ${esc(data.symbol)} · ${esc(data.timeframe)} — </span>${esc(bits.join(" · "))}`;
  }
  wireTimelineHover();
}

function wireTimelineHover(){
  const svg = document.getElementById("tl-svg");
  const tip = document.getElementById("tl-tip");
  const cross = document.getElementById("tl-cross");
  if (!svg || !tip) return;
  const hits = [...svg.querySelectorAll(".tl-hit")];
  if (!hits.length) return;
  const trades = (timelineView.data && timelineView.data.trades) || [];
  const atIndex = new Map();
  for (const t of trades){
    const i = Number(t.entry_index);
    if (!atIndex.has(i)) atIndex.set(i, []);
    atIndex.get(i).push(t);
  }
  const vb = svg.viewBox.baseVal;
  const vbW = (vb && vb.width) || 1200;
  const show = (hit) => {
    const i = Number(hit.dataset.i);
    const c = timelineView.candles && timelineView.candles[i];
    if (!c) return;
    const cx = Number(hit.getAttribute("x")) + Number(hit.getAttribute("width")) / 2;
    if (cross){ cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("opacity", "1"); }
    const rect = svg.getBoundingClientRect();
    const px = (cx / vbW) * rect.width;
    const here = atIndex.get(i) || [];
    const rows = here.slice(0, 4).map(t => {
      const r = Number(t.r_multiple);
      const col = t.is_win ? "var(--ok)" : "var(--bad)";
      return `<div style="color:${col}">${esc(t.direction)} ${r >= 0 ? "+" : ""}${r.toFixed(2)}R · ${esc(t.exit_reason || "")}</div>`;
    }).join("");
    tip.innerHTML = `<div><strong>${esc(c.time)}</strong></div>
      <div>O ${fmtPrice(c.open)} H ${fmtPrice(c.high)}</div>
      <div>L ${fmtPrice(c.low)} C ${fmtPrice(c.close)}</div>
      ${rows ? `<div style="margin-top:4px;border-top:1px solid var(--line);padding-top:4px">${rows}</div>` : ""}`;
    tip.style.left = Math.max(100, Math.min(rect.width - 100, px)) + "px";
    tip.classList.add("on");
  };
  const hide = () => {
    tip.classList.remove("on");
    if (cross) cross.setAttribute("opacity", "0");
  };
  hits.forEach(hit => {
    hit.addEventListener("mouseenter", () => show(hit));
    hit.addEventListener("mousemove", () => show(hit));
  });
  svg.addEventListener("mouseleave", hide);
  svg.addEventListener("click", ev => {
    const hit = ev.target && ev.target.classList && ev.target.classList.contains("tl-hit") ? ev.target : null;
    if (!hit) return;
    const i = Number(hit.dataset.i);
    const here = atIndex.get(i) || [];
    if (!here.length) return;
    // Jump straight from the overview into the existing single-trade viewer.
    const list = (tradeView.history || []).filter(t => t.report === timelineView.report);
    const rec = here[0];
    const pos = list.findIndex(t => Number(t.index) === Number(rec.index));
    if (pos >= 0) openTrade(list, pos, "report", null);
  });
}

function downloadTimelineCsv(){
  const reportSel = document.getElementById("tl-report");
  const report = reportSel ? reportSel.value : "";
  if (!report){
    setTimelineStatus("No persistent report selected, so there is nothing to download.", true);
    return;
  }
  // The server already serves report files by name; this is the exact CSV the
  // chart and the metrics were computed from, so nothing is re-derived here.
  const url = `/reports/${encodeURIComponent(report + "_trades.csv")}`;
  fetch(url, {cache: "no-store"})
    .then(resp => {
      if (!resp.ok) throw new Error(`download failed (${resp.status})`);
      return resp.blob();
    })
    .then(blob => {
      const href = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = href;
      a.download = `${report}_trades.csv`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      // Revoke on the next tick so the click has certainly been handled.
      setTimeout(() => URL.revokeObjectURL(href), 0);
      setTimelineStatus(`Saved ${a.download}`, false);
    })
    .catch(err => setTimelineStatus(esc(err.message), true));
}

function setTimelineStatus(message, isError){
  const status = document.getElementById("tl-status");
  if (!status) return;
  status.innerHTML = isError
    ? `<span style="color:var(--bad)">${esc(message)}</span>`
    : esc(message);
}

function loadTimeline(){
  const reportSel = document.getElementById("tl-report");
  const stratSel = document.getElementById("tl-strategy");
  const barsSel = document.getElementById("tl-bars");
  const status = document.getElementById("tl-status");
  const report = reportSel ? reportSel.value : "";
  if (!report){
    if (status) status.textContent = "No persisted report with trades yet. Run a backtest or bot validate first.";
    return;
  }
  timelineView.report = report;
  tradeFilters.timelineReport = report;
  if (stratSel){
    const strategies = [...new Set((lastState && lastState.trade_history || [])
      .filter(t => t.report === report).map(t => t.strategy).filter(Boolean))].sort();
    const current = stratSel.value;
    stratSel.innerHTML = '<option value="">All strategies in report</option>' +
      strategies.map(s => `<option value="${esc(s)}"${s === current ? " selected" : ""}>${esc(s)}</option>`).join("");
  }
  const payload = {report: report, target_bars: Number(barsSel ? barsSel.value : 600)};
  if (stratSel && stratSel.value) payload.strategy = stratSel.value;
  const token = timelineView.token = (timelineView.token || 0) + 1;
  if (status) status.textContent = "Computing continuous candle chart from local data…";
  post("/api/trade-timeline", payload)
    .then(data => {
      if (token !== timelineView.token) return;
      renderTimeline(data);
    })
    .catch(err => {
      if (token !== timelineView.token) return;
      if (status) status.innerHTML = `<span style="color:var(--bad)">${esc(err.message)}</span>`;
    });
}

function tradeSvg(data){
  const t = data.trade;
  const candles = data.candles || [];
  const n = candles.length;
  if (!n) return '<div class="trade-chart-status">No candles available for this trade window.</div>';
  const W = 1000, H = 460, L = 10, R = 88, T = 18, B = 30;
  const plotW = W - L - R, plotH = H - T - B;
  const entryI = Math.max(0, Math.min(n - 1, Number(data.entry_index)));
  const exitI = Math.max(0, Math.min(n - 1, Number(data.exit_index)));
  const signalI = Math.max(0, Math.min(n - 1, Number(data.signal_index)));
  const stopPath = Array.isArray(t.stop_path) ? t.stop_path : [];
  const targetPath = Array.isArray(t.target_path) ? t.target_path : [];
  const ov = data.overlays || null;
  const noFixedTarget = t.has_fixed_target === false || finiteNum(t.initial_target) === null;
  const baseLevels = [];
  for (const c of candles){ baseLevels.push(c.high, c.low); }
  for (const v of [t.entry_price, t.exit_price, t.final_stop]){
    const num = finiteNum(v);
    if (num !== null) baseLevels.push(num);
  }
  for (const p of stopPath){ const num = finiteNum(p.price); if (num !== null) baseLevels.push(num); }
  for (const p of targetPath){ const num = finiteNum(p.price); if (num !== null) baseLevels.push(num); }
  let baseMin = Infinity, baseMax = -Infinity;
  for (const v of baseLevels){
    if (v < baseMin) baseMin = v;
    if (v > baseMax) baseMax = v;
  }
  if (!isFinite(baseMin) || !isFinite(baseMax) || baseMax <= baseMin){
    baseMin = (isFinite(baseMax) ? baseMax : 0) - 1;
    baseMax = baseMin + 2;
  }
  let fullMin = baseMin, fullMax = baseMax;
  for (const v of [t.initial_stop, t.initial_target]){
    const num = finiteNum(v);
    if (num !== null){
      if (num < fullMin) fullMin = num;
      if (num > fullMax) fullMax = num;
    }
  }
  // A far-away take-profit (common with trailing strategies) must not squash
  // the candles into a flat line; mark it off-scale instead of rescaling.
  const baseSpan = baseMax - baseMin;
  const keepFull = (fullMax - fullMin) <= baseSpan * 2.5;
  let pmin = keepFull ? fullMin : baseMin;
  let pmax = keepFull ? fullMax : baseMax;
  const pad = (pmax - pmin) * 0.07;
  pmin -= pad; pmax += pad;
  const step = plotW / n;
  const x = i => L + (i + 0.5) * step;
  const y = p => T + (pmax - p) / (pmax - pmin) * plotH;
  const tsIndex = new Map(candles.map((c, i) => [Number(c.ts), i]));
  const idxForTs = ts => {
    const tsN = Number(ts);
    if (tsIndex.has(tsN)) return tsIndex.get(tsN);
    let best = 0, bestD = Infinity;
    for (let i = 0; i < n; i++){
      const d = Math.abs(Number(candles[i].ts) - tsN);
      if (d < bestD){ bestD = d; best = i; }
    }
    return best;
  };
  const parts = [];
  const winX0 = Math.max(L, x(entryI) - step / 2);
  const winX1 = Math.min(W - R, x(exitI) + step / 2);
  parts.push(`<rect x="${winX0.toFixed(1)}" y="${T}" width="${Math.max(0, winX1 - winX0).toFixed(1)}" height="${plotH}" fill="rgba(88,166,255,.08)"/>`);
  const pullbackI = ov ? finiteNum(ov.pullback_index) : null;
  const confirmI = ov ? finiteNum(ov.confirmation_index) : null;
  const band = (idx, fill, stroke, label) => {
    if (idx === null || idx < 0 || idx >= n) return;
    const x0 = Math.max(L, x(idx) - step / 2);
    const x1 = Math.min(W - R, x(idx) + step / 2);
    parts.push(`<rect x="${x0.toFixed(1)}" y="${T}" width="${Math.max(2, x1 - x0).toFixed(1)}" height="${plotH}" fill="${fill}" stroke="${stroke}" stroke-width="1" stroke-dasharray="3 3"/>`);
    const anchor = idx > n * 0.8 ? "end" : "start";
    const tx = anchor === "end" ? x(idx) - 4 : x(idx) + 4;
    parts.push(`<text x="${tx.toFixed(1)}" y="${T + 12}" fill="${stroke}" font-size="10" font-weight="700" text-anchor="${anchor}" stroke="#0e1116" stroke-width="3" paint-order="stroke">${esc(label)}</text>`);
  };
  band(pullbackI, "rgba(210,153,34,.16)", "var(--warn)", "EMA89 pullback");
  band(confirmI, "rgba(88,166,255,.18)", "var(--accent)", "confirmation candle");
  for (let g = 0; g <= 4; g++){
    const p = pmin + (pmax - pmin) * (g / 4);
    const yy = y(p);
    parts.push(`<line x1="${L}" y1="${yy.toFixed(1)}" x2="${W - R}" y2="${yy.toFixed(1)}" stroke="var(--line)" stroke-dasharray="2 6" opacity=".45"/>`);
    parts.push(`<text x="${W - R + 6}" y="${(yy + 4).toFixed(1)}" fill="var(--dim)" font-size="11" font-family="ui-monospace,monospace">${fmtPrice(p)}</text>`);
  }
  const ticks = [...new Set([0, Math.round((n - 1) / 4), Math.round((n - 1) / 2),
    Math.round(3 * (n - 1) / 4), n - 1])];
  for (const i of ticks){
    const c = candles[i];
    if (!c) continue;
    const label = (c.time || "").replace(" UTC", "");
    const short = label.length > 10 && !label.endsWith("00:00") ? label.slice(5, 16) : label.slice(0, 10);
    const anchor = i === 0 ? "start" : (i === n - 1 ? "end" : "middle");
    parts.push(`<text x="${x(i).toFixed(1)}" y="${H - 8}" fill="var(--dim)" font-size="10.5" font-family="ui-monospace,monospace" text-anchor="${anchor}">${esc(short)}</text>`);
  }
  if (signalI !== entryI && signalI >= 0 && signalI < n && !ov){
    const sx = x(signalI);
    parts.push(`<line x1="${sx.toFixed(1)}" y1="${T}" x2="${sx.toFixed(1)}" y2="${T + plotH}" stroke="var(--dim)" stroke-dasharray="3 4" opacity=".55"/>`);
    parts.push(`<text x="${sx.toFixed(1)}" y="${T + 12}" fill="var(--dim)" font-size="10" text-anchor="middle">signal bar</text>`);
  }
  for (let i = 0; i < n; i++){
    const c = candles[i];
    const up = c.close >= c.open;
    const col = up ? "var(--ok)" : "var(--bad)";
    const cx = x(i);
    const yh = y(c.high), yl = y(c.low);
    const yo = y(c.open), yc = y(c.close);
    const bodyTop = Math.min(yo, yc);
    const bodyH = Math.max(1, Math.abs(yo - yc));
    const bw = Math.max(1, step * 0.62);
    parts.push(`<line x1="${cx.toFixed(1)}" y1="${yh.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yl.toFixed(1)}" stroke="${col}" stroke-width="1"/>`);
    parts.push(`<rect x="${(cx - bw / 2).toFixed(1)}" y="${bodyTop.toFixed(1)}" width="${bw.toFixed(1)}" height="${bodyH.toFixed(1)}" fill="${col}" opacity=".9"/>`);
  }
  if (ov){
    const seriesPath = (vals, color, width, opacity) => {
      if (!Array.isArray(vals)) return;
      const m = Math.min(vals.length, n);
      let d = "", pen = false;
      for (let i = 0; i < m; i++){
        const v = finiteNum(vals[i]);
        if (v === null){ pen = false; continue; }
        d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
        pen = true;
      }
      if (d) parts.push(`<path d="${d}" fill="none" stroke="${color}" stroke-width="${width}" opacity="${opacity || ".9"}"/>`);
    };
    seriesPath(ov.ema_fast, "#58a6ff", 1.6, ".9");
    seriesPath(ov.ema_mid, "#d29922", 1.7, ".95");
    seriesPath(ov.ema_slow, "#bc8cff", 1.7, ".9");
  }
  const stepPath = (points, color) => {
    if (!points || points.length < 2) return;
    const mapped = points.map(p => ({i: idxForTs(p.ts), p: finiteNum(p.price)}))
      .filter(p => p.p !== null);
    if (mapped.length < 2) return;
    let d = `M${x(mapped[0].i).toFixed(1)},${y(mapped[0].p).toFixed(1)}`;
    for (let k = 1; k < mapped.length; k++){
      const px = x(mapped[k].i).toFixed(1);
      d += ` L${px},${y(mapped[k - 1].p).toFixed(1)} L${px},${y(mapped[k].p).toFixed(1)}`;
    }
    const last = mapped[mapped.length - 1];
    d += ` L${x(exitI).toFixed(1)},${y(last.p).toFixed(1)}`;
    parts.push(`<path d="${d}" fill="none" stroke="${color}" stroke-width="1.8"/>`);
    for (let k = 1; k < mapped.length; k++){
      parts.push(`<circle cx="${x(mapped[k].i).toFixed(1)}" cy="${y(mapped[k].p).toFixed(1)}" r="3" fill="${color}" stroke="#0e1116" stroke-width="1"/>`);
    }
  };
  stepPath(targetPath, "#2dd4bf");
  stepPath(stopPath, "#ff9f43");
  const offScale = [];
  const hline = (price, color, dash, label) => {
    const p = finiteNum(price);
    if (p === null) return;
    if (p > pmax || p < pmin){
      offScale.push({label: label, price: p, color: color, above: p > pmax});
      return;
    }
    const yy = y(p);
    parts.push(`<line x1="${L}" y1="${yy.toFixed(1)}" x2="${W - R}" y2="${yy.toFixed(1)}" stroke="${color}" stroke-width="1.3" stroke-dasharray="${dash}" opacity=".9"/>`);
    parts.push(`<text x="${L + 4}" y="${(yy - 4).toFixed(1)}" fill="${color}" font-size="10.5" font-weight="700" stroke="#0e1116" stroke-width="3" paint-order="stroke">${esc(label)} ${fmtPrice(price)}</text>`);
  };
  const stopLabel = noFixedTarget ? "Emergency SL" : "SL";
  hline(t.initial_stop, "var(--bad)", "6 4", stopLabel);
  if (!noFixedTarget) hline(t.initial_target, "var(--ok)", "6 4", "TP");
  hline(t.entry_price, "var(--accent)", "2 4", "ENTRY");
  hline(t.exit_price, "var(--warn)", "2 4", "EXIT");
  const ex0 = Math.max(L, x(exitI) - step / 2);
  const ex1 = Math.min(W - R, x(exitI) + step / 2);
  parts.push(`<rect x="${ex0.toFixed(1)}" y="${T}" width="${Math.max(2, ex1 - ex0).toFixed(1)}" height="${plotH}" fill="rgba(210,153,34,.10)" stroke="var(--warn)" stroke-width="1" stroke-dasharray="3 3"/>`);
  const mark = (i, price, color, label, below) => {
    const p = finiteNum(price);
    if (p === null) return;
    const mx = x(i), my = y(p);
    parts.push(`<circle cx="${mx.toFixed(1)}" cy="${my.toFixed(1)}" r="5" fill="${color}" stroke="#0e1116" stroke-width="1.5"/>`);
    const anchor = i > n * 0.75 ? "end" : "start";
    const dx = anchor === "end" ? -8 : 8;
    const ty = below ? my + 16 : my - 9;
    parts.push(`<text x="${(mx + dx).toFixed(1)}" y="${ty.toFixed(1)}" fill="${color}" font-size="11.5" font-weight="700" text-anchor="${anchor}" stroke="#0e1116" stroke-width="3" paint-order="stroke">${esc(label)}</text>`);
  };
  mark(entryI, t.entry_price, "var(--accent)", "ENTRY " + fmtPrice(t.entry_price), false);
  const exitTag = t.exit_reason ? `${t.exit_reason} ` : "";
  mark(exitI, t.exit_price, "var(--warn)", `EXIT ${exitTag}${fmtPrice(t.exit_price)}`, true);
  if (noFixedTarget){
    parts.push(`<text x="${W - R - 4}" y="${T + 14}" fill="var(--dim)" font-size="10.5" font-weight="700" text-anchor="end" stroke="#0e1116" stroke-width="3" paint-order="stroke">No fixed TP — exit on opposing BX signal</text>`);
  }
  const offTop = offScale.filter(o => o.above);
  const offBot = offScale.filter(o => !o.above);
  offTop.forEach((o, k) => {
    parts.push(`<text x="${W - R - 4}" y="${T + 30 + k * 14}" fill="${o.color}" font-size="10.5" font-weight="700" text-anchor="end" stroke="#0e1116" stroke-width="3" paint-order="stroke">${esc(o.label)} ${fmtPrice(o.price)} above range</text>`);
  });
  offBot.forEach((o, k) => {
    parts.push(`<text x="${W - R - 4}" y="${T + plotH - 6 - k * 14}" fill="${o.color}" font-size="10.5" font-weight="700" text-anchor="end" stroke="#0e1116" stroke-width="3" paint-order="stroke">${esc(o.label)} ${fmtPrice(o.price)} below range</text>`);
  });
  for (let i = 0; i < n; i++){
    const hx = x(i) - step / 2;
    parts.push(`<rect x="${hx.toFixed(2)}" y="${T}" width="${step.toFixed(2)}" height="${plotH}" fill="transparent" class="tc-hit" data-i="${i}"/>`);
  }
  parts.push(`<line id="tc-cross" x1="0" y1="${T}" x2="0" y2="${T + plotH}" stroke="var(--dim)" stroke-dasharray="3 3" opacity="0"/>`);
  let bxHtml = "";
  if (ov && ov.bx){
    bxHtml = bxPanel(ov, n, pullbackI, confirmI);
  }
  return `<div class="trade-chart-wrap">
    <svg id="tc-chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">${parts.join("")}</svg>
    <div class="trade-chart-tip" id="tc-tip"></div>
  </div>${bxHtml}`;
}

function bxPanel(ov, n, pullbackI, confirmI){
  const bx = ov.bx || {};
  const W = 1000, H = 160, L = 10, R = 88, T = 12, B = 24;
  const plotW = W - L - R, plotH = H - T - B;
  const step = plotW / Math.max(1, n);
  const x = i => L + (i + 0.5) * step;
  const series = {
    short: Array.isArray(bx.short) ? bx.short : [],
    trend: Array.isArray(bx.trend) ? bx.trend : [],
    signal: Array.isArray(bx.signal) ? bx.signal : [],
  };
  const vals = [0];
  for (const arr of Object.values(series)){
    for (const v of arr){ const num = finiteNum(v); if (num !== null) vals.push(num); }
  }
  let min = Math.min(...vals), max = Math.max(...vals);
  if (!isFinite(min) || !isFinite(max) || max <= min){ min = -1; max = 1; }
  const pad = (max - min) * 0.12;
  min -= pad; max += pad;
  const y = v => T + (max - v) / (max - min) * plotH;
  const parts = [];
  for (const g of [min, 0, max]){
    const yy = y(g);
    const zero = g === 0;
    parts.push(`<line x1="${L}" y1="${yy.toFixed(1)}" x2="${W - R}" y2="${yy.toFixed(1)}" stroke="${zero ? "var(--dim)" : "var(--line)"}" stroke-dasharray="${zero ? "5 4" : "2 6"}" opacity="${zero ? ".85" : ".45"}"/>`);
    parts.push(`<text x="${W - R + 6}" y="${(yy + 4).toFixed(1)}" fill="var(--dim)" font-size="10.5" font-family="ui-monospace,monospace">${g.toFixed(1)}</text>`);
  }
  const markBand = (idx, color, label) => {
    if (idx === null || idx < 0 || idx >= n) return;
    const cx = x(idx);
    parts.push(`<line x1="${cx.toFixed(1)}" y1="${T}" x2="${cx.toFixed(1)}" y2="${T + plotH}" stroke="${color}" stroke-dasharray="3 4" opacity=".55"/>`);
  };
  markBand(pullbackI, "var(--warn)", "pullback");
  markBand(confirmI, "var(--accent)", "confirmation");
  const line = (arr, color, width, opacity) => {
    let d = "", pen = false;
    const m = Math.min(arr.length, n);
    for (let i = 0; i < m; i++){
      const v = finiteNum(arr[i]);
      if (v === null){ pen = false; continue; }
      d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    }
    if (d) parts.push(`<path d="${d}" fill="none" stroke="${color}" stroke-width="${width}" opacity="${opacity}"/>`);
  };
  line(series.short, "var(--accent)", 1, ".55");
  // Trend line: colour each segment by its recorded green/red state.
  const trend = series.trend;
  const tg = Array.isArray(bx.trend_green) ? bx.trend_green : [];
  const tr = Array.isArray(bx.trend_red) ? bx.trend_red : [];
  for (let i = 1; i < Math.min(trend.length, n); i++){
    const a = finiteNum(trend[i - 1]), b = finiteNum(trend[i]);
    if (a === null || b === null) continue;
    const col = tg[i] ? "var(--ok)" : (tr[i] ? "var(--bad)" : "var(--dim)");
    parts.push(`<line x1="${x(i - 1).toFixed(1)}" y1="${y(a).toFixed(1)}" x2="${x(i).toFixed(1)}" y2="${y(b).toFixed(1)}" stroke="${col}" stroke-width="1.7"/>`);
  }
  line(series.signal, "#f0f6fc", 1.6, ".95");
  const bull = Array.isArray(bx.bull_signal) ? bx.bull_signal : [];
  const bear = Array.isArray(bx.bear_signal) ? bx.bear_signal : [];
  for (let i = 0; i < Math.min(series.signal.length, n); i++){
    const v = finiteNum(series.signal[i]);
    if (v === null) continue;
    const cy = y(v), cx = x(i);
    if (bull[i]){
      parts.push(`<path d="M${cx.toFixed(1)},${(cy - 7).toFixed(1)} l4,8 l-8,0 z" fill="var(--ok)" stroke="#0e1116" stroke-width=".8"/>`);
    } else if (bear[i]){
      parts.push(`<path d="M${cx.toFixed(1)},${(cy + 7).toFixed(1)} l4,-8 l-8,0 z" fill="var(--bad)" stroke="#0e1116" stroke-width=".8"/>`);
    }
  }
  const label = ov.indicator_label || "BX Trender Approximation";
  const title = `<div class="bx-panel-title"><strong>${esc(label)}</strong> — short oscillator (blue), trend line (green/red vs zero), T3 signal (white), bull/bear shift markers (▲/▼). <span class="muted">Not a verified TradingView reproduction.</span></div>`;
  const svg = `<svg class="bx-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">${parts.join("")}</svg>`;
  return title + svg;
}

function wireTradeChartHover(){
  const svg = document.getElementById("tc-chart");
  const tip = document.getElementById("tc-tip");
  const cross = document.getElementById("tc-cross");
  if (!svg || !tip) return;
  const hits = [...svg.querySelectorAll(".tc-hit")];
  if (!hits.length) return;
  const vb = svg.viewBox.baseVal;
  const vbW = (vb && vb.width) || 1000;
  const show = (hit) => {
    const i = Number(hit.dataset.i);
    const c = tradeView.candles && tradeView.candles[i];
    if (!c) return;
    const cx = Number(hit.getAttribute("x")) + Number(hit.getAttribute("width")) / 2;
    if (cross){ cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("opacity", "1"); }
    const rect = svg.getBoundingClientRect();
    const px = (cx / vbW) * rect.width;
    tip.innerHTML = `<div><strong>${esc(c.time)}</strong></div>
      <div>O ${fmtPrice(c.open)} H ${fmtPrice(c.high)}</div>
      <div>L ${fmtPrice(c.low)} C ${fmtPrice(c.close)}</div>
      <div class="muted">vol ${fmtVol(c.volume)}</div>`;
    tip.style.left = Math.max(95, Math.min(rect.width - 95, px)) + "px";
    tip.style.top = "10px";
    tip.classList.add("on");
  };
  const hide = () => {
    tip.classList.remove("on");
    if (cross) cross.setAttribute("opacity", "0");
  };
  hits.forEach(hit => {
    hit.addEventListener("mouseenter", () => show(hit));
    hit.addEventListener("mousemove", () => show(hit));
  });
  svg.addEventListener("mouseleave", hide);
}

function renderTradeModal(data, pos, total){
  const body = document.getElementById("tm-body");
  if (!body) return;
  tradeView.candles = data.candles || [];
  const t = data.trade;
  const chart = tradeSvg(data);
  const details = tradeDetailsHtml(t, data);
  const hasTarget = t.has_fixed_target !== false && finiteNum(t.initial_target) !== null;
  const ov = data.overlays || null;
  const legend = [
    '<span><i style="background:var(--accent)"></i>Entry</span>',
    '<span><i style="background:var(--warn)"></i>Exit</span>',
    `<span><i style="background:var(--bad)"></i>${hasTarget ? "Initial SL" : "Emergency SL"}</span>`,
    hasTarget ? '<span><i style="background:var(--ok)"></i>Initial TP</span>' : "",
    '<span><i style="background:#ff9f43"></i>Trailing stop path</span>',
    '<span><i style="background:#2dd4bf"></i>Target changes</span>',
    '<span><i style="background:rgba(88,166,255,.35)"></i>Held candles</span>',
    ov ? '<span><i style="background:#58a6ff"></i>EMA 21</span>' : "",
    ov ? '<span><i style="background:#d29922"></i>EMA 89</span>' : "",
    ov ? '<span><i style="background:#bc8cff"></i>EMA 200</span>' : "",
    ov ? '<span><i style="background:var(--warn)"></i>EMA 89 pullback</span>' : "",
    ov ? '<span><i style="background:var(--accent)"></i>Confirmation candle</span>' : "",
  ].filter(Boolean).join("");
  body.innerHTML = `<div class="trade-layout">
    <div class="trade-chart-panel">
      ${chart}
      <div class="trade-legend">${legend}</div>
    </div>
    <div class="trade-details-panel">${details}</div>
  </div>`;
  wireTradeChartHover();
}

function wireModalControls(){
  const modal = document.getElementById("trade-modal");
  const close = document.getElementById("tm-close");
  const prev = document.getElementById("tm-prev");
  const next = document.getElementById("tm-next");
  if (close) close.addEventListener("click", closeTrade);
  if (prev) prev.addEventListener("click", () => showTrade(tradeView.pos - 1));
  if (next) next.addEventListener("click", () => showTrade(tradeView.pos + 1));
  if (modal) modal.addEventListener("click", ev => { if (ev.target === modal) closeTrade(); });
  document.addEventListener("keydown", ev => {
    if (!modal || modal.hidden) return;
    if (ev.key === "Escape") closeTrade();
    else if (ev.key === "ArrowLeft") showTrade(tradeView.pos - 1);
    else if (ev.key === "ArrowRight") showTrade(tradeView.pos + 1);
  });
}

window.addEventListener("DOMContentLoaded", () => {
  // render() calls wireEvents(), so listeners are attached there and survive
  // every subsequent re-render (the download poller re-renders).
  wireModalControls();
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
