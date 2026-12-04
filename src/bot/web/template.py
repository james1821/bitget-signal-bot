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

function sparkline(points){
  if (!points || points.length < 2) return "";
  const w = 1000, h = 120, min = Math.min(...points, 0), max = Math.max(...points, 0);
  const span = (max - min) || 1;
  const x = i => (i / (points.length - 1)) * w;
  const y = v => h - ((v - min) / span) * (h - 12) - 6;
  const path = points.map((v,i) => `${i?"L":"M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const zero = y(0).toFixed(1);
  const last = points[points.length-1];
  const colour = last >= 0 ? "var(--ok)" : "var(--bad)";
  return `<svg class="chart" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
    <line x1="0" y1="${zero}" x2="${w}" y2="${zero}" stroke="var(--line)" stroke-dasharray="4 4"/>
    <path d="${path}" fill="none" stroke="${colour}" stroke-width="2" vector-effect="non-scaling-stroke"/>
  </svg>`;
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
}

window.addEventListener("DOMContentLoaded", () => {
  render(JSON.parse(document.getElementById("initial-state").textContent));
  document.getElementById("refresh").addEventListener("click", async () => {
    const r = await fetch("/api/state", {cache:"no-store"});
    if (r.ok) render(await r.json());
  });
});
</script>
</body>
</html>
"""


def render(state: dict[str, Any]) -> str:
    # json.dumps + "</" escaping so a symbol containing "</script>" cannot break
    # out of the JSON island.
    payload = json.dumps(state, default=str).replace("</", "<\\/")
    return PAGE.replace("__STATE__", payload)
