"""
Builds the CX Pulse dashboards into docs/ (ready for GitHub Pages).

    docs/index.html        overview and links
    docs/drivers.html      Part 1: what drives CSAT
    docs/survey-gap.html   Part 2: filling the survey gap
    docs/branches.html     Part 3: comparing branches fairly

Every number is recalculated from data/cx_pulse_customers.csv with the same
models as the notebooks, so the dashboards and notebooks always agree.
Each page is self-contained: no external scripts, fonts or images.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "docs"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. The analysis (same as the notebooks)
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA / "cx_pulse_customers.csv")
surveyed = df[df["responded_survey"] == 1].copy()
not_surveyed = df[df["responded_survey"] == 0].copy()
true_recipe = json.loads((DATA / "true_effects.json").read_text())
true_quality = json.loads((DATA / "true_branch_quality.json").read_text())

CHANNEL_NAMES = {
    "C(channel, Treatment('Branch'))[T.App]": "channel_App",
    "C(channel, Treatment('Branch'))[T.Call Centre]": "channel_Call Centre",
}
DRIVER_LABELS = {
    "had_complaint": "Raised a complaint",
    "contacts_to_resolve": "Each extra contact needed",
    "channel_Call Centre": "Call Centre (vs Branch)",
    "wait_time_min": "Each extra minute waiting",
    "resolution_time_hrs": "Each extra hour to resolve",
    "products_held": "Each product held",
    "age": "Each year of age",
    "tenure_years": "Each year with the bank",
    "channel_App": "App (vs Branch)",
    "staff_courtesy": "Each courtesy point (1–5)",
}

full_formula = (
    "csat ~ wait_time_min + resolution_time_hrs + contacts_to_resolve + staff_courtesy"
    " + had_complaint + tenure_years + age + products_held"
    " + C(channel, Treatment('Branch'))"
)
recipe_formula = (
    "csat ~ wait_time_min + resolution_time_hrs + contacts_to_resolve + staff_courtesy"
    " + had_complaint + tenure_years + C(channel, Treatment('Branch'))"
)

# Part 1 -------------------------------------------------------------------
m1 = smf.ols(full_formula, data=surveyed).fit()
effects = m1.params.rename(index=CHANNEL_NAMES).drop("Intercept")
pvals = m1.pvalues.rename(index=CHANNEL_NAMES).drop("Intercept")
order = effects.sort_values().index

drivers_rows = [
    {"key": k, "label": DRIVER_LABELS[k], "value": round(float(effects[k]), 3),
     "p": float(pvals[k]), "real": bool(pvals[k] < 0.05)}
    for k in order
]
b1 = effects
what_if = sorted([
    ("Prevent a complaint", -1 * b1["had_complaint"]),
    ("Raise courtesy by 1 point", 1 * b1["staff_courtesy"]),
    ("Resolve 1 contact sooner", -1 * b1["contacts_to_resolve"]),
    ("Resolve 8 hours faster", -8 * b1["resolution_time_hrs"]),
    ("Cut wait by 5 minutes", -5 * b1["wait_time_min"]),
], key=lambda r: -r[1])
check_rows = [
    {"label": DRIVER_LABELS[k], "a": round(float(effects[k]), 3), "b": float(true_recipe[k])}
    for k in order
]

# Part 2 -------------------------------------------------------------------
m2 = smf.ols(recipe_formula, data=surveyed).fit()
not_surveyed["pulse"] = m2.predict(not_surveyed)
miss = not_surveyed["csat"] - not_surveyed["pulse"]
typical_miss_2 = float(np.sqrt((miss ** 2).mean()))
flagged = not_surveyed[not_surveyed["pulse"] < 5]
flag_true_share = float((flagged["csat"] < 5).mean())

bands = pd.cut(not_surveyed["pulse"], bins=[-np.inf, 5, 6, 7, 8, np.inf],
               labels=["Under 5", "5–6", "6–7", "7–8", "8 and up"])
left_by_band = not_surveyed.groupby(bands, observed=True).agg(
    customers=("churned_6m", "size"), left=("churned_6m", "mean"))
avg_left = float(not_surveyed["churned_6m"].mean())

scatter_pts = not_surveyed.sample(900, random_state=7)[["csat", "pulse"]].round(2).values.tolist()

b2 = m2.params
example = not_surveyed.iloc[0]
channel_effect = {"App": b2["C(channel, Treatment('Branch'))[T.App]"],
                  "Call Centre": b2["C(channel, Treatment('Branch'))[T.Call Centre]"],
                  "Branch": 0.0}[example["channel"]]
example_rows = [
    ("Starting score", "", "", b2["Intercept"]),
    ("Minutes waited", example["wait_time_min"], b2["wait_time_min"], b2["wait_time_min"] * example["wait_time_min"]),
    ("Hours to resolve", example["resolution_time_hrs"], b2["resolution_time_hrs"],
     b2["resolution_time_hrs"] * example["resolution_time_hrs"]),
    ("Contacts needed", example["contacts_to_resolve"], b2["contacts_to_resolve"],
     b2["contacts_to_resolve"] * example["contacts_to_resolve"]),
    ("Staff courtesy (1–5)", example["staff_courtesy"], b2["staff_courtesy"],
     b2["staff_courtesy"] * example["staff_courtesy"]),
    ("Complaint (1 = yes)", example["had_complaint"], b2["had_complaint"],
     b2["had_complaint"] * example["had_complaint"]),
    ("Years with the bank", example["tenure_years"], b2["tenure_years"],
     b2["tenure_years"] * example["tenure_years"]),
    (f"Channel: {example['channel']}", "", "", channel_effect),
]
example_total = sum(r[3] for r in example_rows)

# Part 3 -------------------------------------------------------------------
surveyed["expected"] = m2.predict(surveyed)
surveyed["difference"] = surveyed["csat"] - surveyed["expected"]
typical_miss_3 = float(surveyed["difference"].std())

raw = surveyed.groupby("branch")["csat"].mean().sort_values(ascending=False)
case_mix = surveyed.groupby("branch").agg(
    wait=("wait_time_min", "mean"), contacts=("contacts_to_resolve", "mean"),
    fix=("resolution_time_hrs", "mean"), complaints=("had_complaint", "mean")).loc[raw.index]
fair = surveyed.groupby("branch").agg(answers=("difference", "size"), actual=("csat", "mean"),
                                      expected=("expected", "mean"), difference=("difference", "mean"))
fair["margin"] = 2 * typical_miss_3 / np.sqrt(fair["answers"])
fair["verdict"] = np.select([fair["difference"] > fair["margin"], fair["difference"] < -fair["margin"]],
                            ["Better than expected", "Worse than expected"], "About as expected")
fair = fair.sort_values("difference", ascending=False)
usual_rank = raw.rank(ascending=False).astype(int)
fair_rank = fair["difference"].rank(ascending=False).astype(int)
avg_margin = float(fair["margin"].mean())
movers = (usual_rank - fair_rank).sort_values()
biggest_fall, biggest_rise = movers.index[0], movers.index[-1]

# ---------------------------------------------------------------------------
# 2. Formatting helpers
# ---------------------------------------------------------------------------
def esc(x) -> str:
    return html.escape(str(x))


def signed(x: float, dp: int = 2) -> str:
    if round(x, dp) == 0:
        return f"{0:.{dp}f}"
    return f"{x:+.{dp}f}".replace("-", "−")


def pct(x: float) -> str:
    return f"{x:.0%}"


def table(headers: list[str], rows: list[list], numeric_from: int = 1) -> str:
    head = "".join(f"<th{' class=num' if i >= numeric_from else ''}>{esc(h)}</th>" for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(f"<td{' class=num' if i >= numeric_from else ''}>{esc(c)}</td>" for i, c in enumerate(r)) + "</tr>"
        for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def details(rows_html: str, summary: str = "Show the numbers") -> str:
    return f'<details class="numbers"><summary>{esc(summary)}</summary>{rows_html}</details>'


def tile(label: str, value: str, note: str = "") -> str:
    note_html = f'<div class="tile-note">{esc(note)}</div>' if note else ""
    return f'<div class="tile"><div class="tile-label">{esc(label)}</div><div class="tile-value">{esc(value)}</div>{note_html}</div>'


def chart_card(title: str, subtitle: str, chart_id: str, read: str, means: str, extra: str = "") -> str:
    return f"""
<section class="card">
  <h2>{esc(title)}</h2>
  <p class="sub">{esc(subtitle)}</p>
  <div class="chart" id="{chart_id}" role="img" aria-label="{esc(title)}"></div>
  {extra}
  <div class="explain">
    <div><h3>What this shows</h3><p>{read}</p></div>
    <div><h3>What it means for the bank</h3><p>{means}</p></div>
  </div>
</section>"""


# ---------------------------------------------------------------------------
# 3. Shared page shell: styles and the small chart library
# ---------------------------------------------------------------------------
CSS = """
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10);
  --s1: #2a78d6; --s2: #eb6834; --neg: #e34948; --neutral: #c3c2b7; --band: rgba(137,135,129,0.14);
  --accent-ink: #1c5cab;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
    --s1: #3987e5; --s2: #d95926; --neg: #e66767; --neutral: #5a5955; --band: rgba(195,194,183,0.12);
    --accent-ink: #86b6ef;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
  --s1: #3987e5; --s2: #d95926; --neg: #e66767; --neutral: #5a5955; --band: rgba(195,194,183,0.12);
  --accent-ink: #86b6ef;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
       font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
.wrap { max-width: 1040px; margin: 0 auto; padding: 24px 16px 64px; }
nav { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 14px; margin-bottom: 28px; }
nav a { color: var(--ink-2); text-decoration: none; padding: 2px 0; border-bottom: 2px solid transparent; }
nav a:hover { color: var(--ink); }
nav a[aria-current="page"] { color: var(--ink); border-bottom-color: var(--s1); font-weight: 600; }
.eyebrow { color: var(--ink-2); font-size: 13px; letter-spacing: .04em; text-transform: uppercase; margin: 0 0 6px; }
h1 { font-size: 32px; line-height: 1.2; margin: 0 0 12px; }
h2 { font-size: 19px; margin: 0 0 4px; }
h3 { font-size: 14px; margin: 0 0 4px; color: var(--ink); }
p { margin: 0 0 10px; }
.lede { font-size: 17px; color: var(--ink-2); max-width: 760px; margin-bottom: 24px; }
.sub { color: var(--ink-2); font-size: 14px; margin-bottom: 14px; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
        padding: 20px; margin: 0 0 20px; }
.intro { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 20px; }
.intro p { color: var(--ink-2); font-size: 14.5px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin: 0 0 20px; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
.tile-label { color: var(--ink-2); font-size: 13.5px; }
.tile-value { font-size: 30px; font-weight: 600; line-height: 1.25; margin-top: 4px; }
.tile-note { color: var(--muted); font-size: 13px; margin-top: 2px; }
.chart { width: 100%; position: relative; }
.chart svg { display: block; width: 100%; height: auto; overflow: visible; }
.chart text { font: 12.5px system-ui, -apple-system, "Segoe UI", sans-serif; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13px; color: var(--ink-2); margin: 0 0 8px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.key-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.key-bar { width: 14px; height: 10px; border-radius: 2px; display: inline-block; }
.key-line { width: 16px; height: 2px; display: inline-block; }
.explain { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px;
           border-top: 1px solid var(--grid); margin-top: 16px; padding-top: 14px; }
.explain p { color: var(--ink-2); font-size: 14px; margin: 0; }
details.numbers { margin-top: 12px; font-size: 13.5px; }
details.numbers summary { cursor: pointer; color: var(--accent-ink); }
.table-scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; margin-top: 8px; font-size: 13.5px; }
th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--grid); }
th { color: var(--ink-2); font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.findings ol { margin: 0; padding-left: 20px; }
.findings li { margin-bottom: 8px; }
.caveat { border-left: 3px solid var(--axis); padding-left: 12px; color: var(--ink-2); font-size: 14px; }
.next { display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; font-size: 14px; }
.next a { color: var(--accent-ink); }
.cards3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; margin-bottom: 20px; }
.cards3 a.card { display: block; color: inherit; text-decoration: none; margin: 0; }
.cards3 a.card:hover { border-color: var(--s1); }
.cards3 .num-label { color: var(--accent-ink); font-weight: 600; font-size: 13px; }
.big-finding { font-size: 22px; font-weight: 600; margin: 8px 0; }
.tooltip { position: fixed; pointer-events: none; z-index: 10; background: var(--surface); color: var(--ink);
           border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 13px;
           box-shadow: 0 4px 16px rgba(0,0,0,0.12); max-width: 260px; display: none; }
.tooltip .tv { font-weight: 600; font-size: 14px; }
.tooltip .tl { color: var(--ink-2); }
.tooltip .row { display: flex; align-items: center; gap: 6px; }
.hit { fill: transparent; cursor: default; outline: none; }
.hit:hover + .mark, .hit:focus + .mark { opacity: .8; }
.hit:focus-visible { stroke: var(--ink); stroke-width: 1; }
footer { color: var(--muted); font-size: 13px; margin-top: 32px; }
@media (max-width: 560px) { h1 { font-size: 26px; } .tile-value { font-size: 26px; } .card { padding: 16px 12px; } }
"""

JS = r"""
const NS = "http://www.w3.org/2000/svg";
const DATA = JSON.parse(document.getElementById("data").textContent);
const tip = document.createElement("div"); tip.className = "tooltip"; document.body.appendChild(tip);

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function txt(parent, x, y, s, attrs = {}) {
  const t = el("text", Object.assign({ x, y, fill: "var(--ink-2)" }, attrs), parent);
  t.textContent = s; return t;
}
function showTip(evt, lines) {
  tip.replaceChildren();
  for (const l of lines) {
    const row = document.createElement("div"); row.className = "row";
    if (l.color) { const k = document.createElement("span"); k.className = "key-line"; k.style.background = l.color; row.appendChild(k); }
    if (l.value !== undefined) { const v = document.createElement("span"); v.className = "tv"; v.textContent = l.value; row.appendChild(v); }
    if (l.label) { const s = document.createElement("span"); s.className = "tl"; s.textContent = l.label; row.appendChild(s); }
    tip.appendChild(row);
  }
  tip.style.display = "block";
  let x, y;
  if (evt.type === "focus") { const r = evt.target.getBoundingClientRect(); x = r.left + r.width / 2; y = r.top; }
  else { x = evt.clientX; y = evt.clientY; }
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(Math.max(8, x + 14), window.innerWidth - w - 8) + "px";
  tip.style.top = Math.max(8, y - h - 12) + "px";
}
function hideTip() { tip.style.display = "none"; }
function bindTip(node, lines) {
  node.setAttribute("tabindex", "0");
  node.addEventListener("pointermove", e => showTip(e, lines));
  node.addEventListener("pointerleave", hideTip);
  node.addEventListener("focus", e => showTip(e, lines));
  node.addEventListener("blur", hideTip);
}
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const err = step0 / mag, step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
const fmtSigned = (v, dp = 2) => {
  if (Math.abs(v) < 0.5 * Math.pow(10, -dp)) return (0).toFixed(dp);
  return (v > 0 ? "+" : "−") + Math.abs(v).toFixed(dp);
};
const fmtPct = v => Math.round(v * 100) + "%";
// Horizontal bar whose data end is rounded and baseline end is square
function barPath(x0, x1, y, h, r = 4) {
  const left = Math.min(x0, x1), right = Math.max(x0, x1), w = right - left;
  r = Math.min(r, w / 2, h / 2);
  if (x1 >= x0) return `M${left},${y}H${right - r}Q${right},${y} ${right},${y + r}V${y + h - r}Q${right},${y + h} ${right - r},${y + h}H${left}Z`;
  return `M${right},${y}H${left + r}Q${left},${y} ${left},${y + r}V${y + h - r}Q${left},${y + h} ${left + r},${y + h}H${right}Z`;
}
function colPath(x, y0, y1, w, r = 4) {
  const top = Math.min(y0, y1), h = Math.abs(y1 - y0); r = Math.min(r, w / 2, h);
  return `M${x},${y0}V${top + r}Q${x},${top} ${x + r},${top}H${x + w - r}Q${x + w},${top} ${x + w},${top + r}V${y0}Z`;
}
function axisX(svg, x, ticks, y0, y1, fmt) {
  for (const t of ticks) {
    el("line", { x1: x(t), x2: x(t), y1: y0, y2: y1, stroke: t === 0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1 }, svg);
    txt(svg, x(t), y1 + 16, fmt(t), { "text-anchor": "middle", fill: "var(--muted)", "font-variant-numeric": "tabular-nums" });
  }
}

// ---- Horizontal bars (can be negative). rows: {label, value, color, tip:[...]}
function hbar(id, cfg) {
  const root = document.getElementById(id);
  function draw() {
    root.replaceChildren();
    const W = root.clientWidth, narrow = W < 560;
    // On narrow screens the row name sits above its bar, so the bars get the full width
    const labelW = narrow ? 0 : 210, rowH = narrow ? 46 : 34, barH = 16, top = cfg.band ? 22 : 6;
    const barOffset = narrow ? 22 : (rowH - barH) / 2;
    const H = top + cfg.rows.length * rowH + 28;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H }, root);
    const vals = cfg.rows.map(r => r.value).concat([0], cfg.band ? cfg.band : []);
    let lo = Math.min(...vals), hi = Math.max(...vals); const pad = (hi - lo) * 0.03;
    lo = lo < 0 ? lo - pad : 0; hi = hi > 0 ? hi + pad : 0;
    // Fixed room for value labels beyond the bar ends, so they never collide with row names
    const room = narrow ? 44 : 52;
    const x0 = labelW + 10 + (lo < 0 ? room : 0), x1 = W - 8 - (hi > 0 ? (cfg.rightRoom || room) : 0);
    const x = v => x0 + (v - lo) / (hi - lo) * (x1 - x0);
    const yEnd = top + cfg.rows.length * rowH;
    axisX(svg, x, niceTicks(lo, hi, narrow ? 4 : 6), top, yEnd, cfg.tickFmt || (v => v));
    if (cfg.band) {
      el("rect", { x: x(cfg.band[0]), y: top, width: x(cfg.band[1]) - x(cfg.band[0]), height: yEnd - top, fill: "var(--band)" }, svg);
      txt(svg, (x(cfg.band[0]) + x(cfg.band[1])) / 2, top - 8, cfg.bandLabel || "",
          { "text-anchor": "middle", fill: "var(--muted)", "font-size": 11.5 });
    }
    cfg.rows.forEach((r, i) => {
      const y = top + i * rowH + barOffset;
      if (narrow) txt(svg, 0, top + i * rowH + 15, r.label, { fill: "var(--ink)" });
      else txt(svg, labelW, y + barH / 2 + 4, r.label, { "text-anchor": "end", fill: "var(--ink)" });
      const g = el("g", {}, svg);
      const hit = el("rect", { class: "hit", x: 0, y: top + i * rowH, width: W, height: rowH }, g);
      el("path", { class: "mark", d: barPath(x(0), x(r.value), y, barH), style: `fill:${r.color}` }, g);
      const right = r.value >= 0;
      txt(g, x(r.value) + (right ? 6 : -6), y + barH / 2 + 4, r.display || cfg.fmt(r.value),
          { "text-anchor": right ? "start" : "end", fill: "var(--ink)", "font-weight": 600 });
      bindTip(hit, r.tip || [{ value: cfg.fmt(r.value), label: r.label }]);
    });
    el("line", { x1: x(0), x2: x(0), y1: top, y2: yEnd, stroke: "var(--axis)", "stroke-width": 1 }, svg);
  }
  draw(); new ResizeObserver(draw).observe(root);
}

// ---- Dot plot. rows: {label, values:[...]}, series: [{name, color}]
function dotplot(id, cfg) {
  const root = document.getElementById(id);
  function draw() {
    root.replaceChildren();
    if (cfg.series.length > 1) {
      const lg = document.createElement("div"); lg.className = "legend";
      for (const s of cfg.series) {
        const sp = document.createElement("span"), k = document.createElement("span");
        k.className = "key-dot";
        if (cfg.series.indexOf(s) === 0) k.style.background = s.color;
        else { k.style.border = `2.5px solid ${s.color}`; k.style.width = k.style.height = "12px"; }
        sp.appendChild(k);
        sp.appendChild(document.createTextNode(s.name)); lg.appendChild(sp);
      }
      root.appendChild(lg);
    }
    const W = root.clientWidth, narrow = W < 560;
    const labelW = narrow ? Math.min(150, W * 0.42) : 210, rowH = 30, top = 6;
    const H = top + cfg.rows.length * rowH + 28;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H }, root);
    const all = cfg.rows.flatMap(r => r.values).concat(cfg.domain || []);
    let lo = Math.min(...all), hi = Math.max(...all); const pad = (hi - lo) * 0.08;
    lo = cfg.domain ? cfg.domain[0] : lo - pad; hi = cfg.domain ? cfg.domain[1] : hi + pad;
    const x0 = labelW + 12, x1 = W - 16, x = v => x0 + (v - lo) / (hi - lo) * (x1 - x0);
    const yEnd = top + cfg.rows.length * rowH;
    axisX(svg, x, niceTicks(lo, hi, narrow ? 4 : 6), top, yEnd, cfg.tickFmt || (v => v));
    cfg.rows.forEach((r, i) => {
      const cy = top + i * rowH + rowH / 2;
      txt(svg, labelW, cy + 4, r.label, { "text-anchor": "end", fill: "var(--ink)" });
      const g = el("g", {}, svg);
      const hit = el("rect", { class: "hit", x: 0, y: top + i * rowH, width: W, height: rowH }, g);
      if (r.values.length > 1)
        el("line", { x1: x(Math.min(...r.values)), x2: x(Math.max(...r.values)), y1: cy, y2: cy, stroke: "var(--axis)", "stroke-width": 2 }, g);
      // Later series are drawn as hollow rings so an overlapping earlier dot stays visible
      r.values.forEach((v, j) => j === 0
        ? el("circle", { cx: x(v), cy, r: 5.5, style: `fill:${cfg.series[j].color}`, stroke: "var(--surface)", "stroke-width": 2 }, g)
        : el("circle", { cx: x(v), cy, r: 6, fill: "none", style: `stroke:${cfg.series[j].color}`, "stroke-width": 2.5 }, g));
      if (cfg.labelValue) txt(g, x(Math.max(...r.values)) + 12, cy + 4, cfg.fmt(r.values[0]), { fill: "var(--ink)", "font-weight": 600 });
      bindTip(hit, [{ label: r.label }].concat(r.values.map((v, j) => ({ color: cfg.series[j].color, value: cfg.fmt(v), label: cfg.series[j].name }))));
    });
  }
  draw(); new ResizeObserver(draw).observe(root);
}

// ---- Columns with an optional reference line. rows: {label, value, note}
function columns(id, cfg) {
  const root = document.getElementById(id);
  function draw() {
    root.replaceChildren();
    const W = root.clientWidth, H = 260, left = 44, right = 12, top = 22, bottom = 34;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H }, root);
    const hi = Math.max(...cfg.rows.map(r => r.value), cfg.ref ? cfg.ref.value : 0) * 1.15;
    const y = v => top + (1 - v / hi) * (H - top - bottom);
    for (const t of niceTicks(0, hi, 4)) {
      el("line", { x1: left, x2: W - right, y1: y(t), y2: y(t), stroke: t === 0 ? "var(--axis)" : "var(--grid)" }, svg);
      txt(svg, left - 8, y(t) + 4, cfg.tickFmt(t), { "text-anchor": "end", fill: "var(--muted)" });
    }
    const band = (W - left - right) / cfg.rows.length, bw = Math.min(24, band * 0.5);
    cfg.rows.forEach((r, i) => {
      const cx = left + band * i + band / 2;
      const g = el("g", {}, svg);
      const hit = el("rect", { class: "hit", x: cx - band / 2, y: top, width: band, height: H - top - bottom }, g);
      el("path", { class: "mark", d: colPath(cx - bw / 2, y(0), y(r.value), bw), style: `fill:${cfg.color}` }, g);
      txt(g, cx, y(r.value) - 7, cfg.fmt(r.value), { "text-anchor": "middle", fill: "var(--ink)", "font-weight": 600 });
      txt(svg, cx, H - bottom + 18, r.label, { "text-anchor": "middle", fill: "var(--ink-2)" });
      bindTip(hit, [{ value: cfg.fmt(r.value), label: r.note || r.label }]);
    });
    if (cfg.ref) {
      el("line", { x1: left, x2: W - right, y1: y(cfg.ref.value), y2: y(cfg.ref.value), stroke: "var(--ink-2)", "stroke-width": 1.5 }, svg);
      txt(svg, W - right, y(cfg.ref.value) - 6, cfg.ref.label, { "text-anchor": "end", fill: "var(--ink-2)" });
    }
  }
  draw(); new ResizeObserver(draw).observe(root);
}

// ---- Scatter with a y = x reference line and nearest-point hover
function scatter(id, cfg) {
  const root = document.getElementById(id);
  function draw() {
    root.replaceChildren();
    const W = root.clientWidth, H = Math.min(420, Math.max(300, W * 0.62)), left = 44, right = 14, top = 10, bottom = 42;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H }, root);
    const [lo, hi] = cfg.domain;
    const x = v => left + (v - lo) / (hi - lo) * (W - left - right), y = v => top + (1 - (v - lo) / (hi - lo)) * (H - top - bottom);
    for (const t of niceTicks(lo, hi, 5)) {
      el("line", { x1: left, x2: W - right, y1: y(t), y2: y(t), stroke: "var(--grid)" }, svg);
      el("line", { x1: x(t), x2: x(t), y1: top, y2: H - bottom, stroke: "var(--grid)" }, svg);
      txt(svg, left - 8, y(t) + 4, t, { "text-anchor": "end", fill: "var(--muted)" });
      txt(svg, x(t), H - bottom + 16, t, { "text-anchor": "middle", fill: "var(--muted)" });
    }
    txt(svg, (left + W - right) / 2, H - 6, cfg.xLabel, { "text-anchor": "middle", fill: "var(--ink-2)" });
    txt(svg, left + 4, top + 12, cfg.yLabel, { fill: "var(--ink-2)" });
    const g = el("g", {}, svg);
    for (const [a, b] of cfg.points) el("circle", { cx: x(a), cy: y(b), r: 4, style: "fill:var(--s1)", "fill-opacity": 0.35 }, g);
    el("line", { x1: x(lo), y1: y(lo), x2: x(hi), y2: y(hi), stroke: "var(--s2)", "stroke-width": 2 }, svg);
    txt(svg, x(hi * 0.97), y(hi * 0.97) + 18, "perfect estimate", { "text-anchor": "end", fill: "var(--ink-2)" });
    const focus = el("circle", { r: 6, fill: "none", stroke: "var(--ink)", "stroke-width": 2, visibility: "hidden" }, svg);
    const hit = el("rect", { class: "hit", x: left, y: top, width: W - left - right, height: H - top - bottom }, svg);
    hit.addEventListener("pointermove", e => {
      const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * W / r.width, py = (e.clientY - r.top) * H / r.height;
      let best = null, bd = 24 * 24;
      for (const p of cfg.points) { const d = (x(p[0]) - px) ** 2 + (y(p[1]) - py) ** 2; if (d < bd) { bd = d; best = p; } }
      if (!best) { focus.setAttribute("visibility", "hidden"); hideTip(); return; }
      focus.setAttribute("cx", x(best[0])); focus.setAttribute("cy", y(best[1])); focus.setAttribute("visibility", "visible");
      showTip(e, [{ value: best[1].toFixed(1), label: "estimated CSAT" }, { value: best[0].toFixed(1), label: "real CSAT" }]);
    });
    hit.addEventListener("pointerleave", () => { focus.setAttribute("visibility", "hidden"); hideTip(); });
  }
  draw(); new ResizeObserver(draw).observe(root);
}

// ---- Slope chart: rank on the left vs rank on the right. rows: {label, left, right, color}
function slope(id, cfg) {
  const root = document.getElementById(id);
  function draw() {
    root.replaceChildren();
    const lg = document.createElement("div"); lg.className = "legend";
    for (const s of cfg.legend) {
      const sp = document.createElement("span"), k = document.createElement("span");
      k.className = "key-line"; k.style.background = s.color; sp.appendChild(k);
      sp.appendChild(document.createTextNode(s.name)); lg.appendChild(sp);
    }
    root.appendChild(lg);
    const W = root.clientWidth, n = cfg.rows.length, rowH = 30, top = 28, H = top + n * rowH;
    const labW = Math.min(130, W * 0.3), xl = labW + 10, xr = W - labW - 10;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H }, root);
    const y = r => top + (r - 0.5) * rowH;
    txt(svg, xl, 14, cfg.leftTitle, { "text-anchor": "middle", fill: "var(--ink-2)", "font-weight": 600 });
    txt(svg, xr, 14, cfg.rightTitle, { "text-anchor": "middle", fill: "var(--ink-2)", "font-weight": 600 });
    const sorted = [...cfg.rows].sort((a, b) => (a.color === "var(--neutral)") - (b.color === "var(--neutral)")).reverse();
    for (const r of sorted) {
      const g = el("g", {}, svg);
      el("line", { x1: xl, y1: y(r.left), x2: xr, y2: y(r.right), stroke: r.color, "stroke-width": 2, "stroke-linecap": "round" }, g);
      for (const [cx, cy] of [[xl, y(r.left)], [xr, y(r.right)]])
        el("circle", { cx, cy, r: 5, style: `fill:${r.color}`, stroke: "var(--surface)", "stroke-width": 2 }, g);
      const ink = r.color === "var(--neutral)" ? "var(--ink-2)" : "var(--ink)";
      txt(g, xl - 12, y(r.left) + 4, `${r.left}. ${r.label}`, { "text-anchor": "end", fill: ink });
      txt(g, xr + 12, y(r.right) + 4, `${r.right}. ${r.label}`, { fill: ink });
      const hitLine = el("line", { class: "hit", x1: xl, y1: y(r.left), x2: xr, y2: y(r.right), stroke: "transparent", "stroke-width": 18 }, g);
      g.insertBefore(hitLine, g.firstChild);
      const move = r.left - r.right;
      bindTip(hitLine, [{ label: r.label }, { value: `${r.left} → ${r.right}`, label: move > 0 ? `up ${move}` : move < 0 ? `down ${-move}` : "no change" }]);
    }
  }
  draw(); new ResizeObserver(draw).observe(root);
}
"""

NAV = [("index.html", "Overview"), ("drivers.html", "1 · What drives CSAT"),
       ("survey-gap.html", "2 · Filling the survey gap"), ("branches.html", "3 · Comparing branches fairly")]


def page(slug: str, title: str, description: str, body: str, data: dict, script: str) -> None:
    nav = "".join(f'<a href="{href}"{" aria-current=page" if href == slug else ""}>{esc(name)}</a>' for href, name in NAV)
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<meta name="description" content="{esc(description)}">
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
<nav aria-label="Dashboards">{nav}</nav>
{body}
<footer>CX Pulse · synthetic data with planted answers, built with Python (pandas, statsmodels) · all charts drawn without external libraries</footer>
</div>
<script type="application/json" id="data">{json.dumps(data)}</script>
<script>{JS}
{script}
</script>
</body>
</html>"""
    (OUT / slug).write_text(doc)
    print(f"Wrote {OUT / slug}")


# ---------------------------------------------------------------------------
# 4. Dashboard 1 — What drives CSAT?
# ---------------------------------------------------------------------------
top_lever = what_if[0]
d1_body = f"""
<p class="eyebrow">CX Pulse · Part 1</p>
<h1>What drives customer satisfaction?</h1>
<p class="lede">A bank knows <em>how</em> satisfied its surveyed customers are, but not <em>why</em>. This analysis uses
multiple linear regression to work out how much each part of the service experience moves CSAT.</p>

<section class="card intro">
  <div><h3>The question</h3><p>Which parts of the customer experience raise or lower CSAT (0–10), and by how much?</p></div>
  <div><h3>The method in plain English</h3><p>Think of CSAT as a recipe. Regression looks at hundreds of customers and works out how much
  each ingredient (waiting, courtesy, complaints and so on) adds or takes away, with everything else held the same.</p></div>
  <div><h3>The data</h3><p>{len(surveyed):,} survey responses from {len(df):,} synthetic bank customers. The true recipe was planted
  when the data was created, so the model's answers can be checked.</p></div>
</section>

<div class="tiles">
  {tile("Survey responses analysed", f"{len(surveyed):,}", f"{len(surveyed) / len(df):.0%} of customers answered")}
  {tile("Differences in CSAT explained", pct(m1.rsquared), "the rest is random mood")}
  {tile("Biggest single lever", signed(top_lever[1], 1), top_lever[0].lower())}
  {tile("Drivers with no effect", "2 of 10", "age and products held")}
</div>

{chart_card("How much each driver moves CSAT",
            "Change in CSAT for a one-unit increase in each driver, with everything else held the same. Grey = no real effect (p ≥ 0.05).",
            "c-effects",
            "Bars to the left lower CSAT; bars to the right raise it. A complaint costs about "
            f"{abs(b1['had_complaint']):.1f} points and each extra contact about {abs(b1['contacts_to_resolve']):.2f}. "
            f"Each courtesy point adds about {b1['staff_courtesy']:.1f}. Units differ (per minute, per point, per complaint), "
            "so compare bar lengths with care: the next chart puts them on a common footing.",
            "Satisfaction is driven by service and people. Who the customer is (their age, how many products they hold) "
            "makes no difference, so there's no case for targeting CX spend by customer type.",
            details('<div class="table-scroll">' + table(["Driver", "Effect on CSAT", "p-value", "Real effect?"],
                    [[r["label"], signed(r["value"], 3), f"{r['p']:.3f}", "yes" if r["real"] else "no"] for r in drivers_rows])
                    + "</div>"))}

{chart_card("What is each improvement worth?",
            "CSAT points gained per customer = size of the change × effect per unit.",
            "c-whatif",
            "Preventing a complaint is worth the most, followed by more courteous staff and fixing problems at the first contact. "
            "A 5-minute shorter wait is worth about as much as fixing problems 8 hours faster.",
            "Set these gains against the cost of each change to decide where to invest. The sizes of change are adjustable: "
            "a 10-minute cut in waiting would be worth twice the 5-minute figure.",
            details(table(["Improvement", "CSAT gain per customer"], [[k, signed(v)] for k, v in what_if])))}

{chart_card("Did the model find the true recipe?",
            "The data is synthetic, so the true effects are known. Each row compares the model's estimate with the planted value.",
            "c-check",
            "The two dots sit close together on every row, and both no-effect drivers land on zero. "
            "Small gaps are expected: the model learned from about 1,000 responses, each with some random mood in it.",
            "Real data never comes with an answer key. Seeing the method recover a known recipe is what justifies trusting it "
            "on data where the truth can't be checked.",
            details('<div class="table-scroll">' + table(["Driver", "Model estimate", "True value"],
                    [[r["label"], signed(r["a"], 3), signed(r["b"], 3)] for r in check_rows]) + "</div>"))}

<section class="card findings">
  <h2>Key findings</h2>
  <ol>
    <li><strong>Complaints hurt most.</strong> A complaint costs about {abs(b1['had_complaint']):.1f} CSAT points.</li>
    <li><strong>People and first-time fixes matter.</strong> Each courtesy point adds about {b1['staff_courtesy']:.1f}; each extra contact costs about {abs(b1['contacts_to_resolve']):.2f}.</li>
    <li><strong>Waiting matters, but less per minute than often assumed:</strong> about {abs(5 * b1['wait_time_min']):.1f} points per 5 minutes.</li>
    <li><strong>Age and products held make no difference.</strong> Focus CX investment on service, not customer type.</li>
  </ol>
  <p class="caveat" style="margin-top:14px">Regression shows what is linked to CSAT. Here the links are known to be causes because the data was built that way;
  with real data, the safer wording is "is linked to".</p>
</section>

<div class="next"><a href="index.html">← Overview</a><a href="survey-gap.html">Next: filling the survey gap →</a></div>
"""

def driver_color(r):
    if not r["real"]:
        return "var(--neutral)"
    return "var(--s1)" if r["value"] > 0 else "var(--neg)"


d1_data = {
    "effects": [{"label": r["label"], "value": r["value"], "color": driver_color(r),
                 "display": signed(r["value"], 2) + ("  no effect" if not r["real"] else ""),
                 "tip": [{"value": signed(r["value"], 3), "label": r["label"]},
                         {"label": f"p-value {r['p']:.3f} · {'real effect' if r['real'] else 'no real effect'}"}]}
                for r in drivers_rows],
    "whatif": [{"label": k, "value": round(float(v), 3), "color": "var(--s1)"} for k, v in what_if],
    "check": [{"label": r["label"], "values": [r["a"], r["b"]]} for r in check_rows],
}
d1_script = """
hbar("c-effects", { rows: DATA.effects, fmt: v => fmtSigned(v), tickFmt: v => fmtSigned(v, 1), rightRoom: 96 });
hbar("c-whatif", { rows: DATA.whatif, fmt: v => fmtSigned(v), tickFmt: v => v.toFixed(1) });
dotplot("c-check", { rows: DATA.check, series: [{ name: "Model estimate", color: "var(--s1)" }, { name: "True value (planted)", color: "var(--s2)" }],
                     fmt: v => fmtSigned(v, 3), tickFmt: v => fmtSigned(v, 1) });
"""
page("drivers.html", "What Drives CSAT",
     "Multiple linear regression on bank customer survey data: which parts of the service experience move CSAT, and by how much.",
     d1_body, d1_data, d1_script)

# ---------------------------------------------------------------------------
# 5. Dashboard 2 — Filling the survey gap
# ---------------------------------------------------------------------------
under5 = left_by_band.loc["Under 5", "left"]
d2_body = f"""
<p class="eyebrow">CX Pulse · Part 2</p>
<h1>Filling the survey gap</h1>
<p class="lede">Only 1 in 5 customers answers the satisfaction survey. The CSAT recipe from Part 1 only needs data the bank already
holds for everyone, so it can estimate satisfaction for the 4 in 5 who never reply. That estimate is the <strong>CX Pulse</strong>.</p>

<section class="card intro">
  <div><h3>The question</h3><p>How satisfied are the customers who never answer the survey, and which of them are unhappy?</p></div>
  <div><h3>The method in plain English</h3><p>Learn the recipe from customers who answered, then plug in each non-responder's
  wait time, contacts, complaints and so on. Like a weather forecast, it predicts the outcome from the conditions.</p></div>
  <div><h3>How we check it</h3><p>The data is synthetic, so the non-responders' real CSAT is known but hidden from the model.
  Comparing the estimates with it shows how accurate the pulse is.</p></div>
</section>

<div class="tiles">
  {tile("Customers with no survey answer", f"{len(not_surveyed):,}", f"{len(not_surveyed) / len(df):.0%} of all customers")}
  {tile("Estimated vs real average CSAT", f"{not_surveyed['pulse'].mean():.2f} vs {not_surveyed['csat'].mean():.2f}", "almost exactly right on average")}
  {tile("Typical miss per customer", f"±{typical_miss_2:.1f}", "CSAT points, the random mood")}
  {tile("Unhappy customers found", f"{len(flagged):,}", f"{flag_true_share:.0%} of them truly unhappy")}
</div>

<section class="card">
  <h2>Worked example: one customer who never answered</h2>
  <p class="sub">Customer {esc(example['customer_id'])} ({esc(example['channel'])}). Start from the starting score, then add or take away points for each part of their experience.</p>
  <div class="table-scroll">
  {table(["Part of the recipe", "Their value", "Points per unit", "Points"],
         [[r[0], (f"{r[1]:g}" if r[1] != "" else ""), (signed(r[2], 3) if r[2] != "" else ""), signed(r[3])] for r in example_rows]
         + [["Estimated CSAT (CX Pulse)", "", "", f"{example_total:.2f}"]])}
  </div>
  <p class="sub" style="margin-top:10px">Their real CSAT, hidden from the model, was {example['csat']:.1f}.</p>
</section>

{chart_card("Estimated vs real CSAT for customers who never answered",
            f"Each dot is one customer ({len(scatter_pts)} shown of {len(not_surveyed):,}). Dots on the orange line would be perfect estimates.",
            "c-scatter",
            f"The dots follow the line: customers estimated to be happier really are happier. For an individual the estimate is typically "
            f"off by about {typical_miss_2:.1f} points, which is the random mood built into the data that no model can predict.",
            "The pulse is reliable for groups and for spotting who is probably unhappy. Treat it as a guide to who to look at, "
            "not as a precise fact about one person.")}

{chart_card("Customers with a low pulse leave far more often",
            "Share of non-responders who left the bank within 6 months, grouped by their estimated CSAT.",
            "c-left",
            f"Customers with a pulse under 5 left at {pct(under5)}, against {pct(avg_left)} across all non-responders. "
            "The higher the pulse, the fewer leave.",
            f"The pulse points at the customers the bank is most likely to lose, and none of them had answered a survey. "
            f"The {len(flagged):,} customers with a pulse under 5 form a ready-made follow-up list.",
            details(table(["Estimated CSAT", "Customers", "Share who left"],
                          [[str(i), f"{int(r.customers):,}", pct(r.left)] for i, r in left_by_band.iterrows()])))}

<section class="card findings">
  <h2>Key findings</h2>
  <ol>
    <li><strong>Satisfaction can be estimated for every customer</strong>, not just the 20% who reply, using data the bank already holds.</li>
    <li><strong>The estimates are accurate on average</strong> ({not_surveyed['pulse'].mean():.2f} estimated vs {not_surveyed['csat'].mean():.2f} real) and typically within {typical_miss_2:.1f} points for one person.</li>
    <li><strong>It finds hidden unhappy customers:</strong> {len(flagged):,} flagged, {flag_true_share:.0%} of them truly unhappy.</li>
    <li><strong>Those customers are at risk:</strong> {pct(under5)} of them left the bank, more than twice the average.</li>
  </ol>
  <p class="caveat" style="margin-top:14px">Here, who answered the survey was random. In real life the people who reply may differ from those who don't
  (angrier customers, for example, may be more likely to respond), so it's worth surveying a small random sample of non-responders now and then to check.</p>
</section>

<div class="next"><a href="drivers.html">← What drives CSAT</a><a href="branches.html">Next: comparing branches fairly →</a></div>
"""
d2_data = {
    "points": scatter_pts,
    "left": [{"label": str(i), "value": round(float(r.left), 4),
              "note": f"left the bank · {int(r.customers):,} customers"} for i, r in left_by_band.iterrows()],
    "avg": avg_left,
}
d2_script = """
scatter("c-scatter", { points: DATA.points, domain: [0, 10], xLabel: "Real CSAT (hidden from the model)", yLabel: "Estimated CSAT" });
columns("c-left", { rows: DATA.left, color: "var(--s1)", fmt: fmtPct, tickFmt: fmtPct,
                    ref: { value: DATA.avg, label: "average " + fmtPct(DATA.avg) } });
"""
page("survey-gap.html", "Filling the Survey Gap",
     "Using a CSAT regression model to estimate satisfaction for customers who never answer the survey.",
     d2_body, d2_data, d2_script)

# ---------------------------------------------------------------------------
# 6. Dashboard 3 — Comparing branches fairly
# ---------------------------------------------------------------------------
def rank_word(n: int) -> str:
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")


fair_top = fair.index[0]
d3_body = f"""
<p class="eyebrow">CX Pulse · Part 3</p>
<h1>Comparing branches fairly</h1>
<p class="lede">Ranking branches by average CSAT punishes the busy ones: they face longer queues, harder problems and more complaints.
This analysis asks a fairer question: did each branch do better or worse than <em>its own cases</em> would predict?</p>

<section class="card intro">
  <div><h3>The question</h3><p>Which branch teams genuinely perform best once the difficulty of their cases is taken into account?</p></div>
  <div><h3>The method in plain English</h3><p>For each surveyed customer, the CSAT recipe predicts what an average branch would score with that
  case. <strong>Actual − expected</strong>, averaged over a branch, is the part down to the branch team.</p></div>
  <div><h3>How we check it</h3><p>Each branch was given a hidden team quality when the data was created. The fair ranking can be compared with it.</p></div>
</section>

<div class="tiles">
  {tile("Branches compared", f"{len(fair)}", f"about {int(fair['answers'].mean())} survey answers each")}
  {tile("Margin of error per branch", f"±{avg_margin:.2f}", "smaller gaps could be luck")}
  {tile("Biggest rise", esc(biggest_rise), f"{rank_word(usual_rank[biggest_rise])} → {rank_word(fair_rank[biggest_rise])}")}
  {tile("Biggest fall", esc(biggest_fall), f"{rank_word(usual_rank[biggest_fall])} → {rank_word(fair_rank[biggest_fall])}")}
</div>

{chart_card("The usual league table: average CSAT by branch",
            "Average CSAT of surveyed customers, highest first. This is how branches are usually ranked.",
            "c-raw",
            f"{esc(raw.index[0])} and {esc(raw.index[1])} top the table; {esc(raw.index[-3])}, {esc(raw.index[-2])} and {esc(raw.index[-1])} sit at the bottom.",
            "Taken at face value, the bottom branches look like they need fixing. The next table shows why that may be unfair.",
            details('<div class="table-scroll">' + table(
                ["Branch", "Average CSAT", "Avg wait (min)", "Avg contacts", "Avg hours to fix", "Complaint rate"],
                [[b, f"{raw[b]:.2f}", f"{case_mix.loc[b, 'wait']:.1f}", f"{case_mix.loc[b, 'contacts']:.1f}",
                  f"{case_mix.loc[b, 'fix']:.1f}", pct(case_mix.loc[b, 'complaints'])] for b in raw.index]) + "</div>",
                "Show the numbers, with each branch's case mix"))}

{chart_card("The fair league table: actual minus expected CSAT",
            f"How much happier (right) or less happy (left) each branch's customers were than their cases predict. The shaded band is the ±{avg_margin:.2f} margin of error; grey bars fall inside it.",
            "c-fair",
            f"{esc(fair.index[0])}, {esc(fair.index[1])} and {esc(fair.index[2])} beat expectations by more than luck could explain. "
            f"{esc(fair.index[-1])} falls furthest short. The grey branches are within the margin: no clear evidence either way.",
            "These are the teams to learn from (right) and to support (left). The usual league table points in almost the opposite direction.",
            details('<div class="table-scroll">' + table(
                ["Branch", "Answers", "Actual", "Expected", "Difference", "Margin", "Verdict"],
                [[b, int(r.answers), f"{r.actual:.2f}", f"{r.expected:.2f}", signed(r.difference), f"±{r.margin:.2f}", r.verdict]
                 for b, r in fair.iterrows()]) + "</div>"))}

{chart_card("How the rankings change",
            "Each line joins a branch's position on the usual league table (left) to its position on the fair one (right).",
            "c-slope",
            f"{esc(biggest_rise)} climbs from {rank_word(usual_rank[biggest_rise])} to {rank_word(fair_rank[biggest_rise])}, while "
            f"{esc(biggest_fall)} drops from {rank_word(usual_rank[biggest_fall])} to {rank_word(fair_rank[biggest_fall])}.",
            "Judged on the usual table, the bank would praise a struggling team and criticise strong ones working with the hardest cases.",
            details(table(["Branch", "Usual rank", "Fair rank"],
                          [[b, int(usual_rank[b]), int(fair_rank[b])] for b in fair.index])))}

{chart_card("Did the fair comparison find the hidden team quality?",
            "Fair score (actual − expected) next to the team quality planted in the data, in CSAT points.",
            "c-truth",
            "The two dots line up closely for every branch: strong teams come out on top and weak ones at the bottom. "
            "Small differences in order (for example between the top two) are well within the margin of error.",
            "Comparing against expected CSAT recovers real team performance; raw averages do not.",
            details(table(["Branch", "Fair score", "Hidden team quality"],
                          [[b, signed(fair.loc[b, 'difference']), signed(true_quality[b], 1)] for b in fair.index])))}

<section class="card findings">
  <h2>Key findings</h2>
  <ol>
    <li><strong>Raw CSAT rankings are unfair:</strong> busy branches face harder cases and score lower regardless of how good their team is.</li>
    <li><strong>Comparing actual with expected CSAT reverses the picture:</strong> {esc(biggest_rise)} rises from {rank_word(usual_rank[biggest_rise])} to {rank_word(fair_rank[biggest_rise])}; {esc(biggest_fall)} falls from {rank_word(usual_rank[biggest_fall])} to {rank_word(fair_rank[biggest_fall])}.</li>
    <li><strong>The fair ranking matches the hidden team quality</strong>, which the raw ranking does not.</li>
    <li><strong>Only differences bigger than about ±{avg_margin:.2f}</strong> should be acted on with roughly 100 survey answers per branch.</li>
  </ol>
  <p class="caveat" style="margin-top:14px">Waits and repeat contacts were treated as part of each branch's case mix. If some of that is really the branch's fault
  (for example, poor staffing causing queues), a stricter version would leave those drivers out of the expected score. It's a judgement call worth stating.</p>
</section>

<div class="next"><a href="survey-gap.html">← Filling the survey gap</a><a href="index.html">Back to the overview</a></div>
"""

def move_color(b: str) -> str:
    move = usual_rank[b] - fair_rank[b]
    return "var(--s1)" if move >= 4 else ("var(--neg)" if move <= -4 else "var(--neutral)")


def fair_color(r) -> str:
    if r.verdict == "Better than expected":
        return "var(--s1)"
    if r.verdict == "Worse than expected":
        return "var(--neg)"
    return "var(--neutral)"


d3_data = {
    "raw": [{"label": b, "values": [round(float(raw[b]), 3)]} for b in raw.index],
    "fair": [{"label": b, "value": round(float(r.difference), 3), "color": fair_color(r),
              "tip": [{"value": signed(r.difference), "label": b}, {"label": f"{r.verdict} · margin ±{r.margin:.2f}"},
                      {"label": f"actual {r.actual:.2f} vs expected {r.expected:.2f}"}]} for b, r in fair.iterrows()],
    "band": [-avg_margin, avg_margin],
    "slope": [{"label": b, "left": int(usual_rank[b]), "right": int(fair_rank[b]), "color": move_color(b)} for b in raw.index],
    "truth": [{"label": b, "values": [round(float(fair.loc[b, "difference"]), 3), float(true_quality[b])]} for b in fair.index],
}
d3_script = """
dotplot("c-raw", { rows: DATA.raw, series: [{ name: "Average CSAT", color: "var(--s1)" }], fmt: v => v.toFixed(2),
                   tickFmt: v => v.toFixed(1), labelValue: true });
hbar("c-fair", { rows: DATA.fair, fmt: v => fmtSigned(v), tickFmt: v => fmtSigned(v, 1), band: DATA.band, bandLabel: "margin of error" });
slope("c-slope", { rows: DATA.slope, leftTitle: "Usual rank", rightTitle: "Fair rank",
                   legend: [{ name: "Rose 4+ places", color: "var(--s1)" }, { name: "Fell 4+ places", color: "var(--neg)" },
                            { name: "Moved less", color: "var(--neutral)" }] });
dotplot("c-truth", { rows: DATA.truth, series: [{ name: "Fair score (actual − expected)", color: "var(--s1)" },
                     { name: "Hidden team quality (planted)", color: "var(--s2)" }], fmt: v => fmtSigned(v), tickFmt: v => fmtSigned(v, 1) });
"""
page("branches.html", "Comparing Branches Fairly",
     "Ranking bank branches on actual minus expected CSAT, so busy branches with harder cases are judged fairly.",
     d3_body, d3_data, d3_script)

# ---------------------------------------------------------------------------
# 7. Overview page
# ---------------------------------------------------------------------------
index_body = f"""
<p class="eyebrow">Portfolio project · customer experience analytics</p>
<h1>CX Pulse</h1>
<p class="lede">One multiple linear regression model of bank customer satisfaction, used three ways: to find what drives CSAT,
to estimate satisfaction for customers who never answer surveys, and to compare branches fairly.</p>

<div class="cards3">
  <a class="card" href="drivers.html">
    <div class="num-label">Part 1</div>
    <h2>What drives CSAT?</h2>
    <p class="big-finding">{signed(top_lever[1], 1)} CSAT</p>
    <p class="sub">from preventing a single complaint, the biggest lever. Courtesy and first-time fixes follow; age and products held make no difference.</p>
  </a>
  <a class="card" href="survey-gap.html">
    <div class="num-label">Part 2</div>
    <h2>Filling the survey gap</h2>
    <p class="big-finding">{len(flagged):,} unhappy customers</p>
    <p class="sub">found among the {pct(len(not_surveyed) / len(df))} who never answered the survey. {pct(under5)} of them went on to leave the bank.</p>
  </a>
  <a class="card" href="branches.html">
    <div class="num-label">Part 3</div>
    <h2>Comparing branches fairly</h2>
    <p class="big-finding">{esc(biggest_fall)}: {rank_word(usual_rank[biggest_fall])} → {rank_word(fair_rank[biggest_fall])}</p>
    <p class="sub">once each branch is judged against the difficulty of its own cases. Busy branches with strong teams rise to the top.</p>
  </a>
</div>

<section class="card intro">
  <div><h3>The data</h3><p>{len(df):,} synthetic bank customers across 10 branches and three channels (Branch, Call Centre, App).
  About {pct(len(surveyed) / len(df))} answered a 0–10 CSAT survey.</p></div>
  <div><h3>Why synthetic?</h3><p>The true effects were planted when the data was generated, so every result can be checked against a known answer,
  something real data never allows.</p></div>
  <div><h3>The method</h3><p>Multiple linear regression (ordinary least squares, Python statsmodels). The same model powers all three parts;
  the notebooks in the repository walk through every step.</p></div>
</section>
"""
page("index.html", "CX Pulse",
     "A customer experience analytics project: one CSAT regression model used to find drivers, fill the survey gap and compare branches fairly.",
     index_body, {}, "")
