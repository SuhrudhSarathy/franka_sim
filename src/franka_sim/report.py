"""A web report of every suite run under a results folder (see ``franka_sim.suite``).

Every run of a suite plays the same seeded episodes, so runs (checkpoints, policies) line up
episode by episode. The report shows, per suite:

* pooled suite stats per run (ranked bars + a table),
* entry x run success (heatmap) and success by nail count (one line per run),
* every episode as a row, one column per run (outcome, steps, progress), filterable to the
  episodes where runs disagree,
* a side-by-side player: click an episode to watch that seed in every run at once, in sync.

    uv run python -m franka_sim.report ~/results            # writes ~/results/index.html
    uv run python -m franka_sim.report ~/results --serve    # ...and serves it on http://localhost:8000

It's one self-contained HTML file (no network access needed); videos are linked by relative path,
so keep it inside the results folder (the default) or serve the folder.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import webbrowser
from datetime import datetime
from pathlib import Path

from franka_sim.suite import LOCK_FILE


def _video_path(run_dir: Path, entry: str, recorded: str | None, out_dir: Path) -> str | None:
    """The episode's video relative to the report, found by file name in the run's own folder
    (the stored path is relative to wherever the run was started)."""
    if not recorded:
        return None
    candidate = run_dir / "entries" / entry / "videos" / Path(recorded).name
    if not candidate.exists():
        return None
    return Path(os.path.relpath(candidate, out_dir)).as_posix()


def collect(root: str | Path, out_dir: str | Path | None = None) -> dict:
    """Every suite and run under ``root`` as one JSON-able dict (what the report embeds)."""
    root = Path(root).expanduser().resolve()
    out_dir = Path(out_dir).resolve() if out_dir else root
    suites = []
    for lock in sorted(root.glob(f"*/{LOCK_FILE}")):
        suite_dir = lock.parent
        suite = json.loads(lock.read_text())
        runs = []
        for summary_path in sorted(suite_dir.glob("*/suite.json")):
            run_dir = summary_path.parent
            summary = json.loads(summary_path.read_text())
            episodes = {}
            for entry in suite["entries"]:
                stats_path = run_dir / "entries" / entry["name"] / "stats.json"
                if not stats_path.exists():
                    continue
                stats = json.loads(stats_path.read_text())
                episodes[entry["name"]] = [
                    {k: ep.get(k) for k in ("episode", "seed", "success", "wrong_target", "progress",
                                            "sub_goals_done", "sub_goals", "steps", "num_nails", "target")}
                    | {"video": _video_path(run_dir, entry["name"], ep.get("video"), out_dir)}
                    for ep in stats["episode_results"]
                ]
            run = summary["run"]
            runs.append({
                "label": run["label"],
                "policy": run.get("policy"),
                "policy_kwargs": run.get("policy_kwargs", {}),
                "settings": run.get("settings", {}),
                "seconds": run.get("seconds"),
                "stats": summary["stats"],
                "entries": {e["name"]: {k: e.get(k) for k in ("success_rate", "wrong_target_rate", "mean_progress",
                                                               "mean_success_steps", "per_count_success")}
                            for e in summary["entries"]},
                "episodes": episodes,
                # A run of a different suite under this name (shouldn't happen: suite.run refuses).
                "matches_suite": summary["suite"]["fingerprint"] == suite["fingerprint"],
            })
        suites.append({"name": suite["name"], "description": suite.get("description", ""),
                       "fingerprint": suite["fingerprint"], "entries": suite["entries"], "runs": runs})
    return {"generated": datetime.now().isoformat(timespec="seconds"), "root": str(root), "suites": suites}


def render(data: dict) -> str:
    """The report page with ``data`` embedded."""
    payload = json.dumps(data).replace("</", "<\\/")  # never close the <script> early
    return _TEMPLATE.replace("__DATA__", payload)


def write_report(root: str | Path, out: str | Path | None = None) -> tuple[Path, dict]:
    """Write the report for ``root`` (default ``<root>/index.html``); returns (path, data)."""
    root = Path(root).expanduser().resolve()
    out = Path(out).expanduser().resolve() if out else root / "index.html"
    data = collect(root, out.parent)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(data))
    return out, data


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", nargs="?", default="results", help="the results folder (default: results)")
    p.add_argument("--out", default=None, help="report file (default: <root>/index.html)")
    p.add_argument("--serve", action="store_true", help="serve the results folder and open the report")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)

    out, data = write_report(args.root, args.out)
    n_runs = sum(len(s["runs"]) for s in data["suites"])
    print(f"wrote {out}: {len(data['suites'])} suites, {n_runs} runs")
    if args.serve:
        root = Path(args.root).expanduser().resolve()
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
        url = f"http://localhost:{args.port}/{os.path.relpath(out, root)}"
        with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            print(f"serving {root} at {url} (Ctrl-C to stop)")
            webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    return out


# ------------------------------------------------------------------------------------------------
# The page. Colors are the dataviz reference palette's roles (validated light and dark); charts
# are hand-written SVG, so the page needs no network access.
_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>franka_sim suite results</title>
<style>
.viz-root {
  color-scheme: light;
  --page: #f9f9f7; --surface-1: #fcfcfb; --text-primary: #0b0b0b; --text-secondary: #52514e;
  --muted: #898781; --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10); --wash: rgba(11,11,11,0.04);
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100; --s5: #e87ba4; --s6: #008300; --s7: #6250d6; --s8: #e34948;
  --bar: #2a78d6; --good: #0ca30c; --warning: #fab219; --critical: #d03b3b; --focus: #2a78d6;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --page: #0d0d0d; --surface-1: #1a1a19; --text-primary: #f0efec; --text-secondary: #c3c2b7;
    --muted: #898781; --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10); --wash: rgba(255,255,255,0.05);
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s6: #0ca30c; --s7: #9085e9; --s8: #e66767;
    --bar: #3987e5; --focus: #3987e5;
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --page: #0d0d0d; --surface-1: #1a1a19; --text-primary: #f0efec; --text-secondary: #c3c2b7;
  --muted: #898781; --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10); --wash: rgba(255,255,255,0.05);
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s6: #0ca30c; --s7: #9085e9; --s8: #e66767;
  --bar: #3987e5; --focus: #3987e5;
}
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root { font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--text-primary); }
/* Page layout only: the tooltip and player are .viz-root too (for the palette) but must keep their own size. */
#app { background: var(--page); min-height: 100vh; padding: 20px 24px 120px; }
#app.player-open { padding-bottom: 64vh; }
h1 { font-size: 20px; margin: 0; font-weight: 650; }
h2 { font-size: 15px; margin: 0 0 4px; font-weight: 650; }
.sub { color: var(--text-secondary); font-size: 13px; }
.muted { color: var(--muted); }
header { display: flex; align-items: baseline; gap: 16px; flex-wrap: wrap; margin-bottom: 14px; }
header .spacer { flex: 1; }
button, select { font: inherit; color: var(--text-primary); background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 6px; padding: 4px 10px; cursor: pointer; }
button:hover, select:hover { background: var(--wash); }
:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
.filters { display: flex; gap: 18px; align-items: center; flex-wrap: wrap; margin: 6px 0 18px; }
.filters label { display: inline-flex; gap: 6px; align-items: center; color: var(--text-secondary); }
.runs-pick { display: flex; gap: 12px; flex-wrap: wrap; }
.runs-pick label { color: var(--text-primary); }
.key { display: inline-block; width: 14px; height: 3px; border-radius: 2px; vertical-align: middle; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; vertical-align: middle; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
@media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; min-width: 0; }
.card.wide { grid-column: 1 / -1; }
.kpis { display: flex; gap: 28px; flex-wrap: wrap; margin: 4px 0 2px; }
.kpi .v { font-size: 26px; font-weight: 650; font-variant-numeric: tabular-nums; }
.kpi .l { color: var(--text-secondary); font-size: 12px; }
svg text { fill: var(--text-secondary); font-size: 12px; font-variant-numeric: tabular-nums; }
svg .label-strong { fill: var(--text-primary); }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th { color: var(--text-secondary); font-weight: 600; font-size: 12px; position: sticky; top: 0; background: var(--surface-1); }
td.num, th.num { text-align: right; }
.scroll { overflow: auto; max-height: 520px; }
tr.ep { cursor: pointer; }
tr.ep:hover td { background: var(--wash); }
tr.ep.selected td { background: var(--wash); box-shadow: inset 0 0 0 0 transparent; }
tr.ep.selected td:first-child { box-shadow: inset 3px 0 0 var(--focus); }
.out { display: inline-flex; gap: 5px; align-items: baseline; }
.out .icon { font-weight: 700; }
.out.good .icon { color: var(--good); }
.out.critical .icon { color: var(--critical); }
.out.warning .icon { color: var(--warning); }
.tooltip { position: fixed; pointer-events: none; background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 10px; box-shadow: 0 4px 16px rgba(0,0,0,0.12); font-size: 12px; display: none; z-index: 10;
  max-width: 320px; }
.tooltip .t-title { color: var(--text-secondary); margin-bottom: 4px; }
.tooltip .t-row { display: flex; gap: 8px; align-items: center; }
.tooltip .t-row strong { font-size: 13px; font-variant-numeric: tabular-nums; }
.player { position: fixed; left: 0; right: 0; bottom: 0; background: var(--surface-1); border-top: 1px solid var(--border);
  box-shadow: 0 -6px 24px rgba(0,0,0,0.10); padding: 10px 24px 14px; display: none; z-index: 5; max-height: 62vh; overflow: auto; }
.player .bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
.player .bar .title { font-weight: 650; }
.player .bar input[type=range] { flex: 1; min-width: 160px; }
.videos { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px; }
.videos figure { margin: 0; }
.videos video { width: 100%; border-radius: 6px; background: #000; display: block; }
.videos figcaption { display: flex; gap: 6px; align-items: center; font-size: 12px; color: var(--text-secondary); margin-top: 4px; }
.empty { color: var(--muted); padding: 24px 0; }
.tabs { display: flex; gap: 6px; }
.tabs button[aria-pressed="true"] { background: var(--wash); font-weight: 600; }
.note { font-size: 12px; color: var(--muted); margin-top: 6px; }
</style>
</head>
<body>
<div class="viz-root" id="app">
  <header>
    <h1>Suite results</h1>
    <span class="sub" id="generated"></span>
    <span class="spacer"></span>
    <button id="theme" type="button" aria-label="Toggle dark mode">Theme</button>
  </header>
  <div class="filters" id="filters">
    <label>Suite <select id="suite"></select></label>
    <div class="runs-pick" id="runs" role="group" aria-label="Runs shown"></div>
  </div>
  <div id="content"></div>
</div>
<div class="tooltip viz-root" id="tooltip" role="tooltip"></div>
<div class="player viz-root" id="player" aria-live="polite"></div>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const SLOTS = 8;
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") n.textContent = v; else if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v); else n.setAttribute(k, v);
  }
  for (const kid of kids) if (kid != null) n.append(kid);
  return n;
};
const svgEl = (tag, attrs = {}) => {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
};
const pct = v => v == null ? "–" : `${Math.round(v * 100)}%`;
const num = (v, d = 0) => v == null ? "–" : Number(v).toFixed(d);
const css = name => getComputedStyle(document.getElementById("app")).getPropertyValue(name).trim();

// ---- theme ---------------------------------------------------------------------------------
document.getElementById("theme").addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme === "dark" ||
    (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.dataset.theme = dark ? "light" : "dark";
  render();
});
const isDark = () => css("color-scheme") === "dark";

// ---- tooltip ---------------------------------------------------------------------------------
const tip = document.getElementById("tooltip");
function showTip(ev, title, rows) {
  tip.replaceChildren(el("div", { class: "t-title", text: title }));
  for (const r of rows) {
    const row = el("div", { class: "t-row" });
    if (r.color) row.append(el("span", { class: "key", style: `background:${r.color}` }));
    row.append(el("strong", { text: r.value }), el("span", { text: r.label || "" }));
    tip.append(row);
  }
  tip.style.display = "block";
  const x = ev.clientX ?? (ev.target.getBoundingClientRect().right), y = ev.clientY ?? ev.target.getBoundingClientRect().top;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = `${Math.min(x + 14, innerWidth - w - 8)}px`;
  tip.style.top = `${Math.max(8, Math.min(y + 14, innerHeight - h - 8))}px`;
}
const hideTip = () => { tip.style.display = "none"; };
function hoverable(node, title, rows) {
  node.setAttribute("tabindex", "0");
  const show = ev => showTip(ev, title, typeof rows === "function" ? rows() : rows);
  node.addEventListener("pointermove", show); node.addEventListener("focus", show);
  node.addEventListener("pointerleave", hideTip); node.addEventListener("blur", hideTip);
}

// ---- state -----------------------------------------------------------------------------------
const state = { suite: 0, shown: new Set(), entry: "__all__", filter: "all", selected: null };
const suite = () => DATA.suites[state.suite];
// A run's color follows the run (its position in the suite's full, label-sorted list), never
// its rank or the filter: hiding runs never repaints the others.
const runColor = i => css(`--s${(i % SLOTS) + 1}`);
const shownRuns = () => suite().runs.map((r, i) => ({ ...r, idx: i })).filter(r => state.shown.has(r.idx));

document.getElementById("generated").textContent =
  `${DATA.root} · generated ${DATA.generated.replace("T", " ")}`;

function initSuite() {
  const s = suite();
  state.shown = new Set(s.runs.map((_, i) => i).slice(0, SLOTS));
  state.entry = "__all__"; state.filter = "all"; state.selected = null;
  closePlayer();
}

function renderFilters() {
  const select = document.getElementById("suite");
  if (!select.options.length) {
    DATA.suites.forEach((s, i) => select.append(el("option", { value: i, text: `${s.name} (${s.runs.length} runs)` })));
    select.addEventListener("change", () => { state.suite = +select.value; initSuite(); render(); });
  }
  select.value = state.suite;
  const box = document.getElementById("runs");
  box.replaceChildren();
  suite().runs.forEach((r, i) => {
    const cb = el("input", { type: "checkbox" });
    cb.checked = state.shown.has(i);
    cb.addEventListener("change", () => {
      if (cb.checked) {
        if (state.shown.size >= SLOTS) { cb.checked = false; alert(`At most ${SLOTS} runs at once.`); return; }
        state.shown.add(i);
      } else state.shown.delete(i);
      render();
    });
    box.append(el("label", {}, cb, el("span", { class: "key", style: `background:${runColor(i)}` }), el("span", { text: r.label })));
  });
}

// ---- charts ----------------------------------------------------------------------------------
// Charts are drawn at their card's real width, so 12px text stays 12px.
function chartWidth() {
  // Matches the .grid breakpoint: two columns above 900px, one below; minus card padding + border.
  const w = document.getElementById("content").clientWidth;
  return Math.max(280, Math.floor((innerWidth > 900 ? (w - 16) / 2 : w) - 34));
}

function rankedBars(runs, W) {
  const rows = [...runs].sort((a, b) => b.stats.success_rate - a.stats.success_rate);
  const labelW = Math.min(200, W * 0.38), rowH = 32, barH = 18, padR = 48, H = rows.length * rowH + 24;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img",
    "aria-label": "Pooled suite success rate per run" });
  const x = v => labelW + v * (W - labelW - padR);
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    svg.append(svgEl("line", { x1: x(t), x2: x(t), y1: 0, y2: H - 20, stroke: css("--grid"), "stroke-width": 1 }));
    const tx = svgEl("text", { x: x(t), y: H - 6, "text-anchor": "middle" }); tx.textContent = pct(t); svg.append(tx);
  }
  svg.append(svgEl("line", { x1: x(0), x2: x(0), y1: 0, y2: H - 20, stroke: css("--axis"), "stroke-width": 1 }));
  rows.forEach((r, j) => {
    const y = j * rowH + (rowH - barH) / 2, v = r.stats.success_rate, w = Math.max(0, x(v) - x(0));
    const g = svgEl("g", {});
    g.append(svgEl("rect", { x: 0, y: j * rowH, width: W, height: rowH, fill: "transparent" }));
    const sw = svgEl("rect", { x: 0, y: y + barH / 2 - 5, width: 10, height: 10, rx: 2, fill: runColor(r.idx) });
    const name = svgEl("text", { x: 16, y: y + barH / 2 + 4, class: "label-strong" });
    const maxChars = Math.floor((labelW - 24) / 7);
    name.textContent = r.label.length > maxChars ? r.label.slice(0, maxChars - 1) + "…" : r.label;
    // 4px rounded data end, square at the baseline.
    const rr = Math.min(4, w / 2);
    const path = w > 0 ? `M${x(0)},${y} H${x(0) + w - rr} Q${x(0) + w},${y} ${x(0) + w},${y + rr} V${y + barH - rr} Q${x(0) + w},${y + barH} ${x(0) + w - rr},${y + barH} H${x(0)} Z` : "";
    const bar = svgEl("path", { d: path, fill: css("--bar") });
    const val = svgEl("text", { x: x(0) + w + 6, y: y + barH / 2 + 4, class: "label-strong" }); val.textContent = pct(v);
    g.append(sw, name, bar, val);
    hoverable(g, r.label, [
      { value: pct(v), label: "success (all episodes)" },
      { value: pct(r.stats.mean_progress), label: "mean progress" },
      { value: pct(r.stats.wrong_target_rate), label: "wrong target" },
      { value: `${r.stats.episodes}`, label: "episodes" },
    ]);
    svg.append(g);
  });
  return svg;
}

function rampColor(v) {
  // Sequential blue (reference ramp 100 -> 700): more success = darker on light; on dark the
  // near-zero end recedes into the surface, so the ramp runs the other way.
  const steps = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"];
  const s = isDark() ? [...steps].reverse().slice(0, 12) : steps;
  const t = Math.max(0, Math.min(1, v)) * (s.length - 1), i = Math.floor(t), f = t - i;
  const a = s[i], b = s[Math.min(i + 1, s.length - 1)];
  const mix = (p, q) => Math.round(parseInt(a.slice(p, q), 16) * (1 - f) + parseInt(b.slice(p, q), 16) * f);
  return `rgb(${mix(1, 3)},${mix(3, 5)},${mix(5, 7)})`;
}
const inkOn = rgb => {
  const [r, g, b] = rgb.match(/\d+/g).map(Number);
  return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255 > 0.55 ? "#0b0b0b" : "#ffffff";
};

function heatmap(s, runs) {
  const entries = s.entries, cellW = 86, cellH = 34, gap = 2, labelW = 190, headH = 40;
  const W = labelW + runs.length * (cellW + gap), H = headH + entries.length * (cellH + gap);
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: Math.min(W, 1200), role: "img",
    "aria-label": "Success rate per entry and run" });
  runs.forEach((r, j) => {
    const cx = labelW + j * (cellW + gap) + cellW / 2;
    svg.append(svgEl("rect", { x: cx - 5, y: 6, width: 10, height: 10, rx: 2, fill: runColor(r.idx) }));
    const t = svgEl("text", { x: cx, y: 32, "text-anchor": "middle", class: "label-strong" });
    t.textContent = r.label.length > 12 ? r.label.slice(0, 11) + "…" : r.label; svg.append(t);
  });
  entries.forEach((e, i) => {
    const y = headH + i * (cellH + gap);
    const t = svgEl("text", { x: 0, y: y + cellH / 2 + 4, class: "label-strong" }); t.textContent = e.name; svg.append(t);
    runs.forEach((r, j) => {
      const st = r.entries[e.name], v = st ? st.success_rate : null, x = labelW + j * (cellW + gap);
      const fill = v == null ? css("--grid") : rampColor(v);
      const g = svgEl("g", {});
      g.append(svgEl("rect", { x, y, width: cellW, height: cellH, rx: 3, fill }));
      const lab = svgEl("text", { x: x + cellW / 2, y: y + cellH / 2 + 4, "text-anchor": "middle" });
      lab.textContent = pct(v); lab.setAttribute("style", `fill:${v == null ? css("--muted") : inkOn(fill)}`);
      g.append(lab);
      hoverable(g, `${e.name} · ${r.label}`, st ? [
        { value: pct(st.success_rate), label: "success" },
        { value: pct(st.mean_progress), label: "mean progress" },
        { value: pct(st.wrong_target_rate), label: "wrong target" },
        { value: num(st.mean_success_steps), label: "steps to success" },
      ] : [{ value: "–", label: "not run" }]);
      g.addEventListener("click", () => { state.entry = e.name; render(); document.getElementById("episodes").scrollIntoView({ behavior: "smooth" }); });
      svg.append(g);
    });
  });
  return svg;
}

function countLines(runs, W) {
  const counts = [...new Set(runs.flatMap(r => Object.keys(r.stats.per_count || {}).map(Number)))].sort((a, b) => a - b);
  if (counts.length < 2) return null;
  const H = 280, L = 44, R = 120, T = 12, B = 46;
  const x = c => L + (counts.indexOf(c) / (counts.length - 1)) * (W - L - R);
  const y = v => T + (1 - v) * (H - T - B);
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": "Success rate by nail count, per run" });
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    svg.append(svgEl("line", { x1: L, x2: W - R, y1: y(t), y2: y(t), stroke: css(t === 0 ? "--axis" : "--grid"), "stroke-width": 1 }));
    const tx = svgEl("text", { x: L - 6, y: y(t) + 4, "text-anchor": "end" }); tx.textContent = pct(t); svg.append(tx);
  }
  for (const c of counts) { const tx = svgEl("text", { x: x(c), y: H - B + 18, "text-anchor": "middle" }); tx.textContent = c; svg.append(tx); }
  const xl = svgEl("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }); xl.textContent = "nails per episode"; svg.append(xl);
  const ends = [];
  for (const r of runs) {
    const pts = counts.filter(c => r.stats.per_count[c] != null).map(c => [x(c), y(r.stats.per_count[c].success_rate)]);
    if (!pts.length) continue;
    svg.append(svgEl("polyline", { points: pts.map(p => p.join(",")).join(" "), fill: "none", stroke: runColor(r.idx),
      "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    for (const [px, py] of pts) svg.append(svgEl("circle", { cx: px, cy: py, r: 4, fill: runColor(r.idx), stroke: css("--surface-1"), "stroke-width": 2 }));
    ends.push({ r, y: pts[pts.length - 1][1], x: pts[pts.length - 1][0] });
  }
  // Direct end labels for up to 4 runs (the legend above names them all).
  if (ends.length <= 4) {
    ends.sort((a, b) => a.y - b.y);
    let last = -Infinity;
    for (const e of ends) {
      const ly = Math.max(e.y + 4, last + 14); last = ly;
      const t = svgEl("text", { x: e.x + 10, y: ly, class: "label-strong" });
      t.textContent = e.r.label.length > 16 ? e.r.label.slice(0, 15) + "…" : e.r.label; svg.append(t);
    }
  }
  // Crosshair: snaps to the nearest count, lists every run.
  const hair = svgEl("line", { y1: T, y2: H - B, stroke: css("--axis"), "stroke-width": 1, visibility: "hidden" });
  svg.append(hair);
  const hit = svgEl("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" });
  const move = ev => {
    const box = svg.getBoundingClientRect(), sx = (ev.clientX - box.left) * (W / box.width);
    const c = counts.reduce((best, k) => Math.abs(x(k) - sx) < Math.abs(x(best) - sx) ? k : best, counts[0]);
    hair.setAttribute("x1", x(c)); hair.setAttribute("x2", x(c)); hair.setAttribute("visibility", "visible");
    showTip(ev, `${c} nails`, runs.map(r => ({ color: runColor(r.idx), label: r.label,
      value: r.stats.per_count[c] ? pct(r.stats.per_count[c].success_rate) : "–" })));
  };
  hit.addEventListener("pointermove", move);
  hit.addEventListener("pointerleave", () => { hair.setAttribute("visibility", "hidden"); hideTip(); });
  svg.append(hit);
  return svg;
}

function legend(runs) {
  return el("div", { class: "runs-pick", style: "margin:2px 0 8px" }, ...runs.map(r =>
    el("span", {}, el("span", { class: "key", style: `background:${runColor(r.idx)}` }), " ", el("span", { text: r.label }))));
}

// ---- tables ----------------------------------------------------------------------------------
function runsTable(runs) {
  const t = el("table");
  t.append(el("thead", {}, el("tr", {}, ...["run", "checkpoint", "episodes", "success", "wrong target", "progress",
    "steps to success", "entry mean", "time"].map((h, i) => el("th", { class: i > 1 ? "num" : "", text: h })))));
  const body = el("tbody");
  for (const r of runs) {
    const kw = r.policy_kwargs || {};
    const ckpt = kw.pretrained ? `${kw.pretrained}${kw.subfolder ? " / " + kw.subfolder : ""}${kw.revision ? " @" + kw.revision : ""}` : (r.policy || "");
    body.append(el("tr", {},
      el("td", {}, el("span", { class: "key", style: `background:${runColor(r.idx)}` }), " ", el("span", { text: r.label })),
      el("td", { class: "muted", text: ckpt }),
      el("td", { class: "num", text: r.stats.episodes }),
      el("td", { class: "num", text: pct(r.stats.success_rate) }),
      el("td", { class: "num", text: pct(r.stats.wrong_target_rate) }),
      el("td", { class: "num", text: pct(r.stats.mean_progress) }),
      el("td", { class: "num", text: num(r.stats.mean_success_steps) }),
      el("td", { class: "num", text: pct(r.stats.entry_mean_success_rate) }),
      el("td", { class: "num", text: r.seconds == null ? "–" : r.seconds < 60 ? `${Math.round(r.seconds)} s` : `${Math.round(r.seconds / 60)} min` })));
  }
  t.append(body);
  return t;
}

function outcome(ep) {
  if (!ep) return el("span", { class: "muted", text: "–" });
  const [cls, icon, word] = ep.success ? ["good", "✓", "success"] : ep.wrong_target ? ["warning", "⚠", "wrong target"] : ["critical", "✗", "fail"];
  return el("span", { class: `out ${cls}` }, el("span", { class: "icon", "aria-hidden": "true", text: icon }), el("span", { text: word }));
}

function episodeRows(s, runs) {
  const rows = [];
  for (const e of s.entries) {
    if (state.entry !== "__all__" && state.entry !== e.name) continue;
    for (let k = 0; k < e.episodes; k++) {
      const eps = runs.map(r => (r.episodes[e.name] || [])[k] || null);
      const outs = eps.map(ep => ep ? (ep.success ? "s" : ep.wrong_target ? "w" : "f") : "-");
      const agree = outs.every(o => o === outs[0]);
      if (state.filter === "disagree" && agree) continue;
      if (state.filter === "allfail" && !outs.every(o => o === "f" || o === "w")) continue;
      if (state.filter === "allsucc" && !outs.every(o => o === "s")) continue;
      const any = eps.find(Boolean);
      rows.push({ entry: e.name, k, seed: any ? any.seed : e.seeds[0] + k, nails: any ? any.num_nails : null,
        target: any ? any.target : null, eps });
    }
  }
  return rows;
}

function episodesCard(s, runs) {
  const card = el("div", { class: "card wide", id: "episodes" });
  card.append(el("h2", { text: "Episodes" }),
    el("div", { class: "sub", text: "Every run plays the same seeded episodes, so each row is one episode across runs. Click a row to watch it in every run side by side." }));
  const entrySel = el("select", { "aria-label": "Entry" }, el("option", { value: "__all__", text: "all entries" }),
    ...s.entries.map(e => el("option", { value: e.name, text: e.name })));
  entrySel.value = state.entry;
  entrySel.addEventListener("change", () => { state.entry = entrySel.value; render(); });
  const tabs = el("div", { class: "tabs", role: "group", "aria-label": "Show episodes" });
  for (const [v, t] of [["all", "all"], ["disagree", "runs disagree"], ["allfail", "all fail"], ["allsucc", "all succeed"]]) {
    tabs.append(el("button", { type: "button", "aria-pressed": String(state.filter === v), text: t,
      onclick: () => { state.filter = v; render(); } }));
  }
  const rows = episodeRows(s, runs);
  card.append(el("div", { class: "filters", style: "margin:10px 0" }, el("label", {}, "Entry ", entrySel), tabs,
    el("span", { class: "muted", text: `${rows.length} episodes` })));
  const t = el("table");
  t.append(el("thead", {}, el("tr", {},
    el("th", { text: "entry" }), el("th", { class: "num", text: "episode" }), el("th", { class: "num", text: "seed" }),
    el("th", { class: "num", text: "nails" }),
    ...runs.map(r => el("th", {}, el("span", { class: "key", style: `background:${runColor(r.idx)}` }), " ", el("span", { text: r.label }))))));
  const body = el("tbody");
  const MAX = 1500;
  for (const row of rows.slice(0, MAX)) {
    const sel = state.selected && state.selected.entry === row.entry && state.selected.k === row.k;
    const tr = el("tr", { class: `ep${sel ? " selected" : ""}`, tabindex: "0" },
      el("td", { text: row.entry }), el("td", { class: "num", text: row.k }), el("td", { class: "num muted", text: row.seed }),
      el("td", { class: "num", text: row.nails ?? "–" }),
      ...row.eps.map(ep => {
        const td = el("td", {}, outcome(ep));
        if (ep) td.append(el("span", { class: "muted", text: `  ${ep.steps} steps · ${ep.sub_goals_done}/${ep.sub_goals}` }));
        return td;
      }));
    const open = () => { state.selected = { entry: row.entry, k: row.k }; openPlayer(row, runs); render(); };
    tr.addEventListener("click", open);
    tr.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); open(); } });
    body.append(tr);
  }
  t.append(body);
  card.append(el("div", { class: "scroll" }, t));
  if (rows.length > MAX) card.append(el("div", { class: "note", text: `showing the first ${MAX}; pick an entry to narrow down` }));
  return card;
}

// ---- side-by-side player ---------------------------------------------------------------------
const player = document.getElementById("player");
let videos = [];
let closePlayer = function () {
  videos.forEach(v => v.pause());
  player.style.display = "none"; player.replaceChildren(); videos = [];
  document.getElementById("app").classList.remove("player-open");
};
let openPlayer = function (row, runs) {
  player.replaceChildren();
  const range = el("input", { type: "range", min: 0, max: 1000, value: 0, "aria-label": "Scrub all videos" });
  const time = el("span", { class: "muted", text: "0.0 s" });
  const speed = el("select", { "aria-label": "Speed" }, ...[0.25, 0.5, 1, 2].map(v => el("option", { value: v, text: `${v}×` })));
  speed.value = 1;
  const playBtn = el("button", { type: "button", text: "Play" });
  player.append(el("div", { class: "bar" },
    el("span", { class: "title", text: `${row.entry} · episode ${row.k} · seed ${row.seed}${row.nails != null ? ` · ${row.nails} nails` : ""}` }),
    playBtn, el("button", { type: "button", text: "Restart", onclick: () => { videos.forEach(v => { v.currentTime = 0; }); } }),
    speed, range, time, el("button", { type: "button", text: "Close", onclick: () => { state.selected = null; closePlayer(); render(); } })));
  const grid = el("div", { class: "videos" });
  videos = [];
  row.eps.forEach((ep, j) => {
    const r = runs[j];
    const cap = el("figcaption", {}, el("span", { class: "key", style: `background:${runColor(r.idx)}` }), el("span", { text: r.label }), outcome(ep),
      ep ? el("span", { class: "muted", text: `${ep.steps} steps` }) : null);
    if (ep && ep.video) {
      const v = el("video", { src: ep.video, preload: "auto", muted: "", playsinline: "" });
      v.muted = true;
      videos.push(v);
      grid.append(el("figure", {}, v, cap));
    } else {
      grid.append(el("figure", {}, el("div", { class: "empty", text: ep ? "no video recorded" : "not run" }), cap));
    }
  });
  player.append(grid);
  player.style.display = "block";
  document.getElementById("app").classList.add("player-open");
  // One clock for every video: episodes run at the same control rate, so time t is step t in all.
  const longest = () => Math.max(0, ...videos.map(v => v.duration || 0));
  const lead = () => videos.reduce((a, v) => (v.duration || 0) > (a?.duration || 0) ? v : a, videos[0]);
  playBtn.addEventListener("click", () => {
    const playing = videos.some(v => !v.paused);
    videos.forEach(v => { if (playing) v.pause(); else if (v.currentTime < (v.duration || Infinity)) v.play(); });
    playBtn.textContent = playing ? "Play" : "Pause";
  });
  speed.addEventListener("change", () => videos.forEach(v => { v.playbackRate = +speed.value; }));
  range.addEventListener("input", () => {
    const t = (+range.value / 1000) * longest();
    videos.forEach(v => { v.currentTime = Math.min(t, (v.duration || t) - 0.001); });
    time.textContent = `${t.toFixed(1)} s`;
  });
  videos.forEach(v => v.addEventListener("timeupdate", () => {
    const l = lead();
    if (v !== l || !longest()) return;
    range.value = Math.round((v.currentTime / longest()) * 1000);
    time.textContent = `${v.currentTime.toFixed(1)} s`;
    for (const o of videos) if (o !== v && !o.paused && Math.abs(o.currentTime - v.currentTime) > 0.15 && o.currentTime < o.duration) o.currentTime = v.currentTime;
  }));
  videos.forEach(v => v.addEventListener("ended", () => { if (videos.every(o => o.paused || o.ended)) playBtn.textContent = "Play"; }));
};

// ---- page ------------------------------------------------------------------------------------
function render() {
  const content = document.getElementById("content");
  content.replaceChildren();
  if (!DATA.suites.length) {
    document.getElementById("filters").style.display = "none";
    content.append(el("div", { class: "empty", text: "No suite results found. Run a suite with python -m franka_sim.suite run …" }));
    return;
  }
  renderFilters();
  const s = suite(), runs = shownRuns();
  const head = el("div", { style: "margin-bottom:14px" }, el("h2", { text: s.name }),
    el("div", { class: "sub", text: `${s.description ? s.description + " · " : ""}${s.entries.length} entries · ${s.entries.reduce((a, e) => a + e.episodes, 0)} episodes · fingerprint ${s.fingerprint}` }));
  content.append(head);
  if (s.runs.some(r => !r.matches_suite)) {
    content.append(el("div", { class: "note", text: "Some runs were made with a different version of this suite and aren't comparable." }));
  }
  if (!runs.length) { content.append(el("div", { class: "empty", text: "Pick at least one run above." })); return; }

  const top = Math.max(...runs.map(r => r.stats.success_rate));
  const best = runs.filter(r => r.stats.success_rate === top);
  const bestLabel = best.length > 2 ? `best: ${best.length} runs tied` : `best: ${best.map(r => r.label).join(", ")}`;
  const grid = el("div", { class: "grid" });
  const overview = el("div", { class: "card" }, el("h2", { text: "Suite success per run" }),
    el("div", { class: "sub", text: "pooled over every episode of the suite" }),
    el("div", { class: "kpis" },
      el("div", { class: "kpi" }, el("div", { class: "v", text: pct(top) }), el("div", { class: "l", text: bestLabel })),
      el("div", { class: "kpi" }, el("div", { class: "v", text: String(runs.length) }), el("div", { class: "l", text: "runs shown" }))),
    rankedBars(runs, chartWidth()));
  grid.append(overview);
  const lines = countLines(runs, chartWidth());
  if (lines) grid.append(el("div", { class: "card" }, el("h2", { text: "Success by nail count" }),
    el("div", { class: "sub", text: "pooled over the suite's episodes with each count" }), legend(runs), lines));
  grid.append(el("div", { class: "card wide" }, el("h2", { text: "Entries" }),
    el("div", { class: "sub", text: "success rate per entry and run · click a cell to list its episodes" }),
    el("div", { style: "overflow:auto; margin-top:8px" }, heatmap(s, runs))));
  grid.append(el("div", { class: "card wide" }, el("h2", { text: "Runs" }), el("div", { class: "scroll", style: "max-height:none" }, runsTable(runs))));
  grid.append(episodesCard(s, runs));
  content.append(grid);
}

// Deep links: #suite=<name>&entry=<entry>&k=<episode>[&theme=dark|light] open that episode's
// side-by-side player, so a comparison can be shared as a URL.
function rowFor(s, runs, entry, k) {
  const e = s.entries.find(x => x.name === entry);
  if (!e || k < 0 || k >= e.episodes) return null;
  const eps = runs.map(r => (r.episodes[e.name] || [])[k] || null), any = eps.find(Boolean);
  return { entry, k, seed: any ? any.seed : e.seeds[0] + k, nails: any ? any.num_nails : null, eps };
}
function writeHash() {
  const p = new URLSearchParams({ suite: suite().name });
  if (state.selected) { p.set("entry", state.selected.entry); p.set("k", state.selected.k); }
  history.replaceState(null, "", `#${p}`);
}
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  if (p.get("theme")) document.documentElement.dataset.theme = p.get("theme");
  const i = DATA.suites.findIndex(x => x.name === p.get("suite"));
  if (i >= 0) state.suite = i;
  initSuite();
  if (p.get("entry") && p.get("k") != null) state.selected = { entry: p.get("entry"), k: +p.get("k") };
}
const _openPlayer = openPlayer, _closePlayer = closePlayer;
openPlayer = (row, runs) => { _openPlayer(row, runs); writeHash(); };
closePlayer = () => { _closePlayer(); if (DATA.suites.length) writeHash(); };

readHash();
render();
if (state.selected) {
  const row = rowFor(suite(), shownRuns(), state.selected.entry, state.selected.k);
  if (row) openPlayer(row, shownRuns()); else state.selected = null;
}
let resizeTimer;
addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(render, 150); });
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
