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
import re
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


def _natural_key(name: str) -> list:
    """Sort key that orders numbers by value: ``run_50ep`` < ``run_200ep`` < ``run_500ep``."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def collect(root: str | Path, out_dir: str | Path | None = None) -> dict:
    """Every suite and run under ``root`` as one JSON-able dict (what the report embeds)."""
    root = Path(root).expanduser().resolve()
    out_dir = Path(out_dir).resolve() if out_dir else root
    suites = []
    for lock in sorted(root.glob(f"*/{LOCK_FILE}")):
        suite_dir = lock.parent
        suite = json.loads(lock.read_text())
        runs = []
        for summary_path in sorted(suite_dir.glob("*/suite.json"), key=lambda p: _natural_key(p.parent.name)):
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
                                            "sub_goals_done", "sub_goals", "steps", "num_nails", "target",
                                            "failure_stage", "milestones")}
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
<title>Suite results</title>
<style>
.viz-root {
  color-scheme: light;
  --page: #f5f5f2; --surface-1: #ffffff; --surface-2: #f0efeb; --text-primary: #0b0b0b; --text-secondary: #52514e;
  --muted: #898781; --grid: #e7e6e0; --axis: #c3c2b7; --border: rgba(11,11,11,0.09); --wash: rgba(11,11,11,0.045);
  --shadow: 0 1px 2px rgba(0,0,0,0.04), 0 4px 14px rgba(0,0,0,0.05);
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100; --s5: #e87ba4; --s6: #008300; --s7: #6250d6; --s8: #e34948;
  --good: #0ca30c; --warning: #fab219; --critical: #d03b3b; --focus: #2a78d6;
  --good-ink: #087a08; --warning-ink: #8f5f00; --critical-ink: #b02a2a;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --page: #0d0d0d; --surface-1: #171716; --surface-2: #20201e; --text-primary: #f0efec; --text-secondary: #c3c2b7;
    --muted: #8f8d86; --grid: #2c2c2a; --axis: #3d3d3a; --border: rgba(255,255,255,0.09); --wash: rgba(255,255,255,0.06);
    --shadow: 0 1px 2px rgba(0,0,0,0.4);
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s6: #0ca30c; --s7: #9085e9; --s8: #e66767;
    --focus: #3987e5; --good-ink: #4fcf4f; --warning-ink: #f2c14e; --critical-ink: #f07a7a;
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --page: #0d0d0d; --surface-1: #171716; --surface-2: #20201e; --text-primary: #f0efec; --text-secondary: #c3c2b7;
  --muted: #8f8d86; --grid: #2c2c2a; --axis: #3d3d3a; --border: rgba(255,255,255,0.09); --wash: rgba(255,255,255,0.06);
  --shadow: 0 1px 2px rgba(0,0,0,0.4);
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s6: #0ca30c; --s7: #9085e9; --s8: #e66767;
  --focus: #3987e5; --good-ink: #4fcf4f; --warning-ink: #f2c14e; --critical-ink: #f07a7a;
}
* { box-sizing: border-box; }
body { margin: 0; background: #f5f5f2; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) body { background: #0d0d0d; } }
:root[data-theme="dark"] body { background: #0d0d0d; }
:root[data-theme="light"] body { background: #f5f5f2; }
body.modal-open { overflow: hidden; }
.viz-root { font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--text-primary); }
/* Page layout only: the tooltip and player are .viz-root too (for the palette) but must keep their own size. */
#app { background: var(--page); min-height: 100vh; }
main { max-width: 1440px; margin: 0 auto; padding: 24px 28px 80px; }
h1 { font-size: 22px; margin: 0; font-weight: 680; letter-spacing: -0.01em; }
h2 { font-size: 15px; margin: 0; font-weight: 650; }
.sub { color: var(--text-secondary); font-size: 13px; }
.muted { color: var(--muted); }
.small { font-size: 12px; }
.mono { font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: 12px; }
button, select { font: inherit; color: var(--text-primary); background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 7px; padding: 5px 11px; cursor: pointer; }
button:hover, select:hover { background: var(--surface-2); }
button:disabled { opacity: 0.4; cursor: default; }
:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }

/* top bar */
.topbar { position: sticky; top: 0; z-index: 4; display: flex; align-items: center; gap: 14px; padding: 10px 28px;
  background: color-mix(in srgb, var(--page) 88%, transparent); backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--border); }
.brand { display: flex; align-items: center; gap: 8px; font-weight: 650; }
.brand .logo { width: 18px; height: 18px; border-radius: 5px;
  background: linear-gradient(135deg, var(--s1), var(--s3)); }
.topbar .spacer { flex: 1; }
.icon-btn { width: 32px; height: 32px; padding: 0; display: inline-grid; place-items: center; font-size: 16px; }

/* suite header */
.suite-head { display: flex; justify-content: space-between; align-items: flex-end; gap: 20px; flex-wrap: wrap; margin-bottom: 18px; }
.suite-head p { margin: 4px 0 0; color: var(--text-secondary); max-width: 760px; }
.chips { display: flex; gap: 6px; flex-wrap: wrap; }
.chip { font-size: 12px; color: var(--text-secondary); background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 999px; padding: 2px 10px; white-space: nowrap; }
.shared { margin: -8px 0 14px; font-size: 12px; color: var(--muted); overflow-wrap: anywhere; }
.shared b { color: var(--text-secondary); font-weight: 600; }

/* run cards */
.section-title { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; margin: 26px 0 10px; flex-wrap: wrap; }
.run-cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 12px; }
.run-card { text-align: left; display: block; width: 100%; padding: 14px 16px 12px; border-radius: 12px; background: var(--surface-1);
  border: 1px solid var(--border); box-shadow: var(--shadow); position: relative; overflow: hidden; cursor: pointer; }
.run-card:hover { background: var(--surface-1); border-color: color-mix(in srgb, var(--c) 50%, var(--border)); }
.run-card::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--c); }
.run-card.off { opacity: 0.45; box-shadow: none; }
.run-card.off::before { background: var(--axis); }
.rc-top { display: flex; align-items: center; gap: 8px; }
.rc-name { font-weight: 650; font-size: 15px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.badge { font-size: 11px; font-weight: 600; padding: 1px 7px; border-radius: 999px; background: var(--surface-2); color: var(--text-secondary); white-space: nowrap; }
.rc-top .check { margin-left: auto; font-size: 12px; color: var(--muted); }
.rc-full { font-size: 11.5px; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; margin-top: 1px; }
.rc-big { font-size: 30px; font-weight: 680; font-variant-numeric: tabular-nums; margin-top: 8px; line-height: 1.1; }
.rc-big span { font-size: 13px; font-weight: 500; color: var(--text-secondary); margin-left: 4px; }
.meter { height: 6px; border-radius: 3px; background: var(--surface-2); margin: 8px 0 10px; position: relative; overflow: hidden; }
.meter i { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 3px; }
.meter i.prog { opacity: 0.3; }
.rc-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; margin: 0; }
.rc-stats dt { font-size: 11px; color: var(--muted); }
.rc-stats dd { margin: 0; font-weight: 600; font-variant-numeric: tabular-nums; }

/* cards */
.grid2 { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px; }
@media (max-width: 980px) { .grid2 { grid-template-columns: minmax(0, 1fr); } }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; min-width: 0; box-shadow: var(--shadow); }
.card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 12px; flex-wrap: wrap; }
.card-head .sub { margin-top: 2px; }
.seg { display: inline-flex; background: var(--surface-2); border-radius: 8px; padding: 2px; gap: 2px; flex-wrap: wrap; }
.seg button { border: 0; background: transparent; padding: 4px 10px; border-radius: 6px; font-size: 13px; color: var(--text-secondary); }
.seg button:hover { background: var(--wash); }
.seg button[aria-pressed="true"] { background: var(--surface-1); color: var(--text-primary); font-weight: 600; box-shadow: 0 1px 2px rgba(0,0,0,0.12); }
.seg button .n { color: var(--muted); font-weight: 500; margin-left: 4px; font-variant-numeric: tabular-nums; }
svg text { fill: var(--text-secondary); font-size: 12px; font-variant-numeric: tabular-nums; }
svg .label-strong { fill: var(--text-primary); font-weight: 600; }
svg .tick-n { fill: var(--muted); font-size: 11px; }

/* heatmap */
.heat { display: grid; gap: 3px; align-items: stretch; }
.heat .hh { font-size: 12px; font-weight: 600; text-align: center; padding: 0 2px 4px; display: flex; gap: 5px; align-items: center;
  justify-content: center; white-space: nowrap; overflow: hidden; }
.heat .rh { display: flex; flex-direction: column; justify-content: center; padding-right: 10px; min-width: 0; }
.heat .rh b { font-weight: 600; font-size: 13px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.heat .rh span { font-size: 11.5px; color: var(--muted); }
.heat .cell { border: 0; border-radius: 6px; min-height: 44px; font-weight: 600; font-variant-numeric: tabular-nums; padding: 0; }
.heat .cell:hover { outline: 2px solid var(--text-primary); outline-offset: -2px; background-image: none; }
.heat .cell.sel { outline: 2px solid var(--focus); outline-offset: 1px; }
.ramp { display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--muted); margin-top: 10px; }
.ramp i { display: inline-block; width: 120px; height: 8px; border-radius: 4px; }

/* table */
table { border-collapse: separate; border-spacing: 0; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th { color: var(--text-secondary); font-weight: 600; font-size: 12px; position: sticky; top: 0; background: var(--surface-1); z-index: 1; }
td.num, th.num { text-align: right; }
.scroll { overflow: auto; max-height: 620px; margin: 0 -18px -16px; padding: 0 8px; border-top: 1px solid var(--grid); }
tr.ep { cursor: pointer; }
tr.ep:hover td { background: var(--wash); }
tr.ep td:first-child { position: relative; padding-left: 26px; }
tr.ep td:first-child::before { content: "▶"; position: absolute; left: 8px; font-size: 10px; color: var(--muted); opacity: 0; top: 50%; transform: translateY(-50%); }
tr.ep:hover td:first-child::before, tr.ep.selected td:first-child::before { opacity: 1; color: var(--focus); }
tr.ep.selected td { background: color-mix(in srgb, var(--focus) 10%, transparent); }
th .dot { margin-right: 6px; }
.dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; background: var(--c); flex: none; }
.epc { display: inline-grid; grid-template-columns: 104px 44px 34px 40px; align-items: center; gap: 6px; }
.mini { height: 4px; border-radius: 2px; background: var(--surface-2); position: relative; overflow: hidden; }
.mini i { position: absolute; left: 0; top: 0; bottom: 0; background: var(--c); border-radius: 2px; }
.out { display: inline-flex; gap: 5px; align-items: center; font-size: 12px; font-weight: 600; padding: 1px 8px 1px 6px;
  border-radius: 999px; white-space: nowrap; width: fit-content; }
.out .icon { font-weight: 800; }
.out.good { color: var(--good-ink); background: color-mix(in srgb, var(--good) 13%, transparent); }
.out.critical { color: var(--critical-ink); background: color-mix(in srgb, var(--critical) 12%, transparent); }
.out.warning { color: var(--warning-ink); background: color-mix(in srgb, var(--warning) 18%, transparent); }
details.card summary { cursor: pointer; font-weight: 650; list-style: none; display: flex; justify-content: space-between; }
details.card summary::-webkit-details-marker { display: none; }
details.card summary::after { content: "▾"; color: var(--muted); }
details.card:not([open]) summary::after { content: "▸"; }
details.card .tbl { overflow: auto; margin-top: 10px; }
.empty { color: var(--muted); padding: 32px 0; text-align: center; }

/* tooltip */
.tooltip { position: fixed; pointer-events: none; background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 10px; box-shadow: 0 6px 20px rgba(0,0,0,0.16); font-size: 12px; display: none; z-index: 30;
  max-width: 340px; }
.tooltip .t-title { color: var(--text-secondary); margin-bottom: 4px; font-weight: 600; }
.tooltip .t-row { display: flex; gap: 8px; align-items: center; }
.tooltip .t-row strong { font-size: 13px; font-variant-numeric: tabular-nums; min-width: 38px; }

/* player */
.player[hidden] { display: none; }
.player { position: fixed; inset: 0; z-index: 20; display: flex; align-items: stretch; justify-content: center; padding: 18px; }
.pl-backdrop { position: absolute; inset: 0; background: rgba(0,0,0,0.62); backdrop-filter: blur(3px); }
.pl-panel { position: relative; display: flex; flex-direction: column; width: 100%; max-width: 1700px; background: var(--page);
  border: 1px solid var(--border); border-radius: 14px; box-shadow: 0 20px 60px rgba(0,0,0,0.4); overflow: hidden; }
.pl-head { display: flex; align-items: center; gap: 14px; padding: 12px 16px; border-bottom: 1px solid var(--border); background: var(--surface-1); flex-wrap: wrap; }
.pl-title { font-size: 16px; font-weight: 650; }
.pl-title .muted { font-weight: 400; font-size: 13px; margin-left: 6px; }
.pl-head .spacer { flex: 1; }
.pl-nav { display: flex; gap: 6px; align-items: center; }
.pl-stage { flex: 1; min-height: 0; padding: 16px; display: flex; align-items: center; justify-content: center; overflow: auto; }
.pl-grid { display: grid; gap: 12px; justify-content: center; align-content: center; }
.tile { margin: 0; background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
.tile figcaption { height: 34px; display: flex; align-items: center; gap: 7px; padding: 0 10px; font-size: 12.5px;
  border-top: 3px solid var(--c); white-space: nowrap; overflow: hidden; }
.tile figcaption b { font-size: 13px; overflow: hidden; text-overflow: ellipsis; }
.tile figcaption .muted { margin-left: auto; font-variant-numeric: tabular-nums; }
.frame { position: relative; aspect-ratio: var(--ar, 1); background: #000; }
.frame video { width: 100%; height: 100%; display: block; object-fit: contain; transition: filter 0.2s; }
.tile.ended video { filter: saturate(0.35) brightness(0.7); }
.end-badge { position: absolute; left: 50%; bottom: 12px; transform: translateX(-50%); padding: 5px 12px; border-radius: 999px;
  font-size: 12.5px; font-weight: 650; background: rgba(15,15,15,0.82); color: #fff; opacity: 0; transition: opacity 0.2s; white-space: nowrap; }
.end-badge.good .icon { color: #5fe35f; } .end-badge.critical .icon { color: #ff7b7b; } .end-badge.warning .icon { color: #ffc94d; }
.tile.ended .end-badge { opacity: 1; }
.novideo { position: absolute; inset: 0; display: grid; place-items: center; color: #aaa; font-size: 13px; }
.pl-controls { display: flex; align-items: center; gap: 10px; padding: 10px 16px 6px; background: var(--surface-1); border-top: 1px solid var(--border); flex-wrap: wrap; }
.pl-controls .play { width: 40px; height: 40px; border-radius: 50%; padding: 0; font-size: 15px; background: var(--text-primary); color: var(--page); border: 0; }
.pl-controls .play:hover { background: var(--text-secondary); }
.timeline { flex: 1; min-width: 200px; position: relative; height: 30px; display: flex; align-items: center; }
.timeline input { width: 100%; margin: 0; accent-color: var(--text-primary); position: relative; z-index: 1; background: transparent; }
.tl-mark { position: absolute; top: 1px; width: 2px; height: 9px; background: var(--c); border-radius: 1px; transform: translateX(-1px); }
.pl-time { font-variant-numeric: tabular-nums; font-size: 13px; min-width: 150px; text-align: right; }
.pl-keys { padding: 0 16px 10px; background: var(--surface-1); font-size: 11.5px; color: var(--muted); }
.pl-keys kbd { font: 11px ui-monospace, Menlo, monospace; border: 1px solid var(--border); border-bottom-width: 2px; border-radius: 4px; padding: 0 4px; background: var(--surface-2); }
@media (max-width: 700px) { main, .topbar { padding-left: 16px; padding-right: 16px; } .player { padding: 0; } .pl-panel { border-radius: 0; } }
</style>
</head>
<body>
<div class="viz-root" id="app">
  <header class="topbar">
    <div class="brand"><span class="logo" aria-hidden="true"></span><span>Suite results</span></div>
    <select id="suite" aria-label="Suite"></select>
    <span class="spacer"></span>
    <span class="muted small" id="generated"></span>
    <button id="theme" class="icon-btn" type="button" aria-label="Toggle dark mode" title="Toggle theme">◐</button>
  </header>
  <main id="content"></main>
</div>
<div class="tooltip viz-root" id="tooltip" role="tooltip"></div>
<div class="player viz-root" id="player" role="dialog" aria-modal="true" aria-label="Episode player" hidden></div>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const SLOTS = 8;
const $ = id => document.getElementById(id);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null) continue;
    if (k === "text") n.textContent = v; else if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v); else n.setAttribute(k, v);
  }
  for (const kid of kids) if (kid != null) n.append(kid);
  return n;
};
const svgEl = (tag, attrs = {}, text) => {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text != null) n.textContent = text;
  return n;
};
const pct = v => v == null ? "–" : `${Math.round(v * 100)}%`;
const num = (v, d = 0) => v == null ? "–" : Number(v).toFixed(d);
const css = name => getComputedStyle($("app")).getPropertyValue(name).trim();
// A run's color follows the run (its index in the suite's label-sorted list), never its rank
// or which runs are shown: hiding runs never repaints the others.
const runVar = i => `var(--s${(i % SLOTS) + 1})`;
const isDark = () => getComputedStyle($("app")).colorScheme === "dark";

// ---- theme ---------------------------------------------------------------------------------
$("theme").addEventListener("click", () => {
  document.documentElement.dataset.theme = isDark() ? "light" : "dark";
  if (state.selected || location.hash) writeHash();
  render();
});

// ---- tooltip -------------------------------------------------------------------------------
const tip = $("tooltip");
function showTip(ev, title, rows) {
  tip.replaceChildren(el("div", { class: "t-title", text: title }));
  for (const r of rows) {
    const row = el("div", { class: "t-row" });
    if (r.color) row.append(el("span", { class: "dot", style: `--c:${r.color}` }));
    row.append(el("strong", { text: r.value }), el("span", { text: r.label || "" }));
    tip.append(row);
  }
  tip.style.display = "block";
  const box = ev.target.getBoundingClientRect ? ev.target.getBoundingClientRect() : { right: 0, top: 0 };
  const x = ev.clientX ?? box.right, y = ev.clientY ?? box.top;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = `${Math.min(x + 14, innerWidth - w - 8)}px`;
  tip.style.top = `${Math.max(8, Math.min(y + 14, innerHeight - h - 8))}px`;
}
const hideTip = () => { tip.style.display = "none"; };
function hoverable(node, title, rows) {
  const show = ev => showTip(ev, title, typeof rows === "function" ? rows() : rows);
  node.addEventListener("pointermove", show); node.addEventListener("focus", show);
  node.addEventListener("pointerleave", hideTip); node.addEventListener("blur", hideTip);
}

// ---- run names -----------------------------------------------------------------------------
// Checkpoint labels share long prefixes/suffixes ("dit_..._200ep-best_model_success"); show
// only the part that differs, and the shared part once.
function shortNames(labels) {
  const full = { names: labels.slice(), prefix: "", suffix: "" };
  if (labels.length < 2) return full;
  const toks = labels.map(l => l.split(/(?<=[_\-.\/ :@])/));
  let p = 0;
  while (toks.every(t => p < t.length - 1 && t[p] === toks[0][p])) p++;
  let q = 0;
  while (toks.every(t => q < t.length - p - 1 && t[t.length - 1 - q] === toks[0][toks[0].length - 1 - q])) q++;
  const names = toks.map(t => t.slice(p, t.length - q).join("").replace(/^[_\-.\/ :@]+|[_\-.\/ :@]+$/g, ""));
  if (names.some(n => !n) || new Set(names).size !== names.length) return full;
  return { names, prefix: toks[0].slice(0, p).join(""), suffix: toks[0].slice(toks[0].length - q).join("") };
}

// ---- state ---------------------------------------------------------------------------------
const state = { suite: 0, shown: new Set(), entry: "__all__", filter: "all", metric: "success", selected: null,
                runs: [], naming: null };
const suite = () => DATA.suites[state.suite];
const shownRuns = () => state.runs.filter(r => state.shown.has(r.idx));

if (DATA.generated) $("generated").textContent = `generated ${DATA.generated.replace("T", " ")}`;
$("generated").title = DATA.root || "";

function initSuite() {
  const s = suite();
  state.naming = shortNames(s.runs.map(r => r.label));
  state.runs = s.runs.map((r, i) => ({ ...r, idx: i, short: state.naming.names[i] }));
  state.shown = new Set(s.runs.map((_, i) => i).slice(0, SLOTS));
  state.entry = "__all__"; state.filter = "all"; state.selected = null;
  if (!$("player").hidden) closePlayer();
}

function seg(options, value, onpick, label) {
  const g = el("div", { class: "seg", role: "group", "aria-label": label });
  for (const o of options) {
    g.append(el("button", { type: "button", "aria-pressed": String(o.value === value),
      onclick: () => onpick(o.value) }, o.label, o.n != null ? el("span", { class: "n", text: o.n }) : null));
  }
  return g;
}

// ---- outcomes ------------------------------------------------------------------------------
const outKind = ep => ep.success ? ["good", "✓", "success"] : ep.wrong_target ? ["warning", "⚠", "wrong target"] : ["critical", "✗", "fail"];
function outcome(ep) {
  if (!ep) return el("span", { class: "muted", text: "–" });
  const [cls, icon, word] = outKind(ep);
  return el("span", { class: `out ${cls}` }, el("span", { class: "icon", "aria-hidden": "true", text: icon }), el("span", { text: word }));
}
const epProgress = ep => ep.sub_goals ? (ep.sub_goals_done || 0) / ep.sub_goals : (ep.progress || 0);

// ---- header + run cards --------------------------------------------------------------------
function entryMeta(e) {
  const kw = e.task_kwargs || {}, bits = [];
  if (kw.num_nails != null) bits.push(Array.isArray(kw.num_nails) ? `${kw.num_nails[0]}–${kw.num_nails[1]} nails` : `${kw.num_nails} nails`);
  for (const [k, v] of Object.entries(kw)) if (k !== "num_nails") bits.push(`${k}=${JSON.stringify(v)}`);
  bits.push(`${e.episodes} ep`);
  return bits.join(" · ");
}

function suiteHead(s) {
  const total = s.entries.reduce((a, e) => a + e.episodes, 0);
  const tasks = [...new Set(s.entries.map(e => e.task))];
  const frag = document.createDocumentFragment();
  frag.append(el("div", { class: "suite-head" },
    el("div", {}, el("h1", { text: s.name }), s.description ? el("p", { text: s.description }) : null),
    el("div", { class: "chips" },
      el("span", { class: "chip", text: tasks.join(", ") }),
      el("span", { class: "chip", text: `${s.entries.length} entries` }),
      el("span", { class: "chip", text: `${total} episodes` }),
      el("span", { class: "chip", text: `${s.runs.length} runs` }),
      el("span", { class: "chip mono", title: "suite fingerprint", text: s.fingerprint.slice(0, 10) }))));
  const n = state.naming;
  if (n.prefix || n.suffix) {
    frag.append(el("div", { class: "shared" }, "Run names are shortened; every run is ",
      el("span", { class: "mono" }, n.prefix, el("b", { text: "‹name›" }), n.suffix)));
  }
  if (s.runs.some(r => !r.matches_suite)) {
    frag.append(el("div", { class: "shared", text: "⚠ Some runs were made with a different version of this suite and aren't comparable." }));
  }
  return frag;
}

function runCards() {
  const wrap = document.createDocumentFragment();
  const shown = shownRuns();
  const top = shown.length ? Math.max(...shown.map(r => r.stats.success_rate)) : null;
  wrap.append(el("div", { class: "section-title" }, el("h2", { text: "Runs" }),
    el("span", { class: "sub", text: "click a run to hide or show it everywhere" })));
  const grid = el("div", { class: "run-cards" });
  for (const r of state.runs) {
    const on = state.shown.has(r.idx), st = r.stats;
    const best = on && shown.length > 1 && st.success_rate === top && top > 0;
    const card = el("button", { type: "button", class: `run-card${on ? "" : " off"}`, style: `--c:${runVar(r.idx)}`,
      "aria-pressed": String(on), title: r.label },
      el("div", { class: "rc-top" }, el("span", { class: "dot" }), el("span", { class: "rc-name", text: r.short }),
        best ? el("span", { class: "badge", text: "best" }) : null,
        el("span", { class: "check", text: on ? "shown" : "hidden" })),
      r.short !== r.label ? el("div", { class: "rc-full", text: r.label }) : null,
      el("div", { class: "rc-big" }, pct(st.success_rate), el("span", { text: "success" })),
      el("div", { class: "meter", "aria-hidden": "true" },
        el("i", { class: "prog", style: `width:${(st.mean_progress || 0) * 100}%;background:var(--c)` }),
        el("i", { style: `width:${(st.success_rate || 0) * 100}%;background:var(--c)` })),
      el("dl", { class: "rc-stats" },
        el("div", {}, el("dt", { text: "progress" }), el("dd", { text: pct(st.mean_progress) })),
        el("div", {}, el("dt", { text: "steps to ✓" }), el("dd", { text: num(st.mean_success_steps) })),
        el("div", {}, el("dt", { text: "wrong target" }), el("dd", { text: pct(st.wrong_target_rate) }))));
    card.addEventListener("click", () => {
      if (on) state.shown.delete(r.idx);
      else if (state.shown.size >= SLOTS) { alert(`At most ${SLOTS} runs at once.`); return; }
      else state.shown.add(r.idx);
      render();
    });
    grid.append(card);
  }
  wrap.append(grid);
  return wrap;
}

// ---- charts --------------------------------------------------------------------------------
const metricOf = (o, metric) => o == null ? null : metric === "success" ? o.success_rate : o.mean_progress;
const metricName = m => m === "success" ? "success" : "mean progress";

function countLines(runs, W, metric) {
  const counts = [...new Set(runs.flatMap(r => Object.keys(r.stats.per_count || {}).map(Number)))].sort((a, b) => a - b);
  if (counts.length < 2) return null;
  const longest = Math.max(...runs.map(r => r.short.length));
  const H = 290, L = 46, R = Math.min(150, 18 + longest * 7.2), T = 14, B = 52;
  const x = c => L + (counts.indexOf(c) / (counts.length - 1)) * (W - L - R);
  const y = v => T + (1 - v) * (H - T - B);
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img",
    "aria-label": `${metricName(metric)} by nail count, per run` });
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    svg.append(svgEl("line", { x1: L, x2: W - R, y1: y(t), y2: y(t), style: `stroke:var(${t === 0 ? "--axis" : "--grid"})`, "stroke-width": 1 }));
    svg.append(svgEl("text", { x: L - 8, y: y(t) + 4, "text-anchor": "end" }, pct(t)));
  }
  for (const c of counts) {
    const n = Math.max(...runs.map(r => r.stats.per_count[c]?.episodes || 0));
    svg.append(svgEl("text", { x: x(c), y: H - B + 18, "text-anchor": "middle", class: "label-strong" }, c));
    svg.append(svgEl("text", { x: x(c), y: H - B + 32, "text-anchor": "middle", class: "tick-n" }, `n=${n}`));
  }
  svg.append(svgEl("text", { x: (L + W - R) / 2, y: H - 2, "text-anchor": "middle" }, "nails per episode"));
  const ends = [];
  for (const r of runs) {
    const pts = counts.filter(c => r.stats.per_count[c] != null).map(c => [x(c), y(metricOf(r.stats.per_count[c], metric))]);
    if (!pts.length) continue;
    svg.append(svgEl("polyline", { points: pts.map(p => p.join(",")).join(" "), fill: "none", style: `stroke:${runVar(r.idx)}`,
      "stroke-width": 2.25, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    for (const [px, py] of pts) svg.append(svgEl("circle", { cx: px, cy: py, r: 4, style: `fill:${runVar(r.idx)};stroke:var(--surface-1)`, "stroke-width": 2 }));
    ends.push({ r, y: pts[pts.length - 1][1], x: pts[pts.length - 1][0] });
  }
  // Direct end labels, nudged apart so they never overlap.
  ends.sort((a, b) => a.y - b.y);
  let last = -Infinity;
  for (const e of ends) {
    const ly = Math.max(e.y + 4, last + 15); last = ly;
    svg.append(svgEl("text", { x: e.x + 10, y: ly, class: "label-strong", style: `fill:${runVar(e.r.idx)}` }, e.r.short));
  }
  const hair = svgEl("line", { y1: T, y2: H - B, style: "stroke:var(--axis)", "stroke-width": 1, visibility: "hidden" });
  svg.append(hair);
  const hit = svgEl("rect", { x: L - 10, y: T, width: W - L - R + 20, height: H - T - B, fill: "transparent" });
  hit.addEventListener("pointermove", ev => {
    const box = svg.getBoundingClientRect(), sx = (ev.clientX - box.left) * (W / box.width);
    const c = counts.reduce((best, k) => Math.abs(x(k) - sx) < Math.abs(x(best) - sx) ? k : best, counts[0]);
    hair.setAttribute("x1", x(c)); hair.setAttribute("x2", x(c)); hair.setAttribute("visibility", "visible");
    showTip(ev, `${c} nails · ${metricName(metric)}`, runs.map(r => {
      const pc = r.stats.per_count[c];
      return { color: runVar(r.idx), label: pc ? `${r.short}  (n=${pc.episodes})` : r.short, value: pc ? pct(metricOf(pc, metric)) : "–" };
    }));
  });
  hit.addEventListener("pointerleave", () => { hair.setAttribute("visibility", "hidden"); hideTip(); });
  svg.append(hit);
  return svg;
}

const RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"];
function rampColor(v) {
  // Sequential blue: more = darker on light; on dark the low end recedes into the surface.
  const s = isDark() ? [...RAMP].reverse().slice(0, 12) : RAMP;
  const t = Math.max(0, Math.min(1, v)) * (s.length - 1), i = Math.floor(t), f = t - i;
  const a = s[i], b = s[Math.min(i + 1, s.length - 1)];
  const mix = (p, q) => Math.round(parseInt(a.slice(p, q), 16) * (1 - f) + parseInt(b.slice(p, q), 16) * f);
  return `rgb(${mix(1, 3)},${mix(3, 5)},${mix(5, 7)})`;
}
const inkOn = rgb => {
  const [r, g, b] = rgb.match(/\d+/g).map(Number);
  return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255 > 0.55 ? "#0b0b0b" : "#ffffff";
};

function heatmap(s, runs, metric) {
  const g = el("div", { class: "heat", style: `grid-template-columns: minmax(110px, 200px) repeat(${runs.length}, minmax(58px, 1fr))` });
  g.append(el("div"));
  for (const r of runs) g.append(el("div", { class: "hh", style: `--c:${runVar(r.idx)}`, title: r.label }, el("span", { class: "dot" }), el("span", { text: r.short })));
  for (const e of s.entries) {
    g.append(el("div", { class: "rh" }, el("b", { text: e.name, title: e.name }), el("span", { text: entryMeta(e) })));
    for (const r of runs) {
      const st = r.entries[e.name], v = metricOf(st, metric);
      const fill = v == null ? css("--grid") : rampColor(v);
      const cell = el("button", { type: "button", class: `cell${state.entry === e.name ? " sel" : ""}`,
        style: `background:${fill};color:${v == null ? css("--muted") : inkOn(fill)}`, text: pct(v),
        "aria-label": `${e.name}, ${r.short}: ${pct(v)} ${metricName(metric)}` });
      hoverable(cell, `${e.name} · ${r.short}`, st ? [
        { value: pct(st.success_rate), label: "success" },
        { value: pct(st.mean_progress), label: "mean progress" },
        { value: pct(st.wrong_target_rate), label: "wrong target" },
        { value: num(st.mean_success_steps), label: "steps to success" },
      ] : [{ value: "–", label: "not run" }]);
      cell.addEventListener("click", () => {
        hideTip(); state.entry = state.entry === e.name ? "__all__" : e.name; render();
        $("episodes").scrollIntoView({ behavior: "smooth", block: "start" });
      });
      g.append(cell);
    }
  }
  return g;
}

// ---- episodes ------------------------------------------------------------------------------
const FILTERS = [["all", "All"], ["disagree", "Runs disagree"], ["allfail", "All fail"], ["allsucc", "All succeed"]];
function passes(filter, eps) {
  const outs = eps.map(ep => ep ? (ep.success ? "s" : ep.wrong_target ? "w" : "f") : "-");
  if (filter === "disagree") return !outs.every(o => o === outs[0]);
  if (filter === "allfail") return outs.every(o => o === "f" || o === "w");
  if (filter === "allsucc") return outs.every(o => o === "s");
  return true;
}
function episodeRows(s, runs, entry = state.entry, filter = state.filter) {
  const rows = [];
  for (const e of s.entries) {
    if (entry !== "__all__" && entry !== e.name) continue;
    for (let k = 0; k < e.episodes; k++) {
      const eps = runs.map(r => (r.episodes[e.name] || [])[k] || null);
      if (!passes(filter, eps)) continue;
      const any = eps.find(Boolean);
      rows.push({ entry: e.name, k, seed: any ? any.seed : e.seeds[0] + k, nails: any ? any.num_nails : null, eps });
    }
  }
  return rows;
}

function epCell(ep, r) {
  if (!ep) return el("td", { class: "muted", text: "–" });
  return el("td", {}, el("div", { class: "epc", style: `--c:${runVar(r.idx)}` }, outcome(ep),
    el("span", { class: "mini", title: `progress ${pct(epProgress(ep))}${ep.failure_stage ? " · failed at: " + ep.failure_stage : ""}` }, el("i", { style: `width:${epProgress(ep) * 100}%` })),
    el("span", { class: "muted small", text: ep.sub_goals != null ? `${ep.sub_goals_done}/${ep.sub_goals}` : pct(ep.progress) }),
    el("span", { class: "muted small", style: "text-align:right", text: ep.steps })));
}

// ---- failure stages ------------------------------------------------------------------------
// Runs recorded with stage tracking carry `failure_stage` (null on success) and `milestones` on
// each episode; older runs have neither and are listed as "not recorded".
function stageCard(s, runs) {
  const names = [];
  for (const r of runs) for (const eps of Object.values(r.episodes)) for (const ep of eps)
    if (ep && ep.milestones) for (const n of Object.keys(ep.milestones)) if (!names.includes(n)) names.push(n);
  if (!names.length) return null;
  const cols = [...names, "wrong target"];
  const card = el("div", { class: "card", style: "margin-top:16px" });
  card.append(el("div", { class: "card-head" }, el("div", {},
    el("h2", { text: "Where episodes fail" }),
    el("div", { class: "sub", text: `Share of ${state.entry === "__all__" ? "all" : state.entry} episodes by the first milestone never reached (stages in task order). Follows the entry picker below.` }))));
  const t = el("table");
  t.append(el("thead", {}, el("tr", {}, el("th", { text: "Run" }), ...cols.map(c => el("th", { class: "num", text: c })), el("th", { class: "num", text: "success" }))));
  const body = el("tbody");
  for (const r of runs) {
    const eps = Object.entries(r.episodes).filter(([e]) => state.entry === "__all__" || e === state.entry).flatMap(([, v]) => v).filter(Boolean);
    const tr = el("tr", {}, el("td", {}, el("span", { class: "dot", style: `--c:${runVar(r.idx)}` }), " ", el("span", { text: r.short, title: r.label })));
    if (!eps.length || !eps.some(ep => ep.milestones)) {
      tr.append(el("td", { class: "muted", colspan: cols.length + 1, text: "stages not recorded for this run (re-run to get them)" }));
    } else {
      const n = eps.length;
      for (const c of cols) {
        const k = eps.filter(ep => ep.failure_stage === c).length, v = k / n;
        const fill = k ? rampColor(Math.min(1, v * 1.5)) : "transparent";
        tr.append(el("td", { class: "num", style: `background:${fill};color:${k ? inkOn(fill) : "var(--muted)"}`, title: `${k} of ${n} episodes`, text: k ? `${pct(v)} (${k})` : "–" }));
      }
      const ok = eps.filter(ep => ep.success).length;
      tr.append(el("td", { class: "num", text: `${pct(ok / n)} (${ok})` }));
    }
    body.append(tr);
  }
  t.append(body);
  card.append(el("div", { style: "overflow:auto" }, t));
  return card;
}

function episodesCard(s, runs) {
  const card = el("div", { class: "card", id: "episodes" });
  const entryOpts = [{ value: "__all__", label: "All entries" }, ...s.entries.map(e => ({ value: e.name, label: e.name }))];
  const entryPick = s.entries.length <= 6
    ? seg(entryOpts, state.entry, v => { state.entry = v; render(); }, "Entry")
    : (() => { const sel = el("select", { "aria-label": "Entry" }, ...entryOpts.map(o => el("option", { value: o.value, text: o.label })));
        sel.value = state.entry; sel.addEventListener("change", () => { state.entry = sel.value; render(); }); return sel; })();
  const filterPick = seg(FILTERS.map(([v, l]) => ({ value: v, label: l, n: episodeRows(s, runs, state.entry, v).length })),
    state.filter, v => { state.filter = v; render(); }, "Show episodes");
  card.append(el("div", { class: "card-head" },
    el("div", {}, el("h2", { text: "Episodes" }),
      el("div", { class: "sub", text: "Every run plays the same seeded episodes, so a row is one episode across runs. Click a row to watch them side by side." })),
    el("div", { style: "display:flex;gap:10px;flex-wrap:wrap" }, entryPick, filterPick)));
  const rows = episodeRows(s, runs);
  const t = el("table");
  t.append(el("thead", {}, el("tr", {},
    el("th", { text: "entry" }), el("th", { class: "num", text: "#" }), el("th", { class: "num", text: "seed" }),
    el("th", { class: "num", text: "nails" }),
    ...runs.map(r => el("th", { title: r.label }, el("span", { class: "dot", style: `--c:${runVar(r.idx)}` }), r.short,
      el("span", { class: "muted", style: "font-weight:400", text: "  · progress · steps" }))))));
  const body = el("tbody");
  const MAX = 1500;
  for (const row of rows.slice(0, MAX)) {
    const sel = state.selected && state.selected.entry === row.entry && state.selected.k === row.k;
    const tr = el("tr", { class: `ep${sel ? " selected" : ""}`, tabindex: "0", "data-key": `${row.entry}#${row.k}` },
      el("td", { text: row.entry }), el("td", { class: "num", text: row.k }), el("td", { class: "num muted mono", text: row.seed }),
      el("td", { class: "num", text: row.nails ?? "–" }), ...row.eps.map((ep, j) => epCell(ep, runs[j])));
    const open = () => openPlayer(row, runs);
    tr.addEventListener("click", open);
    tr.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); open(); } });
    body.append(tr);
  }
  t.append(body);
  card.append(rows.length ? el("div", { class: "scroll" }, t) : el("div", { class: "empty", text: "No episodes match this filter." }));
  if (rows.length > MAX) card.append(el("div", { class: "sub", style: "margin-top:24px", text: `showing the first ${MAX}; pick an entry to narrow down` }));
  return card;
}

function runsDetails(runs) {
  const d = el("details", { class: "card" }, el("summary", { text: "Run details" }));
  const t = el("table");
  t.append(el("thead", {}, el("tr", {}, ...["run", "checkpoint", "obs", "cameras", "action", "episodes", "success",
    "wrong target", "progress", "steps to ✓", "time"].map((h, i) => el("th", { class: i > 4 ? "num" : "", text: h })))));
  const body = el("tbody");
  for (const r of runs) {
    const kw = r.policy_kwargs || {}, st = r.settings || {};
    const ckpt = kw.pretrained ? `${kw.pretrained}${kw.subfolder ? " / " + kw.subfolder : ""}${kw.revision ? " @" + kw.revision : ""}` : (r.policy || "");
    body.append(el("tr", {},
      el("td", { title: r.label }, el("span", { class: "dot", style: `--c:${runVar(r.idx)};margin-right:6px` }), r.short),
      el("td", { class: "muted mono", text: ckpt }),
      el("td", { text: st.obs_mode || "–" }), el("td", { text: (st.cameras || []).join(", ") || "–" }),
      el("td", { text: st.action_mode || "–" }),
      el("td", { class: "num", text: r.stats.episodes }), el("td", { class: "num", text: pct(r.stats.success_rate) }),
      el("td", { class: "num", text: pct(r.stats.wrong_target_rate) }), el("td", { class: "num", text: pct(r.stats.mean_progress) }),
      el("td", { class: "num", text: num(r.stats.mean_success_steps) }),
      el("td", { class: "num", text: r.seconds == null ? "–" : r.seconds < 60 ? `${Math.round(r.seconds)} s` : `${Math.round(r.seconds / 60)} min` })));
  }
  t.append(body);
  d.append(el("div", { class: "tbl" }, t));
  return d;
}

// ---- page ----------------------------------------------------------------------------------
function renderSuitePicker() {
  const select = $("suite");
  if (!select.options.length) {
    DATA.suites.forEach((s, i) => select.append(el("option", { value: i, text: s.name })));
    select.addEventListener("change", () => { state.suite = +select.value; initSuite(); writeHash(); render(); });
  }
  select.value = state.suite;
  select.hidden = DATA.suites.length < 2;
}

function render() {
  hideTip();
  const content = $("content");
  const scroll = scrollY;
  content.replaceChildren();
  if (!DATA.suites.length) {
    $("suite").hidden = true;
    content.append(el("div", { class: "empty" }, el("h2", { text: "No suite results here" }),
      el("p", { text: "Point the report at the folder that holds the suite folders (each with a suite.lock.json), or run one with python -m franka_sim.suite run …" })));
    return;
  }
  renderSuitePicker();
  const s = suite(), runs = shownRuns();
  content.append(suiteHead(s), runCards());
  if (!runs.length) { content.append(el("div", { class: "empty", text: "Every run is hidden. Click a run above to show it." })); return; }

  content.append(el("div", { class: "section-title" }, el("h2", { text: "Breakdown" }),
    seg([{ value: "success", label: "Success" }, { value: "progress", label: "Progress" }], state.metric,
      v => { state.metric = v; render(); }, "Metric")));
  const grid = el("div", { class: "grid2" });
  const hasCounts = runs.some(r => Object.keys(r.stats.per_count || {}).length > 1);
  let lineHost = null;
  if (hasCounts) {
    lineHost = el("div");
    grid.append(el("div", { class: "card" }, el("div", { class: "card-head" }, el("div", {},
      el("h2", { text: "By nail count" }),
      el("div", { class: "sub", text: `${metricName(state.metric)}, pooled over every episode with that many nails` }))), lineHost));
  }
  const heatCard = el("div", { class: "card", style: hasCounts ? "" : "grid-column:1/-1" },
    el("div", { class: "card-head" }, el("div", {}, el("h2", { text: "By entry" }),
      el("div", { class: "sub", text: `${metricName(state.metric)} per entry and run · click a cell to list its episodes` }))),
    el("div", { style: "overflow:auto" }, heatmap(s, runs, state.metric)),
    el("div", { class: "ramp" }, "0%", el("i", { style: `background:linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1].map(rampColor).join(",")})` }), "100%"));
  grid.append(heatCard);
  content.append(grid);
  const sc = stageCard(s, runs);
  if (sc) content.append(sc);
  content.append(el("div", { class: "section-title" }), episodesCard(s, runs));
  content.append(el("div", { style: "height:16px" }), runsDetails(runs));
  if (lineHost) {
    const svg = countLines(runs, Math.max(300, lineHost.clientWidth), state.metric);
    if (svg) lineHost.append(svg);
  }
  window.scrollTo(0, scroll);
}

// ---- side-by-side player -------------------------------------------------------------------
// One master clock drives every video. Episodes run at the same control rate (one frame per
// step), so time t is the same step in every run. Each video is kept on the clock by nudging its
// playbackRate (seeking only on large drift), and holds its last frame once its episode ended.
const player = $("player");
const P = { row: null, runs: [], tiles: [], t: 0, playing: false, rate: 1, loop: false, raf: 0, last: 0, aspect: 1, ui: {} };
const vidTiles = () => P.tiles.filter(t => t.v);
const longest = () => Math.max(0, ...vidTiles().map(t => t.dur));
const fps0 = () => (vidTiles()[0] || { fps: 20 }).fps;
const maxSteps = () => Math.max(0, ...P.tiles.filter(t => t.ep).map(t => t.ep.steps));

function seekTile(tl, t) {
  const target = Math.max(0, Math.min(t, tl.dur - 0.5 / tl.fps));
  if (Math.abs(tl.v.currentTime - target) > 1e-3) tl.v.currentTime = target;
}
function play() {
  const L = longest(); if (!L) return;
  if (P.t >= L - 1e-3) P.t = 0;
  P.playing = true; P.last = performance.now();
  for (const tl of vidTiles()) {
    tl.v.playbackRate = P.rate;
    if (P.t < tl.dur) { seekTile(tl, P.t); tl.v.play().catch(() => {}); }
  }
  cancelAnimationFrame(P.raf); P.raf = requestAnimationFrame(tick); updateUI();
}
function pause() {
  P.playing = false; cancelAnimationFrame(P.raf);
  for (const tl of vidTiles()) { tl.v.pause(); seekTile(tl, P.t); }
  updateUI();
}
function setTime(t) {
  P.t = Math.max(0, Math.min(longest(), t));
  for (const tl of vidTiles()) {
    if (P.t >= tl.dur) tl.v.pause();
    seekTile(tl, P.t);
  }
  P.last = performance.now(); updateUI();
}
function stepFrames(n) { if (P.playing) pause(); const f = fps0(); setTime((Math.floor(P.t * f + 1e-6) + n + 0.5) / f); }
function tick(now) {
  if (!P.playing) return;
  const dt = Math.min(0.1, (now - P.last) / 1000); P.last = now;
  P.t += dt * P.rate;
  const L = longest();
  if (P.t >= L) {
    if (P.loop) { P.t = 0; vidTiles().forEach(tl => seekTile(tl, 0)); }
    else { P.t = L; pause(); return; }
  }
  for (const tl of vidTiles()) {
    const v = tl.v;
    if (P.t >= tl.dur) { if (!v.paused) { v.pause(); seekTile(tl, tl.dur); } continue; }
    if (v.readyState < 2 || v.seeking) continue;
    if (v.paused) { seekTile(tl, P.t); v.playbackRate = P.rate; v.play().catch(() => {}); continue; }
    const drift = v.currentTime - P.t;
    if (Math.abs(drift) > 0.3) { v.currentTime = P.t; v.playbackRate = P.rate; }
    else v.playbackRate = P.rate * Math.min(1.15, Math.max(0.85, 1 - 1.5 * drift));
  }
  updateUI();
  P.raf = requestAnimationFrame(tick);
}
function updateUI() {
  const u = P.ui; if (!u.range) return;
  const L = longest(), f = fps0();
  if (document.activeElement !== u.range || !u.dragging) u.range.value = L ? Math.round((P.t / L) * 1000) : 0;
  u.time.textContent = `step ${Math.min(maxSteps(), Math.floor(P.t * f + 1e-6))} / ${maxSteps()}  ·  ${P.t.toFixed(1)} s`;
  u.play.textContent = P.playing ? "❚❚" : "▶";
  u.play.setAttribute("aria-label", P.playing ? "Pause" : "Play");
  for (const tl of P.tiles) if (tl.v) tl.fig.classList.toggle("ended", P.t >= tl.dur - 0.75 / tl.fps);
}
function renderMarks() {
  const L = longest(), box = P.ui.marks; if (!box) return;
  box.replaceChildren();
  for (const tl of vidTiles()) {
    const [, icon, word] = outKind(tl.ep);
    const m = el("span", { class: "tl-mark", style: `--c:${runVar(tl.r.idx)};left:${(tl.dur / L) * 100}%` });
    hoverable(m, tl.r.short, [{ value: icon, label: `${word} at step ${tl.ep.steps}` }]);
    box.append(m);
  }
}
function fitGrid() {
  if (player.hidden || !P.ui.stage) return;
  const stage = P.ui.stage, n = Math.max(1, P.tiles.length), gap = 12, cap = 37, a = P.aspect || 1;
  const W = stage.clientWidth - 32, H = stage.clientHeight - 32;
  let best = { s: 0, c: 1 };
  for (let c = 1; c <= n; c++) {
    const rows = Math.ceil(n / c);
    const s = Math.min((W - (c - 1) * gap) / c, ((H - (rows - 1) * gap) / rows - cap) * a);
    if (s > best.s) best = { s, c };
  }
  P.ui.grid.style.gridTemplateColumns = `repeat(${best.c}, ${Math.max(160, Math.floor(best.s))}px)`;
  P.ui.grid.style.setProperty("--ar", a);
}

function navRows() {
  const s = suite();
  let rows = episodeRows(s, P.runs);
  if (!rows.some(r => r.entry === P.row.entry && r.k === P.row.k)) rows = episodeRows(s, P.runs, "__all__", "all");
  return rows;
}
function unloadVideos() { for (const tl of vidTiles()) { tl.v.pause(); tl.v.removeAttribute("src"); tl.v.load(); } }

function openPlayer(row, runs, autoplay = true) {
  hideTip();
  cancelAnimationFrame(P.raf); unloadVideos();
  Object.assign(P, { row, runs, t: 0, playing: false, ui: {} });
  state.selected = { entry: row.entry, k: row.k };
  const nav = navRows(), pos = nav.findIndex(r => r.entry === row.entry && r.k === row.k);
  const go = d => { const r = nav[pos + d]; if (r) openPlayer(r, runs, P.playing || autoplay); };

  P.tiles = row.eps.map((ep, j) => {
    const r = runs[j];
    const fig = el("figure", { class: "tile", style: `--c:${runVar(r.idx)}` });
    const frame = el("div", { class: "frame" });
    const tl = { fig, ep, r, v: null, dur: ep ? (ep.steps + 1) / 20 : 0, fps: 20 };
    fig.append(el("figcaption", {}, el("span", { class: "dot" }), el("b", { text: r.short, title: r.label }), outcome(ep),
      ep ? el("span", { class: "muted", text: `${ep.sub_goals_done ?? "–"}/${ep.sub_goals ?? "–"} · ${ep.steps} steps` }) : null), frame);
    if (ep && ep.video) {
      const v = el("video", { src: ep.video, preload: "auto", playsinline: "", muted: "" });
      v.muted = true; tl.v = v;
      const [cls, icon, word] = outKind(ep);
      frame.append(v, el("div", { class: `end-badge ${cls}` }, el("span", { class: "icon", text: icon }), ` ${word} · step ${ep.steps}`));
      v.addEventListener("loadedmetadata", () => {
        if (isFinite(v.duration) && v.duration > 0) { tl.dur = v.duration; tl.fps = (ep.steps + 1) / v.duration; }
        if (v.videoWidth && v.videoHeight && P.aspect !== v.videoWidth / v.videoHeight) { P.aspect = v.videoWidth / v.videoHeight; fitGrid(); }
        renderMarks(); updateUI();
      });
    } else {
      frame.append(el("div", { class: "novideo", text: ep ? "no video recorded" : "not run" }));
    }
    return tl;
  });

  const u = P.ui;
  u.play = el("button", { type: "button", class: "play", onclick: () => P.playing ? pause() : play() });
  u.range = el("input", { type: "range", min: 0, max: 1000, value: 0, "aria-label": "Scrub all videos" });
  u.range.addEventListener("pointerdown", () => { u.dragging = true; });
  u.range.addEventListener("pointerup", () => { u.dragging = false; });
  u.range.addEventListener("input", () => setTime((+u.range.value / 1000) * longest()));
  u.marks = el("div", { style: "position:absolute;inset:0;pointer-events:auto" });
  u.time = el("span", { class: "pl-time" });
  u.stage = el("div", { class: "pl-stage" });
  u.grid = el("div", { class: "pl-grid" }, ...P.tiles.map(t => t.fig));
  u.stage.append(u.grid);
  const speed = seg([0.5, 1, 2, 4].map(v => ({ value: v, label: `${v}×` })), P.rate, v => {
    P.rate = v; vidTiles().forEach(tl => { tl.v.playbackRate = v; });
    speed.querySelectorAll("button").forEach((b, i) => b.setAttribute("aria-pressed", String([0.5, 1, 2, 4][i] === v)));
  }, "Speed");
  const loop = el("button", { type: "button", "aria-pressed": String(P.loop), text: P.loop ? "Loop on" : "Loop off" });
  loop.addEventListener("click", () => { P.loop = !P.loop; loop.textContent = P.loop ? "Loop on" : "Loop off"; loop.setAttribute("aria-pressed", String(P.loop)); });
  const noVideo = !vidTiles().length;

  const panel = el("div", { class: "pl-panel" },
    el("div", { class: "pl-head" },
      el("div", { class: "pl-title" }, `${row.entry} · episode ${row.k}`,
        el("span", { class: "muted", text: `seed ${row.seed}${row.nails != null ? ` · ${row.nails} nails` : ""}` })),
      el("span", { class: "spacer" }),
      el("div", { class: "pl-nav" },
        el("button", { type: "button", text: "‹ Prev", disabled: pos <= 0 ? "" : null, onclick: () => go(-1), title: "Previous episode ( [ )" }),
        el("span", { class: "muted small", text: pos >= 0 ? `${pos + 1} / ${nav.length}` : "" }),
        el("button", { type: "button", text: "Next ›", disabled: pos < 0 || pos >= nav.length - 1 ? "" : null, onclick: () => go(1), title: "Next episode ( ] )" }),
        el("button", { type: "button", class: "icon-btn", "aria-label": "Close", title: "Close (Esc)", text: "✕", onclick: closePlayer }))),
    u.stage,
    el("div", { class: "pl-controls" },
      u.play,
      el("button", { type: "button", text: "◀︎ 1", title: "Back one step (←)", onclick: () => stepFrames(-1) }),
      el("button", { type: "button", text: "1 ▶︎", title: "Forward one step (→)", onclick: () => stepFrames(1) }),
      el("div", { class: "timeline" }, u.marks, u.range),
      u.time, speed, loop),
    el("div", { class: "pl-keys" }, el("kbd", { text: "Space" }), " play/pause  ", el("kbd", { text: "←" }), el("kbd", { text: "→" }),
      " step  ", el("kbd", { text: "Shift" }), "+", el("kbd", { text: "←" }), el("kbd", { text: "→" }), " 1 s  ",
      el("kbd", { text: "[" }), el("kbd", { text: "]" }), " prev/next episode  ", el("kbd", { text: "Esc" }), " close  · the ticks on the timeline mark where each run's episode ended"));
  if (noVideo) [u.play, u.range].forEach(b => { b.disabled = true; });
  P.go = go;
  player.replaceChildren(el("div", { class: "pl-backdrop", onclick: closePlayer }), panel);
  player.hidden = false;
  document.body.classList.add("modal-open");
  fitGrid(); renderMarks(); updateUI(); writeHash(); markSelected();
  if (autoplay && !noVideo) play();
}
function closePlayer() {
  cancelAnimationFrame(P.raf); P.playing = false; unloadVideos();
  player.hidden = true; player.replaceChildren(); P.tiles = []; P.ui = {};
  document.body.classList.remove("modal-open");
  state.selected = null; hideTip();
  if (DATA.suites.length) writeHash();
  markSelected();
}
function markSelected() {
  const key = state.selected ? `${state.selected.entry}#${state.selected.k}` : null;
  document.querySelectorAll("tr.ep").forEach(tr => tr.classList.toggle("selected", tr.dataset.key === key));
}
document.addEventListener("keydown", ev => {
  if (player.hidden || ev.metaKey || ev.ctrlKey || ev.altKey) return;
  const k = ev.key;
  if (k === "Escape") closePlayer();
  else if (k === " " && ev.target.tagName !== "BUTTON") { P.playing ? pause() : play(); }
  else if (k === "ArrowRight") stepFrames(ev.shiftKey ? Math.round(fps0()) : 1);
  else if (k === "ArrowLeft") stepFrames(ev.shiftKey ? -Math.round(fps0()) : -1);
  else if (k === "]") P.go(1);
  else if (k === "[") P.go(-1);
  else if (k === "Home") setTime(0);
  else return;
  ev.preventDefault();
});

// ---- deep links ----------------------------------------------------------------------------
// #suite=<name>&entry=<entry>&k=<episode>[&theme=dark|light] opens that episode's player, so a
// comparison can be shared as a URL.
function rowFor(s, runs, entry, k) {
  const e = s.entries.find(x => x.name === entry);
  if (!e || !(k >= 0) || k >= e.episodes) return null;
  const eps = runs.map(r => (r.episodes[e.name] || [])[k] || null), any = eps.find(Boolean);
  return { entry, k, seed: any ? any.seed : e.seeds[0] + k, nails: any ? any.num_nails : null, eps };
}
function writeHash() {
  if (!DATA.suites.length) return;
  const p = new URLSearchParams({ suite: suite().name });
  if (state.selected) { p.set("entry", state.selected.entry); p.set("k", state.selected.k); }
  if (document.documentElement.dataset.theme) p.set("theme", document.documentElement.dataset.theme);
  history.replaceState(null, "", `#${p}`);
}
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  if (p.get("theme")) document.documentElement.dataset.theme = p.get("theme");
  const i = DATA.suites.findIndex(x => x.name === p.get("suite"));
  if (i >= 0) state.suite = i;
  return p;
}

const hash = readHash();
if (DATA.suites.length) initSuite();
render();
if (DATA.suites.length && hash.get("entry") && hash.get("k") != null) {
  const row = rowFor(suite(), shownRuns(), hash.get("entry"), +hash.get("k"));
  if (row) openPlayer(row, shownRuns(), false);
}
let resizeTimer;
addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => { render(); fitGrid(); }, 150); });
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
