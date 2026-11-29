"""franka_sim.report: the web report over a results folder of suite runs."""

import json
import re
import shutil
import subprocess

import pytest

from franka_sim.benchmark import scripted_factory
from franka_sim.report import collect, main, render
from franka_sim.suite import parse_suite, run_suite

SCRIPTED = {"obs_mode": "privileged", "cameras": [], "image_size": [64, 64], "mask_camera": None,
            "action_mode": "ee_pose"}
SUITE = {"name": "tiny", "description": "two entries", "defaults": {"episodes": 2},
         "entries": [{"name": "reach_a", "task": "reach"}, {"name": "buttons_b", "task": "buttons"}]}


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """One suite with two runs: ``plain`` (no videos) and ``filmed`` (every episode on video if
    imageio is installed)."""
    root = tmp_path_factory.mktemp("results")
    suite = parse_suite(SUITE)
    run_suite(suite, scripted_factory(), out_dir=root, label="plain", settings=SCRIPTED, videos=False, progress=None)
    try:
        import imageio  # noqa: F401
        filmed = True
    except ImportError:
        filmed = False
    run_suite(suite, scripted_factory(), out_dir=root, label="filmed", settings={**SCRIPTED, "cameras": ["front"]},
              videos=filmed, progress=None)
    return root, filmed


def test_collect_lines_runs_up_episode_by_episode(results):
    root, _ = results
    data = collect(root)
    assert [s["name"] for s in data["suites"]] == ["tiny"]
    s = data["suites"][0]
    assert s["description"] == "two entries" and [e["name"] for e in s["entries"]] == ["reach_a", "buttons_b"]
    assert [r["label"] for r in s["runs"]] == ["filmed", "plain"]  # sorted by label
    for run in s["runs"]:
        assert run["matches_suite"]
        assert run["stats"]["episodes"] == 4 and set(run["entries"]) == {"reach_a", "buttons_b"}
        for entry in s["entries"]:
            seeds = [ep["seed"] for ep in run["episodes"][entry["name"]]]
            assert seeds == list(range(entry["seeds"][0], entry["seeds"][1] + 1))
    json.dumps(data)  # embeddable as-is


def test_video_paths_are_relative_to_the_report(results, tmp_path):
    root, filmed = results
    if not filmed:
        pytest.skip("needs the video extra")
    s = collect(root)["suites"][0]
    plain, film = (next(r for r in s["runs"] if r["label"] == label) for label in ("plain", "filmed"))
    assert all(ep["video"] is None for eps in plain["episodes"].values() for ep in eps)
    videos = [ep["video"] for eps in film["episodes"].values() for ep in eps]
    assert all(v and not v.startswith("/") and (root / v).exists() for v in videos)
    # A report written elsewhere links back into the results folder.
    out_dir = tmp_path / "elsewhere"
    out_dir.mkdir()
    for v in (ep["video"] for eps in collect(root, out_dir)["suites"][0]["runs"][0]["episodes"].values() for ep in eps):
        assert (out_dir / v).resolve().exists()


def test_unfinished_runs_and_empty_folders(results, tmp_path):
    root, _ = results
    unfinished = root / "tiny" / "in_progress" / "entries" / "reach_a"
    unfinished.mkdir(parents=True)  # a run still going: no suite.json yet
    try:
        assert "in_progress" not in [r["label"] for r in collect(root)["suites"][0]["runs"]]
    finally:
        shutil.rmtree(root / "tiny" / "in_progress")
    assert collect(tmp_path)["suites"] == []


def test_render_embeds_the_data_without_closing_the_script_early():
    data = {"generated": "now", "root": "/r", "suites": [{"name": "x", "description": "</script><b>hi</b>"}]}
    page = render(data)
    blob = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1)
    assert "</script>" not in blob and json.loads(blob) == data


def test_page_script_parses(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("needs node")
    page = render({"generated": "now", "root": "/r", "suites": []})
    script = page.rsplit("<script>", 1)[1].split("</script>", 1)[0]
    (tmp_path / "page.js").write_text(script)
    subprocess.run([node, "--check", str(tmp_path / "page.js")], check=True)


def test_cli_writes_index_html(results, tmp_path, capsys):
    root, _ = results
    out = main([str(root), "--out", str(tmp_path / "report.html")])
    assert out == tmp_path / "report.html" and "1 suites, 2 runs" in capsys.readouterr().out
    assert '"name": "tiny"' in out.read_text()
