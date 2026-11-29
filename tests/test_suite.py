"""franka_sim.suite: fixed, name-seeded evaluation suites."""

import csv
import json

import pytest
import yaml

from franka_sim.benchmark import EVAL_SEED, scripted_factory
from franka_sim.suite import (
    LOCK_FILE,
    MAX_EPISODES,
    SuiteError,
    entry_seed,
    load_suite,
    main,
    parse_suite,
    run_suite,
)

SCRIPTED = {"obs_mode": "privileged", "cameras": [], "image_size": [64, 64], "mask_camera": None,
            "action_mode": "ee_pose"}


def suite_dict(**overrides):
    data = {
        "name": "tiny",
        "defaults": {"episodes": 2},
        "entries": [
            {"name": "reach_a", "task": "reach"},
            {"name": "buttons_b", "task": "buttons", "episodes": 3},
        ],
    }
    data.update(overrides)
    return data


def test_seeds_come_from_names_only():
    a = parse_suite(suite_dict())
    reordered = parse_suite(suite_dict(entries=list(reversed(suite_dict()["entries"]))))
    by_name = {e.name: e.seed for e in a.entries}
    assert by_name == {e.name: e.seed for e in reordered.entries}  # position doesn't matter
    assert all(s >= EVAL_SEED and (s - EVAL_SEED) % MAX_EPISODES == 0 for s in by_name.values())
    assert by_name["reach_a"] == entry_seed("reach_a") != entry_seed("reach_b")  # rename -> new episodes


def test_fingerprint_tracks_everything_that_defines_episodes():
    base = parse_suite(suite_dict()).fingerprint
    assert parse_suite(suite_dict()).fingerprint == base
    more = suite_dict()
    more["entries"][0]["episodes"] = 5
    assert parse_suite(more).fingerprint != base
    renamed = suite_dict(name="tiny2")
    assert parse_suite(renamed).fingerprint != base


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"entries": [{"name": "a", "task": "reach", "seed": 1}]}, "seeds are fixed by the entry name"),
        ({"entries": [{"name": "a", "task": "nope"}]}, "unknown task"),
        ({"entries": [{"name": "a", "task": "hammer_nails", "task_kwargs": {"num_nails": 11}}]}, "invalid task_kwargs"),
        ({"entries": [{"name": "a", "task": "hammer_nails", "task_kwargs": {"bogus": 1}}]}, "invalid task_kwargs"),
        ({"entries": [{"name": "a", "task": "reach", "episodes": MAX_EPISODES + 1}]}, "episodes must be"),
        ({"entries": [{"name": "a", "task": "reach"}, {"name": "a", "task": "buttons"}]}, "duplicate entry names"),
        ({"entries": [{"name": "Has Space", "task": "reach"}]}, "name must be"),
        ({"entries": []}, "non-empty list"),
        ({"defaults": {"seed": 3}}, "defaults may only set"),
        ({"seed": 3}, "unknown keys"),
        ({"name": "Bad Name"}, "name must be"),
    ],
)
def test_invalid_suites_are_rejected(change, match):
    with pytest.raises(SuiteError, match=match):
        parse_suite(suite_dict(**change))


def test_task_kwargs_lists_become_tuples(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump({"name": "s", "entries": [
        {"name": "long", "task": "hammer_nails_long", "task_kwargs": {"num_nails": [2, 6]}, "episodes": 1}]}))
    [entry] = load_suite(path).entries
    assert entry.task_kwargs == {"num_nails": (2, 6)}


def test_run_writes_entry_and_pooled_suite_results(tmp_path):
    suite = parse_suite(suite_dict())
    summary = run_suite(suite, scripted_factory(), out_dir=tmp_path, label="expert", settings=SCRIPTED, videos=False, progress=None)
    run_dir = tmp_path / "tiny" / "expert"
    assert json.loads((run_dir / "suite.json").read_text()) == json.loads(json.dumps(summary))

    for entry in suite.entries:
        stats = json.loads((run_dir / "entries" / entry.name / "stats.json").read_text())
        seeds = [ep["seed"] for ep in stats["episode_results"]]
        assert seeds == list(range(entry.seed, entry.seed + entry.episodes))
        rows = list(csv.DictReader(open(run_dir / "entries" / entry.name / "episodes.csv")))
        assert [int(r["seed"]) for r in rows] == seeds

    # Pooled over all 5 episodes; the entry mean weighs each entry once.
    stats = summary["stats"]
    assert stats["episodes"] == 5
    rates = [e["success_rate"] for e in summary["entries"]]
    assert stats["entry_mean_success_rate"] == pytest.approx(sum(rates) / 2)
    episodes = [ep for e in suite.entries
                for ep in json.loads((run_dir / "entries" / e.name / "stats.json").read_text())["episode_results"]]
    assert stats["success_rate"] == pytest.approx(sum(ep["success"] for ep in episodes) / 5)
    assert set(stats["per_task"]) == {"reach", "buttons"}
    assert summary["suite"]["fingerprint"] == suite.fingerprint


def test_reruns_are_identical(tmp_path):
    suite = parse_suite(suite_dict())

    def episodes(label):
        run_suite(suite, scripted_factory(), out_dir=tmp_path, label=label, settings=SCRIPTED, videos=False,
                  progress=None)
        out = {}
        for e in suite.entries:
            stats = json.loads((tmp_path / "tiny" / label / "entries" / e.name / "stats.json").read_text())
            out[e.name] = [{k: ep[k] for k in ("seed", "options", "success", "steps", "progress")}
                           for ep in stats["episode_results"]]
        return out

    assert episodes("first") == episodes("again")


def test_a_changed_suite_is_refused_under_the_same_name(tmp_path):
    run_suite(parse_suite(suite_dict()), scripted_factory(), out_dir=tmp_path, label="first",
              settings=SCRIPTED, videos=False, progress=None)
    assert (tmp_path / "tiny" / LOCK_FILE).exists()
    changed = suite_dict()
    changed["entries"][0]["episodes"] = 4
    with pytest.raises(SuiteError, match="give the changed suite a new name"):
        run_suite(parse_suite(changed), scripted_factory(), out_dir=tmp_path, label="second",
                  settings=SCRIPTED, videos=False, progress=None)


def test_existing_label_needs_overwrite(tmp_path):
    kwargs = {"out_dir": tmp_path, "label": "expert", "settings": SCRIPTED, "videos": False,
              "progress": None}
    run_suite(parse_suite(suite_dict()), scripted_factory(), **kwargs)
    with pytest.raises(SuiteError, match="--overwrite"):
        run_suite(parse_suite(suite_dict()), scripted_factory(), **kwargs)
    run_suite(parse_suite(suite_dict()), scripted_factory(), overwrite=True, **kwargs)


def test_every_episode_gets_a_video(tmp_path):
    pytest.importorskip("imageio")
    suite = parse_suite(suite_dict(entries=[{"name": "reach_a", "task": "reach", "episodes": 2}]))
    run_suite(suite, scripted_factory(), out_dir=tmp_path, label="expert",
              settings={**SCRIPTED, "cameras": ["front"]}, progress=None)
    videos = sorted(p.name for p in (tmp_path / "tiny" / "expert" / "entries" / "reach_a" / "videos").iterdir())
    seed = entry_seed("reach_a")
    assert [v.rsplit("_", 1)[0] for v in videos] == [f"episode_000_seed{seed}", f"episode_001_seed{seed + 1}"]


def test_cli_show_and_run(tmp_path, capsys):
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(suite_dict()))
    main(["show", str(path)])
    assert str(entry_seed("reach_a")) in capsys.readouterr().out
    summary = main(["run", str(path), "--policy", "scripted", "--image-size", "64", "64",
                    "--no-videos", "--out", str(tmp_path / "results")])
    assert summary["run"]["label"] == "scripted" and summary["stats"]["episodes"] == 5
    assert (tmp_path / "results" / "tiny" / "scripted" / "suite.json").exists()


def test_shipped_suites_are_valid():
    from pathlib import Path

    suites = sorted((Path(__file__).parents[1] / "suites").glob("*.yaml"))
    assert suites
    for path in suites:
        load_suite(path)
