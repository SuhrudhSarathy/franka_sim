"""Evaluation suites: a fixed, named set of episodes to score any policy on.

A suite is a YAML file of entries, each a task with fixed task overrides and an episode count:

    name: hammer_counts
    description: hammer_nails_long at fixed and varying nail counts
    defaults:
      episodes: 50
    entries:
      - name: long_3nails
        task: hammer_nails_long
        task_kwargs: {num_nails: 3}
      - name: long_10nails
        task: hammer_nails_long
        task_kwargs: {num_nails: 10}
        episodes: 20

A suite defines *which episodes* are run and nothing else: policies, checkpoints and observation
settings are given when it is run, so any number of checkpoints can be scored on one suite and one
checkpoint on any number of suites.

**Seeds are not configurable.** Episode ``k`` of an entry is reset with
``entry_seed(name) + k`` (and franka_sim's benchmark options for episode ``k``: balanced targets,
cycled nail counts), where ``entry_seed`` is derived from the entry's name alone. So every run of a
suite -- any policy, any ``num_envs`` -- plays exactly the same episodes, and entries can be added,
removed or reordered without changing the others. Renaming an entry gives it new episodes. Every
run uses ``NUM_ENVS`` parallel envs, so a checkpoint's results are also identical on every rerun.

**A suite must not change while results are collected on it.** The first run writes the suite's
fingerprint (a hash of every entry's task, overrides, episodes and seeds) to
``<out>/<suite name>/suite.lock.json``; later runs of a different suite under the same name are
refused. To change a suite, give it a new name.

Running a suite writes, under ``<out>/<suite name>/<run label>/``:

    suite.json                    pooled suite stats over every episode, per-entry summaries, run info
    entries/<entry>/stats.json    the entry's stats (as ``EvalResult``) and one record per episode
    entries/<entry>/episodes.csv  the per-episode records
    entries/<entry>/videos/       every episode: episode_<k>_seed<seed>_<success|fail>.mp4

    uv run python -m franka_sim.suite show suites/hammer_counts.yaml
    uv run python -m franka_sim.suite run suites/hammer_counts.yaml --policy scripted
    uv run python -m franka_sim.suite run suites/hammer_counts.yaml --policy savannah \\
        --policy-kwargs '{"pretrained": "user/run", "subfolder": "best_model_success"}'
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from franka_sim.benchmark import EVAL_SEED, EvalResult, evaluate

MAX_EPISODES = 1000  # per entry: an entry's seeds are entry_seed .. entry_seed + MAX_EPISODES - 1
# Episodes run in parallel. Fixed, like the seeds: episodes don't depend on it, but a policy with
# shared randomness (a scripted expert's per-episode draws, a diffusion policy's sampling noise)
# hands out its random draws in the order slots finish, so a fixed batch makes a checkpoint's
# results identical on every rerun and every machine.
NUM_ENVS = 10
_SEED_SLOTS = 100_000  # distinct entry seed blocks
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_SUITE_KEYS = {"name", "description", "defaults", "entries"}
_ENTRY_KEYS = {"name", "task", "task_kwargs", "episodes"}
_DEFAULT_KEYS = {"episodes"}
LOCK_FILE = "suite.lock.json"


class SuiteError(ValueError):
    """An invalid suite file, or a suite that changed under existing results."""


def entry_seed(name: str) -> int:
    """First seed of entry ``name``: ``EVAL_SEED + 1000 * slot``, ``slot`` a hash of the name.

    Fixed by the name alone, so it never depends on the entry's position, the rest of the suite,
    the policy or ``num_envs``. Always >= ``EVAL_SEED`` (demos use seeds below it)."""
    slot = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big") % _SEED_SLOTS
    return EVAL_SEED + MAX_EPISODES * slot


@dataclass(frozen=True)
class Entry:
    name: str
    task: str
    task_kwargs: dict
    episodes: int

    @property
    def seed(self) -> int:
        return entry_seed(self.name)

    def to_dict(self) -> dict:
        return {"name": self.name, "task": self.task, "task_kwargs": _jsonable(self.task_kwargs),
                "episodes": self.episodes, "seeds": [self.seed, self.seed + self.episodes - 1]}


@dataclass(frozen=True)
class Suite:
    name: str
    description: str
    entries: tuple[Entry, ...]

    @property
    def fingerprint(self) -> str:
        """Hash of everything that defines the suite's episodes."""
        blob = json.dumps({"name": self.name, "entries": [e.to_dict() for e in self.entries]}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {"name": self.name, "description": self.description, "fingerprint": self.fingerprint,
                "entries": [e.to_dict() for e in self.entries]}


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _task_kwargs(raw) -> dict:
    """YAML task overrides -> franka_sim's (lists become the tuples tasks expect)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SuiteError(f"task_kwargs must be a mapping, got {raw!r}")
    return {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}


def parse_suite(data: dict, source: str = "suite") -> Suite:
    """Validate a suite definition (the parsed YAML)."""
    from franka_sim.tasks import TASKS, make_task

    if not isinstance(data, dict):
        raise SuiteError(f"{source}: a suite is a mapping with name, entries (and optional defaults)")
    unknown = set(data) - _SUITE_KEYS
    if unknown:
        raise SuiteError(f"{source}: unknown keys {sorted(unknown)}; allowed: {sorted(_SUITE_KEYS)}")
    name = data.get("name")
    if not isinstance(name, str) or not _NAME.match(name):
        raise SuiteError(f"{source}: name must be lowercase letters, digits, '_' or '-', got {name!r}")
    defaults = data.get("defaults") or {}
    if set(defaults) - _DEFAULT_KEYS:
        raise SuiteError(f"{source}: defaults may only set {sorted(_DEFAULT_KEYS)}, got {sorted(defaults)}")
    raw_entries = data.get("entries")
    if not isinstance(raw_entries, list) or not raw_entries:
        raise SuiteError(f"{source}: entries must be a non-empty list")

    entries = []
    for i, raw in enumerate(raw_entries):
        where = f"{source}: entry {i}"
        if not isinstance(raw, dict):
            raise SuiteError(f"{where}: must be a mapping")
        unknown = set(raw) - _ENTRY_KEYS
        if unknown:
            hint = " (seeds are fixed by the entry name)" if "seed" in unknown else ""
            raise SuiteError(f"{where}: unknown keys {sorted(unknown)}{hint}; allowed: {sorted(_ENTRY_KEYS)}")
        ename = raw.get("name")
        if not isinstance(ename, str) or not _NAME.match(ename):
            raise SuiteError(f"{where}: name must be lowercase letters, digits, '_' or '-', got {ename!r}")
        where = f"{source}: entry {ename!r}"
        task = raw.get("task")
        if task not in TASKS:
            raise SuiteError(f"{where}: unknown task {task!r}; available: {sorted(TASKS)}")
        kwargs = _task_kwargs(raw.get("task_kwargs"))
        try:
            make_task(task, **kwargs)  # validates the overrides without building a scene
        except (TypeError, ValueError) as e:
            raise SuiteError(f"{where}: invalid task_kwargs {kwargs!r}: {e}") from None
        episodes = raw.get("episodes", defaults.get("episodes"))
        if not isinstance(episodes, int) or isinstance(episodes, bool) or not 1 <= episodes <= MAX_EPISODES:
            raise SuiteError(f"{where}: episodes must be an integer in 1..{MAX_EPISODES}, got {episodes!r}")
        entries.append(Entry(ename, task, kwargs, episodes))

    names = [e.name for e in entries]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise SuiteError(f"{source}: duplicate entry names {dupes}")
    seeds = {}
    for e in entries:
        if e.seed in seeds:  # a hash collision: vanishingly rare, but never silently share episodes
            raise SuiteError(f"{source}: entries {seeds[e.seed]!r} and {e.name!r} map to the same seeds; "
                             "rename one of them")
        seeds[e.seed] = e.name
    return Suite(name, str(data.get("description") or ""), tuple(entries))


def load_suite(path: str | Path) -> Suite:
    import yaml

    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise SuiteError(f"{path}: invalid YAML: {e}") from None
    return parse_suite(data, str(path))


def check_lock(suite: Suite, suite_dir: Path) -> None:
    """Refuse to add results for a suite that differs from the one already run under its name."""
    lock = suite_dir / LOCK_FILE
    if lock.exists():
        locked = json.loads(lock.read_text())
        if locked["fingerprint"] != suite.fingerprint:
            raise SuiteError(
                f"suite {suite.name!r} changed since results were first collected in {suite_dir} "
                f"(fingerprint {suite.fingerprint} != {locked['fingerprint']}). Suites must not change "
                "while checkpoints are scored on them: give the changed suite a new name."
            )
    else:
        suite_dir.mkdir(parents=True, exist_ok=True)
        lock.write_text(json.dumps(suite.to_dict(), indent=2) + "\n")


def pooled_stats(results: dict[str, EvalResult]) -> dict:
    """Suite stats over every episode of every entry (each episode counts once), plus the mean of
    the entries' success rates (each entry counts once)."""
    episodes = [ep | {"entry": name, "task": r.task} for name, r in results.items() for ep in r.episode_results]
    success = np.array([e["success"] for e in episodes], dtype=bool)
    steps = np.array([e["steps"] for e in episodes])

    def group(key):
        out = {}
        for value in sorted({e[key] for e in episodes if e[key] is not None}):
            eps = [e for e in episodes if e[key] == value]
            out[value] = {"episodes": len(eps), "success_rate": float(np.mean([e["success"] for e in eps])),
                          "mean_progress": float(np.mean([e["progress"] for e in eps]))}
        return out

    return {
        "episodes": len(episodes),
        "success_rate": float(success.mean()),
        "wrong_target_rate": float(np.mean([e["wrong_target"] for e in episodes])),
        "mean_progress": float(np.mean([e["progress"] for e in episodes])),
        "mean_success_steps": float(steps[success].mean()) if success.any() else None,
        "entry_mean_success_rate": float(np.mean([r.success_rate for r in results.values()])),
        "per_task": group("task"),
        "per_count": group("num_nails"),
    }


_CSV_FIELDS = ["episode", "seed", "options", "success", "wrong_target", "progress", "sub_goals_done",
               "sub_goals", "steps", "target", "num_nails", "video"]


def _write_entry(entry_dir: Path, entry: Entry, result: EvalResult) -> None:
    entry_dir.mkdir(parents=True, exist_ok=True)
    stats = {"entry": entry.to_dict(), **result.to_dict()}
    (entry_dir / "stats.json").write_text(json.dumps(_jsonable(stats), indent=2) + "\n")
    with open(entry_dir / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        w.writeheader()
        for ep in result.episode_results:
            w.writerow({**ep, "options": json.dumps(_jsonable(ep["options"]))})


def run_suite(suite: Suite, policy_factory: Callable, *, out_dir: str | Path = "results", label: str,
              settings: dict, backend: str = "cpu", videos: bool = True,
              video_camera: str | None = None, overwrite: bool = False, run_info: dict | None = None,
              progress: Callable[[str], None] | None = print) -> dict:
    """Score ``policy_factory`` on every entry of ``suite``; write and return the suite results.

    ``settings`` are the policy's observation / action settings (``obs_mode``, ``cameras``,
    ``image_size``, ``mask_camera``, ``action_mode``); they are not part of the suite."""
    if not _NAME.match(label):
        raise SuiteError(f"run label must be lowercase letters, digits, '_' or '-', got {label!r}")
    suite_dir = Path(out_dir) / suite.name
    run_dir = suite_dir / label
    if run_dir.exists() and not overwrite:
        raise SuiteError(f"{run_dir} already exists: pick another --label or pass --overwrite")
    check_lock(suite, suite_dir)

    t0 = time.time()
    results: dict[str, EvalResult] = {}
    if progress:
        progress(f"suite {suite.name} ({suite.fingerprint}), run {label}")
        progress(f"{'entry':<24}{'task':<20}{'eps':>5}{'success':>9}{'wrong':>8}{'progress':>10}{'steps':>8}")
    for entry in suite.entries:
        entry_dir = run_dir / "entries" / entry.name
        r = evaluate(entry.task, policy_factory, episodes=entry.episodes, num_envs=NUM_ENVS, seed=entry.seed,
                     obs_mode=settings["obs_mode"], cameras=settings["cameras"],
                     image_size=tuple(settings["image_size"]), mask_camera=settings["mask_camera"],
                     action_mode=settings["action_mode"], backend=backend, task_kwargs=dict(entry.task_kwargs),
                     video_dir=entry_dir / "videos" if videos else None,
                     video_episodes=entry.episodes if videos else 0, video_camera=video_camera)
        results[entry.name] = r
        _write_entry(entry_dir, entry, r)
        if progress:
            steps = f"{r.mean_success_steps:.0f}" if r.mean_success_steps is not None else "-"
            progress(f"{entry.name:<24}{entry.task:<20}{entry.episodes:>5}{r.success_rate:>9.2f}"
                     f"{r.wrong_target_rate:>8.2f}{r.mean_progress:>10.2f}{steps:>8}")

    stats = pooled_stats(results)
    summary = {
        "suite": suite.to_dict(),
        "run": {"label": label, **(run_info or {}), "settings": _jsonable(settings), "num_envs": NUM_ENVS,
                "backend": backend, "seconds": round(time.time() - t0, 1)},
        "stats": stats,
        "entries": [{**suite.entries[i].to_dict(),
                     **{k: v for k, v in results[e.name].to_dict().items()
                        if k not in ("episode_results", "videos", "task", "episodes")}}
                    for i, e in enumerate(suite.entries)],
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "suite.json").write_text(json.dumps(_jsonable(summary), indent=2) + "\n")
    if progress:
        steps = f"{stats['mean_success_steps']:.0f}" if stats["mean_success_steps"] is not None else "-"
        progress(f"{'SUITE (all episodes)':<44}{stats['episodes']:>5}{stats['success_rate']:>9.2f}"
                 f"{stats['wrong_target_rate']:>8.2f}{stats['mean_progress']:>10.2f}{steps:>8}")
        progress(f"\nwrote {run_dir / 'suite.json'}")
    return summary


# ------------------------------------------------------------------------------------------------
def _default_label(policy: str, policy_kwargs: dict) -> str:
    """e.g. savannah + {"pretrained": "user/run", "subfolder": "best_model"} -> "run-best_model"."""
    if "pretrained" in policy_kwargs:
        parts = [Path(str(policy_kwargs["pretrained"]).rstrip("/")).name, policy_kwargs.get("subfolder") or ""]
        if policy_kwargs.get("revision"):
            parts.append(str(policy_kwargs["revision"]))
    else:
        parts = [policy.rsplit(":", 1)[-1].rsplit(".", 1)[-1]]
    label = re.sub(r"[^a-z0-9_-]+", "-", "-".join(p for p in parts if p).lower()).strip("-")
    return label or "run"


def main(argv: list[str] | None = None) -> Any:
    from franka_sim.evaluate import factory_eval_defaults, load_factory

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    show = sub.add_parser("show", help="validate a suite and print its entries and seeds")
    show.add_argument("suite")
    run = sub.add_parser("run", help="score a policy on a suite")
    run.add_argument("suite")
    run.add_argument("--policy", default="scripted")
    run.add_argument("--policy-kwargs", default="{}", help="JSON dict passed to the policy factory")
    run.add_argument("--label", default=None, help="run name (default: from the policy / checkpoint)")
    run.add_argument("--out", default="results")
    run.add_argument("--backend", default="cpu")
    # The policy's observation / action settings (not part of the suite): flag > policy eval_defaults.
    run.add_argument("--obs-mode", choices=["vision", "privileged"], default=None)
    run.add_argument("--cameras", nargs="*", default=None)
    run.add_argument("--image-size", nargs=2, type=int, default=None)
    run.add_argument("--mask-camera", default=None, help="'none' to disable")
    run.add_argument("--action-mode", default=None)
    run.add_argument("--no-videos", action="store_true", help="skip recording every episode")
    run.add_argument("--video-camera", default=None)
    run.add_argument("--overwrite", action="store_true", help="replace an existing run with this label")
    args = p.parse_args(argv)

    try:
        suite = load_suite(args.suite)
    except SuiteError as e:
        raise SystemExit(str(e)) from None

    if args.cmd == "show":
        print(f"suite {suite.name} ({suite.fingerprint}){': ' + suite.description if suite.description else ''}")
        print(f"{'entry':<24}{'task':<20}{'eps':>5}  {'seeds':<20}task_kwargs")
        for e in suite.entries:
            seeds = f"{e.seed}-{e.seed + e.episodes - 1}"
            print(f"{e.name:<24}{e.task:<20}{e.episodes:>5}  {seeds:<20}{e.task_kwargs}")
        print(f"{sum(e.episodes for e in suite.entries)} episodes")
        return suite

    policy_kwargs = json.loads(args.policy_kwargs)
    factory = load_factory(args.policy, policy_kwargs)
    defaults = factory_eval_defaults(factory, policy_kwargs)
    scripted = args.policy == "scripted"

    def pick(flag, key, builtin):
        return flag if flag is not None else defaults.get(key, builtin)

    mask = pick(args.mask_camera, "mask_camera", None)
    settings = {
        "obs_mode": pick(args.obs_mode, "obs_mode", "privileged" if scripted else "vision"),
        "cameras": list(pick(args.cameras, "cameras", [] if scripted else ["front", "wrist"])),
        "image_size": list(pick(args.image_size, "image_size", (256, 256))),
        "mask_camera": None if isinstance(mask, str) and mask.lower() == "none" else mask,
        "action_mode": pick(args.action_mode, "action_mode", "ee_pose" if scripted else "delta_ee_pose"),
    }
    flags = {"obs_mode": args.obs_mode, "cameras": args.cameras, "image_size": args.image_size,
             "mask_camera": args.mask_camera, "action_mode": args.action_mode}
    from_policy = sorted(k for k, v in flags.items() if v is None and k in defaults)
    other = sorted({e.task for e in suite.entries} - set(defaults.get("tasks") or []))
    if defaults.get("tasks") and other:
        print(f"note: the policy was trained on {defaults['tasks']}; the suite also has {other}")
    try:
        summary = run_suite(suite, factory, out_dir=args.out, label=args.label or _default_label(args.policy, policy_kwargs),
                            settings=settings, backend=args.backend, videos=not args.no_videos,
                            video_camera=args.video_camera, overwrite=args.overwrite,
                            run_info={"policy": args.policy, "policy_kwargs": policy_kwargs,
                                      "settings_from_policy": from_policy})
    except SuiteError as e:
        raise SystemExit(str(e)) from None
    print(f"compare runs: uv run python -m franka_sim.report {args.out} --serve")
    return summary


if __name__ == "__main__":
    main()
