"""Evaluate a policy on the franka_sim benchmark suite (see franka_sim/benchmark.py).

Runs as ``python -m franka_sim.evaluate`` from any environment with franka_sim installed (e.g. a
model trainer's), or as ``scripts/evaluate.py`` from this repo:

    # reference: the scripted expert with privileged state (the upper bound of the suite)
    uv run python -m franka_sim.evaluate --policy scripted

    # your policy: a factory ``make(env, **kwargs) -> policy`` with reset(env_ids, obs) / act(obs)
    uv run python -m franka_sim.evaluate --policy my_pkg.policies:make --policy-kwargs '{"ckpt": "run1"}' \\
        --tasks hammer_nails hammer_nails_long --episodes 50 --cameras front wrist --mask-camera top

    # a savannah checkpoint (franka_sim.policies.savannah), run from savannah's venv: the task,
    # action mode, cameras, mask camera, image size and task kwargs come from the checkpoint
    uv run python -m franka_sim.evaluate --policy savannah \\
        --policy-kwargs '{"pretrained": "user/run", "subfolder": "best_model_success"}' --videos 4

    # nail-count extrapolation: every episode has 1..10 nails (balanced over counts)
    uv run python -m franka_sim.evaluate --tasks hammer_nails hammer_nails_long --task-kwargs 'num_nails=(1,10)'

    # a policy served elsewhere (scripts/serve_policy.py, e.g. on a GPU box)
    uv run --extra server python -m franka_sim.evaluate --policy remote:ws://gpu-box:9000

Settings: a flag you pass always wins; otherwise a factory's ``eval_defaults(**policy_kwargs)``
(if it has one) fills it; otherwise the built-in default. Prints a table and writes every metric to
--out (JSON); with ``--videos N`` also the first N episodes per task as mp4s next to it.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path

from franka_sim.benchmark import EVAL_SEED, SUITE, evaluate


def parse_task_kwargs(items: list[str]) -> dict:
    """``["num_nails=(1,10)", ...]`` -> ``{"num_nails": (1, 10)}`` (values as Python literals)."""
    out = {}
    for kv in items:
        k, v = kv.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def load_factory(spec: str, kwargs: dict) -> Callable:
    from franka_sim.factories import load_factory as _load

    try:
        return _load(spec, kwargs)  # "scripted", "savannah", "module.path:factory", "remote:ws://host:port"
    except ValueError as e:
        raise SystemExit(str(e)) from None


def factory_eval_defaults(factory: Callable, policy_kwargs: dict) -> dict:
    """The factory's ``eval_defaults(**policy_kwargs)``, or ``{}`` if it has none."""
    fn = factory.func if isinstance(factory, partial) else factory
    hook = getattr(fn, "eval_defaults", None)
    return dict(hook(**policy_kwargs)) if hook is not None else {}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default="scripted")
    p.add_argument("--policy-kwargs", default="{}", help="JSON dict passed to the policy factory")
    # None = not given: filled from the factory's eval_defaults, then the built-in defaults.
    p.add_argument("--tasks", nargs="*", default=None, help="default: the whole suite")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--num-envs", type=int, default=10)
    p.add_argument("--seed", type=int, default=EVAL_SEED)
    p.add_argument("--obs-mode", choices=["vision", "privileged"], default=None,
                   help="default: privileged for --policy scripted, vision otherwise")
    p.add_argument("--cameras", nargs="*", default=None, help="default: none for scripted, front wrist otherwise")
    p.add_argument("--image-size", nargs=2, type=int, default=None, help="default: 256 256")
    p.add_argument("--mask-camera", default=None,
                   help="add obs['target_mask'] rendered from this camera ('none' to disable)")
    p.add_argument("--action-mode", default=None, help="default: ee_pose for scripted, delta_ee_pose otherwise")
    p.add_argument("--backend", default="cpu")
    p.add_argument("--max-episode-steps", type=int, default=None, help="override every task's horizon")
    p.add_argument("--task-kwargs", nargs="*", default=None, metavar="KEY=VALUE",
                   help="task overrides (Python literals), e.g. num_nails=(1,10)")
    p.add_argument("--videos", type=int, default=0, help="record the first N episodes of each task")
    p.add_argument("--video-camera", default=None, help="default: the first camera, else front")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out", default="results/eval.json")
    return p


def resolve_settings(args: argparse.Namespace, defaults: dict) -> dict:
    """Every evaluation setting: the flag if given, else the factory's default, else built-in."""
    scripted = args.policy == "scripted"

    def pick(flag, key, builtin):
        if flag is not None:
            return flag
        if key in defaults:
            return defaults[key]
        return builtin

    mask_camera = pick(args.mask_camera, "mask_camera", None)
    if isinstance(mask_camera, str) and mask_camera.lower() == "none":
        mask_camera = None
    task_kwargs = (
        parse_task_kwargs(args.task_kwargs) if args.task_kwargs is not None
        else dict(defaults.get("task_kwargs") or {})
    )
    return {
        "tasks": list(pick(args.tasks, "tasks", list(SUITE))),
        "obs_mode": pick(args.obs_mode, "obs_mode", "privileged" if scripted else "vision"),
        "cameras": list(pick(args.cameras, "cameras", [] if scripted else ["front", "wrist"])),
        "image_size": tuple(pick(args.image_size, "image_size", (256, 256))),
        "mask_camera": mask_camera,
        "action_mode": pick(args.action_mode, "action_mode", "ee_pose" if scripted else "delta_ee_pose"),
        "task_kwargs": {k: tuple(v) if isinstance(v, list) else v for k, v in task_kwargs.items()},
    }


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    policy_kwargs = json.loads(args.policy_kwargs)
    factory = load_factory(args.policy, policy_kwargs)
    defaults = factory_eval_defaults(factory, policy_kwargs)
    s = resolve_settings(args, defaults)
    flags = {"tasks": args.tasks, "obs_mode": args.obs_mode, "cameras": args.cameras,
             "image_size": args.image_size, "mask_camera": args.mask_camera,
             "action_mode": args.action_mode, "task_kwargs": args.task_kwargs}
    from_policy = sorted(k for k, v in flags.items() if v is None and k in defaults)
    if from_policy:
        print("settings from the policy (flags override): " + ", ".join(f"{k}={s[k]}" for k in from_policy))

    out = Path(args.out)
    video_dir = out.parent / f"{out.stem}_videos" if args.videos > 0 else None

    results = []
    print(f"{'task':<22}{'kind':<8}{'success':>9}{'wrong':>8}{'progress':>10}{'steps':>8}  per-target success")
    for task in s["tasks"]:
        r = evaluate(task, factory, episodes=args.episodes, num_envs=args.num_envs, seed=args.seed,
                     obs_mode=s["obs_mode"], cameras=s["cameras"], image_size=s["image_size"],
                     mask_camera=s["mask_camera"], action_mode=s["action_mode"], backend=args.backend,
                     max_episode_steps=args.max_episode_steps, task_kwargs=s["task_kwargs"],
                     progress=print if args.verbose else None,
                     video_dir=video_dir / task if video_dir else None, video_episodes=args.videos,
                     video_camera=args.video_camera)
        results.append(r.to_dict())
        steps = f"{r.mean_success_steps:.0f}" if r.mean_success_steps is not None else "-"
        per = " ".join(f"{k}:{v:.2f}" for k, v in r.per_target_success.items())
        if r.per_count_success:
            per += "  | per-count: " + " ".join(f"{k}:{v:.2f}" for k, v in r.per_count_success.items())
        print(f"{task:<22}{r.kind:<8}{r.success_rate:>9.2f}{r.wrong_target_rate:>8.2f}{r.mean_progress:>10.2f}"
              f"{steps:>8}  {per}", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"policy": args.policy, "policy_kwargs": policy_kwargs, "seed": args.seed,
            "episodes": args.episodes, "obs_mode": s["obs_mode"], "cameras": s["cameras"],
            "image_size": list(s["image_size"]), "mask_camera": s["mask_camera"],
            "action_mode": s["action_mode"], "max_episode_steps": args.max_episode_steps,
            "task_kwargs": {k: repr(v) for k, v in s["task_kwargs"].items()},
            "settings_from_policy": from_policy}
    payload = {"meta": meta, "results": results}
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {out}" + (f" (videos in {video_dir})" if video_dir else ""))
    return payload


if __name__ == "__main__":
    main()
