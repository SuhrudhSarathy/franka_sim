"""The franka_sim benchmark: task suite, seeds, observation protocol and the evaluation loop.

Two kinds of tasks (see ``SUITE``):

* **single**: the instruction names one target among several (nail, button, peg, gear, part,
  connector). Tests language adherence: ``wrong_target`` counts episodes where the policy acted on
  another target (which also fails the episode).
* **long**: every target of the scene must be done, in any order. Tests long-horizon completion:
  ``progress`` counts sub-goals done.

Episode ``k`` of an evaluation is reset with seed ``seed + k`` (single tasks also get target
``k % num_targets``), so every policy is scored on exactly the same layouts and conditions however
fast it finishes episodes. Demonstrations use seeds below ``EVAL_SEED``; evaluation uses
``EVAL_SEED`` and above.

Policy interface (the scripted experts implement it)::

    policy = factory(env)            # env: FrankaEnv built by ``evaluate``
    policy.reset(env_ids, obs)       # called after env_ids were reset
    actions = policy.act(obs)        # (num_envs, env.action_dim)

``obs`` holds the env observations filtered by ``obs_mode`` plus ``instruction`` (an object array
of strings) and, with ``mask_camera``, ``target_mask`` ((N, H, W) uint8, zeros when the task has
no single target).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

import franka_sim

EVAL_SEED = 100_000

# name -> (kind, number of distinct targets the condition chooses from; 0 for long tasks)
SUITE: dict[str, tuple[str, int]] = {
    "hammer_nails": ("single", 4),
    "hammer_nails_long": ("long", 0),
    "buttons": ("single", 4),
    "buttons_long": ("long", 0),
    "peg_insertion": ("single", 3),
    "peg_insertion_long": ("long", 0),
    "gear_assembly": ("single", 3),
    "gear_assembly_long": ("long", 0),
    "kitting": ("single", 4),
    "kitting_long": ("long", 0),
    "pcb_insertion": ("single", 3),
}

# Observations a deployable policy may use ("vision" mode). Everything else the env returns is
# privileged simulator state (object poses, target positions...) for oracle baselines only.
ROBOT_KEYS = ("joint_pos", "joint_vel", "gripper_width", "gripper_command", "ee_pos", "ee_quat")


def episode_options(task: str, k: int, count_range: tuple[int, int] | None = None) -> dict:
    """Reset options of evaluation episode ``k``: balanced targets for single tasks.

    With ``count_range`` (a task whose number of targets varies per episode, e.g. hammer_nails with
    ``num_nails=(1, 10)``), episodes cycle through the counts, and single tasks through the targets
    of each count."""
    kind, n = SUITE.get(task, ("single", 0))
    if count_range is not None and count_range[0] < count_range[1]:
        lo, hi = count_range
        span = hi - lo + 1
        count = lo + k % span
        opts = {"num_nails": count}
        if kind == "single":
            opts["target"] = (k // span) % count
        return opts
    return {"target": k % n} if kind == "single" and n else {}


@dataclass
class EvalResult:
    task: str
    kind: str
    episodes: int
    success_rate: float
    wrong_target_rate: float
    mean_progress: float  # fraction of sub-goals done at the end of the episode
    mean_success_steps: float | None  # steps to success, over successful episodes
    per_target_success: dict[int, float] = field(default_factory=dict)  # single tasks
    per_count_success: dict[int, float] = field(default_factory=dict)  # tasks with a varying target count
    seconds: float = 0.0
    videos: list[str] = field(default_factory=list)  # with ``video_dir``: the recorded episodes
    # One record per episode, in episode order: index, seed, reset options, outcome, video.
    episode_results: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _filter(obs: dict, obs_mode: str) -> dict:
    if obs_mode == "privileged":
        return dict(obs)
    if obs_mode == "vision":
        return {k: v for k, v in obs.items() if k in ROBOT_KEYS or k.startswith("rgb_")}
    raise ValueError("obs_mode must be 'vision' or 'privileged'")


def policy_observation(env, raw: dict, obs_mode: str = "vision", mask_camera: str | None = None) -> dict:
    """What a policy sees (the benchmark protocol): ``raw`` env observations filtered by
    ``obs_mode``, plus ``instruction`` (object array of strings) and, with ``mask_camera``,
    ``target_mask`` ((N, H, W) uint8, zeros when the task has no single target)."""
    obs = _filter(raw, obs_mode)
    obs["instruction"] = np.array(env.instructions(), dtype=object)
    if mask_camera is not None:
        size = env.image_size
        masks = [env.render_target_mask(mask_camera, env_id=i) for i in range(env.num_envs)]
        obs["target_mask"] = np.stack([m if m is not None else np.zeros(size, np.uint8) for m in masks])
    return obs


def evaluate(task: str, policy_factory: Callable, *, episodes: int = 50, num_envs: int = 10,
             seed: int = EVAL_SEED, obs_mode: str = "vision", cameras=("front", "wrist"),
             image_size: tuple[int, int] = (256, 256), mask_camera: str | None = None,
             action_mode: str = "delta_ee_pose", backend: str = "cpu", max_episode_steps: int | None = None,
             task_kwargs: dict | None = None, progress: Callable[[str], None] | None = None,
             video_dir: str | Path | None = None, video_episodes: int = 0,
             video_camera: str | None = None) -> EvalResult:
    """Roll out a policy on ``episodes`` fixed evaluation episodes of ``task`` and score it.

    ``task_kwargs`` override the task's defaults, e.g. ``{"num_nails": (1, 10)}`` to test count
    extrapolation on hammer_nails.

    With ``video_dir`` and ``video_episodes > 0``, episodes ``0 .. video_episodes - 1`` are recorded
    from ``video_camera`` (default: the first of ``cameras``, else ``front``) to
    ``video_dir/episode_<k>_seed<seed>_<success|fail>.mp4`` (needs the ``video`` extra).

    ``EvalResult.episode_results`` holds one record per episode: ``episode`` (k), ``seed``,
    ``options`` (the reset options), ``success``, ``wrong_target``, ``progress`` (fraction),
    ``sub_goals_done`` / ``sub_goals``, ``steps``, ``target`` / ``num_nails`` (when the task has
    them), ``video`` (path or None) and, for tasks with ``stage_names``, ``milestones`` (name -> reached
    at any time) and ``failure_stage`` (None on success, "wrong target", else the first milestone never
    reached)."""
    t0 = time.time()
    kind = SUITE.get(task, ("single", 0))[0]
    num_envs = min(num_envs, episodes)
    env = franka_sim.make(task, num_envs=num_envs, backend=backend, action_mode=action_mode,
                          cameras=cameras, image_size=image_size, max_episode_steps=max_episode_steps,
                          task_kwargs=task_kwargs or {})
    num_steps = env.task.num_steps
    count_range = getattr(env.task, "nail_range", None)
    policy = policy_factory(env)

    def augment(raw: dict) -> dict:
        return policy_observation(env, raw, obs_mode, mask_camera)

    # Videos: frames per slot while that slot runs a recorded episode.
    record = video_dir is not None and video_episodes > 0
    if record:
        try:
            import imageio.v2 as imageio
        except ImportError as e:
            raise ImportError("recording videos needs the video extra: uv sync --extra video") from e
        video_cam = video_camera or (cameras[0] if cameras else "front")
        video_root = Path(video_dir)
        video_root.mkdir(parents=True, exist_ok=True)
        fps = int(round(1 / env.control_dt))
    frames: dict[int, list[np.ndarray]] = {}
    videos: list[str] = []
    episode_options_by_k: dict[int, dict] = {}
    records: dict[int, dict] = {}

    def frame(raw: dict, i: int) -> np.ndarray:
        key = f"rgb_{video_cam}"
        return raw[key][i] if key in raw else env.render(video_cam, env_id=i)

    slot_episode = np.full(num_envs, -1)
    next_episode = 0
    obs = None

    def start(i: int):
        nonlocal next_episode, obs
        k = next_episode
        next_episode += 1
        slot_episode[i] = k
        episode_options_by_k[k] = episode_options(task, k, count_range)
        raw, _ = env.reset(seed=seed + k, env_ids=[i], options=episode_options_by_k[k])
        if record and k < video_episodes:
            frames[i] = [frame(raw, i)]
        return raw

    raw = None
    for i in range(num_envs):
        raw = start(i)
    obs = augment(raw)
    policy.reset(np.arange(num_envs), obs)

    success = np.zeros(episodes, dtype=bool)
    wrong = np.zeros(episodes, dtype=bool)
    prog = np.zeros(episodes)
    steps = np.zeros(episodes, dtype=np.int64)
    targets = np.full(episodes, -1)
    counts = np.full(episodes, -1)
    ep_wrong = np.zeros(num_envs, dtype=bool)
    stage_names = tuple(getattr(env.task, "stage_names", ()))
    reached = np.zeros((num_envs, len(stage_names)), dtype=bool)  # milestones hit so far, per slot
    finished = 0
    while finished < episodes:
        raw, _, terminated, truncated, info = env.step(policy.act(obs))
        ep_wrong |= info["wrong_target"]
        if stage_names:
            reached |= info["milestones"]
        for i in frames:  # before a finished slot is reset below
            frames[i].append(frame(raw, i))
        done_ids = []
        for i in np.flatnonzero(slot_episode >= 0):
            if not (terminated[i] or truncated[i] or ep_wrong[i]):
                continue
            k = slot_episode[i]
            success[k] = bool(info["success"][i]) and not ep_wrong[i]
            wrong[k] = ep_wrong[i]
            ep_steps = info["num_steps"][i] if "num_steps" in info else num_steps  # per-episode count
            prog[k] = float(info["progress"][i]) / ep_steps
            steps[k] = info["elapsed_steps"][i]
            if "cond_target" in info:
                targets[k] = int(np.ravel(info["cond_target"][i])[0])
            if "cond_num_nails" in info:
                counts[k] = int(info["cond_num_nails"][i])
            finished += 1
            ep_wrong[i] = False
            video = None
            if i in frames:
                path = video_root / f"episode_{k:03d}_seed{seed + k}_{'success' if success[k] else 'fail'}.mp4"
                imageio.mimsave(path, frames.pop(i), fps=fps, macro_block_size=8)
                video = str(path)
                videos.append(video)
            records[k] = {
                "episode": int(k), "seed": int(seed + k),
                "options": {key: (val.tolist() if hasattr(val, "tolist") else val)
                            for key, val in episode_options_by_k[k].items()},
                "success": bool(success[k]), "wrong_target": bool(wrong[k]), "progress": float(prog[k]),
                "sub_goals_done": int(info["progress"][i]), "sub_goals": int(ep_steps), "steps": int(steps[k]),
                "target": int(targets[k]) if targets[k] >= 0 else None,
                "num_nails": int(counts[k]) if counts[k] >= 0 else None,
                "video": video,
            }
            if stage_names:
                records[k]["milestones"] = {n: bool(r) for n, r in zip(stage_names, reached[i])}
                records[k]["failure_stage"] = (
                    None if success[k] else "wrong target" if wrong[k]
                    else next((n for n, r in zip(stage_names, reached[i]) if not r), stage_names[-1]))
                reached[i] = False
            if next_episode < episodes:
                raw = start(i)
                done_ids.append(i)
            else:
                slot_episode[i] = -1
            if progress:
                progress(f"  {task} episode {k}: {'success' if success[k] else 'fail'} after {steps[k]} steps")
        obs = augment(raw)
        if done_ids:
            policy.reset(np.array(done_ids), obs)
    env.close()

    per_target = {int(t): float(success[targets == t].mean()) for t in np.unique(targets[targets >= 0])}
    per_count = {}
    if count_range is not None and count_range[0] < count_range[1]:
        per_count = {int(c): float(success[counts == c].mean()) for c in np.unique(counts[counts >= 0])}
    return EvalResult(task=task, kind=kind, episodes=episodes, success_rate=float(success.mean()),
                      wrong_target_rate=float(wrong.mean()), mean_progress=float(prog.mean()),
                      mean_success_steps=float(steps[success].mean()) if success.any() else None,
                      per_target_success=per_target, per_count_success=per_count, seconds=round(time.time() - t0, 1),
                      videos=sorted(videos), episode_results=[records[k] for k in range(episodes)])


def scripted_factory(noise: float = 0.0, seed: int = 0) -> Callable:
    """The scripted expert as a benchmark policy (needs ``obs_mode="privileged"``, ``ee_pose``)."""
    from franka_sim.policies import make_policy

    return lambda env: make_policy(env, noise=noise, seed=seed)
