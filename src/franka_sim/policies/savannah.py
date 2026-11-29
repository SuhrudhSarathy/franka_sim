"""Run policies trained with savannah (https://github.com/SuhrudhSarathy/savannah) in franka_sim.

savannah is optional: it's imported only when this policy is built, so franka_sim never depends on
it. Use it from an environment that has both installed (savannah's, where franka_sim is installed
as an editable package):

    cd ~/savannah && uv run python -m franka_sim.evaluate --policy savannah \\
        --policy-kwargs '{"pretrained": "user/run", "subfolder": "best_model_success"}'

``pretrained`` is a Hugging Face Hub repo id or a local checkpoint / run directory (see
``savannah.pretrained.load_pretrained``). ``eval_defaults`` reads the checkpoint, so the evaluator
uses the task, action mode, cameras, mask camera, image size and task kwargs it was trained with.

The same factory works everywhere franka_sim takes a policy: the benchmark (``evaluate``),
scripted-expert DAgger (``dagger.py collect``), human-gated DAgger (``dagger.py teleop``, which calls
``interrupt`` when a human hands control back), and remote serving (``serve_policy.py``, where the
factory gets an ``EnvSpec`` instead of the env -- this adapter only reads its fields).

How it works: savannah's ``FrankaSimTask`` (rebuilt from the checkpoint's config) owns everything
model-specific -- observation preprocessing exactly as in training (``preprocess_observation_history``)
and turning model outputs into env commands (``postprocess_action``). This adapter only does the
per-env bookkeeping a batched, asynchronously resetting env needs: an observation history and a
queue of the current action chunk per env, replanned (in one batch, for every env whose queue ran
out) every ``execute_steps`` steps.
"""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from typing import Any

import numpy as np


def _import_savannah():
    try:
        import savannah.pretrained  # noqa: F401
        import savannah.tasks.franka_sim  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "franka_sim.policies.savannah needs savannah installed in this environment: run from "
            "savannah's venv (where franka_sim is installed), e.g. `cd ~/savannah && uv run python -m "
            "franka_sim.evaluate --policy savannah ...`"
        ) from e


def _checkpoint_config(pretrained: str, subfolder: str | None, revision: str | None):
    """The checkpoint's resolved run config, without loading weights."""
    from omegaconf import OmegaConf
    from savannah.pretrained import CONFIG_FILE, resolve_pretrained_dir

    path = resolve_pretrained_dir(pretrained, subfolder=subfolder, revision=revision)
    cfg = OmegaConf.load(path / CONFIG_FILE)
    if not str(cfg.task.get("_target_", "")).endswith("FrankaSimTask"):
        raise ValueError(f"{path} was not trained on a franka_sim task (task {cfg.task.get('_target_')})")
    return cfg


def eval_defaults(pretrained: str, subfolder: str | None = "best_model", revision: str | None = None,
                  **_: Any) -> dict:
    """The benchmark settings the checkpoint was trained for (``franka_sim.evaluate`` fills every
    flag the user didn't pass from these)."""
    _import_savannah()
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from omegaconf import OmegaConf
    from savannah.tasks.franka_sim import ACTION_MODES, MASK_CAMERA, MASK_RENDER_CAMERA

    cfg = _checkpoint_config(pretrained, subfolder, revision)
    data = cfg.task.config
    cameras = list(data.cameras)
    rgb = [c for c in cameras if c != MASK_CAMERA]
    # The dataset's own resolution: savannah resizes from it exactly as in training.
    features = LeRobotDatasetMetadata(data.repo_id).features
    h, w = features[f"observation.images.{(rgb or cameras)[0]}"]["shape"][:2]
    # YAML lists (num_nails: [2, 6]) -> the tuples franka_sim takes.
    kwargs_cfg = cfg.task.get("task_kwargs")
    raw_kwargs = OmegaConf.to_container(kwargs_cfg, resolve=True) if kwargs_cfg is not None else {}
    task_kwargs = {k: tuple(v) if isinstance(v, list) else v for k, v in raw_kwargs.items()}
    return {
        "tasks": [data.env_name],
        "action_mode": ACTION_MODES[data.action_key].env_action_mode,
        "cameras": rgb,
        "mask_camera": MASK_RENDER_CAMERA if MASK_CAMERA in cameras else None,
        "image_size": (int(h), int(w)),
        "task_kwargs": task_kwargs,
        "obs_mode": "vision",
    }


_LOGGING_SET = False


def _quiet_savannah_logging(level: str) -> None:
    """savannah logs model internals at DEBUG; outside its own scripts nothing configures its
    (loguru) logger, which would print everything. Set its console level once."""
    global _LOGGING_SET
    if not _LOGGING_SET:
        from savannah.utils.log import setup_logging

        setup_logging(level=level)
        _LOGGING_SET = True


@lru_cache(maxsize=4)
def _load(pretrained: str, subfolder: str | None, revision: str | None, device: str | None, use_ema: bool):
    """(model, task), shared by every policy built from the same checkpoint (``evaluate`` builds one
    per task)."""
    from savannah.factory import build_task
    from savannah.pretrained import load_pretrained
    from savannah.utils.device import get_device

    import torch

    dev = torch.device(device) if device else get_device()
    loaded = load_pretrained(pretrained, subfolder=subfolder, revision=revision, device=dev, use_ema=use_ema)
    task = build_task(loaded.config, device=dev)
    return loaded.policy, task


def _env_task_name(env) -> str:
    task = env.task  # FrankaEnv: a Task; EnvSpec: its name
    return task if isinstance(task, str) else task.name


class SavannahPolicy:
    """A savannah checkpoint as a franka_sim policy: ``reset(env_ids, obs)`` / ``act(obs)`` /
    ``interrupt(env_ids, obs)``.

    Args:
        env: the ``FrankaEnv`` (or an ``EnvSpec`` when served remotely).
        pretrained: Hub repo id or local checkpoint / run directory.
        subfolder: which checkpoint of the run (``best_model``, ``best_model_success``, ``latest``).
        revision: Hub branch / tag / commit (e.g. ``best_model-step-15000``).
        device: torch device (default: savannah's pick, CUDA -> MPS -> CPU).
        execute_steps: actions executed from each predicted chunk before replanning.
        use_ema: load the EMA weights (as savannah's own eval does).
        seed: torch seed, so sampling (DDIM / flow matching) is repeatable.
        log_level: savannah's console log level.
    """

    def __init__(self, env, pretrained: str, subfolder: str | None = "best_model", revision: str | None = None,
                 device: str | None = None, execute_steps: int = 8, use_ema: bool = True, seed: int = 0,
                 log_level: str = "WARNING"):
        _import_savannah()
        _quiet_savannah_logging(log_level)
        import torch
        from savannah.tasks.franka_sim import MASK_CAMERA

        self._torch = torch
        self.model, self.task = _load(pretrained, subfolder, revision, device, use_ema)
        mode, data = self.task.mode, self.task.config
        self.action_mode = mode.env_action_mode  # checked by remote clients
        self.action_dim = mode.action_dim
        self.execute_steps = int(execute_steps)
        self.obs_horizon = int(data.obs_horizon)
        self.horizon = int(self.model.action_horizon)
        if not 0 < self.execute_steps <= self.horizon:
            raise ValueError(f"execute_steps must be in 1..{self.horizon} (the model's action horizon)")
        self.cameras = list(data.cameras)
        self.rgb_cameras = [c for c in self.cameras if c != MASK_CAMERA]
        self.uses_mask = MASK_CAMERA in self.cameras
        self.num_envs = int(env.num_envs)

        # Incompatibilities fail here, each naming the evaluator flag that fixes it.
        if env.action_mode != self.action_mode:
            raise ValueError(f"{pretrained} was trained for {self.action_mode} actions but the env uses "
                             f"{env.action_mode}: evaluate with --action-mode {self.action_mode}")
        if int(env.action_dim) != self.action_dim:
            raise ValueError(f"{pretrained} emits {self.action_dim}-dim actions, the env takes {env.action_dim}")
        missing = [c for c in self.rgb_cameras if c not in list(env.cameras)]
        if missing:
            raise ValueError(f"{pretrained} needs cameras {self.rgb_cameras} but the env renders "
                             f"{list(env.cameras)}: evaluate with --cameras {' '.join(self.rgb_cameras)}")
        features = self.task._get_meta().features
        trained_size = tuple(features[f"observation.images.{(self.rgb_cameras or self.cameras)[0]}"]["shape"][:2])
        if tuple(env.image_size) != trained_size:
            raise ValueError(f"{pretrained} was trained on {trained_size[0]}x{trained_size[1]} images but the env "
                             f"renders {tuple(env.image_size)}: evaluate with --image-size "
                             f"{trained_size[0]} {trained_size[1]}")
        trained_task = str(data.env_name)
        if _env_task_name(env) != trained_task:
            print(f"note: {pretrained} was trained on {trained_task}, evaluating on {_env_task_name(env)}")

        torch.manual_seed(seed)
        self._history = [deque(maxlen=self.obs_horizon) for _ in range(self.num_envs)]
        self._queue: list[deque] = [deque() for _ in range(self.num_envs)]

    # -- franka_sim policy interface ------------------------------------------------------------
    def reset(self, env_ids, obs) -> None:
        """``env_ids`` started new episodes: forget their history and planned actions. (The
        benchmark then calls ``act`` with this same ``obs``, which records it.)"""
        if self.uses_mask and "target_mask" not in obs:
            raise ValueError("this policy uses the target mask but obs has no 'target_mask': evaluate with "
                             "--mask-camera top")
        for i in np.atleast_1d(env_ids):
            self._history[int(i)].clear()
            self._queue[int(i)].clear()

    def interrupt(self, env_ids, obs) -> None:
        """A human handed control back mid-episode (HG-DAgger): drop the chunk planned before the
        takeover, keep the history (the episode goes on)."""
        for i in np.atleast_1d(env_ids):
            self._queue[int(i)].clear()

    def act(self, obs: dict) -> np.ndarray:
        for i in range(self.num_envs):
            self._history[i].append(self._env_obs(obs, i))
        replan = [i for i in range(self.num_envs) if not self._queue[i]]
        if replan:
            self._plan(replan)
        return np.stack([self._queue[i].popleft() for i in range(self.num_envs)]).astype(np.float32)

    # -- internals -------------------------------------------------------------------------------
    def _env_obs(self, obs: dict, i: int) -> dict:
        """Env ``i``'s observation, in the keys savannah's FrankaSimTask reads."""
        from savannah.tasks.franka_sim import GRIPPER_COMMAND_OBS, MASK_CAMERA

        o = {k: np.asarray(obs[k][i]) for k in self.task.mode.env_state_keys}
        o[GRIPPER_COMMAND_OBS] = np.asarray(obs["gripper_command"][i], dtype=np.float32).reshape(1)
        for cam in self.rgb_cameras:
            o[f"rgb_{cam}"] = obs[f"rgb_{cam}"][i]
        if self.uses_mask:
            o[f"rgb_{MASK_CAMERA}"] = np.repeat(np.asarray(obs["target_mask"][i])[..., None], 3, axis=2)
        if "instruction" in obs:
            o["instruction"] = str(obs["instruction"][i])
        return o

    def _plan(self, env_ids: list[int]) -> None:
        """One forward pass for every env in ``env_ids``; queue the first ``execute_steps`` actions
        of each predicted chunk (clamped to [-1, 1] before unnormalizing, as savannah's rollouts do)."""
        from savannah.utils.observation import ObservationKey

        torch = self._torch
        per_env = [self.task.preprocess_observation_history(self._history[i]) for i in env_ids]
        batch = {
            ObservationKey.images: [torch.cat([b[ObservationKey.images][c] for b in per_env])
                                    for c in range(len(self.cameras))],
            ObservationKey.state: torch.cat([b[ObservationKey.state] for b in per_env]),
        }
        if ObservationKey.language in per_env[0]:
            batch[ObservationKey.language] = [s for b in per_env for s in b[ObservationKey.language]]
        with torch.no_grad():
            chunks = self.model.compute_action(batch).actions.clamp(-1, 1)  # (B, horizon, action_dim)
        for i, chunk in zip(env_ids, chunks, strict=True):
            self._queue[i].extend(self.task.postprocess_action(a) for a in chunk[: self.execute_steps])


def make(env, **kwargs) -> SavannahPolicy:
    """The factory franka_sim loads (``--policy savannah`` or ``franka_sim.policies.savannah:make``)."""
    return SavannahPolicy(env, **kwargs)


make.eval_defaults = eval_defaults
