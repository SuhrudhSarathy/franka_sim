"""Human-gated DAgger (HG-DAgger) and teleop demo collection, in real time.

The learner drives the robot; the operator watches (MuJoCo viewer and/or the teleop console) and
takes over whenever it goes wrong, steers it back on track, and hands control back. Every step is
recorded with who was in control; the operator's steps (``intervention``) are the corrective labels.
Without a learner the operator is always in control, which collects plain teleop demonstrations.

Control switches are bumpless: the operator's commands are ``delta_ee_pose`` steps from the
robot's *commanded* pose, and the gripper starts where the learner left it. When control returns to
the learner, ``learner.interrupt(env_ids, obs)`` is called if it exists (``reset`` otherwise) so a
policy that executes action chunks drops the actions it queued before the takeover.

Whatever the operator does is recorded in the learner's action space (``env.executed_action``), so
interventions are labels the learner can be trained on directly; ``commands/*`` additionally hold
the absolute joint and end-effector representations. With ``scripted_labels``, the scripted expert
shadows the whole episode and its labels are stored as ``expert/*`` too (as in ``collect``).
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from franka_sim._signals import interruptible
from franka_sim.benchmark import policy_observation
from franka_sim.dagger.collect import (
    ACTOR_HUMAN,
    ACTOR_LEARNER,
    expert_labels,
    make_expert,
    record_step,
)
from franka_sim.scene import CAMERAS
from franka_sim.recording import STATE_FIELDS, EpisodeBuffer
from franka_sim.teleop.base import TELEOP_FRAMES, TeleopDevice, pane_sizes, twist_to_world

LEARNER, HUMAN = "LEARNER", "HUMAN"
SLOWMO = 0.25  # pace multiplier while slow motion is on
SPEEDS = (0.5, 1.0, 2.0)
REWIND_SECONDS = 1.0
NOTICE_SECONDS = 2.5  # how long a one-line message ("saved", "time is up", ...) stays on the console
MASK_COLORS = ((24, 27, 36), (255, 205, 40))  # target mask tile: background, target


def _now() -> float:
    return time.perf_counter()


class TeleopSession:
    """Real-time loop: learner and/or operator drive one env; episodes go to ``writer``.

    Args:
        env: a single-env ``FrankaEnv`` in the learner's action mode (without a learner: the mode
            the recorded ``actions`` should use).
        device: a ``TeleopDevice`` (e.g. ``KeyboardTeleop``).
        learner: benchmark-style policy, or ``None`` for pure teleop.
        writer: a ``DemoWriter`` (``None``: nothing is saved).
        obs_mode / mask_camera: the learner's observation protocol (see ``policy_observation``).
        console_cameras: cameras streamed to the device's console: the first is the large main view
            (the gripper camera), the rest are small tiles. For single-target tasks a tile with the
            target mask (from ``mask_camera``, ``top`` if unset) is added.
        console_size: ``(height, width)`` of the main view; the tiles are about half that size
            (``teleop.base.pane_sizes``).
        max_episode_seconds: wall-clock budget of one episode (paused time does not count). When set,
            the env's step limit no longer ends episodes; an episode that runs out of time is
            discarded and the next one starts. ``None``: episodes end at the env's step limit.
        speed: operator translation speed at full deflection (m/s); ``rot_speed`` in rad/s.
        frame: initial operator frame of the device's twist, ``"world"`` or ``"heading"`` (see
            ``teleop.base``); the ``frame`` event (key M) switches between them.
        auto_takeover: any motion input while the learner drives takes control immediately.
        scripted_labels: also record the scripted expert's labels (if the task has one).
        realtime_factor: wall-clock pace (0.5 = half speed, for slow learners; 0 = as fast as possible).
        post_success_steps: keep recording this long after success before ending the episode.
        keep_failures: save episodes that end without success (they hold interventions too).
        confirm_end: gate the end of every episode on the operator: instead of ending on its own
            (success, wrong target, time limit) the episode freezes until the operator saves it
            (``save``, key Y) or rejects it (``discard``, key N); Y saves failures too.
        conditions: reset options per episode, e.g. ``lambda k: {"target": k % 4}``.
        seed: episode ``k`` is reset with ``seed + k`` (keep below ``EVAL_SEED``).
        viewer: also open MuJoCo's native viewer on the env (CPU backend; macOS: ``mjpython``).
        on_episode: callback ``(index, buffer, success, saved)``.
    """

    def __init__(self, env, device: TeleopDevice, learner=None, writer=None, *, obs_mode: str = "vision",
                 mask_camera: str | None = None, console_cameras=("wrist", "side", "front"),
                 console_size: tuple[int, int] = (480, 640), max_episode_seconds: float | None = None, speed: float = 0.15, rot_speed: float = 1.0,
                 frame: str = "world", auto_takeover: bool = True, scripted_labels: bool = True, realtime_factor: float = 1.0,
                 post_success_steps: int = 10, keep_failures: bool = True, confirm_end: bool = False,
                 conditions: Callable[[int], dict] | list[dict] | None = None, seed: int = 0,
                 viewer: bool = False, on_episode: Callable | None = None):
        if env.num_envs != 1:
            raise ValueError("TeleopSession drives a single env (num_envs=1)")
        self.env, self.device, self.learner, self.writer = env, device, learner, writer
        self.obs_mode, self.mask_camera = obs_mode, mask_camera
        self.console_cameras, self.console_size = tuple(console_cameras), tuple(console_size)
        self.max_episode_seconds = max_episode_seconds or None
        self.speed, self.rot_speed, self.speed_scale = speed, rot_speed, 1.0
        if frame not in TELEOP_FRAMES:
            raise ValueError(f"unknown teleop frame {frame!r}; expected one of {TELEOP_FRAMES}")
        self.frame = frame
        self.auto_takeover = auto_takeover
        self.realtime_factor = realtime_factor
        self.post_success_steps = post_success_steps
        self.keep_failures = keep_failures
        self.confirm_end = confirm_end
        self.conditions = conditions
        self.seed = seed
        self.on_episode = on_episode
        self.expert = None
        if scripted_labels:
            try:
                self.expert = make_expert(env)
            except ValueError:  # no scripted expert for this task
                self.expert = None
        self._viewer = None
        if viewer:
            import mujoco.viewer

            self._viewer = mujoco.viewer.launch_passive(env.model, env.sim.datas[0])
        self.saved = self.discarded = self.episodes_started = 0
        self.paused = False
        self.slowmo = False  # toggled by the ``slowmo`` event
        self._saved_ok: list[bool] = []  # success flag of every episode in the file, for ``undo``
        self._cams = self.console_cameras
        self.successes = 0
        self.timeouts = 0
        self.learner_ms = 0.0
        self._held_slowmo = False
        self._ep_time = 0.0  # active (unpaused) wall-clock seconds of the current episode
        self._notice: tuple[str, float] | None = None
        self._saved_last = False
        self._target = 0  # episodes to save in this run (for the console)

    # ------------------------------------------------------------------------------------------
    def _options(self, k: int) -> dict:
        if self.conditions is None:
            return {}
        c = self.conditions
        return dict(c(k) if callable(c) else c[k % len(c)])

    def _say(self, text: str) -> None:
        self._notice = (text, _now() + NOTICE_SECONDS)

    def _start_episode(self):
        self._ep_time = 0.0
        k = self.episodes_started
        self.episodes_started += 1
        opts = self._options(k)
        raw, info = self.env.reset(seed=self.seed + k, options=opts or None)
        self.ep = EpisodeBuffer(cond={key[5:]: np.asarray(v[0]).copy() for key, v in info.items()
                                      if key.startswith("cond_")},
                                instruction=self.env.instructions()[0], options=opts)
        self.control = LEARNER if self.learner is not None else HUMAN
        self.grip = 0.0
        self.interventions = 0
        self.ep_wrong = False
        self.awaiting = False  # confirm_end: the episode is over, waiting for the operator's Y / N
        self.raw = raw
        if self.expert is not None:
            self.expert.reset([0], raw)
        if self.learner is not None:
            self.learner.reset(np.array([0]), self._policy_obs())

    def _policy_obs(self) -> dict:
        return policy_observation(self.env, self.raw, self.obs_mode, self.mask_camera)

    def _set_control(self, who: str) -> None:
        if who == self.control or (who == LEARNER and self.learner is None):
            return
        if who == HUMAN:
            self.grip = float(self.env.last_command["gripper"][0])  # continue from the learner's gripper
            self.interventions += 1
        else:
            fn = getattr(self.learner, "interrupt", None) or self.learner.reset
            fn(np.array([0]), self._policy_obs())
        self.control = who

    def _end_episode(self, save: bool) -> None:
        ep = self.ep
        ok = ep.steps_since_success >= 0 and not self.ep_wrong
        saved = save and len(ep) > 0 and (ok or self.keep_failures or self.confirm_end)
        if saved and self.writer is not None:
            self.writer.write(ep, ok)
            self._saved_ok.append(ok)
        self._saved_last = saved
        if saved:
            self.saved += 1
            self.successes += int(ok)
        else:
            self.discarded += 1
        if self.on_episode is not None:
            self.on_episode(self.episodes_started - 1, ep, ok, saved)

    # ------------------------------------------------------------------------------------------
    def _human_action(self, inp) -> np.ndarray:
        scale = self.speed_scale * (0.25 if inp.fine else 1.0)
        dt = self.env.control_dt
        # the frame follows the commanded pose, which the delta is applied to (not the lagging measured one)
        twist = twist_to_world(inp.twist, self.frame, self.env.last_command["ee_pose"][0, 3:7])
        a = np.zeros(7)
        a[:3] = twist[:3] * self.speed * scale * dt
        a[3:6] = twist[3:] * self.rot_speed * scale * dt
        a[6] = self.grip
        return a

    def _mask_tile(self, size: tuple[int, int]):
        """RGB image of the target mask for the console, or ``None`` for tasks without one."""
        mask = self.env.render_target_mask(self.mask_camera or "top", height=size[0], width=size[1])
        if mask is None:
            return None
        bg, fg = (np.asarray(c, dtype=np.uint8) for c in MASK_COLORS)
        return np.where(mask[..., None] > 0, fg, bg)

    def _show(self, paused: bool) -> None:
        env = self.env
        sizes = pane_sizes(self.console_size, len(self._cams))
        tile = sizes[-1]
        frames = [env.render(cam, height=sizes[i][0], width=sizes[i][1]) for i, cam in enumerate(self._cams)]
        labels = list(self._cams)
        mask = self._mask_tile(tile)
        if mask is not None:
            frames.append(mask)
            labels.append("mask:" + (self.mask_camera or "top") + (":policy" if self.mask_camera else ""))
        ep = self.ep
        info = self._last_info
        mode = "PAUSED" if paused else "SAVE? Y / N" if self.awaiting else self.control
        left = None
        if self.max_episode_seconds:
            left = max(0.0, self.max_episode_seconds - self._ep_time)
        notice = self._notice[0] if self._notice and self._notice[1] > _now() else ""
        self.device.show(frames, {
            "mode": mode, "instruction": ep.instruction, "labels": labels, "frame": self.frame,
            "episode": self.episodes_started, "target": self._target, "step": len(ep),
            "max_steps": None if self.max_episode_seconds else int(env.max_episode_steps),
            "progress": int(info.get("progress", 0)), "num_steps": int(env.task.num_steps),
            "success": ep.steps_since_success >= 0, "wrong": bool(self.ep_wrong),
            "time_left": left, "time_limit": self.max_episode_seconds,
            "saved": self.saved, "successes": self.successes, "discarded": self.discarded,
            "timeouts": self.timeouts, "interventions": self.interventions, "speed": self.speed_scale,
            "gripper": "closed" if self.grip > 0.5 else "open",
            "slowmo": bool(self.slowmo or self._held_slowmo),
            "learner_ms": self.learner_ms if self.learner is not None else None,
            "auto_takeover": self.auto_takeover, "notice": notice,
        })

    def _sync_viewer(self) -> bool:
        if self._viewer is None:
            return True
        if not self._viewer.is_running():
            return False
        self._viewer.sync()
        return True

    def run(self, num_episodes: int) -> dict:
        """Collect until ``num_episodes`` episodes are saved or the operator quits (Esc, closing a
        window, or Ctrl+C; the episode in progress is dropped)."""
        with interruptible():
            try:
                return self._run(num_episodes)
            except KeyboardInterrupt:
                return self.summary()

    def _run(self, num_episodes: int) -> dict:
        env = self.env
        dt_wall = env.control_dt / self.realtime_factor if self.realtime_factor > 0 else 0.0
        self.paused = False
        self._held_slowmo = False
        self._last_info = {}
        self._target = num_episodes
        self._start_episode()
        try:
            while self.saved < num_episodes:
                t0 = _now()
                inp = self.device.poll()
                end, save = False, True
                for ev in inp.events:
                    if ev == "quit":
                        return self.summary()
                    if ev == "pause":
                        self.paused = not self.paused
                    elif ev == "toggle":
                        self._set_control(LEARNER if self.control == HUMAN else HUMAN)
                    elif ev == "grip":
                        self._set_control(HUMAN)
                        self.grip = 0.0 if self.grip > 0.5 else 1.0
                    elif ev == "frame":
                        self.frame = TELEOP_FRAMES[(TELEOP_FRAMES.index(self.frame) + 1) % len(TELEOP_FRAMES)]
                    elif ev == "faster":
                        self.speed_scale = min(self.speed_scale * 1.25, 4.0)
                    elif ev == "slower":
                        self.speed_scale = max(self.speed_scale / 1.25, 0.1)
                    elif ev == "speed":
                        nxt = [v for v in SPEEDS if v > self.speed_scale + 1e-9]
                        self.speed_scale = nxt[0] if nxt else SPEEDS[0]
                    elif ev == "slowmo":
                        self.slowmo = not self.slowmo
                    elif ev == "view":  # the main (first) camera stays; the tiles move on to the next cameras
                        self._cams = (self._cams[0], *(CAMERAS[(CAMERAS.index(c) + 1) % len(CAMERAS)]
                                                       if c in CAMERAS else CAMERAS[0] for c in self._cams[1:]))
                    elif ev == "rewind":
                        self._rewind(max(1, round(REWIND_SECONDS / env.control_dt)))
                    elif ev == "retry":
                        self.episodes_started -= 1  # same seed and options: the same layout again
                        self._start_episode()
                        self._say("Retrying the same layout")
                    elif ev == "undo":
                        self._undo()
                    elif ev in ("save", "discard"):
                        end, save = True, ev == "save"
                if not self._sync_viewer():
                    return self.summary()
                if end:
                    self._end_episode(save)
                    self._say("Episode saved" if self._saved_last else "Episode discarded")
                    if self.saved >= num_episodes:
                        break
                    self._start_episode()
                    continue
                if self.paused or self.awaiting:
                    self._show(paused=self.paused)
                    time.sleep(0.03)
                    continue
                if inp.takeover is not None:  # a held button: the human drives exactly while it is down
                    self._set_control(HUMAN if inp.takeover else LEARNER)
                if self.control == LEARNER and inp.moving and self.auto_takeover:
                    self._set_control(HUMAN)
                if inp.grip is not None and self.control == HUMAN:
                    self.grip = float(inp.grip)
                self._step(inp)
                self._show(paused=False)
                ep, new_episode = self.ep, False
                done = (ep.steps_since_success >= self.post_success_steps or self.ep_wrong
                        or (not self.max_episode_seconds and len(ep) >= env.max_episode_steps))
                if done and self.confirm_end:
                    self.awaiting = True  # frozen until the operator presses Y or N
                elif done:
                    self._end_episode(save=True)
                    self._say("Episode saved" if self._saved_last else "Episode discarded")
                    if self.saved >= num_episodes:
                        break
                    self._start_episode()
                    new_episode = True
                self._held_slowmo = inp.slowmo
                if self.slowmo or inp.slowmo:
                    base = self.realtime_factor if self.realtime_factor > 0 else 1.0
                    wait = env.control_dt / (base * SLOWMO)
                else:
                    wait = dt_wall
                if wait:
                    time.sleep(max(0.0, wait - (_now() - t0)))
                if not new_episode and not self.awaiting:  # the episode's clock: paused time does not count
                    self._ep_time += _now() - t0
                    if self.max_episode_seconds and self._ep_time >= self.max_episode_seconds:
                        self.timeouts += 1  # out of time: drop the episode (a new layout comes next)
                        self._end_episode(save=False)
                        self._say(f"Time is up ({self.max_episode_seconds / 60:.0f} min): episode discarded")
                        self._start_episode()
        finally:
            if self._viewer is not None:
                self._viewer.close()
        return self.summary()

    def _rewind(self, steps: int) -> None:
        """Cut the recording ``steps`` back and put the sim in the state it had there.

        The sim is rebuilt by resetting with the episode's seed and options and replaying the kept
        actions (they are stored in the env's action mode, which reproduces each joint command), so
        controller, task and servo state all come back exactly. Costs one sim step per kept step.
        The session pauses afterwards so the operator can reposition."""
        env, ep = self.env, self.ep
        if len(ep) == 0:
            return
        n = max(0, len(ep) - steps)
        opts = self._options(self.episodes_started - 1)
        raw, _ = env.reset(seed=self.seed + self.episodes_started - 1, options=opts or None)
        info = {}
        for a in ep.actions[:n]:
            raw, _, _, _, info = env.step(np.asarray(a, dtype=float)[None])
        for lst in (*ep.obs.values(), ep.actions, *ep.commands.values(), *ep.states.values(), ep.rewards,
                    ep.success, *ep.extras.values()):
            del lst[n:]
        first = next((i for i, s in enumerate(ep.success) if s), None)
        ep.steps_since_success = -1 if first is None else n - 1 - first
        iv = np.asarray(ep.extras.get("intervention", []), dtype=bool)
        self.interventions = int(np.sum(iv[1:] & ~iv[:-1]) + (iv[:1].sum() if len(iv) else 0))
        self.ep_wrong = False
        self.awaiting = False
        self.grip = float(env.last_command["gripper"][0])
        self._last_info = {k: np.asarray(v)[0] for k, v in info.items()} if info else {}
        self.raw = raw
        if self.expert is not None:
            self.expert.reset([0], raw)
        if self.learner is not None:
            self.learner.reset(np.array([0]), self._policy_obs())
        self.paused = True
        self._say("Rewound 1 s: reposition, then resume")

    def _undo(self) -> None:
        """Delete the last saved episode from the file."""
        if self.writer is None or not self._saved_ok or not self.writer.pop():
            return
        ok = self._saved_ok.pop()
        self.saved -= 1
        self.successes -= int(ok)
        self._say("Last saved episode deleted")

    def _step(self, inp) -> None:
        env, ep = self.env, self.ep
        states = {f: env.sim.read(f) for f in STATE_FIELDS}
        labels = None
        if self.expert is not None:
            self.expert.track(env.last_command["ee_pose"])
            labels = expert_labels(env, self.expert.act(self.raw))
        if self.control == HUMAN:
            action, mode, actor = self._human_action(inp)[None], "delta_ee_pose", ACTOR_HUMAN
        else:
            t = time.perf_counter()
            action = np.asarray(self.learner.act(self._policy_obs()), dtype=float).reshape(1, -1)
            self.learner_ms = 0.8 * self.learner_ms + 0.2 * 1e3 * (time.perf_counter() - t)
            mode, actor = env.action_mode, ACTOR_LEARNER
        prev = self.raw
        self.raw, reward, _, _, info = env.step(action, action_mode=mode)
        self._last_info = {k: np.asarray(v)[0] for k, v in info.items()}
        self.ep_wrong |= bool(info["wrong_target"][0])
        record_step(ep, env, 0, prev, states, env.executed_action(), reward[0], info["success"][0], actor,
                    actor == ACTOR_HUMAN, labels)
        if info["success"][0] and ep.steps_since_success < 0:
            ep.steps_since_success = 0
        elif ep.steps_since_success >= 0:
            ep.steps_since_success += 1

    def summary(self) -> dict:
        return {"saved": self.saved, "successes": self.successes, "discarded": self.discarded,
                "episodes": self.episodes_started}
