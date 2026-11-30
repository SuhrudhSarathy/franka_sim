"""Pick up a hammer and drive one selected nail (out of several) into a board, or all of them."""

from __future__ import annotations

import mujoco
import numpy as np

from franka_sim.backends.base import Backend
from franka_sim.tasks import objects as obj
from franka_sim.tasks.base import Evaluation, Task, rotate2d, sample_separated, yaw_quat


class HammerNailsTask(Task):
    """Multi-object hammering with a conditioning target.

    The scene has a hammer resting on a stand and a board with ``max_nails`` nail slots (default
    ``objects.MAX_NAILS`` = 10). Each episode uses ``n`` identical nails, where ``num_nails`` is
    either a fixed count or an inclusive ``(lo, hi)`` range sampled uniformly per episode (e.g.
    ``(2, 6)`` for training data and ``(1, 10)`` to test extrapolation); ``options={"num_nails": n}``
    fixes it for one reset. Unused slots are parked under the floor. Every reset samples the board
    pose and the nail positions on it (at least ``min_nail_dist`` apart). Active nails are indexed by
    position: nail 0 is the one furthest to the robot's left (+y), nail ``n - 1`` the furthest to its
    right, so ``target = k`` always means "the k-th nail from the left". Each episode picks a target
    among the active nails (randomly, or ``options={"target": k}``). The episode succeeds when the
    target nail is driven in (depth >= ``success_depth``) and no other nail is driven past
    ``wrong_depth``.

    With ``long=True`` (registered as ``hammer_nails_long``) every active nail must be driven, in any
    order. Each episode still samples an order (``order``: a permutation of the ``n`` active nails,
    padded with -1 to the largest count of the range; ``options={"order": [...]}``), which the
    scripted expert follows and the recording keeps, but success ignores it. The observations
    ``target_onehot`` / ``target_nail_pos`` then point at the next nail of that order that is not
    driven yet.

    Observations (always sized ``max_nails``, so data from any count range shares one layout):
    ``hammer_pos``, ``hammer_quat``, ``hammer_grip_pos``, ``hammer_face_pos``, ``nail_pos``
    (max_nails*3, top of each head; zeros for unused slots), ``nail_depth`` (max_nails, 0 = up,
    1 = driven), ``nail_active`` (max_nails, 1 for the episode's nails), ``num_nails`` (1),
    ``target_onehot``, ``target_nail_pos``.

    Conditioning: ``num_nails`` (the episode's count) plus ``target`` (single) or ``order`` (long).
    ``Evaluation.info["num_steps"]`` holds each episode's sub-goal count (1, or its nail count).
    """

    name = "hammer_nails"
    max_episode_steps = 300

    def __init__(self, num_nails: int | tuple[int, int] = 4, success_depth: float = 0.75,
                 wrong_depth: float = 0.25, nail_frictionloss: float = 6.0, min_nail_dist: float = 0.075,
                 randomize: bool = True, long: bool = False, max_nails: int = obj.MAX_NAILS):
        lo, hi = (num_nails, num_nails) if np.isscalar(num_nails) else (int(num_nails[0]), int(num_nails[1]))
        if not 1 <= lo <= hi <= max_nails:
            raise ValueError(f"num_nails must lie in 1..{max_nails} (lo <= hi), got {num_nails!r}")
        self.nail_range = (int(lo), int(hi))
        self.max_nails = int(max_nails)
        self.long = long
        self.success_depth = success_depth
        self.wrong_depth = wrong_depth
        self.nail_frictionloss = nail_frictionloss
        self.min_nail_dist = min_nail_dist
        self.randomize = randomize
        # Default horizon for unregistered configurations; registered ones use HORIZONS.
        self.max_episode_steps = 300 if not long else 150 + 60 * hi

    @property
    def num_nails(self) -> int:
        """The largest nail count of an episode (the fixed count when no range is given)."""
        return self.nail_range[1]

    def build(self, spec: mujoco.MjSpec) -> None:
        obj.add_hammer(spec)
        obj.add_hammer_rest(spec)
        obj.add_nail_board(spec, self.max_nails, frictionloss=self.nail_frictionloss)

    def bind(self, model, num_envs):
        super().bind(model, num_envs)
        m = self.max_nails
        self.hammer_body = model.body("hammer").id
        self.hammer_qadr = self.free_joint_qadr("hammer")
        self.rest_mocap = model.body("hammer_rest").mocapid[0]
        self.board_mocap = model.body("board").mocapid[0]
        self.nail_mocap = np.array([model.body(f"nail{i}_base").mocapid[0] for i in range(m)])
        self.grip_site = model.site("hammer_grip").id
        self.face_site = model.site("hammer_face").id
        self.nail_qadr = np.array([self.joint_qadr(f"nail{i}_joint") for i in range(m)])
        self.nail_sites = np.array([model.site(f"nail{i}_top").id for i in range(m)])
        self.count = np.full(num_envs, self.num_nails, dtype=np.int64)
        self.target = np.zeros(num_envs, dtype=np.int64)
        self.order = np.tile(np.arange(self.num_nails), (num_envs, 1))

    @property
    def active(self) -> np.ndarray:
        """``(num_envs, max_nails)`` bool: the slots in use this episode (always the first ``count``)."""
        return np.arange(self.max_nails)[None, :] < self.count[:, None]

    def _sample_count(self, rng, n, options) -> np.ndarray:
        lo, hi = self.nail_range
        if "num_nails" in options:
            count = np.full(n, int(options["num_nails"]))
        elif "order" in options:
            count = np.full(n, len(options["order"]))
        else:
            if "target" in options:  # the target must exist
                lo = max(lo, int(options["target"]) + 1)
            count = rng.integers(lo, hi + 1, size=n)
        if (count < 1).any() or (count > self.max_nails).any():
            raise ValueError(f"num_nails must lie in 1..{self.max_nails}, got {count.tolist()}")
        if "target" in options and (int(options["target"]) >= count).any():
            raise ValueError(f"target {options['target']} needs more than {count.min()} nails")
        return count

    def _layout(self, rng, count: int) -> np.ndarray:
        """``(count, 2)`` nail positions in the board frame."""
        hi = np.array(obj.NAIL_REGION_HALF)
        if not self.randomize:
            cols = min(count, 5)
            rows = -(-count // cols)
            ys = np.linspace(hi[1], -hi[1], cols) if cols > 1 else np.zeros(1)
            xs = np.linspace(-hi[0] / 2, hi[0] / 2, rows) if rows > 1 else np.zeros(1)
            return np.array([[x, y] for x in xs for y in ys])[:count]
        for _ in range(20):  # sequential rejection sampling can paint itself into a corner; restart
            try:
                return sample_separated(rng, count, -hi, hi, self.min_nail_dist)
            except RuntimeError:
                pass
        raise RuntimeError(f"could not place {count} nails {self.min_nail_dist} apart on the board")

    def reset(self, env_ids, qpos, rng, options=None):
        options = options or {}
        env_ids = np.atleast_1d(env_ids)
        n = len(env_ids)
        if self.randomize:
            # Board anywhere in front of the robot, any modest yaw; the hammer lies on a random side
            # of the board (far enough to never overlap it) with a random heading.
            board_xy = rng.uniform([0.5, -0.06], [0.58, 0.06], size=(n, 2))
            board_yaw = rng.uniform(-0.3, 0.3, size=n)
            side = rng.choice([-1.0, 1.0], size=n)
            hammer_xy = np.stack([rng.uniform(0.36, 0.5, size=n),
                                  board_xy[:, 1] + side * rng.uniform(0.39, 0.43, size=n)], axis=1)
            hammer_yaw = rng.uniform(-1.0, 1.0, size=n)
        else:
            board_xy = np.tile([0.56, 0.06], (n, 1))
            board_yaw = np.zeros(n)
            hammer_xy = np.tile([0.42, -0.36], (n, 1))
            hammer_yaw = np.zeros(n)
        count = self._sample_count(rng, n, options)
        target = rng.integers(0, count)
        if "target" in options:
            target[:] = options["target"]
        self.count[env_ids] = count
        self.target[env_ids] = target
        for k, e in enumerate(env_ids):
            c = count[k]
            order = np.asarray(options["order"]) if "order" in options else rng.permutation(c)
            if sorted(order.tolist()) != list(range(c)):
                raise ValueError(f"order must be a permutation of range({c}), got {order.tolist()}")
            self.order[e] = -1
            self.order[e, :c] = order

        a = self.hammer_qadr
        qpos[:, a:a + 2] = hammer_xy
        qpos[:, a + 2] = obj.HAMMER_HANDLE_Z
        qpos[:, a + 3:a + 7] = yaw_quat(hammer_yaw)
        qpos[:, self.nail_qadr] = 0.0

        mocap = self.default_mocap_pos(n)
        quat = self.default_mocap_quat(n)
        mocap[:, self.board_mocap, :2] = board_xy
        quat[:, self.board_mocap] = yaw_quat(board_yaw)
        for k in range(n):
            c = count[k]
            world = board_xy[k] + rotate2d(self._layout(rng, c), board_yaw[k])
            world = world[np.argsort(-world[:, 1])]  # index 0 = furthest to the robot's left (+y)
            mocap[k, self.nail_mocap[:c], :2] = world
            quat[k, self.nail_mocap] = yaw_quat(board_yaw[k])
            # Unused slots: under the floor, spread out so they do not touch each other.
            park = self.nail_mocap[c:]
            mocap[k, park] = np.stack([np.arange(c, self.max_nails) * 0.05, np.zeros(len(park)),
                                       np.full(len(park), obj.NAIL_PARK_Z)], axis=1)
        # The stand goes under the back of the handle, following the hammer's yaw.
        back = -0.07
        mocap[:, self.rest_mocap, 0] = hammer_xy[:, 0] + back * np.cos(hammer_yaw)
        mocap[:, self.rest_mocap, 1] = hammer_xy[:, 1] + back * np.sin(hammer_yaw)
        quat[:, self.rest_mocap] = yaw_quat(hammer_yaw)
        return {"mocap_pos": mocap, "mocap_quat": quat}

    def nail_depth(self, sim: Backend) -> np.ndarray:
        return -sim.read("qpos")[:, self.nail_qadr] / obj.NAIL_TRAVEL * self.active

    def current_target(self, depth: np.ndarray) -> np.ndarray:
        """Nail to work on now: the target, or (long) the next nail of ``order`` not driven yet."""
        if not self.long:
            return self.target
        idx = np.arange(len(depth))
        padded = self.order < 0
        done = (depth[idx[:, None], np.maximum(self.order, 0)] >= self.success_depth) | padded
        first = np.where(done.all(axis=1), self.count - 1, np.argmax(~done, axis=1))
        return self.order[idx, first]

    def observe(self, sim: Backend):
        xpos, xquat, site = sim.read("xpos"), sim.read("xquat"), sim.read("site_xpos")
        active = self.active
        nails = site[:, self.nail_sites] * active[..., None]
        idx = np.arange(sim.num_envs)
        depth = self.nail_depth(sim)
        target = self.current_target(depth)
        return {
            "hammer_pos": xpos[:, self.hammer_body],
            "hammer_quat": xquat[:, self.hammer_body],
            "hammer_grip_pos": site[:, self.grip_site],
            "hammer_face_pos": site[:, self.face_site],
            "nail_pos": nails.reshape(sim.num_envs, -1),
            "nail_depth": depth,
            "nail_active": active.astype(np.float64),
            "num_nails": self.count[:, None].astype(np.float64),
            "target_onehot": np.eye(self.max_nails)[target],
            "target_nail_pos": nails[idx, target],
        }

    # Milestones of an episode, in order; the benchmark ORs them over the episode and reports the
    # first one never reached as the failure stage (``info["milestones"]``: (num_envs, len) bool).
    @property
    def stage_names(self) -> tuple[str, ...]:
        if self.long:
            return ("hammer pickup", "reach nail", "first nail", "remaining nails")
        return ("hammer pickup", "reach target nail", "strike target nail")

    LIFT_HEIGHT = 0.03  # hammer counts as picked up once its handle is this far above its resting height
    REACH_XY = 0.03  # ... and as over a nail when the face is this close (xy) to the nail top

    def _milestones(self, sim: Backend, depth: np.ndarray, driven: np.ndarray) -> np.ndarray:
        idx = np.arange(sim.num_envs)
        xpos, site = sim.read("xpos"), sim.read("site_xpos")
        lifted = xpos[:, self.hammer_body, 2] > obj.HAMMER_HANDLE_Z + self.LIFT_HEIGHT
        dist = np.linalg.norm(site[:, self.nail_sites, :2] - site[:, self.face_site, None, :2], axis=-1)
        near = dist < self.REACH_XY
        if self.long:
            over = (near & self.active).any(axis=1) & lifted
            return np.stack([lifted, lifted & over, driven.any(axis=1), driven.sum(axis=1) == self.count], axis=1)
        over = near[idx, self.target] & lifted
        return np.stack([lifted, over, driven], axis=1)

    def evaluate(self, sim: Backend) -> Evaluation:
        depth = np.clip(self.nail_depth(sim), 0.0, 1.0)
        idx = np.arange(sim.num_envs)
        info = {"nail_depth": depth, "num_nails": self.count.copy()}
        if self.long:
            driven = (depth >= self.success_depth) & self.active
            info.update(progress=driven.sum(axis=1), wrong_target=np.zeros(sim.num_envs, dtype=bool),
                        num_steps=self.count.copy(), milestones=self._milestones(sim, depth, driven))
            return Evaluation(depth.sum(axis=1) / self.count, driven.sum(axis=1) == self.count, info)
        target_depth = depth[idx, self.target]
        others = depth.copy()
        others[idx, self.target] = 0.0
        wrong = others.max(axis=1) > self.wrong_depth
        success = (target_depth >= self.success_depth) & ~wrong
        reward = target_depth - others.sum(axis=1)
        info.update(wrong_target=wrong, progress=(target_depth >= self.success_depth).astype(np.int64),
                    num_steps=np.ones(sim.num_envs, dtype=np.int64),
                    milestones=self._milestones(sim, depth, target_depth >= self.success_depth))
        return Evaluation(reward, success, info)

    def conditioning(self):
        if self.long:
            return {"order": self.order.copy(), "num_nails": self.count.copy()}
        return {"target": self.target.copy(), "num_nails": self.count.copy()}

    @property
    def num_steps(self) -> int:
        """Most sub-goals an episode can have (nails to drive); per episode: ``info["num_steps"]``."""
        return self.num_nails if self.long else 1

    def mask_bodies(self, cond):
        if self.long:
            return None  # multi-step: no mask
        return [f"nail{int(np.ravel(cond['target'])[0])}"]

    def instruction(self, env_id):
        if self.long:
            return "pick up the hammer and hit all the nails"
        k, c = int(self.target[env_id]), int(self.count[env_id])
        if c == 1:
            which = "nail"
        elif k == 0:
            which = "leftmost nail"
        elif k == c - 1:
            which = "rightmost nail"
        else:
            which = f"{_ordinal(k + 1)} nail from the left"
        return f"pick up the hammer and hit the {which}"


def _ordinal(n: int) -> str:
    return {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh",
            8: "eighth", 9: "ninth", 10: "tenth"}.get(n, f"{n}th")
