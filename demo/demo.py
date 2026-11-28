"""Watch the scripted expert do a task, live in the MuJoCo viewer (or saved to an mp4).

Examples (macOS needs ``mjpython`` for the viewer; on Linux use ``python``):

    # hammer 3 episodes, 1-10 nails per episode
    uv run mjpython demo/demo.py --task hammer_nails --num-nails 1-10 --episodes 3

    # always 8 nails, hit the third from the left, at half speed
    uv run mjpython demo/demo.py --num-nails 8 --target 2 --speed 0.5

    # drive every nail, 6 of them
    uv run mjpython demo/demo.py --task hammer_nails_long --num-nails 6

    # any task, any task kwargs
    uv run mjpython demo/demo.py --task kitting --task-kwargs mode='"subset"'

    # no window: save an mp4 instead (needs the video extra)
    uv run --extra video python demo/demo.py --num-nails 2-6 --episodes 2 --save demo.mp4 --camera front wrist

Close the viewer window or press Ctrl+C to stop.
"""

from __future__ import annotations

import argparse
import ast
import sys
import time

import numpy as np

import franka_sim  # before mujoco: sets MUJOCO_GL on headless Linux
from franka_sim._signals import interruptible
from franka_sim.policies import make_policy
from franka_sim.tasks import TASKS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="hammer_nails", choices=sorted(TASKS))
    p.add_argument("--num-nails", default=None,
                   help="hammer tasks: a count (e.g. 6) or an inclusive range per episode (e.g. 2-6)")
    p.add_argument("--target", type=int, default=None, help="target index for single variants (0 = leftmost)")
    p.add_argument("--task-kwargs", nargs="*", default=[], metavar="KEY=VALUE",
                   help="extra task overrides as Python literals")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    p.add_argument("--hold", type=float, default=1.0, help="seconds to keep showing an episode after it ends")
    p.add_argument("--noise", type=float, default=0.0, help="expert action noise (m)")
    p.add_argument("--save", default=None, help="write an mp4 here instead of opening the viewer")
    p.add_argument("--camera", nargs="*", default=["front"], help="cameras tiled in the mp4 (with --save)")
    p.add_argument("--size", nargs=2, type=int, default=[384, 512], metavar=("H", "W"), help="mp4 frame size")
    return p.parse_args()


def task_kwargs(args) -> dict:
    kwargs = {}
    for kv in args.task_kwargs:
        k, v = kv.split("=", 1)
        try:
            kwargs[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            kwargs[k] = v
    if args.num_nails is not None:
        if not args.task.startswith("hammer"):
            raise SystemExit("--num-nails only applies to hammer_nails / hammer_nails_long")
        lo, _, hi = args.num_nails.replace(",", "-").partition("-")
        kwargs["num_nails"] = (int(lo), int(hi)) if hi else int(lo)
    return kwargs


class ViewerSink:
    """Shows env 0 in MuJoCo's passive viewer."""

    def __init__(self, env):
        import mujoco.viewer

        try:
            self.viewer = mujoco.viewer.launch_passive(env.model, env.sim.datas[0])
        except RuntimeError as e:
            if sys.platform == "darwin" and "mjpython" in str(e):
                raise SystemExit("on macOS the viewer needs mjpython: `uv run mjpython demo/demo.py ...`, "
                                 "or pass --save out.mp4") from None
            raise
        self.viewer.cam.lookat[:] = (0.45, 0.0, 0.15)
        self.viewer.cam.distance, self.viewer.cam.azimuth, self.viewer.cam.elevation = 1.6, 180.0, -30.0

    @property
    def open(self) -> bool:
        return self.viewer.is_running()

    def show(self, env, lines: list[str]) -> None:
        import mujoco

        self.viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               "\n".join(lines), ""))
        self.viewer.sync()

    def close(self) -> None:
        self.viewer.close()


class VideoSink:
    """Collects frames (cameras tiled side by side, text on top) and writes an mp4 at the end."""

    def __init__(self, env, path: str, cameras: list[str], size: tuple[int, int]):
        self.path, self.cameras, self.size, self.frames = path, cameras, size, []
        self.fps = int(round(1 / env.control_dt))
        self.open = True

    def show(self, env, lines: list[str]) -> None:
        from PIL import Image, ImageDraw

        tiles = [env.render(c, env_id=0, height=self.size[0], width=self.size[1]) for c in self.cameras]
        img = Image.fromarray(np.concatenate(tiles, axis=1))
        draw = ImageDraw.Draw(img, "RGBA")
        draw.rectangle([0, 0, img.width, 22 * len(lines) + 8], fill=(0, 0, 0, 140))
        for k, line in enumerate(lines):
            draw.text((10, 6 + 22 * k), line, fill=(255, 255, 255, 255))
        self.frames.append(np.asarray(img))

    def close(self) -> None:
        try:
            import imageio.v2 as imageio
        except ImportError:
            raise SystemExit("--save needs the video extra: `uv run --extra video python demo/demo.py ...`") from None
        imageio.mimsave(self.path, self.frames, fps=self.fps, macro_block_size=8)
        print(f"wrote {self.path} ({len(self.frames)} frames)")


def main():
    args = parse_args()
    kwargs = task_kwargs(args)
    env = franka_sim.make(args.task, num_envs=1, action_mode="ee_pose", seed=args.seed, task_kwargs=kwargs,
                          cameras=())
    policy = make_policy(env, noise=args.noise, seed=args.seed)
    sink = VideoSink(env, args.save, args.camera, tuple(args.size)) if args.save else ViewerSink(env)
    dt = env.control_dt / max(args.speed, 1e-3)
    hold_steps = int(round(args.hold / env.control_dt))
    options = {} if args.target is None else {"target": args.target}
    results = []

    def show(status: str):
        lines = [f"{args.task}  |  episode {ep + 1}/{args.episodes}  |  "
                 f"t={env.elapsed_steps[0] * env.control_dt:4.1f}s  |  {status}", instruction]
        if "cond_num_nails" in info:
            lines[0] += f"  |  {int(info['cond_num_nails'][0])} nails"
        sink.show(env, lines)

    try:
        with interruptible():
            for ep in range(args.episodes):
                obs, info = env.reset(seed=args.seed + ep, options=options)
                policy.reset(np.arange(1), obs)
                instruction = env.instructions()[0]
                print(f"episode {ep + 1}: {instruction}"
                      + (f"  ({int(info['cond_num_nails'][0])} nails)" if "cond_num_nails" in info else ""))
                status, done, after = "running", False, 0
                while sink.open and after <= hold_steps:
                    t0 = time.monotonic()
                    if not done:
                        obs, _, term, trunc, step_info = env.step(policy.act(obs))
                        if step_info["success"][0]:
                            status, done = f"SUCCESS after {env.elapsed_steps[0] * env.control_dt:.1f}s", True
                        elif step_info["wrong_target"][0] or trunc[0]:
                            status = "FAILED (wrong target)" if step_info["wrong_target"][0] else "FAILED (time out)"
                            done = True
                    else:
                        after += 1
                    show(status)
                    if not args.save:
                        time.sleep(max(0.0, dt - (time.monotonic() - t0)))
                if not sink.open:
                    break
                print(f"  -> {status}")
                results.append(status.startswith("SUCCESS"))
    except KeyboardInterrupt:
        pass
    finally:
        sink.close()
        env.close()
    if results:
        print(f"{sum(results)}/{len(results)} episodes succeeded")


if __name__ == "__main__":
    main()
