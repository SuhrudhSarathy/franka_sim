# AGENTS.md: working on franka-sim

This is a guide for coding agents and new contributors: what the project is, how it is put
together, the rules the code relies on, and what to do next. `README.md` is the user-facing
documentation. Read both before changing anything.

## What this is

franka-sim is a MuJoCo Franka Panda simulator for **conditional behavior cloning** research.
- **Backends:** a batched env API over two physics backends, MuJoCo on CPU and MuJoCo Warp on GPU.
- **Tasks:** multi-object manipulation tasks whose episodes are conditioned on a target, in a
  language instruction and in `cond_*` metadata.
- **Experts and data:** scripted experts, an HDF5 demo recorder, and a LeRobot v3 dataset exporter.
- **Benchmark:** a suite of tasks with a fixed evaluation protocol.

The benchmark measures three things:
- **Language adherence.** In *single* variants the instruction picks one target, and acting on
  another target fails the episode.
- **Long horizon.** *Long* variants (`*_long`) require every target in the scene, in any order.
- **Task completion.** Measured as success and progress.

## Setup and everyday commands

```sh
uv sync --extra lerobot --extra video --extra server   # all extras except warp; Python 3.12, uv-managed
uv run --extra lerobot --extra server pytest -q        # full suite, ~75-100 s on CPU (149 tests); run before every commit
uv run --extra server mjpython scripts/serve.py --task hammer_nails   # proxy robot + MuJoCo viewer (macOS: mjpython)
uv run --extra teleop mjpython scripts/dagger.py teleop --task peg_insertion --viewer \
    --policy franka_sim.dagger.toy:biased_expert --obs-mode privileged   # try HG-DAgger
uv run python scripts/evaluate.py --policy scripted --episodes 50   # expert must stay at 1.00 on every task
uv run --extra video python scripts/make_videos.py --envs hammer_nails_long --episodes 2   # eyeball a change
uv run --extra video python -m franka_sim.suite run suites/hammer_counts.yaml --policy scripted   # score a policy on a suite
uv run python -m franka_sim.report results --serve   # compare every suite run under results/ in the browser
```

- pytest lives in the `dev` dependency group (installed by `uv sync` by default), not in an extra.
- `uv sync`/`uv add`/`uv remove` drop every extra you don't name. Pass the extras you need to
  each `uv run`.
- The `warp` extra installs `mujoco-warp`. Without a GPU it falls back to CPU kernels, which are
  correct but slow. `tests/test_warp.py` covers it.
- Commit after each milestone, with a descriptive message. The remote is `origin` on GitHub
  (`git@github.com:SuhrudhSarathy/franka_sim.git`, over SSH; HTTPS has no credentials on the
  author's machine). Push only when the user asks.

## Architecture (src/franka_sim)

| module | role |
|---|---|
| `env.py` | `FrankaEnv`: batched `reset(seed, env_ids, options)` / `step(action, action_mode=None)`, observations, set-point interpolation + velocity feedforward, `render`, `render_target_mask`, `instructions()` |
| `controller.py` | action modes (`joint_pos`, `joint_vel`, `joint_delta`, `ee_pose`, `delta_ee_pose`; `ee_delta` alias) -> commanded joints: `MinkIK` (mink QP on an arm-only model), velocity limits (optional acceleration limits), anti-windup |
| `server/` | proxy robot: `SimRobot` (one world, real-time `tick`, commands held like a driver, lockstep `step`), `RobotServer` (main-thread loop + native viewer + uvicorn thread), `web.py` (WebSocket `/ws`, `/api/state`), `protocol.py` (msgpack + numpy) |
| `client.py` | `RobotClient`: `observe`/`act`/`stop` (real time), `pause`/`step`/`reset`/`run` (lockstep) |
| `teleop/` | `TeleopDevice` (`poll() -> TeleopInput(twist, events, fine)`, `show(frames, hud)`); `KeyboardTeleop` = pygame console as `python -m franka_sim.teleop.keyboard` with shared-memory frames; `ScriptedDevice` for tests |
| `dagger/` | `collect.py`: `collect_dagger` (beta-mixture, scripted expert labels, batched) and `record_step`; `session.py`: `TeleopSession` (real-time HG-DAgger / teleop demos, single env); `remote.py` + `policy_server.py`: `serve_policy` / `RemotePolicy` / `load_factory` (`scripted`, `module:factory`, `remote:ws://...`); `toy.py`: `biased_expert` |
| `scene.py` | builds the `MjSpec`: Panda (vendored Menagerie `mjx_panda.xml`), gravity compensation, stiff gripper servo, floor, lights, critically damped arm servos, floor, lights, cameras (`scene.CAMERAS`: `front`/`side`/`left`/`top`/`back`/`angle`/`wrist`); calls `task.build(spec)` |
| `backends/` | `cpu.py` (one `MjData` per env, thread pool) and `warp.py` (one batched Warp `Data`, CUDA graph capture). Same `Backend` interface: `read`/`write`/`reset`/`step`/`forward`/`mjdata` |
| `ik.py` | damped-least-squares IK (used only to sample start poses on reset) and quaternion helpers |
| `tasks/` | one module per family; `objects.py` builds all assets from primitives; `insertion.py` is the shared base for pegs, gears, kitting and PCB; `__init__.py` is the registry (`TASKS`, `HORIZONS`, `make_task`) |
| `policies/` | scripted experts: waypoint state machines emitting `ee_pose` actions. `make_policy(env)` picks the expert by task class. `savannah.py`: savannah checkpoints as policies (optional, imports savannah lazily; `eval_defaults` reads the checkpoint's eval settings) |
| `factories.py` | `load_factory(spec)`: `scripted`, aliases (`savannah`), `module:factory`, `remote:ws://...` (only that one needs the server extra) |
| `suite.py` | evaluation suites: YAML entries (task, task overrides, episodes) with seeds fixed by entry name, a fingerprint lock per results dir, per-entry + pooled stats, every episode on video (`python -m franka_sim.suite show/run`); examples in `suites/` |
| `report.py` | `python -m franka_sim.report <results> [--serve]`: `collect` (every suite + run under a results folder, episodes aligned by index, videos as paths relative to the page) -> `render` (one self-contained HTML page: hand-written SVG charts, episode table, synced side-by-side player, `#suite=&entry=&k=` deep links). No network or extra deps |
| `evaluate.py` | the benchmark CLI (`python -m franka_sim.evaluate`; `scripts/evaluate.py` wraps it): flags > factory `eval_defaults` > built-ins, `--videos` |
| `masks.py` | exact, amodal binary target masks via segmentation rendering (~1 ms per 256² frame) |
| `recording.py` | `DemoWriter`/`collect_demos`: batched collection into robomimic-style HDF5, with full simulator states |
| `dataset.py` | `BCDataset`: observation history plus action chunks from HDF5, for PyTorch |
| `lerobot_export.py` | HDF5 to LeRobot v3. Images are re-rendered from the stored states, so any camera or resolution can be exported later |
| `benchmark.py` | `SUITE`, `EVAL_SEED`, observation protocol, `evaluate()` |

Scripts (`scripts/`):
- `evaluate.py`: runs the benchmark.
- `record_demos.py`: writes HDF5 demos.
- `build_datasets.py`: records every suite task and converts it to LeRobot.
- `to_lerobot.py`: converts HDF5 to LeRobot; with `--push`, uploads.
- `replay.py`: renders saved episodes.
- `make_videos.py`: one mp4 per expert episode.
- `benchmark.py`: physics *speed*, not the task benchmark.
- `serve.py`: the proxy robot (MuJoCo viewer + model API).
- `dagger.py`: `teleop` (HG-DAgger, or plain teleop demos without `--policy`) and `auto` (scripted
  labels). One round per run, written to `data/dagger/<task>/round_<r>.hdf5`.
- `serve_policy.py`: serves a policy factory over WebSocket (GPU box) for `--policy remote:ws://...`.

## Rules the code relies on (do not break)

**Arrays and coordinates**
- Every array is batched as `(num_envs, ...)`. Tasks work on whole batches. `reset` gets `env_ids`
  and must touch only those rows.
- Quaternions are **wxyz** (MuJoCo convention). The robot base is at the origin, facing +x. The
  robot's left is **+y**.
- In the `front` camera, the robot's left appears on the image *right*.

**Targets and conditioning**
- Target index 0 is the target furthest to the robot's left (nails are sorted by y after sampling;
  connectors and buttons are laid out that way). Instructions say "leftmost", "second from the
  left" and so on, from the robot's point of view.
- Conditioning keys (`task.conditioning()`, exposed as `info["cond_<key>"]`, saved as `cond/<key>`
  and `cond.<key>`):
  - `target`: single variants, a scalar index.
  - `order`: long variants, a permutation. It is the order the expert follows. Success never
    depends on it.
  - `targets`: ordered subset mode (insertion `mode="subset"`).
  - `sequence`: ordered button sequences.
  - `goal_pos`: reach.
  - `num_nails`: hammer, the episode's nail count. `num_nails` is an int or an inclusive `(lo, hi)`
    range sampled per episode (e.g. train on 2–6, evaluate on 1–10). The scene always builds
    `objects.MAX_NAILS` = 10 slots; unused ones are parked at `NAIL_PARK_Z` under the floor (nail↔world
    contacts are excluded) and read as zeros in observations, which are always sized 10. Long
    `order` is padded with -1; per-episode sub-goal counts are `info["num_steps"]`, which the
    benchmark divides progress by.
  - Reset options use the same keys, e.g. `env.reset(options={"target": 2})`.
- Every task's `step` info has `success`, `progress` (sub-goals done, 0..`task.num_steps`) and
  `wrong_target`. A wrong target must also make `success` false; the benchmark ends the episode on
  it.
- Long-variant instructions are fixed strings (`long_instruction`, "... all the ..."). Single
  instructions name the target. Instructions must never leak the expert's sampled order in long
  variants.
- `task.mask_bodies(cond)` returns the body names of the single target, or `None` for multi-step
  tasks. Masks exist only for single variants.

**Failure stages**
- A task may define `stage_names` (ordered milestones) and put `info["milestones"]` ((num_envs, len(stage_names)) bool,
  instantaneous) in `Evaluation.info`. `benchmark.evaluate` ORs them over each episode and stores `milestones` and
  `failure_stage` (None on success, "wrong target", else the first milestone never reached) in `episode_results`;
  the report shows them as "Where episodes fail". Done for hammer, buttons and every insertion task (pegs, gears,
  kitting, PCB); reach has none. The thresholds (`LIFT_HEIGHT`, `NEAR_FIXTURE`, `REACH_DIST`, `REACH_XY`) are unvalidated
  guesses; new tasks should add stages too. Runs recorded before this have no stages and show "not recorded".

**Registry and horizons**
- `make_task(name)` sets `task.name = name`. Recordings store that name, and the exporter rebuilds
  the task from it plus the stored `task_kwargs`.
- Variants are `functools.partial`s in `TASKS`. Experts are chosen by **class**
  (`isinstance`), not by name.
- `HORIZONS[name]` is the episode limit for the registered configuration only. It is 2× the longest
  of 64 expert demos, rounded up to 50. Passing custom `task_kwargs` falls back to the task's own
  default. If you change a task or an expert, re-measure: sweep with `max_episode_steps=2000`, take
  the max steps to success, then update `HORIZONS` and the README table.

**Scene and physics**
- Fixtures (board, tray, rack, receptacle, panel, plate) are **mocap bodies**, so every world can
  place them independently on both backends. Free objects get poses through `qpos` in
  `task.reset`.
- Collision bitmasks keep contact counts low for Warp. Gear bores and shafts use bit 4
  (`contype`/`conaffinity` 4); each gear's grip disc uses bit 1. On new assets, check
  `nconmax` overflow warnings on the Warp backend.
- Both backends run `mj_forward` / `mjw.forward` after the substeps, so site positions are current
  when `evaluate`/`observe` read them. `WarpBackend.read` returns copies: Warp's `.numpy()` on CPU
  is a live view.

**Control**
- The arm servos are critically damped (`robot.ARM_KV`). Menagerie's wrist servos ring at a
  damping ratio of about 0.3.
- Set-points ramp across the control period (`interp_substeps`). They lead the command by
  `(kv + damping) / kp * v` (`velocity_feedforward`), which removes servo lag.
- Without the feedforward, each joint lags by its own time constant. The hand then drifts off its
  path by 6-8 mm, which broke gear grasps.
- `delta_ee_pose` is applied at the `gripper` site (TCP between the finger pads): position adds,
  and the rotation vector (world frame) rotates about the tip. It builds on the previously
  *requested* pose (`ArmController.ee_ref`) while that is within 1 cm / 0.1 rad of the joint
  command's pose. Building on `fk(q_cmd)` let IK residuals of about 0.2 mm per step pile up into
  a few mm of drift on long rotations.
- Acceleration limiting is off by default. It made the insertion experts' closed-loop yaw control
  oscillate (peg 0.04, PCB 0.08 success).
- `MinkIK` solves to convergence with *no* velocity limit. `ArmController` applies the limits.
  A velocity-limited IK target is only one step away, so braking cannot anticipate.
- Changing gains, interpolation or the controller changes the expert's timing. Re-run
  `evaluate.py` and re-measure `HORIZONS`.

**DAgger and teleop**
- One policy interface everywhere: `factory(env)` returns an object with `reset(env_ids, obs)`,
  `act(obs)` (batched, in `env.action_mode`) and optionally `interrupt(env_ids, obs)` (a human
  handed back mid-episode). The obs come from `benchmark.policy_observation`.
- Labels go in the learner's action space through `env.executed_action(mode)` /
  `env.convert_action(a, from, to)` (`ArmController.preview` + `express`). Executing a converted
  action reproduces the same joint command exactly; `test_convert_action_round_trips` checks it.
  Never record raw human `delta_ee_pose` as the label of a `joint_pos` learner.
- The scripted expert as a labeler: `make_policy(env, any_env_mode=True)`. Call
  `expert.track(env.last_command["ee_pose"])` before every `act`, otherwise its smoothed command
  continues its own plan instead of correcting from where the learner left the robot.
- Human control is `delta_ee_pose` from the *commanded* pose (bumpless takeover). The gripper is
  taken over from `last_command["gripper"]`.
- Teleop twists are in an operator frame (`teleop.base.twist_to_world`): `world` (fixed axes,
  default) or `heading` (z up, x/y turned by the gripper's yaw); `M` (the `frame` event) switches.
  In both, Q/E (`wz`) spins about the gripper's approach axis. The user rejected a wrist-camera frame
  (the axes were the model's, not intuitive); keep translations world-aligned.
- The `wrist` camera's image up is the hand's +x, so it matches the `back` view (+x up, +y left)
  and A/D = +y/−y read the same in both. Y saves and N rejects an episode;
  `--confirm-end` (`TeleopSession(confirm_end=True)`) freezes the episode at its natural end until
  Y/N.
- DAgger HDF5: `actor` (0 learner / 1 human / 2 expert), `intervention`, and `expert/{actions,
  joint_pos, ee_pose, gripper}`, via `EpisodeBuffer.extras`. The exporter adds `dagger.*` and,
  when all files have them, `expert.*`. DAgger seeds are `20000 + 1000 * round + k`, below
  `EVAL_SEED`.

**Experts and the benchmark**
- Experts emit `ee_pose` actions and read **privileged** observations. Precise phases (final
  insertion) use `Target(noise=0)`: demo noise (2 mm) is larger than PCB and peg clearances.
- Benchmark episode `k` is reset with seed `EVAL_SEED + k` (100 000 + k) on its own env row, so
  layouts do not depend on policy timing. Demo collection must use seeds below `EVAL_SEED`.
- The `vision` observation mode exposes only `benchmark.ROBOT_KEYS`, `rgb_*`, `instruction` and
  `target_mask`. Anything in `observation.environment_state` can reveal the target, such as
  `target_*_pos` or `target_onehot`. Never feed it to a policy that is scored as non-privileged.

**Suites and the results report**
- A suite fixes *which episodes* are played, and nothing else. Seeds come from entry names
  (`entry_seed`), every run uses `NUM_ENVS = 10`, and the first run locks the fingerprint in
  `<out>/<suite>/suite.lock.json`. Never make seeds configurable or bypass the lock: the report
  compares runs episode by episode and silently assumes episode `k` of an entry is the same seed
  in every run.
- On-disk layout the report reads (keep `suite.run_suite` and `report.collect` in step when either
  changes): `<root>/<suite>/suite.lock.json`, `<root>/<suite>/<label>/suite.json` (`run`, `stats`,
  `entries`, `suite.fingerprint`), `<root>/<suite>/<label>/entries/<entry>/stats.json`
  (`episode_results`), `.../videos/episode_<k>_seed<seed>_<success|fail>.mp4`. A run without
  `suite.json` is unfinished and skipped.
- Video paths in `stats.json` are relative to wherever the run was started, so `collect` finds
  each video by file name in the run's own `videos/` folder and links it relative to the page.
  Never embed absolute paths: the page has to keep working when the results folder is copied.
- The page is one self-contained file: no CDN, no build step, no JS dependencies, no Python deps
  beyond the standard library. Charts are hand-written SVG. The data is embedded as JSON with
  `</` escaped (`render`), so a description or label can never close the `<script>`.
- Colors are the dataviz reference palette's roles, as CSS variables with light and dark values
  (`--s1`..`--s8` for runs, `--good`/`--warning`/`--critical` for outcomes, a blue sequential ramp
  for the heatmap). A run's color is fixed by its index in the label-sorted run list, never by
  rank or by which runs are shown. Runs are sorted naturally by label (`_natural_key`: 50ep < 200ep <
  500ep). At most `SLOTS = 8` runs are shown at once, one per color.
- Run names are shown short: `shortNames` strips the prefix/suffix all of a suite's labels share
  (on `_`/`-`/`.` boundaries) and the page prints the shared part once. Full labels stay in tooltips.
- The player is a full-screen modal driven by one master clock (`P.t`): each video is held on it by
  nudging `playbackRate` (seeking only past 0.3 s of drift) and freezes on its last frame when its
  episode ended. Never sync by seeking videos to each other on `timeupdate`; that stuttered.
- Outcomes are never color alone: success / wrong target / fail always carry an icon and a word.
- Deep links are part of the interface: `#suite=<name>&entry=<entry>&k=<episode>[&theme=...]`.
  Don't rename these keys; links get pasted into notes.


1. **Assets.** Add them in `tasks/objects.py`, using primitives only. Use mocap for fixtures and a
   free joint for objects. Set collision bits deliberately.
2. **The task.** Subclass `Task`, or `InsertionTask` for pick-and-place-into-fixture, which gives you
   modes, observations, the expert and the metrics for free. Implement:
   - `build`, `bind`, `reset` (rejection-sample layouts so objects don't start where the open
     gripper works at the fixture);
   - `observe`, `evaluate` (put `progress` and `wrong_target` in `Evaluation.info`);
   - `instruction`, `conditioning`, `num_steps`, `mask_bodies`.
3. **Registry.** Register the single and `_long` variants in `TASKS`. Add a `SUITE` entry in
   `benchmark.py`, with the number of targets for single variants.
4. **Expert.** Add one in `policies/scripted.py`, plus a `make_policy` branch if it's a new class.
   It must reach 1.00 on `evaluate.py --policy scripted`.
5. **Horizon.** Measure it and add it to `HORIZONS`.
6. **Tests.** Extend `tests/test_tasks.py`. The parametrized single and long tests and the mask
   tests pick new names up from lists at the bottom of the file. If the expert needs special
   handling, add a recording test in `tests/test_policies_recording.py`.
7. **Docs.** Update the README task table and benchmark table, and the status section below.

## Gotchas already paid for

- **Masks:** compare MuJoCo enums as `int(mujoco.mjtObj.X)`. Comparing a numpy array with the
  pybind enum object is slow, about 30 ms per image.
- **LeRobot (0.7):**
  - `image` features must be 3-channel; 1-channel PNGs crash the stats.
  - Call `save_episode(parallel_encoding=False)`; otherwise it spawns a process pool per episode.
  - Every frame needs a `task` string.
  - Masks are stored as `image` (lossless PNG), not `video`. AV1 would blur the edges.
- **Conversion cost:** about 0.1–0.15 s per frame. Rendering two cameras takes about 18 ms of that;
  the rest is LeRobot's write path (a PNG per frame, then encoding, then stats). Recording takes
  seconds. On an NVIDIA box, use `MUJOCO_GL=egl` and parallelize across datasets with `--jobs`.
- **Headless Linux:** MuJoCo's default GLFW backend needs a display. `franka_sim/__init__.py`
  sets `MUJOCO_GL=egl` when there is none. This must happen before `mujoco` is first imported, so
  in scripts import `franka_sim` before `mujoco`. Without it, `mujoco.Renderer` fails with
  "an OpenGL platform library has not been loaded".
- **numpy:** lerobot needs numpy < 2.3, so the pin is `numpy>=1.26`.
- **Hammer slipping in the hand:** strikes twisted the hammer ~20° about the finger axis and slid it
  1–2 cm through the fingers over a few nails. The handle has its own contact (`objects.HAMMER_GRIP`:
  torsional friction 1.0, sliding 3, solref 0.004); the expert overshoots the nail by only 5 mm
  (`strike_overshoot`), since pressing on the board pushed the handle up. Now ~1° and ~1 mm per nail.
  A stronger gripper, `noslip_iterations` and softer head contacts did not help (friction stiffness
  in MuJoCo scales with mu, not with grip force).
- **Grasping:** the gripper needs the stiff servo in `robot.py` (kp 3000, 70 N). The Menagerie
  default squeezes about 4 N and the hammer slips. Gears are grasped on a hidden smooth disc,
  because polygon facets squeeze them out of the fingers.
- **Rendering threads:** MuJoCo offscreen rendering hangs when it is called from a non-main thread
  on macOS. The server therefore keeps physics and rendering on the main thread and runs uvicorn
  on a side thread, passing requests in through a job queue.
  - `mujoco.viewer.launch_passive` needs `mjpython` on macOS. Under `mjpython` the script still
    runs as Python's main thread, and offscreen rendering works.
  - Closing a passive viewer finishes asynchronously, so reopening it right away (on a task
    switch) raises "another MuJoCo viewer is already open". `_open_viewer` retries.
- **mjpython ignores SIGINT.** It starts scripts with SIGINT set to `SIG_IGN`, so Ctrl+C silently did
  nothing. Long-running loops (`RobotServer.serve_forever`, `TeleopSession.run`) wrap themselves in
  `_signals.interruptible()`.
- **Teleop console process:**
  - It is a plain `subprocess` (`python -m franka_sim.teleop.keyboard`), not `multiprocessing`.
    `spawn` re-imports the caller's `__main__`, which crashes unguarded scripts and notebooks.
  - Frames go through shared memory and never through a pipe: a console that stops reading must
    not block the simulation. An earlier pipe-based version deadlocked.
  - On Python < 3.13 the child must `resource_tracker.unregister` the attached block, or it
    deletes the parent's shared memory when it exits.
  - Set `FRANKA_SIM_CONSOLE_SNAPSHOT=out.png` to save one frame of the console. macOS denies
    `screencapture` to agents.
- **Progress bars:** `collect_demos(progress=...)` and `convert(bar=...)` draw tqdm bars;
  `build_datasets.py` gives each worker its own terminal line (a slot queue). SVT-AV1 and libav print
  about 15 lines per video straight to the C-level stderr, and `av.logging.set_level` does not stop
  them (LeRobot resets it). `convert` therefore mutes fd 2 around `save_episode`/`finalize` while a bar
  is shown, and draws the bar on a duplicate of stderr. When stderr is not a TTY (`nohup`, log
  files), bars refresh once a minute.
- **Report page styles:** the tooltip and the player also carry the `.viz-root` class (for the
  palette variables), so page layout (`min-height: 100vh`, padding, background) lives on `#app`
  only. On `.viz-root` it made the player and the tooltip full-height and the player covered the
  whole report (`min-height` beats `max-height`).
- **Checking the report visually:** `node --check` (in `tests/test_report.py`) catches syntax
  errors only; look at it before calling a page change done. Build demo results (runs that
  disagree) with the biased toy learner, then screenshot with headless Chrome over `file://`. A
  local `http.server` started from an agent shell was unreachable from headless Chrome, so use
  `file://`; the page works there because videos are relative links.
  ```sh
  uv run --extra video python -m franka_sim.suite run my_suite.yaml --policy scripted --out /tmp/r
  uv run --extra video python -m franka_sim.suite run my_suite.yaml --out /tmp/r --label bias-20mm \
      --policy franka_sim.dagger.toy:biased_expert --policy-kwargs '{"bias": [0, 0.02, 0]}' \
      --obs-mode privileged --cameras --action-mode ee_pose
  uv run python -m franka_sim.report /tmp/r
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --hide-scrollbars \
      --window-size=1400,1300 --virtual-time-budget=5000 --screenshot=/tmp/shot.png \
      "file:///tmp/r/index.html#suite=<suite>&entry=<entry>&k=1&theme=dark"
  ```
  Check light, dark, and the player (deep link with `entry` and `k`). Headless screenshots can't
  show playback; to check sync, start Chrome with `--remote-debugging-port` and
  `--autoplay-policy=no-user-gesture-required`, then evaluate `openPlayer(...)` and read
  `P.t` vs each `video.currentTime` over CDP (Node 22+ has `fetch` and `WebSocket` built in).
  `--dump-dom` with videos playing never returns. A 2-entry suite of
  `hammer_nails_long` at 5 episodes takes 15-40 s per policy on the Mac (failures run to the horizon); a 20 mm bias fails
  every hammer episode, 8 mm succeeds.
- **Recording:** `collect_demos` keeps the reset info and the step info separate. Mixing them once
  overwrote `cond_*`.
- **Action labels:** experts run in `ee_pose`, but every step's command is stored in all three
  representations (`commands/{joint_pos,ee_pose,delta_ee_pose}`; `env.last_command` has the same
  keys). Pick the policy's action space at export (`--action`), not by changing the expert.
  `test_recorded_delta_ee_pose_replays_the_demo` checks that the deltas replay the demo exactly.
  Recordings made before 2026-11-15 lack `delta_ee_pose`; the exporter drops the column for them.
- **Default action space (2026-11-28): `delta_ee_pose`** for learners everywhere: `FrankaEnv`,
  `evaluate` / `--action-mode`, `convert` / `--action` (export and `build_datasets.py`), `BCDataset`
  (`action_key="commands/delta_ee_pose"`), `dagger.py --action-mode`, and `RobotClient.act/step`.
  The scripted experts still run in `ee_pose`. `BCDataset` pads delta chunks past an episode's end
  with zero motion, not with the last delta.

## Project status (2026-11-14)

Done:
- **Variable nail count (2026-11-28):** board enlarged for 1–10 nails, `num_nails` ranges, per-count
  benchmark balancing and `per_count_success`. Expert at 1.00 for every count 1–10 (single and long).
- **Tasks:** single and long variants for hammer, buttons, pegs, gears and kitting, plus PCB
  (single only) and reach (smoke test).
- **Metrics and horizons:** `progress` and `wrong_target` on every task; measured horizons.
- **Evaluation:** `scripts/evaluate.py` with fixed seeds. The scripted expert scores 1.00 on all
  11 suite tasks on held-out seeds.
- **Masks and export:** target masks (top camera) in the env and in the LeRobot export.
- **Control (2026-11-14):**
  - mink controller with 5 action modes, critically damped servos, interpolation and feedforward;
    the arm no longer oscillates.
  - Expert still at 1.00 everywhere. Horizons re-measured.
- **Cameras:** 7 in total (`front`, `side`, `left`, `top`, `back`, `angle`, `wrist`).
- **Proxy robot:** `scripts/serve.py` with the native MuJoCo viewer and a WebSocket model API. The
  user chose the native viewer over a web UI.
- **Teleop and DAgger (2026-11-14):**
  - Keyboard teleop console. `GamepadTeleop` (`--device gamepad`, PS5/SDL; L1 hold = intervene via
    `TeleopInput.takeover`/`grip` edge fields, R2 grip, R1 fine, right-stick-x yaw, Cross/Circle save/discard) is tested with a fake pad only, never
    on real hardware. Session events (also keyboard Z/T/U/V/C): `rewind` (1 s; rebuilds the sim by reset + replaying kept actions, then pauses),
    `retry` (same seed), `undo` (`DemoWriter.pop`), `view` (cycle console cameras), slow-mo (L2 hold / `slowmo`), D-pad roll/pitch,
    right-stick yaw. Not built from `sim_dagger_teleop_2544.md`: the drop-line/contact overlay, large operator render, latched gripper.
  - HG-DAgger sessions and plain teleop demos; automatic DAgger with scripted labels.
  - Remote policies, and LeRobot export of DAgger fields.
  - Not yet tried with a trained learner; the toy biased learner stands in for one.

- **Evaluation suites and results report (2026-11-29):** `franka_sim.suite` (fixed, name-seeded
  episodes, every episode on video) and `franka_sim.report` (web page comparing runs: pooled bars,
  per-count lines, entry heatmap, aligned episode table with disagreement filters, synced
  side-by-side player, deep links). Not yet run on real savannah checkpoints.

On hold (the user asked to wait; do not start without asking):
- **Recording and converting the benchmark datasets.** When asked, run
  `uv run --extra lerobot python scripts/build_datasets.py --overwrite --jobs 3` (add
  `--namespace <hf-user>` once known, `--episodes N` once the user picks a count, and
  `--hdf5-dir` / `--lerobot-dir` to write somewhere other than `data/` and `lerobot_data/`). The whole
  suite is about 280k frames at 100 episodes per task, roughly 2–2.5 h on the M-series Mac.
- **A combined multi-task dataset** (`franka_sim_suite`).
- **Uploading to the Hugging Face Hub.** `to_lerobot.py --push` needs `hf auth login` and the
  user's go-ahead. Pushing is public by default; use `--private` if asked.

Out of date on disk (gitignored):
- `lerobot_data/` and `data/` hold datasets built *before* the variants existed: `reach`,
  `buttons_sequence`, `gear_assembly` (all gears), `kitting` (2-part lists), plus `hammer_nails`,
  `peg_insertion` and `pcb_insertion`, which already have masks. Their cond keys predate the
  current scheme (`cond.targets` and `cond.sequence` instead of `cond.target` and `cond.order`).
  Rebuild them rather than mixing them with new data.

Ideas not started:
- **Report follow-ups** (ask before starting): rebuild `index.html` automatically at the end of
  `suite run` (today it only prints the command); a two-run diff view (per-entry and per-count
  deltas, episodes that flipped); a compare-across-suites view for one checkpoint.
- **A LeRobot policy adapter.** A `factory(env)` that loads a LeRobot checkpoint. It maps
  `policy_observation` to LeRobot batch keys (`observation.state` = joint_pos + gripper_width,
  `observation.images.<cam>`, `task`), as `lerobot_export.py` writes them. `interrupt` must clear
  the action queue. This is the missing piece for HG-DAgger with a trained ACT, diffusion or pi0
  model.
- **SpaceMouse teleop** (`pyspacemouse`). Subclass `TeleopDevice`;
  `TeleopSession` only needs `poll()` (and optionally `show`).
- **Batched GPU rendering for evaluation.** The `mujoco_warp.render` / `create_render_context`
  ray tracer could render image observations for hundreds of worlds at once. It is untested on
  these scenes; check that its images match `mujoco.Renderer`, which produced the training data,
  before using it.
- **GPU testing.** The Warp backend has never run on an NVIDIA GPU in this project; only its CPU
  fallback is tested.
- **Third benchmark tier:** ordered sequences (instruction-dictated order). The user decided
  against it for now.
