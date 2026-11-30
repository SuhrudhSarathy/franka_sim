# Sim DAgger teleop with a PS5 controller (Metaworld)

The code here is a starting sketch and has not been run. Check names against your installed Metaworld, MuJoCo and pygame versions.

## 1. Goals

- Intervene on a running policy and record good corrections.
- Give the operator enough depth information to judge contact.
- Keep operator aids out of the policy's observations.

## 2. Controller mapping

| Input | Action |
|---|---|
| Left stick | x / y, aligned to the main camera |
| Right stick (vertical) | z |
| R2 | Close gripper (released = open) |
| L1 (hold) | Intervene: human action overrides policy |
| R1 (hold) | Fine mode (0.3x motion) |
| Square | Rewind about 1 s |
| Triangle | Pause / resume |
| Cross | Save episode |
| Circle | Discard episode |

```python
import numpy as np
import pygame
from pygame._sdl2 import controller as sdlc

pygame.init()
sdlc.init()
pad = sdlc.Controller(0)

def axis(a, dead=0.08):
    v = float(np.clip(pad.get_axis(a) / 32767.0, -1, 1))
    if abs(v) < dead:
        return 0.0
    return np.sign(v) * (abs(v) - dead) / (1 - dead)

def button(b):
    return bool(pad.get_button(b))

def human_action():
    pygame.event.pump()
    scale = 0.3 if button(pygame.CONTROLLER_BUTTON_RIGHTSHOULDER) else 1.0
    # Flip signs / swap axes until "stick right" is "right on screen"
    x = axis(pygame.CONTROLLER_AXIS_LEFTX)
    y = -axis(pygame.CONTROLLER_AXIS_LEFTY)
    z = -axis(pygame.CONTROLLER_AXIS_RIGHTY)
    grip = 1.0 if axis(pygame.CONTROLLER_AXIS_TRIGGERRIGHT) > 0.3 else -1.0
    return np.array([x * scale, y * scale, z * scale, grip], dtype=np.float32)
```

The gripper follows R2 as soon as you intervene. Hold R2 while pressing L1 if the policy is already grasping, or the object will drop. A latched toggle seeded from the policy's last gripper command is a cleaner fix.

## 3. Intervention loop

- Run at a fixed slow rate (start at 0.25–0.5x of the control rate).
- When L1 is held, execute the human action; otherwise the policy action.
- Store every step with `is_intervention`.
- On takeover and handback, clear the policy's action chunk / queue so stale actions are not replayed.

```python
obs_t = obs
iv = button(pygame.CONTROLLER_BUTTON_LEFTSHOULDER)
if iv != was_iv:
    policy.reset()
action = human_action() if iv else policy_action(obs_t)
buffer.append(dict(obs=obs_t, action=action, is_intervention=iv, snapshot=snapshot(env)))
obs, reward, terminated, truncated, info = env.step(action)
was_iv = iv
```

## 4. Rewind

Save the full integration state, which includes mocap pose, plus the env's own step counter.

```python
import mujoco

SPEC = mujoco.mjtState.mjSTATE_INTEGRATION

def snapshot(env):
    u = env.unwrapped
    s = np.empty(mujoco.mj_stateSize(u.model, SPEC))
    mujoco.mj_getState(u.model, u.data, s, SPEC)
    return s, u.curr_path_length

def restore(env, snap):
    u = env.unwrapped
    s, n = snap
    mujoco.mj_setState(u.model, u.data, s, SPEC)
    u.curr_path_length = n
    mujoco.mj_forward(u.model, u.data)
```

Also restore anything kept outside MuJoCo: previous-observation stacking, success flags, wrapper counters, policy history. Truncate the buffer to the rewind point and rebuild the observation before continuing.

## 5. Operator display

- Large render (e.g. 640x640 per view), separate from the 128x128 policy render.
- Views side by side: a corner camera, `topview`, and `gripperPOV`.
- Depth cues: vertical drop line from the tool to the board, a landing marker, a color change on contact.

```python
# set before creating the renderer
model.vis.global_.offwidth = 640
model.vis.global_.offheight = 640
viewer = mujoco.Renderer(model, 640, 640)   # operator only

def add_drop_line(scene, p, board_z):
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                        np.zeros(3), np.eye(3).flatten(),
                        np.array([1, 0, 0, 0.8], dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.002,
                         p, np.array([p[0], p[1], board_z]))
    scene.ngeom += 1

viewer.update_scene(data, camera="topview")
add_drop_line(viewer.scene, tool_pos, board_z)  # tool_pos: your hammer-head site
frame = viewer.render()
```

**Rule:** overlays go only into `viewer`. The recorded observations come from the policy renderer.

## 6. Scripted expert (no human)

Use this to validate the DAgger loop first.

1. Roll out the learner.
2. At each visited state, query the scripted policy for the label.
3. Execute the learner action (or mix in the expert with probability beta, decayed per round).
4. Aggregate and retrain.

For multiple nails, the script needs the target nail's position passed in. Check that it recovers sensibly from off-nominal states, because bad recovery labels will hurt.

## 7. Build order

- [ ] Read controller input and verify axis directions
- [ ] Teleop the env with multiple views
- [ ] Add L1 intervention and logging
- [ ] Add rewind; test that replaying from a snapshot matches
- [ ] Add drop line and contact cue
- [ ] Verify recorded images contain no overlays
- [ ] Run one DAgger round and compare success rate on fixed eval seeds

## 8. Decide before training

- Train on intervention frames plus the original demos, or on full corrected episodes?
- Upweight interventions?
- Drop the last few learner steps before each takeover from training, since they led to the failure.
