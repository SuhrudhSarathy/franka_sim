"""Gamepad (PS5 DualSense / any SDL game controller) teleop, for HG-DAgger.

====================== =====================================================================
Left stick              forward/back (x) and left/right (y), in the ``world`` operator frame
Right stick             up/down (z); left/right spins the gripper about its approach axis (yaw)
D-pad up/down           pitch;  D-pad right/left: roll (the keyboard's I/K and L/J)
R2                      close the gripper (released = open)
L1 (hold)               intervene: the human action replaces the learner's; release hands back
R1 (hold)               fine mode
L2 (hold)               slow motion (0.25x pace)
Triangle                pause / resume
Square                  rewind about 1 s (cuts the recording, then pauses to reposition)
Cross                   save the episode
Circle                  discard the episode (the next one gets a new layout)
Options                 retry: drop the recording, restart the same layout
Create / Share          undo: delete the last *saved* episode from the file
L3 (stick click)        next cameras in the console panes
R3 (stick click)        cycle the teleop speed (x0.5, x1, x2)
PS button               quit
====================== =====================================================================

Stick right is *right* as seen from behind the robot (the ``back`` console camera has +x up, +y left),
so left-stick-right maps to -y. The gripper follows R2 only while L1 is held; at takeover the session
seeds it from the learner's last command, and R2 overrides it only once it has been pressed or
released since takeover, so a grasping policy does not drop its object.

``display`` can be a ``KeyboardTeleop`` (or any device): it shows the camera frames and its events and
twist are merged in, so the console window still works for keys.
"""

from __future__ import annotations

import numpy as np

from franka_sim.teleop.base import TeleopDevice, TeleopInput

DEAD = 0.08
TRIGGER_ON = 0.3


def shape_axis(raw: float, dead: float = DEAD) -> float:
    """SDL axis value (-32768..32767) -> [-1, 1] with a rescaled dead zone."""
    v = float(np.clip(raw / 32767.0, -1.0, 1.0))
    return 0.0 if abs(v) < dead else float(np.sign(v) * (abs(v) - dead) / (1.0 - dead))


def pad_to_twist(lx: float, ly: float, ry: float, rx: float = 0.0, roll: float = 0.0,
                 pitch: float = 0.0) -> np.ndarray:
    """Shaped stick values (SDL: +y is down) -> operator twist (forward, left, up, 0, 0, spin).

    Right stick right spins clockwise seen from above (the keyboard's Q is counter-clockwise, +wz)."""
    return np.array([-ly, -lx, -ry, roll, pitch, -rx])


class GamepadTeleop(TeleopDevice):
    def __init__(self, index: int = 0, display: TeleopDevice | None = None, pad=None):
        import pygame

        self._pg = pygame
        self._pump = pad is None  # an injected pad (tests) needs no SDL event loop
        if pad is None:
            from pygame._sdl2 import controller as sdlc

            pygame.init()
            sdlc.init()
            if sdlc.get_count() <= index:
                raise RuntimeError("no game controller found (is it paired, and visible to SDL?)")
            pad = sdlc.Controller(index)
        self.pad = pad
        self.display = display
        self._prev: dict[str, bool] = {}
        self._grip_touched = False

    def _btn(self, name: str) -> bool:
        return bool(self.pad.get_button(getattr(self._pg, f"CONTROLLER_BUTTON_{name}")))

    def _axis(self, name: str) -> float:
        return float(self.pad.get_axis(getattr(self._pg, f"CONTROLLER_AXIS_{name}")))

    def _pressed(self, name: str) -> bool:
        """Rising edge of a button since the last poll."""
        now, was = self._btn(name), self._prev.get(name, False)
        self._prev[name] = now
        return now and not was

    def poll(self) -> TeleopInput:
        if self._pump:
            self._pg.event.pump()
        events: list[str] = []
        for name, ev in (("Y", "pause"), ("X", "rewind"), ("A", "save"), ("B", "discard"), ("START", "retry"),
                         ("BACK", "undo"), ("LEFTSTICK", "view"), ("RIGHTSTICK", "speed"), ("GUIDE", "quit")):
            if self._pressed(name):
                events.append(ev)
        held = self._btn("LEFTSHOULDER")
        trig = self._axis("TRIGGERRIGHT") / 32767.0 > TRIGGER_ON
        edge = held != self._prev.get("_held", False)
        if held and edge:
            self._grip_touched = trig  # at takeover, trust the learner's gripper unless R2 is already down
        self._prev["_held"] = held
        self._grip_touched |= trig != self._prev.get("_trig", False)
        self._prev["_trig"] = trig
        grip = (1.0 if trig else 0.0) if (held and self._grip_touched) else None
        twist = pad_to_twist(shape_axis(self._axis("LEFTX")), shape_axis(self._axis("LEFTY")),
                             shape_axis(self._axis("RIGHTY")), shape_axis(self._axis("RIGHTX")),
                             roll=float(self._btn("DPAD_RIGHT")) - float(self._btn("DPAD_LEFT")),
                             pitch=float(self._btn("DPAD_UP")) - float(self._btn("DPAD_DOWN")))
        inp = TeleopInput(twist=twist, events=events, fine=self._btn("RIGHTSHOULDER"),
                         slowmo=self._axis("TRIGGERLEFT") / 32767.0 > TRIGGER_ON, takeover=held if edge else None, grip=grip)
        if self.display is not None:
            other = self.display.poll()
            inp.events += other.events
            if not inp.moving:
                inp.twist = other.twist
            inp.fine |= other.fine
        return inp

    def show(self, frames, hud) -> None:
        if self.display is not None:
            self.display.show(frames, {**hud, "gamepad": True})

    def close(self) -> None:
        if self.display is not None:
            self.display.close()
        close = getattr(self.pad, "quit", None)
        if close:
            close()
