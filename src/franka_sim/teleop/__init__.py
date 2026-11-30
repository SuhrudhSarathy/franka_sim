"""Teleoperation: devices that turn an operator's input into end-effector motion (see ``base``)."""

from franka_sim.teleop.base import EVENTS, ScriptedDevice, TeleopDevice, TeleopInput

__all__ = ["EVENTS", "GamepadTeleop", "KeyboardTeleop", "ScriptedDevice", "TeleopDevice", "TeleopInput"]


def __getattr__(name):  # pygame is imported only when the keyboard console is used
    if name == "KeyboardTeleop":
        from franka_sim.teleop.keyboard import KeyboardTeleop

        return KeyboardTeleop
    if name == "GamepadTeleop":
        from franka_sim.teleop.gamepad import GamepadTeleop

        return GamepadTeleop
    raise AttributeError(name)
