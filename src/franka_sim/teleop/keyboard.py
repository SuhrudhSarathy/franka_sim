"""Teleop console: a pygame window showing the cameras, who is in control and every control.

The window has a large gripper-camera view, tiles for the other cameras (and, for single-target tasks,
the target mask the policy is conditioned on), a status card (episode, progress, time left, saved /
discarded, speed, gripper) and a table of all controls for the keyboard and the gamepad. It is drawn
on a fixed canvas that scales with the window, so it can be resized freely. The keyboard works while
the window has focus:

======================  =============================================
W / S, A / D            forward / back, left / right
R / F                   up / down
Q / E                   spin the gripper
I / K, J / L            pitch, roll
Shift (held)            fine mode (1/4 speed)
Space                   toggle the gripper
Tab or Return           take control / hand back to the learner
P                       pause / resume
Y                       save the episode
N or Backspace          discard the episode
[ / ]                   slower / faster
Z / T / U               rewind 1 s / retry the same layout / undo the last save
V / C / M               next camera views / slow motion / move frame
Esc or close window     quit
======================  =============================================

Why a separate process: MuJoCo's viewer only reports key presses (not releases), so it cannot
tell a held key from a tap; and on macOS every GUI window must live on the main thread of its
process, which the MuJoCo viewer occupies under ``mjpython``. The console is started as
``python -m franka_sim.teleop.keyboard`` (not ``multiprocessing``, which would re-import the
caller's main script). Frames and the held-key twist share one memory block (latest frame wins,
never blocks the simulation); events come back as lines on the child's stdout and status lines go
to its stdin, so the console exits by itself if the simulation dies. Needs the ``teleop`` extra.
"""

from __future__ import annotations

import os
import queue
from multiprocessing import shared_memory

import numpy as np

from franka_sim.teleop.base import TeleopDevice, TeleopInput, pane_sizes

# key name -> (twist axis, sign)
MOTION_KEYS = {
    "w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1), "r": (2, 1), "f": (2, -1),
    "l": (3, 1), "j": (3, -1), "i": (4, 1), "k": (4, -1), "q": (5, 1), "e": (5, -1),
}
EVENT_KEYS = {
    "space": "grip", "tab": "toggle", "return": "toggle", "p": "pause", "y": "save", "n": "discard",
    "backspace": "discard", "escape": "quit", "[": "slower", "]": "faster", "m": "frame",
    "z": "rewind", "t": "retry", "u": "undo", "v": "view", "c": "slowmo",
}
def keys_to_twist(pressed: set[str]) -> np.ndarray:
    """Twist (6,) from the set of held key names."""
    twist = np.zeros(6)
    for key in pressed:
        if key in MOTION_KEYS:
            axis, sign = MOTION_KEYS[key]
            twist[axis] += sign
    return np.clip(twist, -1.0, 1.0)


# ---- shared memory: header (frame counter, held-key twist, number of panes in use), then the panes ----
_HEADER = 128  # bytes: frame sequence number (uint64) | twist (7 x float64: 6 axes + fine flag) | panes in use (uint64)


def _views(buf, sizes: list[tuple[int, int]]):
    seq = np.ndarray((1,), dtype=np.uint64, buffer=buf, offset=0)
    twist = np.ndarray((7,), dtype=np.float64, buffer=buf, offset=8)
    active = np.ndarray((1,), dtype=np.uint64, buffer=buf, offset=64)
    frames, offset = [], _HEADER
    for h, w in sizes:
        frames.append(np.ndarray((h, w, 3), dtype=np.uint8, buffer=buf, offset=offset))
        offset += h * w * 3
    return seq, twist, active, frames


def _shm_size(sizes: list[tuple[int, int]]) -> int:
    return _HEADER + sum(h * w * 3 for h, w in sizes)


# ---- what the console shows -------------------------------------------------------------------
BG, PANEL, EDGE = (15, 17, 23), (25, 28, 37), (46, 51, 66)
TEXT, DIM, FAINT = (232, 235, 242), (146, 153, 172), (92, 98, 116)
BLUE, ORANGE, GREEN, RED, GRAY = (82, 156, 255), (247, 160, 52), (74, 201, 132), (241, 92, 92), (132, 138, 154)
MODES = {  # mode -> (headline, color)
    "LEARNER": ("POLICY DRIVING", BLUE), "HUMAN": ("YOU ARE DRIVING", ORANGE), "PAUSED": ("PAUSED", GRAY),
    "SAVE? Y / N": ("SAVE THIS EPISODE?", GREEN),
}
CAMERA_NAMES = {"wrist": "GRIPPER CAM", "top": "TOP", "front": "FRONT", "back": "BACK", "side": "RIGHT SIDE",
                "left": "LEFT SIDE", "angle": "ANGLE"}
PAD_COLORS = {"Cross": (110, 165, 255), "Circle": (255, 110, 110), "Square": (240, 130, 215),
              "Triangle": (90, 215, 165)}

# (action, keyboard, gamepad): "~text" is plain text, anything else a key cap ("_" is a space)
CONTROLS_DRIVE = [
    ("Forward / back", ["W", "S"], ["Left_stick", "~up / down"]),
    ("Left / right", ["A", "D"], ["Left_stick", "~left / right"]),
    ("Up / down", ["R", "F"], ["Right_stick", "~up / down"]),
    ("Spin the gripper", ["Q", "E"], ["Right_stick", "~left / right"]),
    ("Pitch", ["I", "K"], ["D-pad", "~up / down"]),
    ("Roll", ["J", "L"], ["D-pad", "~left / right"]),
    ("Gripper", ["Space", "~toggle"], ["R2", "~hold = closed"]),
    ("Fine mode (1/4 speed)", ["Shift", "~hold"], ["R1", "~hold"]),
    ("Slow motion", ["C", "~toggle"], ["L2", "~hold"]),
    ("Speed up / down", ["]", "["], ["R3", "~click to cycle"]),
]
CONTROLS_SESSION = [
    ("Take over / hand back", ["Tab"], ["L1", "~hold (release = back)"]),
    ("Pause / resume", ["P"], ["Triangle"]),
    ("Rewind 1 s", ["Z"], ["Square"]),
    ("Next camera views", ["V"], ["L3", "~click"]),
    ("Move frame", ["M", "~world / heading"], ["~keyboard only"]),
]
CONTROLS_EPISODE = [
    ("Save episode", ["Y"], ["Cross"]),
    ("Discard episode", ["N", "Backspace"], ["Circle"]),
    ("Retry (same layout)", ["T"], ["Options"]),
    ("Undo last save", ["U"], ["Share_/_Create"]),
    ("Quit", ["Esc"], ["PS_button"]),
]
ROW_H, CARD_H, MARGIN = 23, 344, 16


def _fmt_time(seconds: float) -> str:
    seconds = max(0, int(seconds + 0.999))
    return f"{seconds // 60}:{seconds % 60:02d}"


def _console(shm_name: str, sizes: list[tuple[int, int]], title: str) -> None:
    """Child process: the pygame window."""
    import json
    import sys
    import threading

    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    shm = shared_memory.SharedMemory(name=shm_name)
    try:  # Python < 3.13 registers attached blocks for deletion at exit; the simulation owns this one
        from multiprocessing import resource_tracker

        resource_tracker.unregister(shm._name, "shared_memory")
    except Exception:
        pass
    seq, twist, active, frames = _views(shm.buf, sizes)
    latest = {"hud": {}}
    stop = threading.Event()

    def read_stdin():  # status lines from the simulation; EOF = the simulation is gone
        for line in sys.stdin:
            if line.strip() == "stop":
                break
            try:
                latest["hud"] = json.loads(line)
            except ValueError:
                pass
        stop.set()

    threading.Thread(target=read_stdin, daemon=True).start()

    def emit(event: str) -> None:
        try:
            sys.stdout.write(event + "\n")
            sys.stdout.flush()
        except (BrokenPipeError, OSError):
            stop.set()

    pygame.init()
    ui, mono = "inter,helveticaneue,helvetica,arial,dejavusans,liberationsans", "dejavusansmono,menlo,consolas,liberationmono"
    font = lambda size, bold=False: pygame.font.SysFont(ui, size, bold=bold)  # noqa: E731
    f_title, f_big, f_text, f_small, f_tiny = font(26, True), font(40, True), font(16), font(13), font(12, True)
    f_head, f_text_b = font(13, True), font(19, True)
    f_key = pygame.font.SysFont(mono, 12, bold=True)

    # ---- layout (canvas pixels) ----
    bar_h, gap = 64, 16
    mh, mw = sizes[0]
    tiles = sizes[1:]
    th, tw = tiles[0] if tiles else (mh // 2, mw // 2)
    rows = max(1, -(-(len(tiles) + 1) // 2))
    top = bar_h + 12
    main_rect = pygame.Rect(MARGIN, top, mw, mh)
    grid_x = MARGIN + mw + gap
    cell = lambda i: pygame.Rect(grid_x + (i % 2) * (tw + 8), top + (i // 2) * (th + 8), tw, th)  # noqa: E731
    view_bottom = max(main_rect.bottom, cell(2 * rows - 1).bottom)
    width = max(grid_x + 2 * tw + 8 + MARGIN, 1240)
    card_rect = pygame.Rect(MARGIN, view_bottom + 12, width - 2 * MARGIN, CARD_H)
    height = card_rect.bottom + MARGIN
    canvas = pygame.Surface((width, height))

    try:
        dw, dh = pygame.display.get_desktop_sizes()[0]
    except Exception:
        dw, dh = 1920, 1080
    fit = min(1.0, 0.94 * dw / width, 0.90 * dh / height)
    screen = pygame.display.set_mode((int(width * fit), int(height * fit)), pygame.RESIZABLE)
    pygame.display.set_caption(title)
    clock = pygame.time.Clock()

    cache: dict = {}

    def txt(text, fnt, color):
        key = (text, id(fnt), color)
        if key not in cache:
            if len(cache) > 600:
                cache.clear()
            cache[key] = fnt.render(text, True, color)
        return cache[key]

    def fit_text(text, fnt, color, max_w):
        img = txt(text, fnt, color)
        while img.get_width() > max_w and len(text) > 4:
            text = text[: max(4, len(text) - max(2, len(text) // 12))].rstrip()
            img = txt(text + "...", fnt, color)
        return img

    def card(surface, rect, color=PANEL, edge=EDGE, radius=10):
        pygame.draw.rect(surface, color, rect, border_radius=radius)
        if edge:
            pygame.draw.rect(surface, edge, rect, 1, border_radius=radius)

    def overlay(surface, rect, color=(10, 12, 18), alpha=190, radius=8):
        layer = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(layer, (*color, alpha), layer.get_rect(), border_radius=radius)
        surface.blit(layer, rect.topleft)

    def key_cap(surface, x, y, label):
        """One key cap / button label at ``x, y`` (top left); returns the x after it."""
        label = label.replace("_", " ")
        fg = PAD_COLORS.get(label, TEXT)
        img = txt(label, f_key, fg)
        rect = pygame.Rect(x, y, max(img.get_width() + 14, 24), 20)
        pygame.draw.rect(surface, (40, 45, 60), rect, border_radius=5)
        pygame.draw.rect(surface, PAD_COLORS.get(label, (74, 81, 104)), rect, 1, border_radius=5)
        surface.blit(img, (rect.x + (rect.w - img.get_width()) // 2, rect.y + (rect.h - img.get_height()) // 2))
        return rect.right + 5

    def cell_items(surface, x, y, items):
        for item in items:
            if item.startswith("~"):
                img = txt(item[1:], f_small, DIM)
                surface.blit(img, (x + 2, y + 3))
                x += img.get_width() + 8
            else:
                x = key_cap(surface, x, y, item)
        return x

    def build_card(auto_takeover: bool):
        """The (static) controls table."""
        surf = pygame.Surface(card_rect.size)
        surf.fill(BG)
        half = (card_rect.w - gap) // 2
        takeover = [*CONTROLS_SESSION]
        if auto_takeover:
            takeover[0] = ("Take over / hand back", ["Tab", "~or just move"], takeover[0][2])
        tables = [("DRIVE THE GRIPPER", CONTROLS_DRIVE), ("CONTROL", takeover), ("EPISODE", CONTROLS_EPISODE)]
        columns = [[tables[0]], [tables[1], tables[2]]]
        for ci, column in enumerate(columns):
            box = pygame.Rect(ci * (half + gap), 0, half, card_rect.h)
            card(surf, box)
            kx, gx = box.x + 200, box.x + 200 + 218
            y = box.y + 10
            surf.blit(txt("KEYBOARD", f_head, BLUE), (kx, y + 2))
            surf.blit(txt("GAMEPAD  (PS4 / PS5)", f_head, GREEN), (gx, y + 2))
            y += 28
            for name, rows_ in column:
                surf.blit(txt(name, f_head, ORANGE), (box.x + 14, y))
                pygame.draw.line(surf, EDGE, (box.x + 14, y + 19), (box.right - 14, y + 19))
                y += 26
                for action, keys, pad in rows_:
                    surf.blit(txt(action, f_text, TEXT), (box.x + 14, y + 1))
                    cell_items(surf, kx, y, keys)
                    cell_items(surf, gx, y, pad)
                    y += ROW_H
                y += 4
        return surf

    cards: dict = {}
    seen, surfaces, notice_t = None, [], 0.0
    codes = {name: pygame.key.key_code(name) for name in MOTION_KEYS}
    snapshot, frame_count = os.environ.get("FRANKA_SIM_CONSOLE_SNAPSHOT"), 0

    def pane_label(name: str) -> tuple[str, str]:
        if name.startswith("mask:"):
            _, cam, *policy = name.split(":")
            return f"TARGET MASK  /  {CAMERA_NAMES.get(cam, cam.upper())}", "what the policy is told to reach" if policy else "target (not a policy input)"
        return CAMERA_NAMES.get(name, name.upper()), ""

    def draw_bar(hud, focused):
        pygame.draw.rect(canvas, PANEL, (0, 0, width, bar_h))
        pygame.draw.line(canvas, EDGE, (0, bar_h), (width, bar_h))
        mode = hud.get("mode", "")
        head, color = MODES.get(mode, ("WAITING FOR THE SIMULATION", GRAY))
        img = txt(head, f_title, (15, 17, 23))
        pill = pygame.Rect(MARGIN, 11, img.get_width() + 36, bar_h - 22)
        pygame.draw.rect(canvas, color, pill, border_radius=pill.h // 2)
        canvas.blit(img, (pill.x + 18, pill.centery - img.get_height() // 2))
        right = width - MARGIN
        left = hud.get("time_left")
        if left is not None:  # time budget of the episode
            limit = max(hud.get("time_limit") or 1, 1)
            low = left <= 30
            tcol = RED if low and int(left * 2) % 2 == 0 else (TEXT if not low else (255, 160, 160))
            ti = txt(_fmt_time(left), f_title, tcol)
            canvas.blit(ti, (right - ti.get_width(), 8))
            lab = txt("TIME LEFT", f_tiny, DIM)
            canvas.blit(lab, (right - ti.get_width() - lab.get_width() - 10, 18))
            bar = pygame.Rect(right - 220, bar_h - 18, 220, 6)
            pygame.draw.rect(canvas, (45, 50, 66), bar, border_radius=3)
            pygame.draw.rect(canvas, RED if low else BLUE, (bar.x, bar.y, int(bar.w * left / limit), bar.h), border_radius=3)
            right -= 250
        ep, tgt = hud.get("episode", 0), hud.get("target", 0)
        ei = txt(f"Episode {ep}" + (f"   ({hud.get('saved', 0)} / {tgt} saved)" if tgt else ""), f_text, DIM)
        canvas.blit(ei, (right - ei.get_width() - 14, bar_h // 2 - ei.get_height() // 2))
        right -= ei.get_width() + 40
        x = pill.right + 22
        avail = max(60, right - x)
        text_ = hud.get("instruction", "")
        img = txt(text_, f_title, TEXT)
        if img.get_width() <= avail:
            canvas.blit(img, (x, bar_h // 2 - 16))
        else:  # too long for one line: wrap onto two smaller ones
            words, line1 = text_.split(), ""
            while words and txt((line1 + " " + words[0]).strip(), f_text_b, TEXT).get_width() <= avail:
                line1 = (line1 + " " + words.pop(0)).strip()
            canvas.blit(txt(line1, f_text_b, TEXT), (x, 9))
            canvas.blit(fit_text(" ".join(words), f_text_b, TEXT, avail), (x, 33))

    def draw_stats(rect, hud):
        card(canvas, rect)
        canvas.blit(txt("STATUS", f_head, DIM), (rect.x + 14, rect.y + 10))
        maxs = hud.get("max_steps")
        n = hud.get("num_steps", 1)
        stats = [
            ("Step", f"{hud.get('step', 0)}" + (f" / {maxs}" if maxs else ""), None, TEXT),
            ("Progress", f"{hud.get('progress', 0)} / {n}", hud.get("progress", 0) / max(n, 1), GREEN),
            ("Saved", f"{hud.get('saved', 0)}  ({hud.get('successes', 0)} ok)", None, TEXT),
            ("Discarded", f"{hud.get('discarded', 0)}" + (f"  ({hud['timeouts']} timed out)" if hud.get("timeouts") else ""), None, TEXT),
            ("Interventions", f"{hud.get('interventions', 0)}", None, ORANGE),
            ("Speed", f"x{hud.get('speed', 1.0):.2f}" + ("  SLOW-MO" if hud.get("slowmo") else ""), None, TEXT),
            ("Gripper", hud.get("gripper", "open").upper(), None, ORANGE if hud.get("gripper") == "closed" else TEXT),
            ("Move frame" if hud.get("learner_ms") is None else "Policy latency",
             hud.get("frame", "world") if hud.get("learner_ms") is None else f"{hud['learner_ms']:.0f} ms", None, TEXT),
        ]
        cols = 2 if rect.w < 400 else 4
        cw, rh = (rect.w - 28) // cols, 46
        for i, (label, value, frac, col) in enumerate(stats):
            x, y = rect.x + 14 + (i % cols) * cw, rect.y + 36 + (i // cols) * rh
            canvas.blit(txt(label.upper(), f_tiny, FAINT), (x, y))
            canvas.blit(fit_text(value, f_text, col, cw - 10), (x, y + 15))
            if frac is not None:
                bar = pygame.Rect(x, y + 36, cw - 22, 4)
                pygame.draw.rect(canvas, (45, 50, 66), bar, border_radius=2)
                pygame.draw.rect(canvas, col, (bar.x, bar.y, int(bar.w * min(frac, 1.0)), bar.h), border_radius=2)

    def draw_view(rect, surf, name, color):
        canvas.blit(surf, rect.topleft)
        pygame.draw.rect(canvas, color, rect.inflate(2, 2), 2, border_radius=2)
        label, sub = pane_label(name)
        img = txt(label, f_tiny, TEXT)
        lab = pygame.Rect(rect.x + 8, rect.y + 8, img.get_width() + 16, 22)
        overlay(canvas, lab, alpha=170, radius=6)
        canvas.blit(img, (lab.x + 8, lab.y + 4))
        if sub and rect.h > 100:
            si = txt(sub, f_small, DIM)
            overlay(canvas, pygame.Rect(rect.x + 8, rect.bottom - 26, si.get_width() + 16, 20), alpha=150, radius=5)
            canvas.blit(si, (rect.x + 16, rect.bottom - 24))

    try:
        while not stop.is_set():
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    emit("quit")
                elif ev.type == pygame.KEYDOWN:
                    name = pygame.key.name(ev.key)
                    if name in EVENT_KEYS:
                        emit(EVENT_KEYS[name])
            focused = pygame.key.get_focused()
            pressed = pygame.key.get_pressed()
            held = {name for name, code in codes.items() if focused and pressed[code]}
            twist[:6] = keys_to_twist(held)
            twist[6] = 1.0 if focused and pygame.key.get_mods() & pygame.KMOD_SHIFT else 0.0

            n_active = min(int(active[0]), len(sizes))
            if n_active > 0 and int(seq[0]) != seen:
                seen = int(seq[0])
                surfaces = [pygame.image.frombuffer(np.ascontiguousarray(frames[i]).tobytes(),
                                                    (sizes[i][1], sizes[i][0]), "RGB") for i in range(n_active)]
            hud = latest["hud"]
            mode = hud.get("mode", "")
            color = MODES.get(mode, ("", GRAY))[1]
            canvas.fill(BG)
            draw_bar(hud, focused)
            labels = hud.get("labels", [])
            if surfaces:
                draw_view(main_rect, surfaces[0], labels[0] if labels else "wrist", color)
            slot = 0
            for i in range(1, len(surfaces)):
                draw_view(cell(slot), surfaces[i], labels[i] if i < len(labels) else "", EDGE)
                slot += 1
            stats_rect = cell(slot)
            if slot % 2 == 0:  # an unused cell next to it: the status card takes both
                stats_rect = stats_rect.union(cell(slot + 1))
            draw_stats(stats_rect, hud)

            # banners on the main view
            if mode == "SAVE? Y / N":
                msg = txt("Success! Save this episode?" if hud.get("success") else "Episode over: save it?", f_big,
                          GREEN if hud.get("success") else TEXT)
                sub = txt("Save: Y / Cross          Discard: N / Circle          Rewind: Z / Square", f_text, TEXT)
                box = pygame.Rect(0, 0, max(msg.get_width(), sub.get_width()) + 60, 110)
                box.center = main_rect.center
                overlay(canvas, box, alpha=205, radius=14)
                canvas.blit(msg, (box.centerx - msg.get_width() // 2, box.y + 14))
                canvas.blit(sub, (box.centerx - sub.get_width() // 2, box.y + 70))
            elif mode == "PAUSED":
                msg = txt("PAUSED", f_big, TEXT)
                sub = txt("P / Triangle to resume", f_text, DIM)
                box = pygame.Rect(0, 0, max(msg.get_width(), sub.get_width()) + 60, 100)
                box.center = main_rect.center
                overlay(canvas, box, alpha=190, radius=14)
                canvas.blit(msg, (box.centerx - msg.get_width() // 2, box.y + 12))
                canvas.blit(sub, (box.centerx - sub.get_width() // 2, box.y + 62))
            flags = [("SUCCESS", GREEN)] * bool(hud.get("success")) + [("WRONG TARGET", RED)] * bool(hud.get("wrong"))
            x = main_rect.right - 10
            for text_, col in flags:
                img = txt(text_, f_head, (15, 17, 23))
                badge = pygame.Rect(0, main_rect.y + 8, img.get_width() + 20, 24)
                badge.right = x
                pygame.draw.rect(canvas, col, badge, border_radius=12)
                canvas.blit(img, (badge.x + 10, badge.y + 5))
                x = badge.x - 8
            if hud.get("notice"):
                img = txt(hud["notice"], f_text, TEXT)
                box = pygame.Rect(0, 0, img.get_width() + 36, 36)
                box.midbottom = (main_rect.centerx, main_rect.bottom - 14)
                overlay(canvas, box, alpha=215, radius=18)
                canvas.blit(img, (box.x + 18, box.y + 9))
            if not focused and not hud.get("gamepad"):
                warn = txt("Click this window to use the keyboard", f_small, ORANGE)
                box = pygame.Rect(0, 0, warn.get_width() + 24, 26)
                box.midtop = (main_rect.centerx, main_rect.y + 8)
                overlay(canvas, box, alpha=205, radius=13)
                canvas.blit(warn, (box.x + 12, box.y + 5))

            takeover_key = bool(hud.get("auto_takeover", True))
            if takeover_key not in cards:
                cards[takeover_key] = build_card(takeover_key)
            canvas.blit(cards[takeover_key], card_rect.topleft)

            sw, sh = screen.get_size()
            if (sw, sh) == (width, height):
                screen.blit(canvas, (0, 0))
            else:
                scale = min(sw / width, sh / height)
                size = (max(1, int(width * scale)), max(1, int(height * scale)))
                screen.fill(BG)
                screen.blit(pygame.transform.smoothscale(canvas, size), ((sw - size[0]) // 2, (sh - size[1]) // 2))
            pygame.display.flip()
            frame_count += 1
            if snapshot and frame_count == 45:  # debugging aid: FRANKA_SIM_CONSOLE_SNAPSHOT=path.png
                pygame.image.save(canvas, snapshot)
            clock.tick(60)
    finally:
        twist[:] = 0.0
        pygame.quit()
        del seq, twist, active, frames
        shm.close()


class KeyboardTeleop(TeleopDevice):
    """Keyboard teleop console (see the module docstring).

    Args:
        panes: ``(height, width)`` of every image pane, in the order ``show`` receives them: the main
            view first, then the tiles (``teleop.base.pane_sizes`` gives the layout ``TeleopSession``
            uses). ``show`` may send fewer frames than panes (e.g. no mask tile).
        title: window title.
    """

    def __init__(self, panes: list[tuple[int, int]] | None = None, title: str = "franka-sim teleop"):
        import json
        import subprocess
        import sys
        import threading

        self.sizes = [tuple(map(int, p)) for p in (panes or pane_sizes((480, 640), 3))]
        self._shm = shared_memory.SharedMemory(create=True, size=_shm_size(self.sizes))
        self._seq, self._twist, self._active, self._frames = _views(self._shm.buf, self.sizes)
        self._twist[:] = 0.0
        self._seq[0] = 0
        self._active[0] = 0
        self._events: queue.Queue = queue.Queue()
        self._hud: queue.Queue = queue.Queue(maxsize=2)
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "franka_sim.teleop.keyboard", self._shm.name, json.dumps(self.sizes), title],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        threading.Thread(target=self._read_events, daemon=True).start()
        threading.Thread(target=self._write_hud, daemon=True).start()

    def _read_events(self) -> None:
        for line in self._proc.stdout:
            if line.strip():
                self._events.put(line.strip())

    def _write_hud(self) -> None:
        import json

        while True:
            hud = self._hud.get()
            try:
                self._proc.stdin.write((hud if isinstance(hud, str) else json.dumps(hud)) + "\n")
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                return
            if hud == "stop":
                return

    @property
    def alive(self) -> bool:
        return self._proc.poll() is None

    def poll(self) -> TeleopInput:
        events = []
        try:
            while True:
                events.append(self._events.get_nowait())
        except queue.Empty:
            pass
        if not self.alive:
            events.append("quit")
        vals = self._twist.copy()
        return TeleopInput(twist=vals[:6], events=events, fine=bool(vals[6] > 0.5))

    def show(self, frames: list[np.ndarray], hud: dict) -> None:
        for i, img in enumerate(frames[: len(self.sizes)]):
            if img.shape[:2] != self.sizes[i]:
                raise ValueError(f"pane {i} must be {self.sizes[i]}, got {img.shape[:2]}")
            self._frames[i][...] = img
        self._active[0] = min(len(frames), len(self.sizes))
        self._seq[0] += 1
        try:
            self._hud.put_nowait(hud)
        except queue.Full:  # the console is behind: drop this status line, the next one replaces it
            pass

    def close(self) -> None:
        import contextlib

        with contextlib.suppress(queue.Full):
            self._hud.put("stop", timeout=0.5)
        try:
            self._proc.wait(timeout=3)
        except Exception:
            self._proc.kill()
        del self._seq, self._twist, self._active, self._frames
        self._shm.close()
        self._shm.unlink()


if __name__ == "__main__":  # the console process
    import sys

    import json

    _console(sys.argv[1], [tuple(p) for p in json.loads(sys.argv[2])], sys.argv[3])
