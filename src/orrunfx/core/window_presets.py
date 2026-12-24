# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready windows (docs/WINDOWS.md): each builds a subnet of ordinary nodes, a Window with its parts and the Energy Surfaces that make it
shine, with the settings people change on it. ``Engine.create_window`` adds one in a single undo step."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .effect_presets import Recipe
from .windows import LOOKS

PARTS = {"text": ("window_text", "Text"), "list": ("window_list", "List"), "bar": ("window_bar", "Bar"), "icon": ("window_icon", "Icon"), "line": ("window_line", "Line"), "buttons": ("window_buttons", "Buttons"),
         "columns": ("window_columns", "Columns")}
# what of each part stands on the subnet
SLIDERS = {"window_text": (("text", "Text"), ("size", "Text size")), "window_list": (("rows", "Rows"),), "window_bar": (("label", "Label"), ("value", "Value"), ("most", "Full at"), ("colour", "Colour")),
           "window_icon": (("icon", "Icon"), ("colour", "Colour"), ("size", "Icon size")), "window_line": (("kind", "Line"),), "window_buttons": (("labels", "Buttons"), ("picked", "Picked"))}  # fmt: skip
SURFACE = {"colour": (1.0, 1.0, 1.0), "colour2": (1.0, 1.0, 1.0), "amount": 0.0, "rim": 0.0, "change": 0.0, "flow": (0.0, 0.0, 0.0), "scale": 0.05, "tinted": True}
# each layer's brightness beside the frame's, and how much it hides
LAYERS = {"panel": (0.35, 0.8), "glow": (0.3, 0.0), "frame": (1.0, 0.9), "bars": (0.8, 0.95), "text": (1.0, 1.0)}
BRIGHT = 3.0


class Window(Recipe):
    """A recipe whose parts are wired into its window as they come."""

    def part(self, key: str, type_: str, **params) -> str:
        return self.into("window", key, type_, params)

    def into(self, where: str, key: str, type_: str, params: dict) -> str:
        self.add(key, type_, params)
        self.wire(key, "geometry", where, "items")
        self.sliders += [(f"{key}.{p}", label, key.replace("_", " ").capitalize()) for p, label in SLIDERS.get(type_, ())]
        return key

    def columns(self, key: str, *parts, **params) -> None:
        self.add(key, "window_columns", params)
        for k, type_, p in parts:
            self.into(key, k, type_, p)
        self.wire(key, "geometry", "window", "items")


def _status(w: Window) -> None:
    w.part("who", "window_list", rows="Name | Robin\\nClass | Ranger\\nLevel | 7", values="text")
    w.part("health", "window_bar", label="Health", value=84.0, most=120.0, colour="bad")
    w.part("mana", "window_bar", label="Mana", value=45.0, most=60.0)
    w.part("experience", "window_bar", label="Experience", value=1340.0, most=2000.0, colour="gold", show="percent")
    w.part("line", "window_line", kind="diamond")
    w.columns("stats", ("left_stats", "window_list", {"rows": "Strength | 12\\nAgility | 17\\nStamina | 14"}), ("right_stats", "window_list", {"rows": "Wisdom | 11\\nCharm | 9\\nLuck | 8"}), gap=1.6)


def _level_up(w: Window) -> None:
    w.part("sign", "window_icon", icon="up", colour="gold", ring=True, size=3.2)
    w.part("level", "window_text", text="Level [gold]{a:.0f}[/]", a=8.0, size=1.7, across="middle")
    w.part("line", "window_line", kind="diamond")
    w.part("gains", "window_list", rows="Strength | 12 -> 14\\nAgility | 17 -> 20\\nHealth | 120 -> 150", values="good")
    w.part("points", "window_text", text="3 points to spend", colour="dim", across="middle", size=0.9)


def _skills(w: Window) -> None:
    w.part("skills", "window_list", rows=":flame: Fireball | Level 3\\n> Throws a ball of fire at one target.\\n:shield: Stone Skin | Level 2\\n> Takes the edge off every blow.\\n:eye: Keen Sight | Level 5\\n> Sees twice as far at night.", values="gold", lines=1.15)
    w.part("line", "window_line")
    w.part("next", "window_bar", label="Next skill", value=65.0, show="percent")


def _quest(w: Window) -> None:
    w.part("story", "window_text", text="The bridge is out, and the market opens in two days. Find another way across.")
    w.part("steps", "window_list", rows="# Goals\\n:check: Ask the miller | 1 / 1\\n:arrow: Gather rope | 2 / 5\\n:dot: Cross the river | 0 / 1", values="main")
    w.part("line", "window_line")
    w.part("reward", "window_list", rows="# Reward\\n:coin: Coins | 50\\n:star: Experience | 300", values="gold")


def _item(w: Window) -> None:
    w.columns("top", ("picture", "window_icon", {"icon": "sword", "colour": "gold", "ring": True, "size": 3.6}), ("name", "window_text", {"text": "[b]Iron Sword[/]\\n[dim]One hand, common[/]", "size": 1.1}), widths="1 2.4", up="middle")
    w.part("line", "window_line")
    w.part("numbers", "window_list", rows="Damage | 14 - 19\\nSpeed | 1.2\\nWear | 80 / 100", values="gold")
    w.part("about", "window_text", text="[i]Plain, sharp and well looked after.[/]", colour="dim", size=0.9)


def _message(w: Window) -> None:
    w.columns("row", ("sign", "window_icon", {"icon": "info", "size": 2.0}), ("text", "window_text", {"text": "You have a new message."}), widths="1 5", up="middle")


def _warning(w: Window) -> None:
    w.part("sign", "window_icon", icon="warning", size=3.0)
    w.part("text", "window_text", text="Something large is coming this way.", size=1.15, across="middle")
    w.part("time", "window_bar", label="Time left", value=20.0, most=30.0, decimals=1)


def _choice(w: Window) -> None:
    w.part("text", "window_text", text="Accept the offer?", size=1.2, across="middle")
    w.part("buttons", "window_buttons", labels="Yes | No", picked=1)


@dataclass(frozen=True)
class Ready:
    label: str
    help: str
    title: str
    build: Callable
    width: float = 0.9
    look: str = "modern"


WINDOWS = {
    "status": Ready("Status", "Who someone is, bars for health and mana, and their stats", "Status", _status, 1.0),
    "level_up": Ready("Level up", "A new level, with numbers that count up", "Level Up", _level_up, 0.75),
    "skills": Ready("Skills", "A list of skills with icons and a line about each", "Skills", _skills, 1.0),
    "quest": Ready("Quest", "What to do, step by step, and the reward", "New Quest", _quest, 0.95),
    "item": Ready("Item", "One thing with its picture and numbers", "Item", _item, 0.8),
    "message": Ready("Message", "A short note with a sign", "Notice", _message, 0.9),
    "warning": Ready("Warning", "A red alert with a bar for the time left", "Warning", _warning, 0.9, "warning"),
    "choice": Ready("Choice", "A question with buttons", "Choose", _choice, 0.75),
    "empty": Ready("Empty", "A window to fill in yourself", "Window", lambda w: None, 0.8),
}


def recipe(kind: str, look: str = "", title: str | None = None, position=(0.0, 0.0, 0.0), size: float = 1.0, faces=(0.0, -1.0, 0.0), follow: bool = False) -> Window:
    """``position``: the window's middle; ``size``: 1 is near a metre wide."""
    r = WINDOWS[kind]
    look = look or r.look
    k = LOOKS[look]
    w = Window()
    w.add("window", "window", {"title": r.title if title is None else title, "look": look, "width": r.width * size, "text_size": 0.045 * size, "position": tuple(float(x) for x in np.asarray(position, float)), "direction": tuple(float(x) for x in faces),
                               "scan_lines": k.lines, "flicker": k.flicker})  # fmt: skip
    w.sliders = [(f"window.{p}", label, "Window") for p, label in (("title", "Title"), ("look", "Look"), ("width", "Width"), ("text_size", "Text size"), ("position", "Position"), ("direction", "Faces"), ("curve", "Curve"))]
    if follow:
        w.add("camera", "scene_camera")
        w.wire("camera", "position", "window", "look_at")
    r.build(w)
    for layer, (bright, hides) in LAYERS.items():
        expr = {} if layer == "frame" else {"brightness": f'ch("{{frame_light}}.brightness") * {bright}'}
        w.add(f"{layer}_light", "energy_surface", {**SURFACE, "brightness": BRIGHT * bright, "opacity": hides}, "window", layer, **expr)
    w.show(*(f"{k}_light" for k in LAYERS))
    w.wire("window", "shapes", "all", "geometry")
    w.sliders += [("frame_light.brightness", "Brightness", "Light"), ("panel_light.opacity", "Panel hides", "Light"), ("window.glow", "Glow round it", "Light"), ("window.scan_lines", "Scan lines", "Light"), ("window.flicker", "Flicker", "Light")]
    w.sliders += [(f"window.{p}", label, "Opening") for p, label in (("start", "Opens at frame"), ("close", "Closes at frame"), ("opening", "Opens by"), ("opens", "Opening takes"), ("writing", "Texts come in by"), ("writes", "Writing takes"), ("open", "Open"), ("written", "Written"))]
    return w
