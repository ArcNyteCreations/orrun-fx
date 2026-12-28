# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for windows in the scene: list_windows, create_window, add_to_window, move_in_window and take_from_window (docs/WINDOWS.md)."""

from __future__ import annotations

from typing import Any

from . import nets as N
from . import nodegraph as G
from . import validate as V
from .effect_commands import add_recipe
from .window_presets import HOLDERS

WINDOW_COMMANDS = ("list_windows", "create_window", "add_to_window", "move_in_window", "take_from_window")
WINDOW_READS = ("list_windows",)


def _three(v, what: str) -> list[float]:
    from .commands import CommandError, _check

    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise CommandError(f"{what} is [x, y, z]")
    for x in v:
        _check(V.check_number, x, what, -1e5, 1e5)
    return [float(x) for x in v]


def items_of(data: dict, node: str) -> list[str]:
    """What is wired into a window (or columns, or a group), from top to bottom."""
    return [e["from"] for e in data["links"] if e["to"] == node and e["in"] == "items"]


def _reorder(g: G.Graph, node: str, order: list[tuple[str, str]]) -> None:
    """Puts the wires into ``node``'s items in the order of ``order`` ((from, out) each)."""
    mine = [i for i, e in enumerate(g.links) if e["to"] == node and e["in"] == "items"]
    by = {(g.links[i]["from"], g.links[i]["out"]): g.links[i] for i in mine}
    for i, k in zip(mine, order, strict=True):
        g.links[i] = by[k]


class WindowCommands:
    """Mixed into Engine (core/commands.py)."""

    scene: Any
    _edit: Any

    def list_windows(self) -> dict:
        """The ready windows create_window can add, their looks, and the parts add_to_window takes."""
        from .window_presets import PARTS, WINDOWS
        from .windows import LOOKS

        return {"kinds": {k: {"label": w.label, "help": w.help} for k, w in WINDOWS.items()}, "looks": list(LOOKS), "parts": {k: label for k, (_t, label) in PARTS.items()}}

    def create_window(self, kind: str = "status", look: str | None = None, title: str | None = None, name: str | None = None, position: list | None = None, size: float = 1.0, faces: list | None = None,
                      follow_camera: bool = False) -> dict:  # fmt: skip
        """Add a glowing window that stands in the scene (see list_windows): a subnet of ordinary nodes with its texts, bars and
        timing on it. ``position`` [m] is its middle (none: 1.4 m up, beside the windows that are there), ``size`` 1 makes it about a metre wide, ``faces`` is the
        direction it looks in; ``follow_camera`` keeps it turned to the render camera. Change it with set_node_param on the nodes
        ``params`` names, and key ``open``, ``written`` or a bar's ``value``. One undo step."""
        from .commands import CommandError, _check
        from .window_presets import WINDOWS, recipe
        from .windows import LOOKS

        _check(V.check_choice, kind, tuple(WINDOWS), "window")
        if look is not None:
            _check(V.check_choice, look, tuple(LOOKS), "look")
        if name is not None:
            _check(V.check_name, name)
        if title is not None and (not isinstance(title, str) or len(title) > 4096):
            raise CommandError("title is a text of at most 4096 letters")
        _check(V.check_number, size, "size", 0.01, 1e4)
        pos = self._free_place(float(size)) if position is None else _three(position, "position")
        way = [0.0, -1.0, 0.0] if faces is None else _three(faces, "faces")
        if max(map(abs, way)) < 1e-9:
            raise CommandError("faces is a direction, so it can't be all 0")
        if not isinstance(follow_camera, bool):
            raise CommandError("follow_camera is true or false")
        if follow_camera and not self.scene.render.camera:
            raise CommandError("the scene has no render camera to follow yet; set one, or leave follow_camera off")
        label = f"{WINDOWS[kind].label} window" if kind != "warning" else "Warning window"
        got = add_recipe(self, recipe(kind, look or "", title, pos, float(size), way, follow_camera), name or f"{kind}_window", label)
        return {**got, "kind": kind, "window": got["nodes"]["window"]}

    def _free_place(self, size: float) -> list[float]:
        """Where a new window goes: the middle, or to the right of the ones that stand there."""
        held = [n["params"] for n in self.scene.graph["nodes"].values() if n["type"] == "window"]
        x, z = 0.0, 1.4 * size
        for _ in range(len(held) + 1):
            near = [p for p in held if abs(p["position"][1]) < 0.1 * size and abs(p["position"][2] - z) < size and abs(p["position"][0] - x) < 0.5 * (p["width"] + size)]
            if not near:
                break
            x = max(p["position"][0] + 0.5 * p["width"] for p in near) + 0.6 * size
        return [x, 0.0, z]

    def add_to_window(self, window: str, part: str, params: dict | None = None, at: int | None = None) -> dict:
        """Add a part (see list_windows) to a window: ``window`` is its node, its subnet, or the node of columns or a group in it, ``params`` the part's settings, ``at``
        its place from the top, from 0 (none: last). One undo step."""
        from .commands import CommandError, _check
        from .window_presets import PARTS, SLIDERS

        data = self.scene.graph
        win = _window(data, window)
        _check(V.check_choice, part, tuple(PARTS), "part")
        if params is not None and not isinstance(params, dict):
            raise CommandError("params is {setting: value}")
        count = len(items_of(data, win))
        if at is not None and (isinstance(at, bool) or not isinstance(at, int) or not 0 <= at <= count):
            raise CommandError(f"at is a whole number from 0 to {count}")
        type_, label = PARTS[part]
        level = N.level_of(data, win)
        made: list[str] = []

        def change(g: G.Graph) -> None:
            k = g.add_node(type_, g.unique_id(f"{level or win}_{part}"), dict(params or {}))
            made.append(k)
            N.forget(g, [k])  # (settings shown of a deleted part that had this name)
            x, y = g.nodes[win]["pos"]
            g.edit_node(k)["pos"] = [x - 170.0, y + 70.0 * count]
            if level is not None:
                g.edit_node(k)[N.KEY] = level
            g.connect(k, "geometry", win, "items")
            order = [(e["from"], e["out"]) for e in g.links if e["to"] == win and e["in"] == "items"]
            if at is not None:
                order.insert(at, order.pop())
                _reorder(g, win, order)
            if level is not None:
                rec = N.editable(g)[level]
                n = sum(1 for m in items_of(g.data, win) if g.nodes[m]["type"] == type_)
                group = label if n < 2 else f"{label} {n}"
                for p, name in SLIDERS.get(type_, ()):
                    rec.setdefault("params", []).append(N.promotion(rec, f"{k}.{p}", None, name, group, name))

        self._edit(f"add {label.lower()} to window", change)
        return {"node": made[0], "window": win, "items": items_of(self.scene.graph, win)}

    def move_in_window(self, node: str, to: int) -> dict:
        """Move a part of a window (or of columns or a group in it) to place ``to`` from the top, from 0. One undo step."""
        from .commands import CommandError

        data = self.scene.graph
        if node not in data["nodes"]:
            raise CommandError(f"no node {node!r}")
        into = [e for e in data["links"] if e["from"] == node and e["in"] == "items" and data["nodes"][e["to"]]["type"] in HOLDERS]
        if not into:
            raise CommandError(f"{node!r} isn't in a window")
        win = into[0]["to"]
        order = [(e["from"], e["out"]) for e in data["links"] if e["to"] == win and e["in"] == "items"]
        if isinstance(to, bool) or not isinstance(to, int) or not 0 <= to < len(order):
            raise CommandError(f"to is a whole number from 0 to {len(order) - 1}")
        me = (node, into[0]["out"])
        order.remove(me)
        order.insert(to, me)
        self._edit("move in window", lambda g: _reorder(g, win, order))
        return {"node": node, "window": win, "items": items_of(self.scene.graph, win)}


    def take_from_window(self, node: str) -> dict:
        """Take a part out of a window (or columns or a group in it). A window's own part is deleted, columns and groups with what only they hold; any other
        geometry is only unwired, and stays. One undo step."""
        from .commands import CommandError
        from .window_presets import PARTS

        data = self.scene.graph
        wires = [e for e in data["links"] if e["from"] == node and e["in"] == "items" and data["nodes"][e["to"]]["type"] in HOLDERS]
        if not wires:
            raise CommandError(f"{node!r} isn't in a window")
        win = wires[0]["to"]
        own = {t for t, _label in PARTS.values()}
        gone: list[str] = []
        look = [node]
        while look:
            k = look.pop()
            if data["nodes"][k]["type"] in own and all(k == node or e["to"] in gone for e in data["links"] if e["from"] == k):
                gone.append(k)
                look += items_of(data, k)
        if any(e["from"] == node and e["to"] != win for e in data["links"]):  # (something else uses it too)
            gone = []

        def change(g: G.Graph) -> None:
            for e in [e for e in g.links if e["from"] == node and e["to"] == win and e["in"] == "items"]:
                g.disconnect(node, e["out"], win, "items")
            for k in gone:
                g.remove_node(k)
            N.forget(g, gone)

        self._edit("take out of window", change)
        return {"node": node, "window": win, "deleted": gone, "items": items_of(self.scene.graph, win)}


def _window(data: dict, name: str) -> str:
    """The window node ``name`` is, or the one inside subnet ``name``."""
    from .commands import CommandError

    if isinstance(name, str):
        if data["nodes"].get(name, {}).get("type") in HOLDERS:
            return name
        if name in N.nets(data):
            got = [k for k in N.inside(data, name) if data["nodes"].get(k, {}).get("type") == "window"]
            if len(got) == 1:
                return got[0]
            if got:
                raise CommandError(f"{name!r} holds {len(got)} windows; name one of them: {', '.join(sorted(got))}")
    raise CommandError(f"{name!r} is no window, nor a subnet with one")
