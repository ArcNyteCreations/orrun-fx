# SPDX-License-Identifier: GPL-3.0-or-later
"""Modifiers of an object, as Blender has them: steps between a field shape and its place, each a node of its own.

A modifier works in the shape's own space, so moving or turning the object carries what it does along. The node editor
shows the same steps, and either place can change them (docs/SCENE_OBJECTS.md).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import nodegraph as G
from .object_commands import is_place

MODIFIER_COMMANDS = ("object_modifiers", "add_modifier", "move_modifier", "duplicate_modifier", "turn_modifier", "remove_modifier")
MODIFIER_READS = ("object_modifiers",)

# type: (its name, the node that does it, what it does, the settings it starts with for a shape of that size (x, y, z) [m])
MODIFIERS: dict[str, tuple[str, str, str, Any]] = {
    "array": ("Array", "field_array", "Copies in a row", lambda s: {"count": 2, "step": [1.25 * s[0], 0.0, 0.0]}),
    "radial_array": ("Radial Array", "field_radial", "Copies round a center",
                     lambda s: {"count": 6, "center": [0.0, -1.25 * max(s), 0.0]}),
    "bevel": ("Bevel", "field_filter", "Cuts or rounds every outside edge",
              lambda s: {"filter": "chamfer", "radius": 0.08 * min(s)}),
    "mirror": ("Mirror", "field_mirror", "The same on both sides of a plane", lambda s: {}),
    "shell": ("Solidify", "field_shell", "Hollows it out to a wall", lambda s: {"thickness": 0.05 * min(s)}),
    "displace": ("Displace", "field_texture_displace", "Raises the surface by noise or a picture",
                 lambda s: {"amplitude": 0.03 * min(s), "scale": 0.25 * min(s)}),
    "pattern": ("Surface Pattern", "field_displace", "Knurls, ribs, scales and other patterns",
                lambda s: {"amplitude": 0.02 * min(s), "scale": 0.12 * min(s)}),
    "bend": ("Bend", "field_simple_deform", "Curls it along an axis", lambda s: {"mode": "bend"}),
    "twist": ("Twist", "field_simple_deform", "Turns one end against the other", lambda s: {"mode": "twist", "axis": "z"}),
    "taper": ("Taper", "field_simple_deform", "Makes one end smaller", lambda s: {"mode": "taper", "axis": "z"}),
    "stretch": ("Stretch", "field_simple_deform", "Makes it longer and thinner", lambda s: {"mode": "stretch", "axis": "z"}),
    "wave": ("Wave", "field_wave", "Ripples through it", lambda s: {"amplitude": 0.05 * max(s), "wavelength": 0.5 * max(s)}),
    "smooth": ("Smooth", "field_filter", "Softens every edge and corner", lambda s: {"filter": "smooth", "radius": 0.05 * min(s)}),
}  # fmt: skip
GENERATE, DEFORM = ("array", "bevel", "mirror", "radial_array", "shell"), ("bend", "displace", "smooth", "stretch", "pattern", "taper", "twist", "wave")
TYPES = {m[1] for m in MODIFIERS.values()} | {"field_boolean"}  # (a Boolean comes from combine_objects: it needs another object)


class ModifierCommands:
    """Mixed into Engine (core/commands.py)."""

    scene: Any
    _edit: Any
    _shape: Any
    _carried: Any
    _chain: Any
    field: Any

    def object_modifiers(self, object: str) -> dict:
        """The modifiers of a field shape, first to last: each one's node (set_node_param changes its settings), its type and
        whether it is on (turn_modifier), the ``objects`` a Boolean works with, and whether it can go before the one above it."""
        from . import scene_objects as SO

        key, end = self._shape(object)
        data = self.scene.graph
        nodes = data["nodes"]
        way = [k for k in reversed(self._chain(end))]
        out = []
        for i, k in enumerate(way):
            if nodes[k]["type"] in TYPES and i:  # (the first one is the shape itself, whatever makes it)
                others = [SO.label(data, SO.of_node(data, e["from"]) or e["from"]) for e in data["links"] if e["to"] == k and e["in"] == "b"]
                out.append({"node": k, "type": nodes[k]["type"], "label": _label(nodes[k]), "on": not nodes[k].get("flags", {}).get("bypass"),
                            "objects": others, "can_move_up": nodes[way[i - 1]]["type"] in TYPES and i > 1})
        return {"object": key, "modifiers": out}

    def add_modifier(self, object: str, type: str, settings: dict | None = None) -> dict:
        """Add a modifier to a field shape, after the ones it has: array, radial_array, bevel, mirror, shell, displace, pattern,
        bend, twist, taper, stretch, wave or smooth. It works in the shape's own space, before its location, rotation and
        scale, and starts with settings that fit the shape's size; ``settings`` sets others. One undo step."""
        from .commands import CommandError

        if type not in MODIFIERS:
            raise CommandError(f"no modifier {type!r}; there are {', '.join(MODIFIERS)}")
        key, end = self._shape(object)
        data = self.scene.graph
        _move, last = self._carried(end)  # the new step goes before a Move and the object's place
        if is_place(data["nodes"][last]):
            last = next((e["from"] for e in data["links"] if e["to"] == last and e["in"] == "field"), last)
        f = self.field(last)
        if f is None or is_place(data["nodes"][last]):
            raise CommandError("Modifiers work on field shapes: this one isn't one")
        word, node_type, _tip, fit = MODIFIERS[type]
        lo, hi = f.size_box()
        size = np.asarray(hi, float) - np.asarray(lo, float)
        size = [float(v) for v in size] if np.all(np.isfinite(size)) and size.min() > 0 else [1.0, 1.0, 1.0]
        made: list[str] = []

        def change(g: G.Graph) -> None:
            x, y = g.nodes[last]["pos"]
            new = g.add_node(node_type, None, None, [x + 220.0, y])
            if g.nodes[last].get("net"):
                g.edit_node(new)["net"] = g.nodes[last]["net"]
            _put_after(g, key, last, new)
            for k, v in {**fit(size), **(settings or {})}.items():
                g.set_param(new, k, v)
            made.append(new)

        self._edit(f"add {word}", change)
        return {"object": key, "node": made[0], "type": node_type, "label": word}

    def _modifier(self, object: str, modifier: str) -> tuple[str, dict, list[dict]]:
        from .commands import CommandError

        got = self.object_modifiers(object)
        one = next((m for m in got["modifiers"] if m["node"] == modifier), None)
        if one is None:
            raise CommandError(f"no modifier {modifier!r} on it; it has {[m['node'] for m in got['modifiers']]}")
        return got["object"], one, got["modifiers"]

    def move_modifier(self, object: str, modifier: str, by: int = -1) -> dict:
        """Move a modifier one place earlier (``by`` -1) or later (1): they work from the first to the last, so a bevel before an
        array bevels each copy and one after it bevels the whole. One undo step."""
        from .commands import CommandError

        if by not in (-1, 1) or isinstance(by, bool):
            raise CommandError("by is -1 (earlier) or 1 (later)")
        key, one, all_ = self._modifier(object, modifier)
        i = all_.index(one)
        later = one if by < 0 else all_[i + 1] if i + 1 < len(all_) else None
        if later is None or not later["can_move_up"]:
            raise CommandError(f"{one['label']} can't go {'earlier' if by < 0 else 'later'}")
        node = later["node"]

        def change(g: G.Graph) -> None:
            before = _source(g, node)["from"]
            _take_out(g, key, node)
            first = _source(g, before)
            g.disconnect(first["from"], first["out"], before, first["in"])
            g.connect(first["from"], first["out"], node, g.type_of(node).inputs[0].name)
            g.connect(node, g.type_of(node).outputs[0].name, before, first["in"])
            a, b = g.edit_node(node), g.edit_node(before)
            a["pos"], b["pos"] = list(b["pos"]), list(a["pos"])

        self._edit(f"move {one['label']}", change)
        return self.object_modifiers(key)

    def duplicate_modifier(self, object: str, modifier: str) -> dict:
        """Put a copy of a modifier, with the same settings, right after it. One undo step."""
        from .commands import CommandError

        key, one, _ = self._modifier(object, modifier)
        if one["objects"]:
            raise CommandError("A Boolean can't be duplicated: cut it with another object")
        made: list[str] = []

        def change(g: G.Graph) -> None:
            from copy import deepcopy

            n = g.nodes[modifier]
            new = g.add_node(n["type"], None, deepcopy(n["params"]), [n["pos"][0] + 220.0, n["pos"][1]])
            for k in ("net", "anim", "expr", "flags"):
                if n.get(k):
                    g.edit_node(new)[k] = deepcopy(n[k])
            _put_after(g, key, modifier, new)
            made.append(new)

        self._edit(f"duplicate {one['label']}", change)
        return {"object": key, "node": made[0], "type": one["type"], "label": one["label"]}

    def turn_modifier(self, object: str, modifier: str, on: bool) -> dict:
        """Turn a modifier off, so that it does nothing for now, or on again. One undo step."""
        key, one, _ = self._modifier(object, modifier)
        self._edit(f"turn {'on' if on else 'off'} {one['label']}", lambda g: g.set_flag(modifier, "bypass", not on))
        return self.object_modifiers(key)

    def remove_modifier(self, object: str, modifier: str) -> dict:
        """Remove a modifier (its node, from object_modifiers); the steps after it go on from the one before. What a Boolean worked
        with is an object of its own again. One undo step."""
        key, one, _ = self._modifier(object, modifier)

        def change(g: G.Graph) -> None:
            _take_out(g, key, modifier)
            g.remove_node(modifier)

        self._edit(f"remove {one['label']}", change)
        return {"object": key, "removed": modifier}


def _source(g: G.Graph, node: str) -> dict:
    """The wire into a modifier's first input."""
    return dict(next(e for e in g.links if e["to"] == node and e["in"] == g.type_of(node).inputs[0].name))


def _hand_on(g: G.Graph, key: str, old: str, new: str, out: str) -> None:
    """What came from ``old`` (its wires, its place as the object's last step, what the view shows) comes from ``new``."""
    from . import scene_objects as SO

    if SO.end_of(g.data, key) == old:
        SO.put(g.data, key, node=new)
    for e in [dict(e) for e in g.links if e["from"] == old]:
        g.disconnect(e["from"], e["out"], e["to"], e["in"])
        g.connect(new, out, e["to"], e["in"], e.get("mode"))
    if g.data.get("display") == old:
        g.data["display"] = new


def _take_out(g: G.Graph, key: str, node: str) -> None:
    """Take a step off its wires, healing the chain; the node stays."""
    back = _source(g, node)
    g.disconnect(back["from"], back["out"], node, back["in"])
    _hand_on(g, key, node, back["from"], back["out"])


def _put_after(g: G.Graph, key: str, node: str, new: str) -> None:
    out = g.type_of(new).outputs[0].name
    _hand_on(g, key, node, new, out)
    g.connect(node, g.type_of(node).outputs[0].name, new, g.type_of(new).inputs[0].name)


def _label(n: dict) -> str:
    """What the modifier is called: the Simple Deform's and the Filter's name says what they are set to."""
    if n["type"] == "field_simple_deform":
        return n["params"]["mode"].capitalize()
    if n["type"] == "field_boolean":
        return "Boolean"
    if n["type"] == "field_filter":
        return {"chamfer": "Bevel", "round": "Bevel", "smooth": "Smooth"}.get(n["params"]["filter"], "Filter")
    return next(m[0] for m in MODIFIERS.values() if m[1] == n["type"])
