# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for ready effects: list_effects and create_effect (docs/EFFECTS.md)."""

from __future__ import annotations

from typing import Any

from . import nets as N
from . import nodegraph as G
from . import validate as V

EFFECT_COMMANDS = ("list_effects", "create_effect")
EFFECT_READS = ("list_effects",)


class EffectCommands:
    """Mixed into Engine (core/commands.py)."""

    scene: Any
    _edit: Any

    def list_effects(self) -> dict:
        """The ready effects create_effect can add: {kind: {label, help}}."""
        from .effect_presets import EFFECTS

        return {k: {"label": e.label, "help": e.help} for k, e in EFFECTS.items()}

    def create_effect(self, kind: str, name: str | None = None, position: list | None = None, size: float = 1.0) -> dict:
        """Add a ready effect (see list_effects): a subnet of ordinary nodes with its main settings on it, drawn in the
        viewport and in renders. ``position`` [m] is where it stands, ``size`` scales it (1: a metre or two). Change its
        settings with set_node_param on the nodes ``params`` names. One undo step."""
        from .commands import CommandError, _check
        from .effect_presets import EFFECTS, recipe

        _check(V.check_choice, kind, tuple(EFFECTS), "effect")
        if name is not None:
            _check(V.check_name, name)
        pos = [0.0, 0.0, 0.0] if position is None else position
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            raise CommandError("position is [x, y, z]")
        for v in pos:
            _check(V.check_number, v, "position", -1e5, 1e5)
        _check(V.check_number, size, "size", 1e-3, 1e4)
        r = recipe(kind, pos, size)
        got = add_recipe(self, r, name or kind, EFFECTS[kind].label)
        return {**got, "kind": kind}


def add_recipe(engine: Any, r: Any, base: str, label: str) -> dict:
    """Add a recipe (effect_presets.py) as a subnet named after ``base``, in one undo step."""
    from .commands import CommandError

    if "." in base:
        raise CommandError(f"the name {base!r} has a dot in it, which parts a node from its setting; leave it out")
    made: dict[str, str] = {}
    data = engine.scene.graph
    taken = set(data["nodes"]) | set(N.nets(data)) | set(engine.scene.object_names())
    n, sid = 2, base
    while sid in taken:
        sid, n = f"{base}_{n}", n + 1

    def change(g: G.Graph) -> None:
        xs = [v["pos"] for k, v in g.nodes.items() if N.KEY not in v]
        at = [0.0, max((p[1] for p in xs), default=-110.0) + 110.0]
        rec = N.editable(g)
        rec[sid] = {"label": label, "pos": at, "params": []}
        for key, type_, params, _expr in r.nodes:
            made[key] = g.add_node(type_, g.unique_id(f"{sid}_{key}"), params)
            g.edit_node(made[key])[N.KEY] = sid
        for a, out, b, inp in r.links:
            g.connect(made[a], out, made[b], inp)
        for key, _t, _p, expr in r.nodes:
            for channel, text in expr.items():
                g.set_expression(made[key], channel, text.format_map(made))
        _lay_out(g, list(made.values()))
        for target, title, *group in r.sliders:
            key, _, p = target.partition(".")
            rec[sid]["params"].append(N.promotion(rec[sid], f"{made[key]}.{p}", None, title, group[0] if group else None, title))

    engine._edit(f"add {label.lower()}", change)
    return {"net": sid, "nodes": made, "params": {i["name"]: i["target"] for i in N.nets(engine.scene.graph)[sid]["params"]}}


def _lay_out(g: G.Graph, ids: list[str]) -> None:
    """Columns by how far along the wires a node is."""
    mine, ups = set(ids), {k: [] for k in ids}
    for e in g.links:
        if e["from"] in mine and e["to"] in mine:
            ups[e["to"]].append(e["from"])
    col: dict[str, int] = {}

    def depth(k: str) -> int:
        if k not in col:
            col[k] = 0
            col[k] = 1 + max((depth(u) for u in ups[k]), default=-1)
        return col[k]

    rows: dict[int, int] = {}
    for k in ids:
        c = depth(k)
        g.edit_node(k)["pos"] = [150.0 * c, 70.0 * rows.get(c, 0)]
        rows[c] = rows.get(c, 0) + 1
