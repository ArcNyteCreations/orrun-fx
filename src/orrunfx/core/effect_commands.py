# SPDX-License-Identifier: GPL-3.0-or-later
"""Commands for ready effects: list_effects and create_effect (docs/EFFECTS.md)."""

from __future__ import annotations

from typing import Any

from . import nets as N
from . import nodegraph as G
from . import progress
from . import validate as V

EFFECT_COMMANDS = ("list_effects", "create_effect", "effect_at_hits", "find_hits")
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


    def _look_for_hits(self, of: str, against: str, seconds: float, least_speed: float, again: float) -> list:
        from . import hits as H
        from .commands import CommandError, _check

        spec = G.NODE_TYPES["hits"].params
        for k, v in (("of", of), ("against", against), ("seconds", seconds), ("least_speed", least_speed), ("again", again)):
            _check(spec[k].check, k, v)
        try:
            with progress.Steps(["Playing the shot", "Looking for hits"]) as steps:  # named, so the window offers Cancel
                steps.next()
                things = H.play(self.scene, max(2, round(float(seconds) * float(self.scene.settings.fps))), (of, against))
                if not things:
                    raise ValueError("nothing in the scene moves and is solid; name a mesh or field node, or add a box, a breakable or a character")
                steps.next()
                return H.find(things, float(self.scene.settings.fps), of, against, float(least_speed), float(again))
        except (ValueError, G.GraphError) as e:
            raise CommandError(str(e)) from None

    def find_hits(self, node: str) -> dict:
        """Look for the hits of a Hits node again, after the shot has changed: plays the shot (a private copy) with the node's own
        settings and keeps every hit's frame, place, normal and speed on it. One undo step."""
        from . import hits as H
        from .commands import CommandError

        n = self.scene.graph["nodes"].get(node)
        if n is None or n["type"] != "hits":
            raise CommandError(f"{node!r} is not a Hits node")
        p = {**G.NODE_TYPES["hits"].defaults, **n["params"]}
        found = self._look_for_hits(p["of"], p["against"], p["seconds"], p["least_speed"], p["again"])
        self._edit(f"find hits of {node}", lambda g: g.set_param(node, "found", H.to_text(found)))
        return {"node": node, "hits": _told(found)}

    def effect_at_hits(self, kind: str = "sparks", of: str = "", against: str = "", seconds: float = 3.0, least_speed: float = 2.0,
                       again: float = 0.15, name: str = "", most: int = 8) -> dict:
        """Sparks, dust or an explosion where and when things hit each other, as a sword on a shield or a stone on the ground. Plays the
        shot (a private copy) for ``seconds`` and finds each hit between solid things: boxes, breakables, characters, the ground, and any
        mesh or field node you name. of: only hits of this object, against: only hits on that one ("ground" too); empty is any.
        least_speed [m/s] straight into the surface leaves softer touches out. sparks: a subnet with a Hits node; dust and explosion: a
        Gas Source at each of the ``most`` hardest hits, from its frame on. After the shot changes: find_hits, or make them again."""
        from . import hits as H
        from .commands import CommandError, _check
        from .effect_presets import sparks_at_hits

        _check(V.check_choice, kind, ("sparks", "dust", "explosion"), "effect")
        if name:
            _check(V.check_name, name)
        if isinstance(most, bool) or not isinstance(most, int) or not 1 <= most <= 64:
            raise CommandError("most is a whole number from 1 to 64")
        found = self._look_for_hits(of, against, seconds, least_speed, again)
        if not found:
            raise CommandError(f"nothing hits anything at {least_speed:g} m/s or faster in the first {seconds:g} seconds")
        if kind == "sparks":
            own = {"of": of, "against": against, "seconds": float(seconds), "least_speed": float(least_speed), "again": float(again)}
            got = add_recipe(self, sparks_at_hits(H.to_text(found), own, 1.0), name or "sparks", "Sparks at hits")
        else:
            got = self._gas_at_hits(kind, sorted(found, key=lambda h: -h.speed)[:most], name or kind)
        return {**got, "kind": kind, "hits": _told(found)}

    def _gas_at_hits(self, kind: str, found: list, base: str) -> dict:
        import numpy as np

        from ..scene.scene import GasSource
        from .commands import _check

        engine: Any = self
        spec = G.NODE_TYPES["gas_source"].params
        fps = float(self.scene.settings.fps)
        made, lo, hi, small = [], np.full(3, np.inf), np.full(3, -np.inf), np.inf
        for i, h in enumerate(sorted(found, key=lambda h: h.frame)):
            # as wide as a hit at that speed throws dust: a hand's width at walking speed, half a metre from a fast one
            r = float(np.clip(0.05 * h.speed ** 0.7, 0.04, 0.6))
            start = int(np.ceil(h.frame - 1e-6))
            s = GasSource("", center=tuple(np.add(h.at, np.multiply(h.normal, 0.5 * r)).tolist()), size=(r, r, r), start=start, noise=0.6, noise_size=0.5 * r,
                          velocity=tuple(np.multiply(h.normal, 0.35 * h.speed).tolist()))
            if kind == "dust":
                s.density, s.temperature, s.push_out, s.end = 1.2, 4.0, 0.25 * h.speed, start + max(2, round(0.12 * fps))
            else:
                s.density, s.temperature, s.fuel, s.push_out, s.end = 0.3, 1500.0, 2.5, 3.0, start + max(2, round(0.1 * fps))
            params = {k: getattr(s, k) for k in spec}
            for k, v in params.items():
                _check(spec[k].check, k, v)
            made.append(params)
            room = (4.0 if kind == "dust" else 8.0) * r + 0.3 * h.speed * (0.5 if kind == "dust" else 1.0)
            lo, hi, small = np.minimum(lo, np.array(h.at) - room), np.maximum(hi, np.array(h.at) + [room, room, 1.6 * room]), min(small, r)
        lo[2] = max(lo[2], min(0.0, min(h.at[2] for h in found)))
        dom = {"lo": lo.tolist(), "hi": hi.tolist(), "voxel_size": float(np.clip(small / 4.0, 0.01, 1.0))}
        names, taken = [], {*self.scene.object_names(), *self.scene.graph["nodes"]}
        for i in range(len(made)):
            k = i + 1
            while f"{base}_{k}" in taken:
                k += 1
            taken.add(f"{base}_{k}")
            names.append(f"{base}_{k}")
        new = "" if self.scene.gas_domains else engine._library_name("gas_domain")

        def change(g: G.Graph) -> None:
            solver = engine._ensure_solver(g, "gas")
            for n, params in zip(names, made, strict=True):
                g.add_node("gas_source", n, params)
                g.connect(n, "objects", solver, "objects")
            if new:
                g.add_node("gas_domain", new, dom)
                g.connect(new, "objects", solver, "objects")

        self._edit(f"{kind} where things hit", change)
        d = self.scene.gas_domains[0]
        out = [n for n, q in zip(names, made, strict=True) if not new and np.any((np.array(q["center"]) < d.lo) | (np.array(q["center"]) > d.hi))]
        return {"sources": names, "domain": d.name, "notes": [f"{', '.join(out)}: outside the Gas Domain {d.name!r}; make it larger"] if out else []}


def _told(found: list) -> list[dict]:
    return [{"frame": round(h.frame, 2), "at": [round(x, 4) for x in h.at], "speed": round(h.speed, 2), "a": h.a, "b": h.b} for h in found]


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
