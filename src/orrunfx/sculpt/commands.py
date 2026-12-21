# SPDX-License-Identifier: GPL-3.0-or-later
"""Sculpt mode commands (M3, MCP group ``sculpt``): add a stroke to a Sculpt Layer, list and change the layer stack,
read a body's joints, tissues and corrective angles. Stage's Sculpt mode calls the same commands, so an agent can
sculpt and undo the same way. Each stroke is one undo step.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from .brushes import Stroke, StrokeError
from .layer import TARGETS

SCULPT_COMMANDS = ("sculpt_stroke", "sculpt_layers", "sculpt_layer_add", "sculpt_layer_set", "sculpt_body")
SCULPT_READS = ("sculpt_layers", "sculpt_body")
LAYER_SETTINGS = ("opacity", "tissue", "driver", "cell", "name")


def _err(msg: str):
    from ..core.commands import CommandError

    return CommandError(msg)


class SculptCommands:
    """Sculpt mode's commands; mixed into the Engine (core/commands.py)."""

    if TYPE_CHECKING:
        scene: Any
        _gens: dict

        def field(self, node: str, frame: float = 0.0, graph: dict | None = None) -> Any: ...
        def _edit(self, label: str, change: Callable) -> Any: ...
        def _prune_gens(self) -> None: ...

    # -- reading ----------------------------------------------------------------------------------------------------
    def _node(self, node: str) -> dict:
        g = self.scene.graph
        if node not in g["nodes"]:
            raise _err(f"no node {node!r}")
        return g["nodes"][node]

    def _upstream(self, node: str) -> str | None:
        for lk in self.scene.graph.get("links", []):
            if lk["to"] == node and lk["in"] == "field":
                return lk["from"]
        return None

    def _stack(self, node: str) -> list[str]:
        """The Sculpt Layer nodes ending at ``node`` (the layer stack), first to last."""
        out = []
        cur: str | None = node
        while cur is not None and self.scene.graph["nodes"].get(cur, {}).get("type") == "sculpt_layer":
            out.append(cur)
            cur = self._upstream(cur)
        return out[::-1]

    def sculpt_layers(self, node: str) -> dict:
        """The layer stack ending at ``node``: each layer's name, tissue, opacity, driver, stroke count, keys, and
        the field under the stack (``base``)."""
        self._node(node)
        stack = self._stack(node)
        base = self._upstream(stack[0]) if stack else node
        rows = []
        for n in stack:
            p = self.scene.graph["nodes"][n]["params"]
            strokes = json.loads(p.get("strokes") or "[]")
            keys = sorted({s["key"] for s in strokes if s.get("key") is not None})
            rows.append({"name": n, "tissue": p.get("tissue", "surface"), "opacity": p.get("opacity", 1.0),
                         "driver": p.get("driver", ""), "strokes": len(strokes), "keys": keys,
                         "bypass": bool(self.scene.graph["nodes"][n].get("bypass", False))})  # fmt: skip
        return {"base": base, "layers": rows}

    def sculpt_body(self, node: str) -> dict:
        """What Sculpt mode needs to know about the body ``node`` outputs: joints, muscles, the pose's joint angles,
        and whether it is a body at all (a plain field sculpts on its surface only)."""
        from ..core.sculpt_nodes import body_of
        from .body import joint_angle

        f = self.field(node)
        if f is None:
            raise _err(f"{node!r} does not output a field")
        b = body_of(f)
        if b is None:
            return {"body": False, "tissues": ["surface"]}
        st = b.state
        return {"body": True, "tissues": list(TARGETS[1:]), "joints": list(st.ch.skeleton.joints),
                "muscles": list(st.muscle_names), "angles": {j: joint_angle(st, j) for j in st.pose},
                "lengths": st.lengths}  # fmt: skip

    # -- changing ---------------------------------------------------------------------------------------------------
    def sculpt_layer_add(self, node: str, tissue: str = "surface", name: str = "") -> dict:
        """Start a new Sculpt Layer after ``node`` (the display moves to it). ``tissue``: where its strokes land
        on a Character Body (surface, bone, muscle, fat, skin, detail)."""
        if tissue not in TARGETS:
            raise _err(f"tissue must be one of {', '.join(TARGETS)}")
        self._node(node)
        if self.field(node) is None:
            raise _err(f"{node!r} does not output a field: sculpt a field node")
        out = {}

        def change(g):
            from ..fields.commands import _insert_after

            nid = g.add_node("sculpt_layer", g.unique_id(name or f"{node}_sculpt", numbered=not name), {})
            g.set_param(nid, "tissue", tissue)
            _insert_after(g, node, nid, "field")
            out["layer"] = nid

        self._edit(f"Sculpt layer ({tissue})", change)
        return out

    def sculpt_layer_set(self, layer: str, **settings) -> dict:
        """Change a layer: ``opacity`` (-2..2), ``tissue``, ``driver`` (a joint whose angle blends in its keyed
        strokes), ``cell`` (metres, 0 automatic)."""
        n = self._node(layer)
        if n["type"] != "sculpt_layer":
            raise _err(f"{layer!r} is not a Sculpt Layer node")
        extra = set(settings) - set(LAYER_SETTINGS)
        if extra:
            raise _err(f"unknown settings {sorted(extra)}; a layer takes {', '.join(LAYER_SETTINGS)}")
        settings.pop("name", None)

        def change(g):
            for k, v in settings.items():
                g.set_param(layer, k, v)
            if {"tissue", "cell"} & set(settings):  # the stored bricks were made on the old tissue or cell
                g.set_param(layer, "gens", "")

        self._edit("Sculpt layer settings", change)
        return {"layer": layer, **settings}

    def sculpt_stroke(self, node: str, stroke: dict, layer: str | None = None, tissue: str | None = None,
                      driver: str | None = None, new_layer: bool = False) -> dict:
        """Add one stroke to a Sculpt Layer: ``stroke`` is {brush, radius, strength, dabs: [[x, y, z, pressure],
        ...] in world space as the view shows the field now, invert, falloff, symmetry ("x"), radial, stamp, height,
        cavity, ...} (docs/SCULPT_MODE.md). It goes into ``layer``, or into ``node`` when that is a Sculpt Layer, or
        into a new layer after ``node`` (with ``tissue`` and ``driver``; ``new_layer`` asks for one even when ``node`` is a
        Sculpt Layer). On a Character Body the dabs are moved back into the
        layer's rest frames, so the stroke stays where it was made when the body is posed again; a layer with a
        driver joint records the joint's angle now as the stroke's key (a pose corrective)."""
        plan = self._stroke_plan(node, stroke, layer, tissue, driver, new_layer)
        gens_text = self._stroke_gens(plan["target"] or node, plan["f"], plan["body"], plan["p"],
                                      plan["frames_text"], plan["text"])  # fmt: skip
        change, out = self._stroke_change(node, plan, gens_text)
        try:
            self._edit(f"Sculpt: {plan['brush'].replace('_', ' ')}", change)
        except Exception:
            self._prune_gens()  # a refused stroke: its generations are held by nothing
            raise
        return {**out, "strokes": plan["count"], "key": plan["data"].get("key")}

    def _sculpt_preview(self, node: str, stroke: dict, layer: str | None = None, tissue: str | None = None,
                        driver: str | None = None, new_layer: bool = False) -> tuple[dict, str, dict]:
        """The graph as it would be with ``stroke`` added (sculpt_stroke's arguments), for the view to show a
        stroke while it is drawn: (graph data, the node to show, the plan for _sculpt_dirty). Nothing is cooked into the scene or undo; the
        layer replays only this stroke (the state before it is remembered, layer.cook), so the last preview of a
        stroke is the same cook the finished stroke makes. Not a tool (the app calls it off the UI thread)."""
        from ..core import nodegraph as G

        plan = self._stroke_plan(node, stroke, layer, tissue, driver, new_layer)
        g = G.Graph.fork(self.scene.graph)
        change, out = self._stroke_change(node, plan, None)
        change(g)
        shown = g.data.get("display") or out["layer"] or node
        return g.data, shown, plan

    def _stroke_plan(self, node, stroke, layer, tissue, driver, new_layer) -> dict:
        """sculpt_stroke's checks and data: the target layer, its params, the field under it and the new strokes
        text (dabs moved into the layer's rest frames on a body)."""
        from ..core.sculpt_nodes import body_of
        from .body import Frames, joint_angle

        try:
            st = Stroke.from_dict(stroke)
        except StrokeError as e:
            raise _err(str(e)) from None
        if not len(st.dabs):
            raise _err("a stroke needs at least one dab")
        self._node(node)
        is_layer = self.scene.graph["nodes"][node]["type"] == "sculpt_layer"
        target = layer or (node if is_layer and not new_layer else None)
        if tissue is not None and tissue not in TARGETS:
            raise _err(f"tissue must be one of {', '.join(TARGETS)}")
        if target is None:  # a new layer after node: made in the same undo step as its first stroke
            p = {"tissue": tissue or "surface", "frames": "", "strokes": "[]", "driver": driver or ""}
            under = node
        else:
            n = self._node(target)
            if n["type"] != "sculpt_layer":
                raise _err(f"{target!r} is not a Sculpt Layer node")
            p = n["params"]
            under = self._upstream(target)
        f = self.field(under) if under else None
        if f is None:
            raise _err(f"there is no field under {target or node!r} to sculpt")
        body = body_of(f)
        data = st.to_dict()
        frames_text = p.get("frames", "")
        if body is not None:
            state = body.state
            tissue_now = p.get("tissue", "surface")
            tissue_now = "skin" if tissue_now == "surface" else tissue_now
            frames = Frames.from_dict(json.loads(frames_text)) if frames_text else Frames.capture(state, tissue_now)
            if not frames_text:
                frames_text = json.dumps(frames.to_dict(), separators=(",", ":"))
            if not frames.identity(state):
                q = frames.map(state, st.dabs[:, :3], to_rest=True)
                data["dabs"] = [[round(float(v), 6) for v in row] + [round(float(pr), 3)]
                                for row, pr in zip(q, st.dabs[:, 3], strict=True)]  # fmt: skip
            drv = p.get("driver", "")
            if drv:
                ang = joint_angle(state, drv)
                if ang > 1.0:
                    data["key"] = round(ang, 2)
        strokes = json.loads(p.get("strokes") or "[]")
        strokes.append(data)
        return {"target": target, "p": p, "f": f, "body": body, "data": data, "frames_text": frames_text,
                "text": json.dumps(strokes, separators=(",", ":")), "count": len(strokes), "brush": st.brush}

    @staticmethod
    def _stroke_change(node: str, plan: dict, gens_text: str | None):
        """The graph change that adds a planned stroke (``gens_text`` None: the stored bricks are left as they
        are; they no longer match the strokes, so the layer replays). Returns (change, out)."""
        target, p, text, frames_text = plan["target"], plan["p"], plan["text"], plan["frames_text"]
        out = {"layer": target}

        def change(g):
            nid = target
            if nid is None:
                from ..fields.commands import _insert_after

                nid = g.add_node("sculpt_layer", g.unique_id(f"{node}_sculpt", numbered=True), {})
                g.set_param(nid, "tissue", p["tissue"])
                if p["driver"]:
                    g.set_param(nid, "driver", p["driver"])
                _insert_after(g, node, nid, "field")
                out["layer"] = nid
            g.set_param(nid, "strokes", text)
            if frames_text != p.get("frames", ""):
                g.set_param(nid, "frames", frames_text)
            if gens_text is not None:
                g.set_param(nid, "gens", gens_text)

        return change, out

    def _stroke_gens(self, who: str, f, body, p: dict, frames_text: str, text: str) -> str:
        """Replay the layer with its new stroke (only the new stroke: the state before it is remembered; a live
        stroke the view already made is remembered whole) and hold its brick generations, so the undo step and the
        saved scene keep them. Returns the node's new ``gens`` parameter."""
        from ..unified.gen import remember
        from . import layer as LY

        spec, key, cell, state = self._stroke_state(who, f, body, p, frames_text, text)
        for g in state.all_gens():
            self._gens.setdefault(g.hash(), g)
            remember(g)
        return LY.stored_text(spec, key, cell, state)

    def _stroke_state(self, who: str, f, body, p: dict, frames_text: str, text: str):
        """The layer's state (LayerGens) with strokes ``text``: (spec, base key, cell, state)."""
        from ..core.sculpt_nodes import body_state, plain_state
        from . import layer as LY

        pp = {"tissue": p.get("tissue", "surface"), "cell": p.get("cell", 0.0), "frames": frames_text,
              "gens": p.get("gens", "")}  # fmt: skip
        try:
            spec = LY.parse(text)
            if body is None:
                state, key, cell = plain_state(f, pp, spec)
            else:
                state, key, cell, _fr, _t = body_state(who, body, pp, spec)
        except (StrokeError, ValueError) as e:
            raise _err(str(e)) from None
        return spec, key, cell, state

    def _sculpt_dirty(self, node: str, plan: dict, before) -> tuple[object, Any]:
        """After a preview cooked: the layer's brick generation for the stroke's key and the bricks (Morton keys,
        level 0) that differ from ``before`` (a generation of the same layer, or None: all of them). This is the
        dirty list a viewport that uploads bricks itself takes (generation + dirty keys)."""
        from .gens import _core

        *_, state = self._stroke_state(plan["target"] or node, plan["f"], plan["body"], plan["p"],
                                       plan["frames_text"], plan["text"])  # fmt: skip
        work = state.work(plan["data"].get("key"))
        if before is None:
            return work, None
        return work, _core().sculpt_changed(work, before)


def dab_positions(points: np.ndarray, radius: float, spacing: float = 0.1) -> np.ndarray:
    """Even dabs along a stroke's path: one every ``spacing`` radii (Blender's spacing, as a fraction)."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    if len(p) < 2:
        return p
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    step = max(radius * max(spacing, 0.01), 1e-9)
    t = np.arange(0.0, s[-1] + 1e-12, step)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(3)], 1)


def stabilize(points: np.ndarray, rope: float) -> np.ndarray:
    """Lazy mouse: the stroke follows the pointer on a rope ``rope`` metres long, so hand jitter shorter than the
    rope never reaches the surface and corners round off (Blender's stabilize stroke). 0 = off."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    if rope <= 0 or len(p) < 2:
        return p
    out = [p[0]]
    cur = p[0].copy()
    for q in p[1:]:
        d = q - cur
        n = float(np.linalg.norm(d))
        if n > rope:
            cur = cur + d * (1.0 - rope / n)
            out.append(cur.copy())
    if len(out) == 1:
        out.append(cur.copy())
    return np.asarray(out)


def jitter(dabs: np.ndarray, radius: float, amount: float, seed: int = 0) -> np.ndarray:
    """Dabs moved at random by up to ``amount`` radii across the stroke (the same every replay: seeded)."""
    d = np.asarray(dabs, np.float64).reshape(-1, 3)
    if amount <= 0 or len(d) == 0:
        return d
    rng = np.random.default_rng(seed)
    off = rng.uniform(-1.0, 1.0, d.shape)
    if len(d) > 1:  # only across the stroke: take out the part along it
        t = np.gradient(d, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        off -= (off * t).sum(1, keepdims=True) * t
    return d + off * (amount * radius)

