# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit Bevel (docs/plans/live-cutter.md): point at a bevel or fillet that is already there and change its width, switch
it between round and flat, or take it away, as MESHmachine's Change Width and Unbevel do.

Every bevel is a live number on some node, so there is nothing to repair: the work is finding which one made the spot
under the mouse. ``find`` asks the field itself: the owner is the bevel without which the surface there moves."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .model import FieldError

FLAT = {"round": "flat", "flat": "round"}
HOLDERS = ("field_boolean", "field_box", "field_cylinder", "field_outline", "field_filter", "field_edge_bevel")
SEAMS = {"round": "round", "chamfer": "flat", "smooth": "smooth"}


@dataclass
class Bevel:
    """One bevel in the graph: the ``node`` that holds it, ``what`` it is in words, its ``width`` (m) and ``style``
    (round, flat or smooth). ``at`` tells ``values`` where on the node it is."""

    node: str
    what: str
    width: float
    style: str
    at: tuple


def upstream(graph: dict, node: str) -> list[str]:
    """Every node that feeds ``node``, itself first."""
    out, todo = [], [node]
    while todo:
        k = todo.pop(0)
        if k in out or k not in graph["nodes"]:
            continue
        out.append(k)
        todo += [lk["from"] for lk in graph["links"] if lk["to"] == k]
    return out


def bevels_of(graph: dict, node: str) -> list[Bevel]:
    """Every bevel and fillet on the nodes that feed ``node``."""
    out = []
    for k in upstream(graph, node):
        n = graph["nodes"][k]
        t, p = n["type"], n["params"]
        num = lambda name, p=p: float(p.get(name) or 0.0) if not isinstance(p.get(name), (dict, str)) else 0.0  # noqa: E731
        if t == "field_boolean" and p.get("seam") in SEAMS and num("radius") > 0:
            out.append(Bevel(k, "seam", num("radius"), SEAMS[p["seam"]], ("seam",)))
        elif t == "field_box" and num("corner_radius") > 0:
            out.append(Bevel(k, "every edge of the box", num("corner_radius"), p.get("corner_style", "round"),
                             ("size", "corner_radius", "corner_style")))
        elif t == "field_cylinder" and num("edge_radius") > 0:
            out.append(Bevel(k, "both rims of the cylinder", num("edge_radius"), p.get("edge_style", "round"),
                             ("size", "edge_radius", "edge_style")))
        elif t == "field_outline":
            for name, word in (("corner", "the cutter's corners"), ("cap", "the cutter's floor")):
                if num(name) > 0:
                    out.append(Bevel(k, word, num(name), p[f"{name}_style"], ("size", name, f"{name}_style")))
        elif t == "field_filter" and p["filter"] in ("fillet", "round", "chamfer", "chamfer_inside") and num("radius") > 0:
            where = "every inside corner" if p["filter"] in ("fillet", "chamfer_inside") else "every outside edge"
            out.append(Bevel(k, where, num("radius"), "flat" if "chamfer" in p["filter"] else "round", ("filter",)))
        elif t == "field_edge_bevel":
            for i, ed in enumerate(json.loads(p.get("edits") or "[]")):
                size, mode = _edit(ed)
                if size:
                    out.append(Bevel(k, "one edge", size, "flat" if mode == "chamfer" else "round", ("edit", i)))
    return out


def _edit(ed: dict) -> tuple[float, str]:
    for n in ed["nodes"].values():
        if n.get("kind") == "edge":
            return float(n["radius"]), n.get("mode", "round")
        if n.get("blend") in ("round", "chamfer"):
            return float(n["radius"]), n["blend"]
    return 0.0, "round"


def values(graph: dict, b: Bevel, width: float | None = None, style: str | None = None) -> dict:
    """The node's parameters with the bevel ``width`` wide (0 takes it away) and round or flat."""
    width = b.width if width is None else float(width)
    if style is not None and style not in FLAT:
        raise FieldError("style must be round or flat")
    p = graph["nodes"][b.node]["params"]
    if b.at[0] == "seam":
        if width <= 0:
            return {"seam": "sharp"}
        return {"radius": width, **({"seam": "chamfer" if style == "flat" else "round"} if style else {})}
    if b.at[0] == "size":
        _, size, how = b.at
        return {size: max(width, 0.0), **({how: style} if style else {})}
    if b.at[0] == "filter":
        inside = p["filter"] in ("fillet", "chamfer_inside")
        kind = {(True, "round"): "fillet", (True, "flat"): "chamfer_inside", (False, "round"): "round",
                (False, "flat"): "chamfer"}  # fmt: skip
        return {"radius": max(width, 0.0), **({"filter": kind[inside, style]} if style else {})}
    edits = json.loads(p["edits"])
    i = b.at[1]
    if width <= 0:
        del edits[i]
        return {"edits": json.dumps(edits)}
    scale = width / b.width
    for n in edits[i]["nodes"].values():
        if n.get("kind") == "edge" or n.get("blend") in ("round", "chamfer"):
            n["radius"] = width
            if style:
                n["mode" if n["kind"] == "edge" else "blend"] = "chamfer" if style == "flat" else "round"
        elif n.get("kind") == "box":  # the box along the edge that holds a frozen sliver: as wide as before, in bevels
            n["size"] = [n["size"][0], *(float(v) * scale for v in n["size"][1:])]
    return {"edits": json.dumps(edits)}


def at_frame(graph: dict, node: str, frame: float, fps: float) -> dict:
    """The graph with the bevels that feed ``node`` as wide as they are at ``frame``, free of keyframes and expressions,
    so a trial copy can set them."""
    from ..core.nodegraph import Graph

    g = {**graph, "nodes": dict(graph["nodes"])}
    for k in upstream(graph, node):
        n = graph["nodes"][k]
        if n["type"] in HOLDERS and (n.get("anim") or n.get("expr")):
            still = {key: v for key, v in n.items() if key not in ("anim", "expr", "curves")}
            g["nodes"][k] = {**still, "params": copy.deepcopy(Graph(graph).params_at(k, frame, fps))}
    return g


def write(g, node: str, new: dict, frame: float = 0.0, fps: float = 24.0) -> None:
    """Set what ``values`` answered on the graph ``g`` (a ``Graph``): a keyed width gets a key at ``frame``, and a node
    from an older scene, which could only be round, takes its new version first."""
    known = g.type_of(node).params
    if any(k not in known or (known[k].choices and v not in known[k].choices) for k, v in new.items()):
        g.upgrade_node(node)
    g.set_values_at(node, new, frame, fps)


def find(graph: dict, node: str, cook: Callable[[dict], Any], p) -> Bevel:
    """The bevel that made the surface of ``node``'s field at the point ``p``. ``cook`` gives the field of a graph."""
    every = bevels_of(graph, node)
    if not every:
        raise FieldError("nothing on this part is bevelled yet: the Bevel tool makes one")
    p = np.asarray(p, np.float64).reshape(1, 3)

    def without(gone: list[Bevel]) -> float:
        g = {**graph, "nodes": dict(graph["nodes"])}
        for b in sorted(gone, key=lambda b: b.at[1] if b.at[0] == "edit" else 0, reverse=True):
            g["nodes"][b.node] = copy.deepcopy(g["nodes"][b.node])
            g["nodes"][b.node]["params"].update(values(g, b, 0.0))
        f = cook(g)
        return float(f.distance(p)[0]) if f is not None else 0.0

    # filters bake the whole part, so they are set aside while the quick ones are tried
    slow = [b for b in every if b.at[0] == "filter"]
    quick = [b for b in every if b.at[0] != "filter"]
    now = without(slow)
    moves = [(abs(without([*slow, b]) - now), b) for b in quick]
    if slow:
        f = cook(graph)
        real = float(f.distance(p)[0])
        moves += [(abs(real - without([b])) if len(slow) > 1 else abs(real - now), b) for b in slow]
    far, best = max(moves, key=lambda m: m[0])
    if far < max(1e-6, 1e-3 * best.width):
        raise FieldError("no bevel there: point at the rounded or flat strip itself")
    return best


__all__ = ["Bevel", "at_frame", "bevels_of", "find", "values", "write"]
