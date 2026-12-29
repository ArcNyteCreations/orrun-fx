# SPDX-License-Identifier: GPL-3.0-or-later
"""What an object's small settings (scene/object_props.py) do to a picture: hidden in renders or in the view, which rays see it,
holdout, shadow catcher, light linking, its own motion blur, and frames it holds. A scene that sets none renders as it would
without this module."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

RAYS = {"ray_camera": "camera", "ray_diffuse": "diffuse", "ray_glossy": "glossy", "ray_transmission": "transmission", "ray_volume": "volume",
        "ray_shadow": "shadow", "holdout": "holdout", "shadow_catcher": "catcher"}  # fmt: skip
LIGHTS = {"lit_by": "lights", "shadows_from": "shadows"}
MOST_LINKED = 31  # lamps that light linking can tell apart


def props(scene) -> dict:
    """{object: its changed settings}."""
    return dict((getattr(scene, "graph", None) or {}).get("props") or {})


def gone(scene, view: bool) -> frozenset:
    """The objects left out of a render, or of the ``view``: by their own switch or by their groups."""
    from ..core import groups

    key = "show_viewport" if view else "show_render"
    return frozenset(n for n, p in props(scene).items() if p.get(key) is False) | groups.off(getattr(scene, "graph", None), "view" if view else "render")


def owner(name: str, known) -> str:
    """Which of the objects ``known`` a drawn thing belongs to: "shirt.front" to "shirt", an ocean's foam to the ocean."""
    from ..solvers.liquid import body_of
    from ..solvers.weather import owner as weather

    name = weather(body_of(name))
    while name not in known and "." in name:
        name = name.rsplit(".", 1)[0]
    return name


def names(text: str) -> tuple[bool, list[str]]:
    """(leave these out, names) of "key, fill" or "not rim"."""
    out = text.strip()
    without = out.lower().startswith("not ")
    return without, [x.strip() for x in (out[4:] if without else out).split(",") if x.strip()]


def _mask(b, text: str) -> int:
    """The lamps of a list as bits; each lamp named by any list gets a number of its own."""
    without, wanted = names(text)
    if not wanted:
        return -1
    bits = 0
    for w in wanted:
        found = [la for la in b.sc.lamps if la.name == w]
        if not found:
            b.notes.append(f"light linking: there is no lamp named {w!r}")
        for la in found:
            if la.link < 0:
                k = 1 + max((x.link for x in b.sc.lamps), default=-1)
                if k >= MOST_LINKED:
                    b.notes.append(f"light linking tells at most {MOST_LINKED} lamps apart: {w} lights everything")
                    continue
                la.link = k
            bits |= 1 << la.link
    return ~bits if without else bits


def seen(b, p: dict):
    """The renderer's Visibility for these settings (an object's, or those a look carries), or None when they are all plain."""
    from orrunrender.controls import Visibility

    kw: dict[str, Any] = {v: bool(p[k]) for k, v in RAYS.items() if k in p}
    kw |= {v: _mask(b, p[k]) for k, v in LIGHTS.items() if p.get(k)}
    out = Visibility(**kw)
    return None if out == Visibility() else out


def both(a, c):
    """What two sets say together: a ray has to be let through by each."""
    if a is None or c is None:
        return a or c
    from orrunrender.controls import Visibility

    rays = {k: getattr(a, k) and getattr(c, k) for k in ("camera", "diffuse", "glossy", "transmission", "volume", "shadow")}
    return Visibility(**rays, holdout=a.holdout or c.holdout, catcher=a.catcher or c.catcher, lights=a.lights & c.lights, shadows=a.shadows & c.shadows)


def apply(b) -> None:
    """Puts the objects' settings on what was built (``b``: orrun._Builder). An object with settings gets materials of its own, so
    another one with the same material keeps its look."""
    from ..core import scene_objects as SO

    known, graph = props(b.shot.scene), getattr(b.shot.scene, "graph", None) or {}
    nodes = graph.get("nodes") or {}

    def whose(name: str) -> str:
        """The object with settings that drew ``name``; a shape is drawn by the name of the step that is shown."""
        who = owner(name, known)
        if who not in known and (step := owner(name, nodes)) in nodes:
            who = SO.of_node(graph, step) or who
        return who

    vis = {n: s for n, p in known.items() if (s := seen(b, p)) is not None}
    own: dict[tuple, int] = {}
    for item in (*b.sc.meshes, *b.sc.fields):
        who = whose(item.name)
        if item.material in b.looks:
            b.owners[item.material] = who if who in known else item.name.split(".")[0]
        if who not in vis:
            continue
        k = own.get((item.material, who))
        if k is None:
            b.sc.materials.append(replace(b.sc.materials[item.material], seen=vis[who]))
            k = own[(item.material, who)] = len(b.sc.materials) - 1
            if item.material in b.looks:
                b.looks[k] = b.looks[item.material]
                b.owners[k] = who
        item.material = k
    for st in b.sc.strands:
        st.seen = vis.get(owner(st.name, known))
    loose = [n for n in vis if any(owner(getattr(g, "name", "") or "", known) == n for g in b.sc.glows)]
    if loose:
        b.notes.append(f"{', '.join(loose)}: loose grains and points are always seen by every ray")


def still(scene) -> frozenset:
    """Objects that motion blur leaves sharp: those that say so, and those drawn on held frames."""
    return frozenset(n for n, p in props(scene).items() if p.get("motion_blur") is False or p.get("held_frames", 1) > 1)


# -- held frames ---------------------------------------------------------------------------------------------------------------
def held_frames(scene, frame: int) -> dict[str, int]:
    """{object: the earlier frame it still shows at ``frame``}."""
    from ..core.anime_nodes import held

    out = {}
    for n, p in props(scene).items():
        step = int(p.get("held_frames", 1))
        if step > 1:
            f = max(int(held(frame, step, int(p.get("held_from", 0)))), 0)
            if f < frame:
                out[n] = f
    return out


BY_NAME = ("characters", "cloth", "hair", "sheets", "mpm", "mpm_surfaces", "mpm_grains", "liquid_surfaces", "seas", "thermal")


def hold(snap, scene, at):
    """``snap`` with every object on held frames as it was at the frame it holds; ``at(frame)`` gives that frame's snapshot, or
    None where there is none (the object then moves on)."""
    if snap is None or not (want := held_frames(scene, int(snap.frame))):
        return snap
    known, new = props(scene), {}
    for name, f in want.items():
        old = at(f)
        if old is None:
            continue
        for k in BY_NAME:
            now, was = new.get(k, getattr(snap, k, None)), getattr(old, k, None) or {}
            if not now:
                continue
            mine = {x: was[x] for x in now if x in was and owner(x.split(":", 1)[-1], known) == name}
            if mine:
                new[k] = {**now, **mine}
        if flows := new.get("flows", getattr(snap, "flows", None)):  # held still: no blur of its own
            new["flows"] = {k: c for k, c in flows.items() if owner(k, known) != name}
        rows = _bodies(scene, name)
        now = new.get("bodies", snap.bodies)
        if rows and now is not None and old.bodies is not None and len(old.bodies) == len(now):
            now = now.copy()
            now[rows] = old.bodies[rows]
            new["bodies"] = now
        if any(x.name == name and x.hot for x in getattr(scene, "liquid_bodies", ())) and old.points is not None:
            new |= {"points": old.points, "temps": old.temps, "points_size": old.points_size}
    return replace(snap, **new) if new else snap


def _bodies(scene, name: str) -> list[int]:
    """The rows of a snapshot's rigid bodies that are this object's (render/orrun.py _boxes and _pieces read them so)."""
    boxes = list(getattr(scene, "rigid_boxes", ()))
    out: list[int] = [i for i, x in enumerate(boxes) if x.name == name]
    brk = [x for x in getattr(scene, "breakables", ()) if x.solver == "rigid"]
    if any(x.name == name for x in brk):
        from ..destruction.build import break_up

        first = sum(1 for x in boxes if x.solver == "rigid")
        for x in brk:
            n = len(break_up(x).pieces)
            if x.name == name:
                out += range(first, first + n)
            first += n
    return out


__all__ = ["apply", "gone", "held_frames", "hold", "names", "owner", "props", "seen", "still"]
