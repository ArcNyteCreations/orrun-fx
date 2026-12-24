# SPDX-License-Identifier: GPL-3.0-or-later
"""What a graph knows of the scene round it: the render camera, for the nodes that look through it (docs/VALUES.md "Camera, bones, sound").

The engine writes it into the graph as ``graph["view"]``, only while a node reads it, so every place that cooks the graph sees the same
camera. The render settings stay the one place where the camera is set."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

READS = {"scene_camera"}
MAY_READ = {"scatter_things": ("cull", "fade_to"), "grow_plants": ("by_camera",), "plant_community": ("by_camera",), "plant_wind": ("own_within",)}  # only with one of these settings on
FINAL = "scene_final"
DIFFER = {FINAL, "plant_wind", "scatter_things", "grow_plant", "grow_plants", "plant_community", "dead_wood"}  # nodes that make something else for the final picture
_final: ContextVar[bool] = ContextVar("final picture", default=False)


@contextmanager
def final():
    """While this is open, geometry the engine cooks on this thread is for the final picture (Is Final Render says yes)."""
    was = _final.set(True)
    try:
        yield
    finally:
        _final.reset(was)


def for_picture(data: dict) -> dict:
    """The graph to cook now: ``data``, marked as final while :func:`final` is open."""
    return {**data, "final": True} if _final.get() else data


def sees(kind: str, params: dict | None) -> bool:
    """Whether a node looks through the camera."""
    return kind in READS or any((params or {}).get(k) for k in MAY_READ.get(kind, ()))


def key_part(kind: str, category: str, data: dict, params: dict | None = None) -> tuple:
    """What a node's content key holds of the view, for the nodes that see it (an asset may hold one)."""
    inside = category == "asset"
    out = ()
    if data.get("view") is not None and (inside or sees(kind, params)):
        out += (data["view"],)
    if data.get("final") and (inside or kind in DIFFER):
        out += ("final",)
    return out


def reads(data: dict | None) -> bool:
    """Whether a node of the graph, or of an asset stored in it, looks through the camera."""
    if not data:
        return False
    if any(sees(n.get("type"), n.get("params")) for n in data.get("nodes", {}).values()):
        return True
    return any(reads(d.get("graph")) for versions in data.get("assets", {}).values() for d in versions.values())


def view_of(scene) -> dict | None:
    r = scene.render
    cam = r.camera
    if not cam:
        return None
    return {"eye": [float(x) for x in cam["eye"]], "target": [float(x) for x in cam["target"]], "up": [float(x) for x in cam.get("up") or (0, 0, 1)],
            "fov": float(cam.get("fov", 40.0)), "width": int(r.width), "height": int(r.height)}  # fmt: skip


def sync(data: dict, scene) -> None:
    """Puts the scene's camera into graph ``data`` (its top level is changed in place), or takes it out when nothing reads it."""
    view = view_of(scene) if reads(data) else None
    if view is None:
        data.pop("view", None)
    else:
        data["view"] = view
