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
DIFFER = {FINAL, "feather_strands", "plant_wind", "scatter_things", "grow_plant", "grow_plants", "plant_community", "dead_wood"}  # nodes that make something else for the final picture
_final: ContextVar[bool] = ContextVar("final picture", default=False)
_carried: ContextVar[bool] = ContextVar("everything where it is carried to", default=False)
_through: ContextVar[str | None] = ContextVar("the camera of this picture", default=None)


@contextmanager
def final():
    """While this is open, geometry the engine cooks on this thread is for the final picture (Is Final Render says yes)."""
    was = _final.set(True)
    try:
        yield
    finally:
        _final.reset(was)


@contextmanager
def carried():
    """While this is open, an attached object that is being modelled is where it is carried to as well: a picture to keep."""
    was = _carried.set(True)
    try:
        yield
    finally:
        _carried.reset(was)


@contextmanager
def through(camera: str):
    """While this is open, Render Camera is this Camera node and not the one in use: a take's picture."""
    was = _through.set(camera or None)
    try:
        yield
    finally:
        _through.reset(was)


def for_picture(data: dict, scene=None, frame: float = 0.0, motion=None, still=()) -> dict:
    """The graph to cook now: ``data``, with ``scene``'s camera where it is at ``frame`` when that moves, marked as final while
    :func:`final` is open, and what is attached to something carried to where that is (core/attach.py; all but ``still``)."""
    from .placing_nodes import held

    data = held(data, scene, frame, motion)  # cables whose ends are on objects
    if data.get("props"):
        from .attach import placed

        data = placed(data, scene, frame, motion, () if _carried.get() else still)
    if scene is not None and data.get("view") is not None and (moves(data) or _through.get()):
        data = {**data, "view": view_of(scene, frame, motion) or data["view"]}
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


def moves(data: dict) -> bool:
    """Whether the camera the graph sees is another one from frame to frame."""
    return bool((data.get("view") or {}).get("moves"))


def view_of(scene, frame: float = 0.0, motion=None) -> dict | None:
    """The camera in use at ``frame``. What feeds a simulation sees the one the shot starts with."""
    from .nodegraph import GraphError
    from .render_camera import camera_at
    from .render_camera import moves as moving

    r = scene.render
    try:
        cam = camera_at(scene, frame, _through.get(), motion)
    except GraphError:
        cam = None
    if not cam:
        return None
    size = cam.get("size") or (r.width, r.height)
    return {**({"moves": True} if moving(scene) else {}), "eye": [float(x) for x in cam["eye"]], "target": [float(x) for x in cam["target"]], "up": [float(x) for x in cam.get("up") or (0, 0, 1)],
            "fov": float(cam.get("fov", 40.0)), "width": int(size[0]), "height": int(size[1])}  # fmt: skip


def sync(data: dict, scene) -> None:
    """Puts the scene's camera into graph ``data`` (its top level is changed in place), or takes it out when nothing reads it."""
    view = view_of(scene) if reads(data) else None
    if view is None:
        data.pop("view", None)
    else:
        data["view"] = view
