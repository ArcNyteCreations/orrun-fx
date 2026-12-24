# SPDX-License-Identifier: GPL-3.0-or-later
"""The render camera on every frame: a camera made of nodes (docs/CAMERAS.md), or the render settings' own camera with keys
(docs/INTERCHANGE.md). ``camera_at`` is the one place renders, exports and nodes read it from.

The settings hold one camera (``scene.render.camera``); its keys are ordinary animation channels of the scene's own
store, owned by ``render_camera``: ``eye``, ``target``, ``up`` (three numbers each) and ``fov`` (vertical degrees).
They count only while the settings hold a camera, so a render from the viewport's view stays that. A camera never
changes a simulation (core/simcache.py leaves these channels out).
"""

from __future__ import annotations

import math

import numpy as np

OWNER = "render_camera"
CHANNELS = ("eye", "target", "up", "fov")
PATHS = tuple(f"{OWNER}/{c}" for c in CHANNELS)


def without(anim: dict | None) -> dict | None:
    """The scene's animation store without the camera's channels (None when nothing else is in it)."""
    if not anim:
        return anim
    chans = {p: c for p, c in (anim.get("channels") or {}).items() if p not in PATHS}
    layers = [{**ly, "channels": {p: c for p, c in (ly.get("channels") or {}).items() if p not in PATHS}}
              for ly in anim.get("layers") or []]
    if not chans and not any(ly["channels"] for ly in layers):
        return None
    return {**anim, "channels": chans, "layers": layers}


def camera_of(scene, frame: float) -> str:
    """The Camera node in use at ``frame`` ("" = the settings' own camera): the newest marker named after a camera cuts to
    it, before the first one the render settings' ``active_camera`` counts."""
    from ..camera import solve as S

    known = S.cameras(scene)
    if not known:
        return ""
    use = getattr(scene.render, "active_camera", "")
    use = use if use in known else ""
    if not use and not scene.render.camera and len(known) == 1:  # one camera and nothing else to look through
        use = next(iter(known))
    names = {**{p.get("name", ""): k for k, p in reversed(known.items())}, **{k: k for k in known}}  # a cut names a camera, or its node
    names.pop("", None)
    past = [m for m in getattr(scene, "markers", ()) if m["frame"] <= frame and m["name"] in names]
    return names[max(past, key=lambda m: m["frame"])["name"]] if past and use else use


def cut_frames(scene) -> list[int]:
    """The first frame after each cut from one camera to another, sorted."""
    out, now = [], None
    for f in sorted({0, *(int(m["frame"]) for m in getattr(scene, "markers", ()))}):
        got = camera_of(scene, f)
        if now is not None and got != now:
            out.append(f)
        now = got
    return out


def moves(scene) -> bool:
    if camera_of(scene, 0.0) or cut_frames(scene):
        return True
    return bool(getattr(scene.render, "camera", None)) and any(p in _store(scene)["channels"] for p in PATHS)


def _store(scene) -> dict:
    a = getattr(scene, "anim", None) or {}
    return {"channels": a.get("channels") or {}, "layers": a.get("layers") or []}


def camera_at(scene, frame: float, camera: str | None = None, motion=None) -> dict | None:
    """The render camera at ``frame``: {eye, target, up, fov} and, when it has more to say, ``lens`` (camera/optics.py) and
    ``size`` (its own picture size); None when there is none. ``camera``: that Camera node in place of the one in use ("" the
    settings' own). ``motion``: where simulated objects were (camera/motion.py), default the live record. GraphError when the
    camera's nodes can't work."""
    use = camera_of(scene, frame) if camera is None else camera
    if use:
        from ..camera import solve as S

        from .attach import carry_camera

        return carry_camera(S.path(scene, use, frame, motion).at(frame), scene, use, frame, motion if motion is not None else S.M.of(scene))
    cam = scene.render.camera
    if cam is None or not any(p in _store(scene)["channels"] for p in PATHS):
        return cam
    from ..anim import store as AS

    got = AS.evaluate(_store(scene), float(frame), paths=PATHS)
    out = dict(cam)
    for c, p in zip(CHANNELS, PATHS, strict=True):
        if p in got:
            v = got[p]
            out[c] = float(np.clip(v, 1.0, 170.0)) if c == "fov" else [float(x) for x in np.asarray(v).reshape(3)]
    if math.dist(out["eye"], out["target"]) < 1e-6:  # keys that put them on one point keep the way it looked
        out["target"] = [a + b - c for a, b, c in zip(out["eye"], cam["target"], cam["eye"], strict=True)]
    return out


def key_camera(scene, frames, cameras: list[dict]) -> None:
    """Make ``cameras`` (one a frame) the scene's render camera, keyed on each frame; one camera leaves no keys.
    Changes ``scene`` in place: the caller keeps the undo step."""
    from dataclasses import replace

    from ..anim import keys as K
    from ..anim import store as AS

    kept = without(getattr(scene, "anim", None))
    if len(cameras) > 1:
        kept = dict(kept or AS.empty())
        chans = dict(kept.get("channels") or {})
        for c, p in zip(CHANNELS, PATHS, strict=True):
            v = [cam[c] for cam in cameras]
            if any(x != v[0] for x in v):
                chans[p] = [K.make(float(f), x, "linear") for f, x in zip(frames, v, strict=True)]
        kept["channels"] = chans
        if not chans and not kept.get("layers"):
            kept = None
    scene.anim = kept
    scene.render = replace(scene.render, camera=cameras[0])


def of_matrix(world: np.ndarray, fov_y: float, reach: float = 1.0) -> dict:
    """A camera that looks down its matrix's -Z with +Y up, as the settings write one. ``fov_y``: radians."""
    m = np.asarray(world, float)
    eye = m[:3, 3]
    return {"eye": eye.tolist(), "target": (eye - reach * m[:3, 2]).tolist(), "up": m[:3, 1].tolist(),
            "fov": float(np.clip(math.degrees(fov_y), 1.0, 170.0))}


def matrix_of(cam: dict) -> np.ndarray:
    """The inverse of :func:`of_matrix`: the camera's (4, 4) world matrix."""
    eye, target = np.asarray(cam["eye"], float), np.asarray(cam["target"], float)
    z = eye - target
    z /= np.linalg.norm(z)
    up = np.asarray(cam.get("up", (0.0, 0.0, 1.0)), float)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-9:  # looking straight along up: any side will do
        x = np.cross([0.0, 1.0, 0.0] if abs(z[1]) < 0.9 else [1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, np.cross(z, x), z, eye
    return m
