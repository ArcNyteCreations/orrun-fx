# SPDX-License-Identifier: GPL-3.0-or-later
"""The moving render camera: the render settings' camera with keys (docs/INTERCHANGE.md).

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


def moves(scene) -> bool:
    return bool(getattr(scene.render, "camera", None)) and any(p in _store(scene)["channels"] for p in PATHS)


def _store(scene) -> dict:
    a = getattr(scene, "anim", None) or {}
    return {"channels": a.get("channels") or {}, "layers": a.get("layers") or []}


def camera_at(scene, frame: float) -> dict | None:
    """The render camera at ``frame`` as the settings write one ({eye, target, up, fov}); None when the settings hold
    none."""
    cam = scene.render.camera
    if cam is None or not moves(scene):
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
