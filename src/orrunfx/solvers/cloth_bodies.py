# SPDX-License-Identifier: GPL-3.0-or-later
"""The bodies clothes lie on: imported mesh colliders, and people whose skin is posed through the whole shot ahead of time."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..scene.scene import MeshCollider


def strain(x: np.ndarray, rest: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """The most each triangle of ``x`` is stretched in any direction against ``rest``: 0 at its own size."""

    def edges(p):
        return p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]]

    a, b = edges(np.asarray(rest, float))
    u = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    w = b - (b * u).sum(1, keepdims=True) * u
    w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)
    flat = np.stack([np.stack([(a * u).sum(1), (b * u).sum(1)], -1), np.stack([(a * w).sum(1), (b * w).sum(1)], -1)], 1)
    now = np.stack(edges(np.asarray(x, float)), -1)
    return np.linalg.svd(now @ np.linalg.inv(flat), compute_uv=False)[:, 0] - 1.0


def _solid(frames: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """The triangles with some area in every frame. Scanned and sculpted bodies carry slivers: ZOZO refuses a zero-area
    collider triangle, and it stops nothing."""
    tris = np.asarray(tris)
    ok = np.ones(len(tris), bool)
    for x in frames:
        x = np.asarray(x, np.float32)  # as ZOZO keeps them
        area = np.linalg.norm(np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]]), axis=-1) / 2
        ok &= area > 1e-10
    return tris[ok]


def body_frames(m: MeshCollider) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """A mesh collider as (times, frames (K, N, 3), triangles, friction), read from USD or given inline."""
    if m.source:
        from ..scene.usd_character import read_body

        b = read_body(m.source, m.prim, m.start)
        times, frames, tris = b.times, b.frames, b.triangles
    else:
        if not m.points or not m.triangles:
            raise ValueError(f"mesh collider {m.name!r} needs a USD source, or points and triangles")
        times, frames, tris = np.zeros(1), np.asarray(m.points, float)[None], np.asarray(m.triangles, int)
    if tris.min() < 0 or tris.max() >= frames.shape[1]:
        raise ValueError(f"mesh collider {m.name!r}: a triangle names a point it does not have")
    if not 0.0 <= m.friction <= 2.0:
        raise ValueError(f"mesh collider {m.name!r}: friction {m.friction} is outside 0 to 2")
    if m.hold < 0:
        raise ValueError(f"mesh collider {m.name!r}: hold {m.hold} is negative")
    if m.hold > 0 and len(times) > 1:  # the first pose, held, then the shot
        times = np.concatenate([[0.0], np.asarray(times, float) + m.hold])
        frames = np.concatenate([frames[:1], frames])
    tris = _solid(frames, tris)
    if not len(tris):
        raise ValueError(f"mesh collider {m.name!r} has no triangle with any area")
    return times, frames + np.asarray(m.position, float), tris, float(m.friction)


def _met(frames: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``frames`` (K, N, 3) with only the points that triangles use, those triangles, and which points (M,) they are.
    A point without a triangle still stops cloth: skin hidden under clothes, or a finger inside its mitten."""
    used, new = np.unique(tris, return_inverse=True)
    return frames[:, used], new.reshape(-1, 3), used


@dataclass
class Body:
    """A person's skin through a shot, as clothes meet it."""

    times: np.ndarray
    frames: np.ndarray  # (K, N, 3), world
    triangles: np.ndarray
    friction: float
    used: np.ndarray  # which of the character's points the first of ``frames``'s are (plates come after the skin)
    gives: np.ndarray | None = None  # (N,) which points are soft flesh (skin_folds.parted); None: all follow the pose exactly


def character_bodies(scene, names, fps: float, device: str) -> dict[str, Body]:
    """The bodies of the characters ``names``. One in a fitted outfit starts as the fit left it, with the same room in its folds, and wears
    its plates under what goes over them; a fitting hands over its own body (cloth/worn.py)."""
    from ..cloth import worn
    from .character import character_frames
    from .skin_folds import parted, room_for

    given, gives_of = getattr(scene, "body_frames", {}), getattr(scene, "body_gives", {})
    out: dict[str, Body] = {}
    for c in scene.characters:
        if c.name not in names:
            continue
        times, frames, tris, mu = given[c.name] if c.name in given else character_frames(c, fps, device)
        gives = gives_of.get(c.name)
        if c.name not in given and (on := {n for r in scene.outfits if r["character"] == c.name and r["fit"] for n in r["pieces"]}):
            rest = worn.resting(c, fps, device)  # the same room in the folds as the outfit was fitted with
            raw = worn.gloved_body(frames[0], tris, rest)[0]
            frames, tris, gives = parted(frames, tris, rest, room_for([g for g in scene.garments if g.name in on]))
            for r in scene.outfits:
                if r["character"] == c.name and r["fit"]:
                    frames, tris, gives = worn.body_start(scene, r, c, times, raw, frames, tris, gives)
        frames, tris, used = _met(frames, _solid(frames, tris))
        gives = None if gives is None else np.asarray(gives, bool)[used]
        metal = getattr(scene, "body_plates", {}).get(c.name)
        if c.name not in given and any(r["character"] == c.name and worn.over_armor(scene, r) for r in scene.outfits):
            from ..character.armory import colliders

            metal = colliders(c, times)
        if metal is not None and len(metal[1]):  # what goes over armor rests on its plates; they may touch the skin, as it may itself
            n = frames.shape[1]
            frames, tris = np.concatenate([frames, metal[0].astype(frames.dtype)], 1), np.concatenate([tris, metal[1].astype(tris.dtype) + n])
            gives = None if gives is None else np.r_[gives, np.zeros(frames.shape[1] - n, bool)]
        out[c.name] = Body(np.asarray(times, float), frames, tris, float(mu), used, gives)
    return out
