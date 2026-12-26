# SPDX-License-Identifier: GPL-3.0-or-later
"""Sand, snow, mud and jelly poured steadily out of a shape (docs/MPM.md "Pouring").

Everything a pour gives is worked out before the simulation starts: when each particle comes, where and how fast. The core holds
the particles from the start, out of the grid, and lets them in when their time comes, so a replay, a checkpoint and a cache are
exact and nothing grows on the graphics card.

The stream is a column of material at rest density whose cross-section is the shape's outline seen along the flow, moving at the
exit speed: a particle appears where its line leaves the shape, so the stream is as dense as the material and as wide as the
shape, whatever the shape. Asked for fewer litres than that column carries, an even share of its particles comes; asked for more,
the column moves faster. Turned towards ``push_out`` alone, the material comes off the whole surface instead."""

from __future__ import annotations

import math

import numpy as np

DOWN = 0.5  # m/s a pour without any speed of its own leaves at, straight down
LOOKS = 4  # times a frame a keyframed pour is looked at


def _frame_of(d: np.ndarray) -> np.ndarray:
    """Rows: two axes across ``d`` and ``d`` itself."""
    d = d / np.linalg.norm(d)
    a = np.eye(3)[int(np.argmin(np.abs(d)))]
    u = np.cross(a, d)
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(d, u), d])


def _mouth(shape, d: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """(cells of a lattice across the flow that hit the shape (m, 2), how far along the flow each line leaves it), in the shape's own frame."""
    R = _frame_of(d)
    reach = float(np.linalg.norm(shape.half))
    n = max(1, math.ceil(reach / spacing))
    g = np.arange(-n, n) + 0.5
    uv = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2) * spacing
    w = np.arange(reach, -reach - 0.5 * spacing, -0.5 * spacing)
    out = np.full(len(uv), np.nan)
    left = np.arange(len(uv))
    for k in range(0, len(w), 16):  # from the far side in, a few layers at a time
        ww = w[k:k + 16]
        P = np.repeat(uv[left], len(ww), 0) @ R[:2] + np.tile(ww, len(left))[:, None] * R[2]
        got = shape.inside(P).reshape(len(left), len(ww))
        hit = got.any(1)
        out[left[hit]] = ww[np.argmax(got[hit], 1)]
        left = left[~hit]
        if not len(left):
            break
    on = np.isfinite(out)
    if not on.any():  # thinner than the particles' spacing: one line through its middle
        return np.zeros((1, 2)), np.zeros(1)
    return uv[on], out[on]


def births(b, shape, spacing: float, fps: float, most: int, place) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(when (n,), where (n, 3), velocity (n, 3), how dense beside the material at rest (n,)) of everything pour ``b`` gives, in the order it comes. ``place(t)`` ->
    its numbers at a time (dict of ``b``'s fields), its middle and its rotation matrix."""
    rng = np.random.default_rng(int(b.seed) + 7919)
    T0, T = float(b.start), float(b.lasts)
    p, _mid, R = place(T0)
    push = float(p["push_out"])
    keyed = {c.split(".")[0] for c, keys in (b.anim or {}).items() if keys}
    litres = lambda q: float(q["litres"]) * 1e-3 if q.get("on", True) else 0.0  # noqa: E731
    looks = np.linspace(T0, T0 + T, max(2, math.ceil(T * fps * LOOKS) + 1)) if keyed else np.array([T0, T0 + T])
    seen = [place(t) for t in looks]
    asked = max(litres(q[0]) for q in seen)  # the most it ever gives [m^3/s]
    if not any(q[0].get("on", True) for q in seen):
        return np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    v3 = spacing**3
    # how it comes out at each look, in the world: along the shape's own Z, and Velocity on top
    out = np.array([q[2][:, 2] * float(q[0]["speed"]) + np.asarray(q[0]["velocity"], float) for q in seen])
    fast = np.linalg.norm(out, axis=1)
    if fast.max() < 1e-6 and push > 0:  # off its whole surface
        P, N, A = shape.surface()
        area = float(A.sum())
        rate = asked or area * push
        speed = max(push, rate / area)
        n = _count(rate * T / v3, most, b.name)
        t = T0 + (np.arange(n) + rng.random(n)) * v3 / rate
        i = np.searchsorted(np.cumsum(A) / area, rng.random(n)).clip(0, len(A) - 1)
        side = np.cross(N[i], rng.normal(size=(n, 3)))
        side *= (np.sqrt(A[i] * rng.random(n) / math.pi) / np.maximum(np.linalg.norm(side, axis=1), 1e-9))[:, None]
        x, v = P[i] + side, N[i] * speed
        dense = np.full(n, rate / (area * speed))
    else:
        if fast.max() < 1e-6:
            out, fast = np.tile([0.0, 0.0, -DOWN], (len(seen), 1)), np.full(len(seen), DOWN)
        first = int(np.argmax(fast >= 1e-6))  # the opening faces the way it first comes out
        d = seen[first][2].T @ out[first]
        ways, way = np.empty_like(out), d / np.linalg.norm(d)  # in the shape's own frame; while it stands still, the last one
        for q in range(len(seen)):
            way = seen[q][2].T @ out[q] / fast[q] if fast[q] >= 1e-6 else way
            ways[q] = way
        uv, w = _mouth(shape, d, spacing)
        full = len(uv) * spacing**2
        speeds = np.maximum(fast, asked / full)
        F = _frame_of(d)
        # how far the stream has come at each look: a layer leaves for every spacing of it, so that it is as dense at any speed
        gone = np.r_[0.0, np.cumsum(0.5 * (speeds[1:] + speeds[:-1]) * np.diff(looks))]
        layers = _count(gone[-1] / spacing * len(uv), 4 * most, b.name) // len(uv) + 1
        k = np.repeat(np.arange(layers), len(uv))
        m = np.tile(np.arange(len(uv)), layers)
        far = (k + rng.random(len(k))) * spacing
        t = np.interp(far, gone, looks)
        keep = far < gone[-1]
        t, m = t[keep], m[keep]
        order = np.argsort(t, kind="stable")
        t, m = t[order], m[order]
        dense = np.ones(len(t))
        if asked:  # an even share of the full stream
            dense = np.minimum(asked / (full * np.interp(t, looks, speeds)), 1.0)
            c = np.cumsum(dense)
            keep = np.floor(c + 1e-9) > np.floor(np.r_[0.0, c[:-1]] + 1e-9)
            t, m, dense = t[keep], m[keep], dense[keep]
        _count(len(t), most, b.name)
        j = uv[m] + (rng.random((len(m), 2)) - 0.5) * spacing
        x = j @ F[:2] + w[m][:, None] * F[2]
        i = np.clip(np.searchsorted(looks, t, side="right") - 1, 0, len(looks) - 1)
        v = ways[i] * np.interp(t, looks, speeds)[:, None]
        if push > 0:
            v = v + push * _outward(shape, x)
    if b.spread > 0:
        v = _spread(v, math.radians(float(b.spread)), rng)
    if b.uneven > 0:
        v = v * (1.0 + float(b.uneven) * (2.0 * rng.random(len(v)) - 1.0))[:, None]
    # where the shape is, how it is turned and how it moves when each comes
    i = np.clip(np.searchsorted(looks, t, side="right") - 1, 0, len(looks) - 1)
    mids, turns = np.array([q[1] for q in seen]), np.array([q[2] for q in seen])
    f = ((t - looks[i]) / np.maximum(looks[np.minimum(i + 1, len(looks) - 1)] - looks[i], 1e-9))[:, None]
    nxt = np.minimum(i + 1, len(looks) - 1)
    mid = mids[i] + f * (mids[nxt] - mids[i])
    if keyed & {"lo", "hi", "rotation"}:
        dt = np.maximum(looks[nxt] - looks[i], 1e-9)[:, None]
        world = np.einsum("nij,nj->ni", turns[i], x)
        moved = (mids[nxt] - mids[i]) / dt + (np.einsum("nij,nj->ni", turns[nxt], x) - world) / dt
    else:
        world, moved = x @ R.T, 0.0
    vel = np.einsum("nij,nj->ni", turns[i], v) + float(b.inherit) * moved
    if keyed & {"on", "litres"}:
        give = np.array([(litres(q[0]) / asked if asked else 1.0) if q[0].get("on", True) else 0.0 for q in seen])[i]
        c = np.cumsum(give)
        keep = np.floor(c + 1e-9) > np.floor(np.r_[0.0, c[:-1]] + 1e-9)
        t, mid, world, vel, dense = t[keep], mid[keep], world[keep], vel[keep], (dense * give)[keep]
    order = np.argsort(t, kind="stable")
    return t[order], (mid + world)[order], vel[order], dense[order]


def _count(n: float, most: int, name: str) -> int:
    if n > most:
        raise ValueError(f"MPM body {name!r} pours {n:,.0f} particles; the limit is {most:,} (pour less, for a shorter time, or use bigger cells)")
    return max(int(n), 0)


def _outward(shape, x: np.ndarray) -> np.ndarray:
    e = 1e-3 * float(shape.half.max())
    g = np.stack([shape.sdf(x + e * a) - shape.sdf(x - e * a) for a in np.eye(3)], 1)
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)


def _spread(v: np.ndarray, angle: float, rng) -> np.ndarray:
    """Each velocity turned to an even place within a cone ``angle`` wide from its middle to its side."""
    s = np.linalg.norm(v, axis=1, keepdims=True)
    d = v / np.maximum(s, 1e-12)
    side = np.cross(d, rng.normal(size=v.shape))
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
    c = 1.0 - rng.random((len(v), 1)) * (1.0 - math.cos(min(angle, math.pi)))
    return s * (c * d + np.sqrt(np.maximum(1.0 - c * c, 0.0)) * side)
