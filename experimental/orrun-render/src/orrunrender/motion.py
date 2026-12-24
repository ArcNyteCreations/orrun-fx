"""Motion blur: the shutter and the motion of things during it (film mode).

The model is pbrt-v4's and Cycles': every camera sample happens at its own moment ``tau`` in [0, 1) across the shutter,
and the camera, the field instances and the meshes are where they are at that moment. ``Scene.shutter`` is the open
time as a fraction of a frame, centred on the frame (Blender's Shutter, "Center" position); 0 = no blur.

Motion comes from what the scene already carries for the Vector pass: the previous and next frame's camera
(``Scene.camera_prev/next``), instance matrices (``FieldInstance.matrix_prev/next``) and mesh vertices
(``Mesh.vertices_prev/next``). From them each moving thing gets ``KEYS`` keys evenly spaced over the shutter
(tau = 0, 0.5, 1: the shutter's open, the frame, its close), and the renderer interpolates between keys:

- transforms as pbrt's AnimatedTransform: decomposed into translation, rotation (quaternion) and stretch
  (M = R S, polar decomposition), translation and stretch linear, rotation by slerp, so a spinning wheel stays round;
- mesh vertices linearly (Cycles' deformation motion).

The hardware ray tracer has no notion of time (Vulkan's motion extension is NVIDIA only), so a moving field instance
goes into the scene's acceleration structure as the boxes its bricks sweep during the shutter (``swept_boxes``), in
world space; a ray that reaches one is moved into the instance at its own moment (res.slang ``inst_at``) and the
bricks are walked there as usual. Moving mesh triangles are procedural boxes the same way, intersected at the ray's
moment (scene.slang); those of a solid piece (``Mesh.parts``) share one box, and the ray goes on in the piece's own space, where
the hardware finds the triangle (``solids``).
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

KEYS = 3  # keys over the shutter: open, middle, close (the middle is the frame for a centred shutter)
KEY_F4 = 5  # float4 rows a transform key takes on the GPU: translation, quaternion, stretch rows


class Shutter(float):
    """The open time in frames, and where the frame sits in it (``Scene.shutter_position``)."""

    position = 0.0

    def moments(self) -> tuple[float, float, float]:
        """When it opens, is half way and closes, in frames from the frame."""
        c = 0.5 * float(self) * self.position
        return c - 0.5 * float(self), c, c + 0.5 * float(self)


def shutter_of(scene) -> Shutter:
    out = Shutter(getattr(scene, "shutter", 0.0) or 0.0)
    out.position = min(max(float(getattr(scene, "shutter_position", 0.0) or 0.0), -1.0), 1.0)
    return out


def _moments(shutter) -> tuple[float, float, float]:
    return shutter.moments() if isinstance(shutter, Shutter) else (-0.5 * shutter, 0.0, 0.5 * shutter)


# --- transforms ------------------------------------------------------------------------------------------------
def _quat_from_matrix(r: np.ndarray) -> np.ndarray:
    """(x, y, z, w) of a rotation matrix (Shepperd's method)."""
    t = np.trace(r)
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        q = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        q = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    q = np.asarray(q, np.float64)
    return q / np.linalg.norm(q)


def quat_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(a: np.ndarray, b: np.ndarray, f: float) -> np.ndarray:
    """Shortest-arc slerp of unit quaternions (as res.slang ``q_slerp``)."""
    d = float(np.dot(a, b))
    if d < 0.0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + f * (b - a)
        return q / np.linalg.norm(q)
    th = math.acos(min(d, 1.0))
    return (math.sin((1 - f) * th) * a + math.sin(f * th) * b) / math.sin(th)


def decompose(m) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """3x4 local -> world as (translation, rotation quaternion, stretch 3x3): M = R S (polar decomposition by
    Higham's iteration, as pbrt-v4 AnimatedTransform::Decompose)."""
    m = np.asarray(m, np.float64)
    t = m[:3, 3].copy()
    a = m[:3, :3].copy()
    r = a.copy()
    for _ in range(100):
        rn = 0.5 * (r + np.linalg.inv(r).T)
        if np.abs(rn - r).max() < 1e-12:
            r = rn
            break
        r = rn
    if np.linalg.det(r) < 0:  # a mirror: keep R a rotation, the flip goes into S
        r = -r
    s = np.linalg.inv(r) @ a
    return t, _quat_from_matrix(r), s


def compose(t, q, s) -> np.ndarray:
    out = np.zeros((3, 4))
    out[:, :3] = quat_matrix(q) @ s
    out[:, 3] = t
    return out


def interp(a, b, f: float):
    """Decomposed keys a -> b at fraction f."""
    return a[0] + f * (b[0] - a[0]), slerp(a[1], b[1], f), a[2] + f * (b[2] - a[2])


def transform_keys(matrix, prev, nxt, shutter: float) -> list | None:
    """``KEYS`` decomposed keys over a centred shutter of ``shutter`` frames, from the frame's matrix and the
    previous / next frame's (None: that side did not move). None when nothing moves."""
    def ok(m) -> bool:  # scaled to nothing (or nearly) has no rotation to take apart: that side stays still
        return m is not None and abs(np.linalg.det(np.asarray(m, np.float64)[:3, :3])) > 1e-12

    prev = prev if ok(prev) else None
    nxt = nxt if ok(nxt) else None
    if shutter <= 0.0 or (prev is None and nxt is None) or not ok(matrix):
        return None
    cur = decompose(matrix)
    ends = {-1: decompose(prev) if prev is not None else cur, 1: decompose(nxt) if nxt is not None else cur}
    keys = [cur if t == 0.0 else interp(cur, ends[1 if t > 0 else -1], abs(t)) for t in _moments(shutter)]
    if all(np.allclose(compose(*k), compose(*cur), atol=1e-9) for k in keys):
        return None
    return keys


def at(keys, tau: float) -> np.ndarray:
    """The 3x4 transform at shutter time ``tau`` in [0, 1] (as res.slang ``inst_at``)."""
    x = min(max(tau, 0.0), 1.0) * (len(keys) - 1)
    i = min(int(x), len(keys) - 2)
    return compose(*interp(keys[i], keys[i + 1], x - i))


def keys_f4(keys) -> np.ndarray:
    """The keys as GPU rows: per key translation, quaternion (xyzw) and the three rows of S."""
    rows = []
    for t, q, s in keys:
        rows += [[*t, 0.0], list(q), [*s[0], 0.0], [*s[1], 0.0], [*s[2], 0.0]]
    return np.asarray(rows, np.float32)


def _max_step_angle(keys) -> float:
    ang = 0.0
    for a, b in zip(keys, keys[1:]):
        d = min(abs(float(np.dot(a[1], b[1]))), 1.0)
        ang = max(ang, 2.0 * math.acos(d))
    return ang


def swept_boxes(lo: np.ndarray, hi: np.ndarray, keys, steps: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """World boxes holding each local box (n, 3) wherever ``keys`` put it during the shutter: the union of its
    world boxes at ``steps`` moments a key segment, grown by how far a rotation's arc bulges past its chords."""
    lo = np.asarray(lo, np.float64)
    hi = np.asarray(hi, np.float64)
    corners = np.stack([np.where(np.array([(c >> k) & 1 for k in range(3)], bool), hi, lo) for c in range(8)], 1)
    wlo = np.full(lo.shape, np.inf)
    whi = np.full(lo.shape, -np.inf)
    n = (len(keys) - 1) * steps
    for j in range(n + 1):
        m = at(keys, j / n)
        w = corners @ m[:, :3].T + m[:, 3]
        wlo = np.minimum(wlo, w.min(1))
        whi = np.maximum(whi, w.max(1))
    # between two of the moments a point turning by dtheta about the rotation's centre leaves the chord by at most
    # r (1 - cos(dtheta / 2)); r <= the box corner's farthest distance from the instance origin, stretched
    dth = _max_step_angle(keys) / steps
    if dth > 0.0:
        smax = max(float(np.linalg.norm(k[2], 2)) for k in keys)
        r = np.linalg.norm(np.maximum(np.abs(lo), np.abs(hi)), axis=1) * smax
        pad = (r * (1.0 - math.cos(0.5 * dth)) + 1e-6)[:, None]
        wlo -= pad
        whi += pad
    return wlo.astype(np.float32), whi.astype(np.float32)


# --- camera ----------------------------------------------------------------------------------------------------
def camera_keys(scene) -> list | None:
    """The camera's keys over the shutter as (position, quaternion of the basis (right, up, -forward) as columns,
    tan(fov/2)) or None (no blur / still)."""
    sh = shutter_of(scene)
    cp, cn = getattr(scene, "camera_prev", None), getattr(scene, "camera_next", None)
    if sh <= 0.0 or (cp is None and cn is None):
        return None

    def dec(cam):
        pos, right, up, fwd = cam.basis()
        # (right, up, back) is right-handed: (right, up, forward) would be a mirror, which no quaternion holds
        return pos, _quat_from_matrix(np.stack([right, up, -fwd], 1)), math.tan(math.radians(cam.fov_deg) / 2)

    cur = dec(scene.camera)

    def at_moment(t):
        o = cn if t > 0 else cp
        if o is None or t == 0.0:
            return cur
        b = dec(o)
        f = abs(t)
        return cur[0] + f * (b[0] - cur[0]), slerp(cur[1], b[1], f), cur[2] + f * (b[2] - cur[2])

    keys = [at_moment(t) for t in sh.moments()]
    if all(np.allclose(k[0], cur[0]) and abs(abs(float(np.dot(k[1], cur[1]))) - 1) < 1e-12 and k[2] == cur[2]
           for k in keys):
        return None
    return keys


def vertex_keys(vertices, prev, nxt, shutter: float) -> np.ndarray | None:
    """(KEYS, n, 3) vertex positions over the shutter (linear in time between frames), or None."""
    if shutter <= 0.0 or (prev is None and nxt is None):
        return None
    v = np.asarray(vertices, np.float64)
    keys = []
    for t in _moments(shutter):
        o = nxt if t > 0 else prev
        keys.append(v if o is None or t == 0.0 else v + abs(t) * (np.asarray(o, np.float64) - v))
    if all(np.allclose(k, v) for k in keys):
        return None
    return np.stack(keys)


def solid_moves(rest, other, part, n: int) -> np.ndarray:
    """(n, 3, 4): the turn and shift that takes each of ``n`` pieces from ``rest`` to ``other`` (points of all of them, ``part``
    says whose), by least squares (Kabsch 1976)."""
    rest, other = np.asarray(rest, np.float64), np.asarray(other, np.float64)
    count = np.maximum(np.bincount(part, minlength=n), 1)[:, None]
    mid = lambda x: np.stack([np.bincount(part, x[:, k], n) for k in range(3)], 1) / count  # noqa: E731
    a, b = mid(rest), mid(other)
    p, q = rest - a[part], other - b[part]
    H = np.stack([np.bincount(part, p[:, i] * q[:, j], n) for i in range(3) for j in range(3)], 1).reshape(n, 3, 3)
    U, _, Vt = np.linalg.svd(H)
    flip = np.ones((n, 3))
    flip[:, 2] = np.sign(np.linalg.det(U) * np.linalg.det(Vt))
    R = np.einsum("nji,nj,nkj->nik", Vt, flip, U)
    return np.concatenate([R, (b - np.einsum("nij,nj->ni", R, a))[:, :, None]], 2)


@dataclass
class Solids:
    """Moving pieces that keep their shape, each a box in the scene and its triangles in a space of their own, side by side."""

    tris: np.ndarray  # (t,) scene triangles, piece after piece
    rest: np.ndarray  # (t, 3, 3) their corners in that space, every piece in its own cell
    rows: np.ndarray  # (n * SOLID_F4, 4) per piece: KEYS 3x4 matrices from the cell's middle to the world, then the cell's middle
    lo: np.ndarray  # (n, 3) boxes around each piece all shutter long
    hi: np.ndarray


SOLID_F4 = 3 * KEYS + 1
CELL = 1.25  # how far apart the pieces' cells are; a piece is 1 at its longest


BLOCK = 1 << 15  # points looked at in one go, so the numbers stay in the processor's cache


def _solid_block(now, ends, count, moments):
    """For whole pieces whose points lie one after another (``count`` each): their matrices at every moment, the boxes round them now
    and all shutter long, how far any point is from where its matrix takes it, and the largest coordinate."""
    n = len(count)
    starts = np.r_[0, np.cumsum(count)[:-1]]
    part = np.repeat(np.arange(n), count)
    eye = np.broadcast_to(np.eye(4)[:3], (n, 3, 4))
    to = {k: solid_moves(now, v, part, n) for k, v in ends.items()}
    off = {k: np.maximum.reduceat(np.abs(np.einsum("nij,nj->ni", m[part, :, :3], now) + m[part, :, 3] - ends[k]).max(1), starts)
           for k, m in to.items()}
    a, b = np.minimum.reduceat(now, starts), np.maximum.reduceat(now, starts)
    lo, hi, miss, M = a, b, np.zeros(n), []
    big = max(float(np.abs(v).max()) for v in (now, *ends.values()))
    for t in moments:
        k = 1 if t > 0 else -1
        M.append(eye if t == 0.0 else eye + abs(t) * (to[k] - eye))
        if t != 0.0:
            real = now + abs(t) * (ends[k] - now)
            lo, hi = np.minimum(lo, np.minimum.reduceat(real, starts)), np.maximum(hi, np.maximum.reduceat(real, starts))
            miss = np.maximum(miss, abs(t) * off[k])
    return np.stack(M, 1), a, b, lo, hi, miss, big


def solids(moving, shutter) -> tuple[Solids | None, np.ndarray]:
    """The pieces (``Mesh.parts``) among ``moving``: [(mesh, its first scene triangle, its triangles that move)]. Returns them and the
    scene triangles they hold; a piece that does not keep its shape is left to be met triangle by triangle."""
    ids, at, tris, now, ends, base = [], [], [], [], {-1: [], 1: []}, 0
    for m, first, t in moving:
        if m.parts is None or not len(t):
            continue
        T, part = np.asarray(m.triangles)[t], np.asarray(m.parts, np.int64)
        own = part[T]
        ok = (own[:, 0] >= 0) & (own[:, 0] == own[:, 1]) & (own[:, 0] == own[:, 2])
        if not ok.any():
            continue
        used = np.zeros(len(part), bool)
        used[T[ok]] = True
        tris.append((np.cumsum(used) - 1)[T[ok]] + base)
        at.append(first + t[ok])
        ids.append(part[used])
        v = np.asarray(m.vertices, np.float64)
        now.append(v[used])
        for side, o in ((-1, m.vertices_prev), (1, m.vertices_next)):
            ends[side].append(now[-1] if o is None else np.asarray(o, np.float64)[used])
        base += len(ids[-1])
    none = np.zeros(0, np.int64)
    if not ids:
        return None, none
    ids, at, tris, now = np.concatenate(ids), np.concatenate(at), np.concatenate(tris), np.concatenate(now)
    ends = {k: np.concatenate(v) for k, v in ends.items()}
    order = np.argsort(ids, kind="stable")  # the points piece after piece
    ids = ids[order]
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    n, count = len(starts), np.diff(np.r_[starts, len(ids)])
    of = np.repeat(np.arange(n), count)
    cuts = np.unique(np.r_[np.searchsorted(starts, np.arange(0, len(ids), BLOCK)), n])  # (a piece is never split)
    moments = _moments(shutter)

    def block(e):
        rows = order[starts[e[0]]:starts[e[1] - 1] + count[e[1] - 1]]
        return _solid_block(now[rows], {k: v[rows] for k, v in ends.items()}, count[e[0]:e[1]], moments)

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        got = list(pool.map(block, zip(cuts[:-1].tolist(), cuts[1:].tolist(), strict=True)))
    M, a, b, lo, hi, miss = (np.concatenate([g[k] for g in got]) for k in range(6))
    bad = miss > 3e-6 * max(g[6] for g in got)
    # (a turn of a good part of a circle in one shutter: the straight way between its ends squeezes the piece flat)
    bad |= np.abs(np.linalg.det(M[..., :3])).min(1) < 1e-3
    bad |= np.linalg.det(M[:, 0, :, :3] + M[:, 1, :, :3]) < 8e-3
    bad |= np.linalg.det(M[:, 1, :, :3] + M[:, 2, :, :3]) < 8e-3
    keep = ~bad
    if not keep.any():
        return None, none
    c, s = 0.5 * (a + b), 1.0 / np.maximum((b - a).max(1), 1e-9)
    m = int(keep.sum())
    side = int(np.ceil(m ** (1 / 3) - 1e-9))
    j = np.arange(m)
    cell = (np.stack([j % side, j // side % side, j // side**2], 1) - 0.5 * (side - 1)) * CELL
    rows = np.zeros((m, SOLID_F4, 4))
    L, mid = M[keep], c[keep]
    rows[:, :-1, :3] = (L[..., :3] / s[keep][:, None, None, None]).reshape(m, -1, 3)
    rows[:, :-1, 3] = (np.einsum("nkij,nj->nki", L[..., :3], mid) + L[..., 3]).reshape(m, -1)
    rows[:, -1, :3] = cell
    place, piece = np.zeros((n, 3)), np.empty(len(ids), np.int64)
    place[keep] = cell
    piece[order] = of
    rest = ((now - c[piece]) * s[piece][:, None] + place[piece]).astype(np.float32)
    whose = piece[tris[:, 0]]
    mine = np.flatnonzero(keep[whose])
    mine = mine[np.argsort(whose[mine], kind="stable")]
    pad = 1e-5 * np.maximum(np.abs(lo).max(1), np.abs(hi).max(1))[:, None] + 1e-7
    return Solids(at[mine], rest[tris[mine]], rows.reshape(-1, 4).astype(np.float32), (lo - pad)[keep].astype(np.float32),
                  (hi + pad)[keep].astype(np.float32)), at[mine]


__all__ = ["KEYS", "SOLID_F4", "Shutter", "Solids", "at", "camera_keys", "compose", "decompose", "interp", "keys_f4", "shutter_of", "slerp", "solids", "swept_boxes",
           "transform_keys", "vertex_keys"]
