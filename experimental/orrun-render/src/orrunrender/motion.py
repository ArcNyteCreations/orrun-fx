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


def solids(moving, shutter) -> tuple[Solids | None, np.ndarray]:
    """The pieces (``Mesh.parts``) among ``moving``: [(mesh, its first scene triangle, its triangles that move)]. Returns them and the
    scene triangles they hold; a piece that does not keep its shape is left to be met triangle by triangle."""
    ids, at, now, ends = [], [], [], {-1: [], 1: []}
    for m, first, t in moving:
        if m.parts is None or not len(t):
            continue
        T, part = m.triangles[t], np.asarray(m.parts, np.int64)
        own = part[T]
        ok = (own[:, 0] >= 0) & (own == own[:, :1]).all(1)
        T = T[ok]
        ids.append(own[ok, 0])
        at.append(first + t[ok])
        v = np.asarray(m.vertices, np.float64)
        now.append(v[T])
        for side, o in ((-1, m.vertices_prev), (1, m.vertices_next)):
            ends[side].append((v if o is None else np.asarray(o, np.float64))[T])
    none = np.zeros(0, np.int64)
    if not ids or not sum(map(len, ids)):
        return None, none
    ids, at, now = np.concatenate(ids), np.concatenate(at), np.concatenate(now)
    ends = {k: np.concatenate(v) for k, v in ends.items()}
    order = np.argsort(ids, kind="stable")
    ids, at, now, ends = ids[order], at[order], now[order], {k: v[order] for k, v in ends.items()}
    _, part = np.unique(ids, return_inverse=True)
    n = int(part[-1]) + 1
    corner = np.repeat(part, 3)
    flat = now.reshape(-1, 3)
    # where the piece is at each key: as vertex_keys has its corners, which is linear in the matrix too
    eye = np.broadcast_to(np.eye(4)[:3], (n, 3, 4))
    to = {k: solid_moves(flat, v.reshape(-1, 3), corner, n) for k, v in ends.items()}
    M = np.stack([eye if t == 0.0 else eye + abs(t) * (to[1 if t > 0 else -1] - eye) for t in _moments(shutter)], 1)
    bad = np.zeros(n, bool)
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    starts = np.flatnonzero(np.r_[True, part[1:] != part[:-1]])
    size = np.abs(flat).max()
    for k, t in enumerate(_moments(shutter)):
        real = now if t == 0.0 else now + abs(t) * (ends[1 if t > 0 else -1] - now)
        fit = np.einsum("nij,ncj->nci", M[part, k, :, :3], now) + M[part, k, None, :, 3]
        off = np.maximum.reduceat(np.abs(fit - real).max((1, 2)), starts)
        bad |= off > 3e-6 * max(size, float(np.abs(real).max()))
        lo, hi = np.minimum(lo, np.minimum.reduceat(real.min(1), starts)), np.maximum(hi, np.maximum.reduceat(real.max(1), starts))
    # (a turn of a good part of a circle in one shutter: the straight way between its ends squeezes the piece flat)
    bad |= np.abs(np.linalg.det(M[..., :3])).min(1) < 1e-3
    bad |= np.linalg.det(M[:, 0, :, :3] + M[:, 1, :, :3]) < 8e-3
    bad |= np.linalg.det(M[:, 1, :, :3] + M[:, 2, :, :3]) < 8e-3
    keep = ~bad
    if not keep.any():
        return None, none
    a, b = np.minimum.reduceat(now.min(1), starts), np.maximum.reduceat(now.max(1), starts)
    c, s = 0.5 * (a + b), 1.0 / np.maximum((b - a).max(1), 1e-9)
    new = np.cumsum(keep) - 1
    m = int(keep.sum())
    side = int(np.ceil(m ** (1 / 3) - 1e-9))
    j = np.arange(m)
    cell = (np.stack([j % side, j // side % side, j // side**2], 1) - 0.5 * (side - 1)) * CELL
    rows = np.zeros((m, SOLID_F4, 4))
    L, mid = M[keep], c[keep]
    rows[:, :-1, :3] = (L[..., :3] / s[keep][:, None, None, None]).reshape(m, -1, 3)
    rows[:, :-1, 3] = (np.einsum("nkij,nj->nki", L[..., :3], mid) + L[..., 3]).reshape(m, -1)
    rows[:, -1, :3] = cell
    mine = keep[part]
    p = part[mine]
    rest = (now[mine] - c[p][:, None]) * s[p][:, None, None] + cell[new[p]][:, None]
    pad = 1e-5 * np.maximum(np.abs(lo).max(1), np.abs(hi).max(1))[:, None] + 1e-7
    return Solids(at[mine], rest.astype(np.float32), rows.reshape(-1, 4).astype(np.float32), (lo - pad)[keep].astype(np.float32),
                  (hi + pad)[keep].astype(np.float32)), at[mine]


__all__ = ["KEYS", "SOLID_F4", "Shutter", "Solids", "at", "camera_keys", "compose", "decompose", "interp", "keys_f4", "shutter_of", "slerp", "solids", "swept_boxes",
           "transform_keys", "vertex_keys"]
