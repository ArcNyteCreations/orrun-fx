# SPDX-License-Identifier: GPL-3.0-or-later
"""What a scene file holds, as plain numpy data: every format reads to a :class:`Doc` and writes from one.

Conventions, the same whatever the file used:

* metres, Z up, right-handed; matrices are 4x4 for column vectors (``world = parent @ local``);
* anything that moves has one sample per entry of ``Doc.frames`` as its first axis; what stays still has none;
* polygons keep their corners: UVs and normals are per corner, UV v goes up (0 at the image's bottom);
* a camera looks down its own -Z with +Y up; its lens is in millimetres;
* a skinned mesh's points are its rest shape. With ``J`` a joint's posed matrix and ``B`` its bind matrix, both in the
  skeleton node's space, a point goes to ``world(skeleton) @ sum(w * J @ inv(B)) @ skin.bind @ p``; the mesh node's own
  matrix is not used (UsdSkel's and glTF's rule).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


class InterchangeError(ValueError):
    """A file that cannot be read or written; the message says why in plain words."""


@dataclass
class Image:
    """A texture: a file on disk, or the bytes of one that was packed inside the scene file."""

    name: str
    path: str = ""
    data: bytes = b""


@dataclass
class Material:
    """The metal and roughness surface every format here can say. Colours are linear."""

    name: str
    colour: tuple[float, float, float] = (0.8, 0.8, 0.8)
    metallic: float = 0.0
    roughness: float = 0.5
    opacity: float = 1.0
    emission: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # "colour", "metal_rough" (glTF packing: G roughness, B metal), "normal", "emission"
    images: dict[str, Image] = field(default_factory=dict)


@dataclass
class Skin:
    skeleton: int  # index of the node that holds the skeleton
    joints: np.ndarray  # (N, K) joint indices
    weights: np.ndarray  # (N, K), each row sums to 1
    bind: np.ndarray = field(default_factory=lambda: np.eye(4))  # the mesh's points -> skeleton space at bind


@dataclass
class Mesh:
    points: np.ndarray  # (N, 3) or (F, N, 3)
    counts: np.ndarray  # (P,) corners per polygon
    indices: np.ndarray  # (C,) point of each corner
    uv: np.ndarray | None = None  # (C, 2)
    normals: np.ndarray | None = None  # (C, 3)
    material: np.ndarray | None = None  # (P,) index into Doc.materials, -1 for none
    skin: Skin | None = None
    shapes: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # blend shape: points (K,), moves (K, 3)


@dataclass
class MeshFrames:
    """A mesh whose faces change over time (a fluid surface): one whole still mesh a frame."""

    frames: list[Mesh]


@dataclass
class Points:
    points: np.ndarray | list[np.ndarray]  # (N, 3), (F, N, 3), or one array a frame when the count changes
    widths: np.ndarray | float = 0.01


@dataclass
class Curves:
    points: np.ndarray  # (N, 3) or (F, N, 3)
    counts: np.ndarray  # points per curve
    widths: np.ndarray | float = 0.001


@dataclass
class Camera:
    focal: np.ndarray | float = 35.0  # mm; one value, or one a frame
    width: float = 36.0  # film back, mm
    height: float = 20.25
    near: float = 0.01
    far: float = 10000.0

    def fov_y(self):
        """Vertical field of view, radians (one value, or one a frame)."""
        return 2.0 * np.arctan(0.5 * self.height / np.asarray(self.focal, float))


@dataclass
class Skeleton:
    names: list[str]
    parents: np.ndarray  # (J,), -1 for a root; parents come before children
    bind: np.ndarray  # (J, 4, 4) in the skeleton node's space
    local: np.ndarray  # (J, 4, 4) or (F, J, 4, 4), each joint in its parent joint

    def posed(self) -> np.ndarray:
        """Joint matrices in the skeleton node's space, (J, 4, 4) or (F, J, 4, 4)."""
        out = np.array(self.local, float)
        for j, p in enumerate(self.parents):
            if p >= 0:
                out[..., j, :, :] = out[..., p, :, :] @ out[..., j, :, :]
        return out


@dataclass
class Node:
    name: str
    parent: int = -1  # index into Doc.nodes; parents come before children
    matrix: np.ndarray = field(default_factory=lambda: np.eye(4))  # (4, 4) or (F, 4, 4), in the parent
    data: Mesh | MeshFrames | Points | Curves | Camera | Skeleton | None = None

    def skeleton(self) -> Skeleton:
        """The skeleton this node holds, where one is known to be (a skin's)."""
        if not isinstance(self.data, Skeleton):
            raise InterchangeError(f"{self.name} is not a skeleton")
        return self.data


@dataclass
class Doc:
    nodes: list[Node] = field(default_factory=list)
    materials: list[Material] = field(default_factory=list)
    frames: np.ndarray = field(default_factory=lambda: np.zeros(1))  # frame number of each sample
    fps: float = 24.0
    notes: list[str] = field(default_factory=list)  # what a format could not hold
    clips: list[str] = field(default_factory=list)  # the animations the file names, any of which ``read(clip=)`` takes

    def add(self, node: Node) -> int:
        self.nodes.append(node)
        return len(self.nodes) - 1

    def world(self, i: int) -> np.ndarray:
        """Node ``i``'s matrix in the scene, (4, 4) or (F, 4, 4)."""
        m = np.asarray(self.nodes[i].matrix, float)
        p = self.nodes[i].parent
        while p >= 0:
            m = np.asarray(self.nodes[p].matrix, float) @ m
            p = self.nodes[p].parent
        return m

    def world_points(self, i: int) -> np.ndarray:
        """A mesh's, points' or curves' points in the scene, posed by its skeleton; (N, 3) or (F, N, 3)."""
        d = self.nodes[i].data
        if not isinstance(d, (Mesh, Points, Curves)) or isinstance(d.points, list):
            raise InterchangeError(f"{self.nodes[i].name} has no single set of points")
        if isinstance(d, Mesh) and d.skin is not None:
            return self._skinned(d, d.skin)
        return moved(self.world(i), d.points)

    def _skinned(self, mesh: Mesh, skin: Skin) -> np.ndarray:
        sk = self.nodes[skin.skeleton].data
        if not isinstance(sk, Skeleton):
            raise InterchangeError("a skin names a node that is not a skeleton")
        m = sk.posed() @ np.linalg.inv(sk.bind)  # (F?, J, 4, 4)
        rest = moved(skin.bind, mesh.points)
        out = np.zeros(np.broadcast_shapes(m.shape[:-3] + rest.shape[-2:], rest.shape))
        for k in range(skin.joints.shape[1]):
            mk = m[..., skin.joints[:, k], :, :]
            out += skin.weights[:, k, None] * (np.einsum("...nij,...nj->...ni", mk[..., :3, :3], rest) + mk[..., :3, 3])
        return moved(self.world(skin.skeleton), out)

    def at(self, frame: float) -> Doc:
        """The scene standing still at ``frame``: between two samples straight lines join them, before the first and
        after the last it holds; what turns, turns along the shortest way. What changes its number of points or faces keeps the sample before."""
        k = float(np.interp(frame, self.frames, np.arange(len(self.frames))))
        i = min(int(np.floor(k + 1e-9)), len(self.frames) - 1)
        w = max(k - i, 0.0) if i + 1 < len(self.frames) else 0.0

        def pick(a, still_dims: int):
            a = np.asarray(a, float)
            if a.ndim <= still_dims:
                return a
            return a[i] if w < 1e-6 else (1.0 - w) * a[i] + w * a[i + 1]

        def place(a, still_dims: int):
            a = np.asarray(a, float)
            return pick(a, still_dims) if a.ndim <= still_dims or w < 1e-6 else between(a[i], a[i + 1], w)

        nodes = []
        for n in self.nodes:
            d = n.data
            if isinstance(d, MeshFrames):
                d = d.frames[i] if d.frames else None
            elif isinstance(d, Points):
                d = replace(d, points=d.points[i] if isinstance(d.points, list) else pick(d.points, 2))
            elif isinstance(d, (Mesh, Curves)):
                d = replace(d, points=pick(d.points, 2))
            elif isinstance(d, Skeleton):
                d = replace(d, local=place(d.local, 3))
            elif isinstance(d, Camera):
                d = replace(d, focal=float(pick(d.focal, 0)))
            nodes.append(replace(n, matrix=place(n.matrix, 2), data=d))
        return replace(self, nodes=nodes, frames=np.array([float(frame)]))

    def moves(self) -> bool:
        """True when anything but a camera changes over time."""
        if len(self.frames) < 2:
            return False
        held = [i for i, n in enumerate(self.nodes) if n.data is not None and not isinstance(n.data, Camera)]
        for i in held:
            d = self.nodes[i].data
            if isinstance(d, MeshFrames) or (isinstance(d, Points) and isinstance(d.points, list)):
                return True
            arrays = [(self.world(i), 2)]
            if isinstance(d, (Mesh, Points, Curves)):
                arrays.append((np.asarray(d.points), 2))
            elif isinstance(d, Skeleton):
                arrays.append((np.asarray(d.local), 3))
            if any(a.ndim > k and not still(a, 1e-9) for a, k in arrays):
                return True
        return False

    def in_basis(self, turn: np.ndarray, scale: float = 1.0) -> Doc:
        """The same scene with other axes and units: a point ``p`` becomes ``scale * turn @ p``. Node matrices stay
        free of that scale and turn, and cameras keep looking down their own -Z."""
        T, S = np.eye(4), np.eye(4)
        T[:3, :3] = scale * np.asarray(turn, float)
        S[:3, :3] *= scale
        iT = np.linalg.inv(T)
        own = [S if isinstance(n.data, Camera) else T for n in self.nodes]
        nodes = []
        for n, a in zip(self.nodes, own, strict=True):
            before = T if n.parent < 0 else own[n.parent]
            nodes.append(replace(n, matrix=before @ np.asarray(n.matrix, float) @ np.linalg.inv(a),
                                 data=_data_in_basis(n.data, T, iT, np.asarray(turn, float), scale)))
        return replace(self, nodes=nodes)


def _data_in_basis(d, T: np.ndarray, iT: np.ndarray, turn: np.ndarray, scale: float):
    if isinstance(d, Mesh):
        skin = None if d.skin is None else replace(d.skin, bind=T @ d.skin.bind @ iT)
        shapes = {k: (at, np.asarray(by, float) @ T[:3, :3].T) for k, (at, by) in d.shapes.items()}
        return replace(d, points=moved(T, d.points), skin=skin, shapes=shapes,
                       normals=None if d.normals is None else np.asarray(d.normals) @ turn.T)
    if isinstance(d, MeshFrames):
        return MeshFrames([_data_in_basis(m, T, iT, turn, scale) for m in d.frames])
    if isinstance(d, Points):
        pts = [moved(T, p) for p in d.points] if isinstance(d.points, list) else moved(T, d.points)
        return replace(d, points=pts, widths=np.asarray(d.widths) * scale)
    if isinstance(d, Curves):
        return replace(d, points=moved(T, d.points), widths=np.asarray(d.widths) * scale)
    if isinstance(d, Camera):
        return replace(d, near=d.near * scale, far=d.far * scale)
    if isinstance(d, Skeleton):
        return replace(d, bind=T @ d.bind @ iT, local=T @ d.local @ iT)
    return d


def first_faces(d: Doc, what: str, notes: list[str]) -> list[Node]:
    """``d``'s nodes for a format that cannot change a mesh's faces: such a mesh keeps its first frame, and is noted."""
    out = []
    for n in d.nodes:
        if isinstance(n.data, MeshFrames):
            notes.append(f"{n.name}: {what} cannot hold faces that change over time; the first frame is written (USD and "
                         "Alembic keep them all)")
            n = replace(n, data=n.data.frames[0] if n.data.frames else None)
        out.append(n)
    return out


def moved(m: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Points ``p`` (N, 3) or (F, N, 3) through ``m`` (4, 4) or (F, 4, 4)."""
    m, p = np.asarray(m, float), np.asarray(p, float)
    return p @ np.swapaxes(m[..., :3, :3], -1, -2) + m[..., None, :3, 3]


def between(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """The placement ``w`` of the way from ``a`` to ``b``, matrices (..., 4, 4): its turn goes along the shortest arc,
    its place and its stretch in straight lines. Blending the matrices themselves would shrink what turns."""
    from scipy.spatial.transform import Rotation

    def parts(m):
        u, s, vt = np.linalg.svd(m[..., :3, :3])
        flip = np.where(np.linalg.det(u @ vt) < 0, -1.0, 1.0)[..., None, None]
        return flip * (u @ vt), flip * (np.swapaxes(vt, -1, -2) * s[..., None, :] @ vt)

    (ra, sa), (rb, sb) = parts(a), parts(b)
    turn = Rotation.from_matrix((np.swapaxes(ra, -1, -2) @ rb).reshape(-1, 3, 3)).as_rotvec()
    part = Rotation.from_rotvec(w * turn).as_matrix().reshape(ra.shape)
    out = (1.0 - w) * a + w * b
    out[..., :3, :3] = ra @ part @ ((1.0 - w) * sa + w * sb)
    return out


def reversed_corners(counts: np.ndarray) -> np.ndarray:
    """Corner numbers with every polygon's corners in the opposite order."""
    counts = np.asarray(counts, np.int64)
    end = np.cumsum(counts)
    return np.repeat(end + end - counts - 1, counts) - np.arange(counts.sum())


def facing(m: Mesh, place: np.ndarray) -> Mesh:
    """``m`` for points that ``place`` has already moved: a mirroring matrix turns every face inside out, so its corners
    go round the other way."""
    if np.linalg.det(np.asarray(place, float).reshape(-1, 4, 4)[0, :3, :3]) >= 0:
        return m
    t = reversed_corners(m.counts)
    return replace(m, indices=np.asarray(m.indices)[t], uv=None if m.uv is None else np.asarray(m.uv)[t],
                   normals=None if m.normals is None else np.asarray(m.normals)[t])


def triangles(counts: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fan triangles of polygons, as (corner numbers (T, 3), polygon of each triangle (T,)). ``indices[corners]`` gives
    the points; per-corner UVs and normals follow by the same corner numbers. Polygons under 3 corners are dropped."""
    counts = np.asarray(counts, np.int64)
    if (counts < 0).any() or counts.sum() != len(indices):
        raise InterchangeError("the polygon sizes do not add up to the corner list")
    start = np.concatenate([[0], np.cumsum(counts)])[:-1]
    n = np.maximum(counts - 2, 0)
    poly = np.repeat(np.arange(len(counts)), n)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    s = start[poly]
    return np.stack([s, s + k + 1, s + k + 2], 1), poly


def trs(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Move (..., 3), turn as a unit quaternion (..., 4) in (x, y, z, w), and scale (..., 3) of matrices without
    shear. A mirrored matrix gets a negative x scale. Quaternions along the first axis take the short way round."""
    m = np.asarray(m, float)
    a = m[..., :3, :3]
    s = np.linalg.norm(a, axis=-2)
    s[..., 0] = np.where(np.linalg.det(a) < 0, -s[..., 0], s[..., 0])
    r = a / np.where(np.abs(s) < 1e-30, 1.0, s)[..., None, :]
    q = quat_of(r)
    if q.ndim == 2:
        flip = np.cumprod(np.where((q[1:] * q[:-1]).sum(-1) < 0, -1.0, 1.0))
        q[1:] *= flip[:, None]
    return m[..., :3, 3].copy(), q, s


def quat_of(r: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 3, 3) as quaternions (x, y, z, w), taking the best-conditioned of the four forms."""
    r = np.asarray(r, float)
    xx, yy, zz = r[..., 0, 0], r[..., 1, 1], r[..., 2, 2]
    sq = np.stack([1 + xx - yy - zz, 1 - xx + yy - zz, 1 - xx - yy + zz, 1 + xx + yy + zz], -1)
    a, b, c = r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]
    d, e, f = r[..., 0, 1] + r[..., 1, 0], r[..., 0, 2] + r[..., 2, 0], r[..., 1, 2] + r[..., 2, 1]
    forms = np.stack([np.stack([sq[..., 0], d, e, a], -1), np.stack([d, sq[..., 1], f, b], -1),
                      np.stack([e, f, sq[..., 2], c], -1), np.stack([a, b, c, sq[..., 3]], -1)], -2)
    best = np.argmax(sq, -1)
    q = np.take_along_axis(forms, best[..., None, None], -2)[..., 0, :]
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(n > 0, q / np.where(n > 0, n, 1.0), [0.0, 0.0, 0.0, 1.0])


def matrix_of(t: np.ndarray, q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The inverse of :func:`trs`."""
    t, q, s = np.asarray(t, float), np.asarray(q, float), np.asarray(s, float)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q / np.where(n > 0, n, 1.0), -1, 0)
    r = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                  np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                  np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)
    shape = np.broadcast_shapes(t.shape[:-1], q.shape[:-1], s.shape[:-1])
    m = np.zeros((*shape, 4, 4))
    m[..., :3, :3] = r * s[..., None, :]
    m[..., :3, 3] = t
    m[..., 3, 3] = 1.0
    return m


def unique_names(names: list[str], bad: str = "/") -> list[str]:
    """``names`` made different from each other, with the characters in ``bad`` replaced."""
    out: list[str] = []
    used: set[str] = set()
    tried: dict[str, int] = {}
    for name in names:
        base = "".join("_" if c in bad or not c.isprintable() else c for c in name) or "object"
        new, k = base, tried.get(base, 0)
        while new in used:
            k += 1
            new = f"{base}_{k}"
        tried[base] = k
        used.add(new)
        out.append(new)
    return out


def rigid(m: np.ndarray) -> np.ndarray:
    """``m`` without its scale. Files in other units often hang cameras under scaled nodes; a camera ignores that."""
    t, q, s = trs(m)
    return matrix_of(t, q, np.ones_like(s))


def still(a: np.ndarray, tol: float = 0.0) -> bool:
    """True when every sample along the first axis is the same."""
    a = np.asarray(a)
    return bool(len(a) < 2 or np.abs(a - a[:1]).max(initial=0.0) <= tol)
