# SPDX-License-Identifier: GPL-3.0-or-later
"""A creator character's body wearing a :class:`skin_recipe.Skin` (docs/characters/SKIN.md).

The body's smooth rest skin becomes one brick store, once per body: its shape, and for every texel of its skin tiles where
on the body that is (part weights, veins). A skin is then only worked out at those texels, so another tone or a few more
freckles bakes in seconds. Both are kept in a cache folder (``cache_dir``); what is missing there is made again. A render
poses the store with a shell map over the solver's skin, as imported bodies do; the live view draws one colour a mesh point.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..unified import bricks as B
from . import recipe_maps as RM
from . import skin_recipe as R
from . import skin_relief as RL
from .regions import nails, vein_field, veins
from .skin_maps import CHANNELS, NAMES
from .skin_surface import CharacterSource

VERSION = 10  # of what the cache holds: raise it when the bake changes
DETAIL_MM = 1.0  # the skin's cell and texel
DETAIL_RANGE = (0.5, 4.0)
TILE_R = 8
SHELL_STEPS = 2  # Loop steps of the shell over the solver's skin
SHELL_LEAST = 1e-3  # m, a skin cell: any thinner and specks of the fold under the closed lid fall outside
KEEP_BODIES, KEEP_SKINS = 12, 4
ROOM = 6e9  # bytes: bodies past KEEP_BODIES stay while all fit in this, so the small ones of a crowd do
_lock = threading.RLock()


def cache_dir() -> Path:
    from .creator_commands import characters_dir

    env = os.environ.get("ORRUNFX_SKIN_CACHE")
    return Path(env) if env else characters_dir().parent / "skin-cache"


# -- the body ---------------------------------------------------------------------------------------------------------
def source_of(ch, levels: int = 3) -> CharacterSource:
    """A character package's body as the skin tools take it. The creator's bodies have the human species' triangles, so
    its masks (lips, ears, nose) are theirs; another body goes without."""
    from splatchar.family.species import human_species

    b, sk, sp = ch.body, ch.skeleton, human_species()
    faces = np.asarray(b.face_indices, np.int64).reshape(-1, 3)
    same = np.array_equal(faces, np.asarray(sp.faces))
    masks = {k: np.asarray(v, np.float64) for k, v in sp.masks.items()} if same else {}
    return CharacterSource.from_arrays(ch.name, b.points, faces, sk.joints, np.asarray(sk.bind)[:, :3, 3],
                                       b.joint_indices, b.joint_weights, masks=masks, levels=levels)  # fmt: skip


def is_creator_body(ch) -> bool:
    """A body this look can be made for: grown in the creator, on the human species' skin."""
    from splatchar.family.species import human_species

    b = ch.body
    return len(b.face_indices) == 3 * len(human_species().faces) and np.array_equal(
        np.asarray(b.face_indices).reshape(-1, 3), human_species().faces)


def _depth_in_skin(q: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """How many times each point is inside the skin: crossings of a ray along +z, front faces less back faces. Right also where
    the skin folds onto itself, where the nearest point's normal can't tell the sides apart. ``tri`` (t, 3, 3)."""
    a, b, c = (tri[:, k, :] for k in range(3))
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    ok = np.abs(area) > 1e-16
    a, b, c, area = a[ok], b[ok], c[ok], area[ok]
    out = np.zeros(len(q), np.int64)
    if not len(q) or not len(a):
        return out
    # triangles sorted by the 1 mm squares they reach, so that a ray meets only those of its own square
    step, low = 1e-3, q[:, :2].min(0)
    wide, high = (np.floor((q[:, :2].max(0) - low) / step).astype(np.int64) + 1).tolist()
    corners = np.stack([a, b, c])[..., :2]
    lo = np.maximum(np.floor((corners.min(0) - low) / step).astype(np.int64), 0)
    hi = np.minimum(np.floor((corners.max(0) - low) / step).astype(np.int64), [wide - 1, high - 1])
    span = np.maximum(hi - lo + 1, 0)
    n = span.prod(1)
    t = np.repeat(np.arange(len(a)), n)
    k = np.arange(len(t)) - np.repeat(np.cumsum(n) - n, n)
    square = (lo[t, 0] + k % np.maximum(span[t, 0], 1)) * high + lo[t, 1] + k // np.maximum(span[t, 0], 1)
    order = np.argsort(square, kind="stable")
    t, square = t[order], square[order]
    mine = np.floor((q[:, :2] - low) / step).astype(np.int64) @ [high, 1]
    first = np.searchsorted(square, mine)
    count = np.searchsorted(square, mine, side="right") - first
    for i in range(0, len(q), 20000):
        m = count[i : i + 20000]
        of = np.repeat(np.arange(i, i + len(m)), m)
        s = t[np.repeat(first[i : i + 20000], m) + np.arange(len(of)) - np.repeat(np.cumsum(m) - m, m)]
        (x, y, z), A, B_, C = q[of].T, a[s], b[s], c[s]
        u = ((B_[:, 0] - x) * (C[:, 1] - y) - (B_[:, 1] - y) * (C[:, 0] - x)) / area[s]
        v = ((C[:, 0] - x) * (A[:, 1] - y) - (C[:, 1] - y) * (A[:, 0] - x)) / area[s]
        w = 1 - u - v
        hit = (u >= 0) & (v >= 0) & (w > 0) & (u * A[:, 2] + v * B_[:, 2] + w * C[:, 2] > z)
        np.add.at(out, of[hit], np.sign(area[s[hit]]).astype(np.int64))
    return out


def open_lids(src):
    """The skin's distance with the lids open: the solver's skin is closed over the eyes, and its shape there is the lids. Part
    of the bricks and not an edit over them, because a renderer reads the bricks alone."""
    from .stores import FISSURE, SIDES, _inverse, eye_frame, fissure_sdf

    frames = [eye_frame(src, side) for side in SIDES if src.has(f"{side}_eye")]
    near = FISSURE[0] + 0.015
    folds = []  # the skin round each eye, in its frame
    for xf in frames:
        t = _inverse(xf, src.surface.points)[src.surface.faces]
        folds.append(t[(np.abs(t[..., :2]).min(1) < near + 0.002).all(1) & (t[..., 2].max(1) > 0)])

    def distance(p: np.ndarray) -> np.ndarray:
        d = np.array(src.distance(p), np.float64)
        for xf, tri in zip(frames, folds, strict=True):
            q = _inverse(xf, p)
            on = np.nonzero((np.abs(q[:, :2]) < near).all(1) & (q[:, 2] > 0.006) & (q[:, 2] < 0.05) & (np.abs(d) < 0.02))[0]
            if len(on):  # the closed lids' fold has the wrong side in front of it
                d[on] = np.where(_depth_in_skin(q[on], tri) > 0, -1.0, 1.0) * np.abs(d[on])
            on = np.nonzero(np.linalg.norm(p - xf[:, 3], axis=1) < FISSURE[0] + 0.03)[0]
            if len(on):
                cut = np.maximum(fissure_sdf(_inverse(xf, p[on])), np.linalg.norm(p[on] - xf[:, 3], axis=1) - FISSURE[0] - 0.02)
                d[on] = -B._smin(-d[on], cut, 0.0012)
        return d

    return distance


@lru_cache(maxsize=1)
def reference() -> R.Reference:
    """Where marks may go, on the species' own body: the same for every creator character."""
    from splatchar.family.species import human_species

    sp = human_species()
    rig: Any = sp.rig
    src = CharacterSource.from_arrays("reference", sp.base, sp.faces, rig["joints"], np.asarray(rig["bind"])[:, :3, 3],
                                      rig["joint_indices"], rig["joint_weights"],
                                      masks={k: np.asarray(v, np.float64) for k, v in sp.masks.items()})  # fmt: skip
    s = src.surface
    tri = s.points[s.faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(fn, axis=1)
    centre = tri.mean(1)
    pr = src.probe(centre, np.arange(len(tri)), np.full((len(tri), 3), 1 / 3))
    return R.Reference(0.5 * size, centre, R.part_weights(src, pr, fn / np.maximum(size, 1e-30)[:, None], nails(src)))


def _mask_at(p: np.ndarray, n: np.ndarray, value) -> np.ndarray:
    """A mask worked out at rest points, as any value is on a geometry's points."""
    from ..core.geometry import Geometry
    from ..core.value_use import Here

    g = Geometry.from_points(np.asarray(p, float))
    g.set_attrib("point", "N", np.asarray(n, float))
    a = np.asarray(Here(g, "point").read(value)[0], float)
    a = np.broadcast_to(a, (len(p), *a.shape[1:]))
    return a if a.ndim == 1 else a.mean(1)


def _points(src: CharacterSource, p, n, weights, vein) -> R.Points:
    s = src.surface

    def on(value):
        def mask(face, bary):
            tri = s.faces[face]
            return _mask_at(np.einsum("mk,mkc->mc", bary, s.points[tri]),
                            np.einsum("mk,mkc->mc", bary, src.vertex_normals[tri]), value)  # fmt: skip

        return mask

    return R.Points(p, n, weights, vein, reference(), lambda marks: marks.points(s), lambda v: _mask_at(p, n, v), on)


class SkinBody:
    """One body, ready to wear skins."""

    def __init__(self, package: str | Path, detail_mm: float = DETAIL_MM):
        from splatchar.package import read_character

        self.ch = read_character(str(package))
        if not is_creator_body(self.ch):
            raise ValueError("skin nodes need a character made in the creator (an imported body has its file's skin)")
        lo, hi = DETAIL_RANGE
        if not lo <= detail_mm <= hi:
            raise ValueError(f"skin detail must be {lo} to {hi} mm")
        self.src = source_of(self.ch)
        self.cell = detail_mm * 1e-3
        h = hashlib.sha256(json.dumps([VERSION, detail_mm, TILE_R]).encode())
        for a in (self.src.mesh_points, self.src.mesh_faces, self.src.joints, self.src.weights):
            h.update(np.ascontiguousarray(a).tobytes())
        self.folder = cache_dir() / h.hexdigest()[:20]
        self._shape: tuple | None = None
        self._shell: Any = None
        self._bared: tuple[int, np.ndarray] | None = None
        self._skins: dict[str, B.BrickStore] = {}

    # -- the shape and where its texels are ---------------------------------------------------------------------------
    def shape(self) -> tuple[B.BrickStore, R.Points, np.ndarray, np.ndarray]:
        """(the store without skin, its texels as points, each tile's brick, its facing)."""
        with _lock:
            if self._shape is None:
                self._shape = self._open_shape() or self._bake_shape()
            try:
                os.utime(self.folder)  # used last: pruned last
            except OSError:
                pass
            return self._shape

    def _open_shape(self):
        try:
            with np.load(self.folder / "texels.npz") as z:
                a = {k: z[k] for k in z.files}
            st = B.open_store(self.folder / "shape")
        except (OSError, ValueError, KeyError, EOFError):
            return None
        w = {k[2:]: a[k].astype(np.float64) / 255.0 for k in a if k.startswith("w_")}
        return st, _points(self.src, a["p"].astype(np.float64), a["n"], w, (a["dv"], a["rv"])), a["brick"], a["facing"]

    def _bake_shape(self):
        from ..unified.colour_quality import Tiles
        from .stores import frame_xf, skin_samples

        src, cell, xf = self.src, self.cell, frame_xf(np.zeros(3), np.eye(3))
        s = src.surface
        box = np.stack([s.points.min(0) - 0.004, s.points.max(0) + 0.004])
        st = B.BrickStore.from_distance(open_lids(src), box, cell, edges=None, name="skin")
        side = B.BRICK * cell
        smp = skin_samples(src, st, xf, box, side / TILE_R)
        # each texel's own place: the samples' places in their bricks, fitted like any other texture
        local = (smp.rel / side - np.floor(smp.rel / side)) * 200.0 + 25.0
        t = Tiles(side, TILE_R).fit(smp.rel, smp.facing, local.astype(np.float32), iters=8)
        bp = t.keys >> 10
        coord = np.stack([bp >> 34, (bp >> 17) & ((1 << 17) - 1), bp & ((1 << 17) - 1)], 1)
        facing, brick = (t.keys & 1023).astype(np.int64), st.levels[0].find(coord)
        ok = brick >= 0
        coord, facing, brick, img = coord[ok], facing[ok], brick[ok], t.img[ok][..., :3]
        p = ((img.astype(np.float64) - 25.0) / 200.0 + coord[:, None]).reshape(-1, 3) * side + st.origin
        nail_list, vein_list = nails(src), veins(src, 0)
        lines = RM.recipe_source(src, nail_list) if cell <= RL.FINEST else None
        if lines is not None:
            lines.crease_distance(p[:1])  # what the parts share is made before they start
        src.vertex_normals  # noqa: B018
        across = np.repeat(facing, TILE_R * TILE_R)

        def some(a: int) -> tuple:
            q, face, bary = src.distance.closest(p[a : a + 200_000])
            n = np.einsum("mk,mkc->mc", bary, src.vertex_normals[s.faces[face]])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
            w = R.part_weights(src, src.probe(q, face, bary), n, nail_list)
            way = np.zeros((len(q), 2))
            if lines is not None:
                w["friction"] = RM._ridge_mask(src, lines, q, n, w)
                way = RM._facing_vector(*RM.tension(src, q, n, w), across[a : a + 200_000])
            return q, n, *vein_field(vein_list, q), way, w

        with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            *got, ws = zip(*pool.map(some, range(0, len(p), 200_000)), strict=True)
        ps, ns, dv, rv, flow = (np.concatenate(x) for x in got)
        out: dict[str, Any] = {"p": ps.astype(np.float32), "n": ns.astype(np.float32), "dv": dv.astype(np.float32), "rv": rv.astype(np.float32),
               "brick": brick, "facing": facing,
               **{f"w_{k}": np.round(np.clip(np.concatenate([w[k] for w in ws]), 0, 1) * 255).astype(np.uint8)
                  for k in ws[0]}}  # fmt: skip
        if lines is not None:
            RL.bake_shape(src, st, lines, xf, box, brick, facing, np.concatenate([w["friction"] for w in ws]), flow, TILE_R)
        self._write(self.folder / "shape", lambda f: B.save(st, f))
        tmp = self.folder / f"texels.{os.getpid()}.tmp.npz"
        try:
            np.savez(tmp, **out)
            os.replace(tmp, self.folder / "texels.npz")
        except OSError:
            tmp.unlink(missing_ok=True)
        _prune(cache_dir(), KEEP_BODIES, room=ROOM)
        w = {k[2:]: v.astype(np.float64) / 255.0 for k, v in out.items() if k.startswith("w_")}
        return st, _points(src, out["p"].astype(np.float64), out["n"], w, (out["dv"], out["rv"])), brick, facing

    @staticmethod
    def _write(folder: Path, save) -> None:
        """A folder that is there only when it is whole; nothing when the disk can't take it (it is baked again)."""
        tmp = folder.with_name(f"{folder.name}.{os.getpid()}.tmp")
        try:
            tmp.parent.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(tmp, ignore_errors=True)
            save(tmp)
            if folder.exists():
                shutil.rmtree(folder)
            os.replace(tmp, folder)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)

    # -- skins ----------------------------------------------------------------------------------------------------------
    def key(self, skin: R.Skin, seed: int, extra: str = "") -> str:
        s = {**R.SURFACE, **skin.surface}
        rest = json.dumps([seed, *(s[k] for k in ("roughness", "oiliness", "scatter", "pores", "wrinkles", "definition"))])
        return hashlib.sha256((skin.key(extra) + rest).encode()).hexdigest()[:20]

    def ready(self, key: str) -> bool:
        return key in self._skins or (self.folder / key / "meta.json").is_file()

    def store(self, skin: R.Skin, seed: int = 0, extra: str = "") -> B.BrickStore:
        """The body wearing ``skin``: the shape with the renderer's skin tiles, roughness and pigment."""
        key = self.key(skin, seed, extra)
        with _lock:
            if key not in self._skins:
                st = None
                if (self.folder / key / "meta.json").is_file():
                    try:
                        st = B.open_store(self.folder / key)
                        os.utime(self.folder / key)
                    except (OSError, ValueError, KeyError):
                        st = None
                if st is None:
                    st = self._bake_skin(skin, seed)
                    self._write(self.folder / key, lambda f: B.save(st, f))
                    _prune(self.folder, KEEP_SKINS, skip=("shape",))
                while len(self._skins) >= 2:
                    self._skins.pop(next(iter(self._skins)))
                self._skins[key] = st
            return self._skins[key]

    def _bake_skin(self, skin: R.Skin, seed: int) -> B.BrickStore:
        import copy

        bare, at, brick, facing = self.shape()
        got = R.values(skin, at, seed)
        st = copy.copy(bare)  # the shape's arrays are shared, the levels get tiles of their own
        st.levels = [copy.copy(lv) for lv in bare.levels]
        for lv in st.levels:
            lv.tiles, lv._decoded = dict(lv.tiles), {}
        st.tile_channels = dict(bare.tile_channels)

        def put(ch: B.TileChannel, vals: np.ndarray) -> None:
            RL.put(st, ch, brick, facing, vals)

        for name in ("skin_epi", "skin_derm"):
            cols = [NAMES.index(c) for c in CHANNELS[name]]
            put(B.TileChannel(name, "f16", TILE_R, "skin", tuple(float(x) for x in np.median(got.v[:, cols], 0))), got.v[:, cols])
        rough = got.roughness * 255.0
        put(B.TileChannel("roughmetal", "bc5", TILE_R, "linear", (float(np.median(rough)), 0.0, 0.0)), rough)
        if (got.pigment < 0.999).any():
            from .look_read import _to_srgb

            put(B.TileChannel("colour", "bc7", TILE_R, "srgb", (255.0, 255.0, 255.0)), _to_srgb(got.pigment) * 255.0)
        if "friction" in at.weights:
            s, tone = {**R.SURFACE, **skin.surface}, skin.base("tone")
            RL.wear(st, brick, facing, at.p, at.weights, TILE_R, float(tone.p["age"] if tone is not None else R.TONE["age"]),
                    float(s["pores"]), float(s["wrinkles"]), seed, float(s["definition"]))  # fmt: skip
        return st

    def eyes(self, world: np.ndarray) -> list[np.ndarray]:
        """Each eye's place (3x4, ``skin_eyes``' frame to world) with the joints at ``world`` (J, 4, 4)."""
        from .skin_eyes import carried
        from .stores import SIDES, eye_frame

        sk = self.ch.skeleton
        return carried(sk.joints, sk.bind, world, {s: eye_frame(self.src, s) for s in SIDES if self.src.has(f"{s}_eye")})

    def _bare(self, shell, hidden: np.ndarray) -> np.ndarray:
        """Which of the shell is not under clothes."""
        from scipy.spatial import KDTree

        key = hash(hidden.tobytes())
        if self._bared is None or self._bared[0] != key:
            mid = np.asarray(shell.rest_shell, float)[shell.tets].mean(1)
            self._bared = key, ~hidden[KDTree(self.src.mesh_points).query(mid, workers=-1)[1]]
        return self._bared[1]

    # -- posing -----------------------------------------------------------------------------------------------------------
    def posed_shell(self, posed: np.ndarray, shell_map, hidden: np.ndarray | None = None):
        """The shell that carries the store to the solver's skin ``posed``. The store holds the surface that goes through the
        mesh's points; Loop steps from the surface's control points give the same one. ``hidden``: (P,) points under clothes; the shell there is left out."""
        import copy

        s = self.src.surface
        if len(posed) != len(self.src.mesh_points):
            raise ValueError(f"the skin has {len(self.src.mesh_points):,} points, the body {len(posed):,}")
        with _lock:
            if self._shell is None:
                rest = s.control.solve(self.src.mesh_points)
                kept, depths = self.folder / "shell.npz", None
                try:
                    with np.load(kept) as z:
                        depths = (z["h_in"], z["h_out"])
                except (OSError, ValueError, KeyError, EOFError):
                    pass
                sh = shell_map.build(rest, s.control_faces, name="skin", subdivide=SHELL_STEPS, least=SHELL_LEAST, depths=depths)
                if depths is None:
                    tmp = self.folder / f"shell.{os.getpid()}.tmp.npz"
                    try:
                        np.savez(tmp, h_in=sh.depths[0], h_out=sh.depths[1])
                        os.replace(tmp, kept)
                    except OSError:
                        tmp.unlink(missing_ok=True)
                self._shell = sh
        sh = copy.copy(self._shell)
        sh.pose(s.control.solve(np.asarray(posed, np.float64)))
        if hidden is not None:
            sh.tets = sh.tets[self._bare(sh, hidden)]
        sh.drop_inverted()
        sh.trims = True  # skin that touches itself (closed lids, lips) leaves the shell no room for a few specks of it
        return sh


def _prune(folder: Path, keep: int, skip=(), room: float = 0.0) -> None:
    """The ``keep`` folders used last stay, and older ones while all together take under ``room`` bytes."""
    try:
        old = sorted((f for f in folder.iterdir() if f.is_dir() and f.name not in skip and not f.name.endswith(".tmp")),
                     key=lambda f: f.stat().st_mtime, reverse=True)  # fmt: skip
        used = 0.0
        for i, f in enumerate(old):
            if room:
                used += sum(x.stat().st_size for x in f.rglob("*") if x.is_file())
            if i >= keep and used >= room:
                shutil.rmtree(f, ignore_errors=True)
    except OSError:
        pass


@lru_cache(maxsize=4)
def _body(package: str, _stamp: int, detail_mm: float) -> SkinBody:
    return SkinBody(package, detail_mm)


def body(package: str, detail_mm: float = DETAIL_MM) -> SkinBody:
    return _body(package, os.stat(package).st_mtime_ns, detail_mm)


# -- the live view ------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _vertex_points(package: str, _stamp: int) -> tuple[CharacterSource, R.Points]:
    """The mesh's own points, for the live view's colours."""
    from splatchar.package import read_character

    from .stores import _vertex_probe

    src = source_of(read_character(package), levels=1)
    n = len(src.mesh_points)
    face, bary = _vertex_probe(src)
    p, nrm = src.surface.points[:n], src.vertex_normals[:n]
    w = R.part_weights(src, src.probe(p, face[:n], bary[:n]), nrm, nails(src))
    return src, _points(src, p, nrm, w, None)


def vertex_colours(package: str, skin: R.Skin) -> np.ndarray:
    """(V, 3) uint8 sRGB a mesh point: tone, parts and pigment. Marks are smaller than the mesh's triangles, so they show
    in the Rendered view and in renders."""
    from .look_read import _to_srgb

    _src, at = _vertex_points(package, os.stat(package).st_mtime_ns)
    plain = R.Skin(tuple(y for y in skin.layers if y.kind not in R.MARKS), skin.surface)
    return np.round(np.clip(_to_srgb(R.shown(R.values(plain, at))), 0, 1) * 255).astype(np.uint8)


__all__ = ["SkinBody", "body", "cache_dir", "reference", "vertex_colours"]
