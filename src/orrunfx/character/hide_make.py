# SPDX-License-Identifier: GPL-3.0-or-later
"""A character's stones laid out on its resting body and kept (docs/plans/stone-hide.md): ``make`` gives the same ones for
the same choices, ``Hide.field`` their field model, baked once and kept on disk."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import zipfile
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from . import hide as H
from . import pattern as P
from . import stone_field as F
from . import stones as S

VERSION = 12  # of the kept field models: raise it when a stone's shape or colours are worked out another way
FINEST, COARSEST = 0.0005, 0.0016  # m, cells by the stones' size
CELLS = 4.8  # of them across a usual stone's half width
MOST = 20000  # stones on one body

_lock = threading.RLock()


def cache_dir() -> Path:
    from .skin_body import cache_dir as skins

    return skins().with_name("hides")


@dataclass
class Hide:
    """The stones of one body."""

    full: dict  # hide.settings_of
    carried: F.Carried
    cell: float
    key: str
    tris: np.ndarray

    def __post_init__(self):
        self._field: Any = None
        self._shell: Any = None
        self._mesh: tuple | None = None
        self._rgb: np.ndarray | None = None

    def __reduce__(self):  # a playing scene's frames cross to the app one by one: without what is baked
        return Hide, (self.full, self.carried, self.cell, self.key, self.tris)

    @property
    def stones(self) -> S.Stones:
        return self.carried.stones

    def field(self):
        """The stones' field model in the rest pose, baked the first time."""
        with _lock:
            if self._field is None:
                self._field = _kept(self.key, lambda: F.bake(self.stones, self.cell, self.full["full"], self.full["agate"], self.full["band"], self.full["rough"], self.full["vivid"]))
            return self._field

    def material(self) -> dict:
        """The renderer's settings: polished stone that light goes a little way into."""
        g, c = self.full["gloss"], self.full["clear"]
        return {"subsurface": 0.15 + 0.75 * c, "radius": tuple(c * x for x in (0.0050, 0.0030, 0.0018)) if c > 0 else (1e-5,) * 3,
                "bsdf": {"roughness": 0.78 - 0.64 * g, "ior": 1.54, "coat_weight": 0.45 * g * g, "coat_roughness": 0.12 - 0.08 * g, "coat_ior": 1.5}}  # fmt: skip

    def posed_shell(self, posed: np.ndarray, shell_map, bare: np.ndarray | None = None):
        """The shell (``orrunrender.shell.ShellMap``) that carries the field to the skin points ``posed``. ``bare``: which stones are drawn."""
        import copy

        with _lock:
            if self._shell is None:
                q = F.prisms(self.stones)
                self._shell = shell_map(q["rest"], q["tris"], q["h_in"], q["h_out"], q["normals"], name="stones")
        sh = copy.copy(self._shell)
        turn, at = self.carried.moves(posed)
        k = np.repeat(np.arange(len(self.stones)), F.CORNERS + 1)
        sh.pose(np.einsum("mij,mj->mi", turn[k], sh.rest - self.stones.centre[k]) + at[k], np.einsum("mij,mj->mi", turn[k], sh.rest_normals))
        if bare is not None and not bare.all():
            sh.keep_tets(np.repeat(bare, len(sh.tets) // len(bare)))
        sh.trims = True
        return sh

    def bare(self, hidden: np.ndarray | None) -> np.ndarray | None:
        """Which stones are not under clothes; ``hidden``: (V,) skin points that are."""
        return None if hidden is None else ~np.asarray(hidden, bool)[self.carried.face].all(1)

    def mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(points of the resting tops, triangles, which stone each is of, linear colours) for the live views."""
        if self._mesh is None:
            p, t, k = F.solid_mesh(self.stones, 4, self.full["full"], self.full["rough"])
            q = F.local(self.stones, k, p)
            self._mesh = p, t, k, F.agate(self.stones, k, q, 0.6 * self.full["agate"], self.full["band"], self.full["vivid"])
        return self._mesh

    @property
    def rgb(self) -> np.ndarray:
        """(points of ``mesh``, 3) uint8 sRGB."""
        if self._rgb is None:
            from .marble import _to_srgb

            self._rgb = np.round(255 * _to_srgb(self.mesh()[3])).astype(np.uint8)
        return self._rgb

    def palette(self, bare: np.ndarray | None = None, most: int = 12) -> tuple[dict, dict]:
        """The stones sorted into a few colours, for files that keep one a material: ({part: (material, sRGB, roughness)}, {part: triangles of
        ``posed_mesh``})."""
        from scipy.cluster.vq import kmeans2

        from .marble import _to_srgb

        c = F.rich(self.stones, self.full["vivid"])[:, 0]
        k = min(most, len(np.unique(c.round(3), axis=0)))
        mid, of = kmeans2(c, k, seed=1, minit="++")
        which = self.mesh()[2][self.mesh()[1][:, 0]]
        tri = of[which if bare is None else which[bare[which]]]
        used = [j for j in range(k) if (tri == j).any()]
        rough = self.material()["bsdf"]["roughness"]
        looks = {f"stone {n + 1}": ("granite", tuple(float(x) for x in _to_srgb(mid[j])), rough) for n, j in enumerate(used)}
        return {"": next(iter(looks.values())), **looks}, {f"stone {n + 1}": np.nonzero(tri == j)[0] for n, j in enumerate(used)}

    def posed_mesh(self, posed: np.ndarray, bare: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(points, triangles) of the tops with the skin at ``posed``."""
        p, t, k, _c = self.mesh()
        turn, at = self.carried.moves(posed)
        return np.einsum("mij,mj->mi", turn[k], p - self.stones.centre[k]) + at[k], t if bare is None else t[bare[k[t[:, 0]]]]


@dataclass
class Worn:
    """What a character's ``hide`` puts on it, as the views and the renders draw it."""

    stones: Hide | None
    package: str
    marble: dict  # hide.MARBLE's settings
    seed: int

    def __post_init__(self):
        self._tops: tuple | None = None

    def __reduce__(self):
        return Worn, (self.stones, self.package, self.marble, self.seed)

    @property
    def marbled(self) -> bool:
        return self.marble["amount"] > 0 or self.marble["eyes"] > 0 or (self.marble["own"] > 0 and self._own() is not None)

    def tops(self, points: np.ndarray, hidden: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(points, triangles, sRGB colours (uint8)) of the stones over the skin ``points``, for the live views."""
        assert self.stones is not None
        if self._tops is None or self._tops[0] is not points or self._tops[1] is not hidden:
            p, t = self.stones.posed_mesh(points, self.stones.bare(hidden))
            self._tops = points, hidden, (p.astype(np.float32), np.ascontiguousarray(t, np.uint32), self.stones.rgb)
        return self._tops[2]

    def _rest(self) -> np.ndarray:
        return _body(self.package, Path(self.package).stat().st_mtime_ns).points

    def skin_rgb(self, rgb: np.ndarray | None, skin: np.ndarray | None = None) -> np.ndarray:
        """The marble on the skin's points for the live views, over the colours they had. ``skin``: which points are skin
        (``BodyLook.skin_points``); clothes, teeth and nails of a file's own keep their colours."""
        return _live_marble(self.package, Path(self.package).stat().st_mtime_ns, json.dumps(self.marble), self.seed,
                            None if rgb is None else np.ascontiguousarray(rgb, np.uint8).tobytes(), None if skin is None else skin.tobytes(), self._own())  # fmt: skip

    def _own(self):
        if self.stones is None or not self.stones.full["copies"].get("placed"):
            return None
        return _own_skin(self.package, Path(self.package).stat().st_mtime_ns, self.stones.full["pattern"], P.stamp(self.stones.full["pattern"]))

    def _beside(self):
        """The stones on the resting skin, for the grooves between them; None without stones."""
        return None if self.stones is None else F.Distance(self.stones.stones, self.stones.full["full"])

    def walk(self) -> dict:
        """How light goes through the marble: the renderer's skin settings."""
        return {"scatter": float(1.0 + (1.6 * 0.3 ** self.marble["clear"] - 1.0) * self.marble["amount"]), "melanin": 0.02, "blood": 0.008}

    def painted(self, store, name: str, exact: bool = False):
        """A skin's store with the marble on it. ``name``: which skin that is, to keep it on disk."""
        from . import marble

        own = self._own()
        key = hashlib.sha256(f"{name}:{own and own.key}:{marble.key(self.marble, self.seed)}:{self.stones and self.stones.key}:{store.folder and Path(store.folder).stat().st_mtime_ns}".encode()).hexdigest()[:24]
        with _lock:
            if key not in _painted:
                while len(_painted) >= 4:
                    _painted.pop(next(iter(_painted)))
                _painted[key] = _kept("m" + key, lambda: marble.painted(store, self.marble, self.seed, exact, _eyes(self.package, Path(self.package).stat().st_mtime_ns), self._beside(), own))
            return _painted[key]

    def look_text(self) -> str:
        """The look of marble on a plain mesh."""
        from ..core import looks as L
        from ..core import values as V

        far = 0.012 * (0.2 + self.marble["clear"])
        return L.dump(L.Shader([L.Lobe(V.const((1.0, 1.0, 1.0)), {"base": V.attr("tint", 3), "sss": V.const(1.0), "radius": V.const((far, 0.55 * far, 0.35 * far)),
                                                                   "roughness": V.const(0.42), "ior": V.const(1.45)})]))  # fmt: skip

    def embers(self, points: np.ndarray, own: tuple[np.ndarray, list[np.ndarray], float] | None = None) -> list[tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]]:
        """The glowing eyes on a body posed at ``points``: (points, triangles, attributes) each. ``own``: the eyes a look draws itself,
        (the points of their cornea, where each is: (3, 4) from the eye's frame in metres, the eyeball's radius); otherwise the body's mesh says."""
        from . import embers

        if self.marble["ember"] <= 0:
            return []
        if own is not None and own[1]:
            unit = [np.c_[np.asarray(m, float)[:3, :3] * own[2], np.asarray(m, float)[:3, 3]] for m in own[1]]
            out_by: list = [embers.form(own[0], own[2])] * len(unit)
        else:
            body = _body(self.package, Path(self.package).stat().st_mtime_ns)
            balls = embers.eyeballs(body)
            unit = [embers.placed(body.points, np.asarray(points, float), x) for x in balls]
            out_by = [embers.stands(body.points, x) for x in balls]
        return embers.meshes(unit, self.marble["ember"], self.seed, out_by)

    def ember_look(self) -> str:
        from ..core import looks as L
        from ..core import values as V

        crust = L.Lobe(V.const((1.0, 1.0, 1.0)), {"base": V.attr("tint", 3), "roughness": V.const(0.12), "ior": V.const(1.4)})
        return L.dump(L.Shader([crust], emit=V.attr("glow", 3)))

    def look_attrs(self, points: np.ndarray, tris: np.ndarray) -> dict[str, np.ndarray]:
        from ..core.character_view import vertex_normals
        from .marble import _to_linear

        return {"N": vertex_normals(points, tris), "tint": _to_linear(self.skin_rgb(None) / 255.0).astype(np.float32)}


_painted: dict[str, Any] = {}
KEEP_BYTES = 6e9  # of kept field models on disk


@lru_cache(maxsize=16)
def _live_marble(package: str, stamp: int, said: str, seed: int, rgb: bytes | None, skin: bytes | None = None, own=None) -> np.ndarray:
    from . import embers, marble

    rest = _body(package, stamp).points
    under = np.full((len(rest), 3), 180, np.uint8) if rgb is None else np.frombuffer(rgb, np.uint8).reshape(-1, 3)
    m = json.loads(said)
    out = marble.vertex_colours(rest, under, m, seed, _eyes(package, stamp), own=own)
    if skin is not None:
        out = np.where(np.frombuffer(skin, bool)[:, None], out, under)
    for i, (ids, mid, r) in enumerate(embers.eyeballs(_body(package, stamp))):  # an eye is no skin
        out[ids] = under[ids]
        if m["ember"] > 0:
            q = (rest[ids] - mid) @ embers.AHEAD / r
            out[ids] = np.round(255 * marble._to_srgb(0.012 + 1.6 * m["ember"] * embers.light(embers.heat(q, seed + i)))).astype(np.uint8)
    return out


@lru_cache(maxsize=8)
def _own_skin(package: str, stamp: int, pattern: str, _said: str):
    """The skin colours the pattern holds, on this body; None without any."""
    from .hide_copy import carried
    from .marble import Own

    got = P.skin(P.find(pattern))
    if got is None:
        return None
    at, colour, was = got
    return Own(carried(_body(package, stamp), was, at)[0], colour)


@lru_cache(maxsize=16)
def _eyes(package: str, stamp: int) -> np.ndarray | None:
    """The fronts of a body's eyes, (2, 3); None where they can't be found."""
    from .hide_copy import landmarks

    try:
        f = landmarks(_body(package, stamp))
    except ValueError:
        return None
    return np.array([f["left eye"], f["right eye"]])


def worn(package: str, hide: dict) -> Worn | None:
    """All that ``Character.hide`` puts on a character; None for nothing. ValueError when this body can't wear it."""
    full = H.settings_of(hide)
    if not full:
        return None
    stones = make(package, hide)
    if stones is None and max(full["marble"][k] for k in ("amount", "eyes", "ember")) <= 0:
        return None
    return _worn(stones, str(package), json.dumps(full["marble"]), full["seed"])


_last: dict[tuple, Worn] = {}


def _worn(stones: Hide | None, package: str, marble: str, seed: int) -> Worn:
    k = (id(stones), package, marble, seed)
    got = _last.get(k)
    if got is None or got.stones is not stones:
        while len(_last) >= 32:
            _last.pop(next(iter(_last)), None)
        got = _last[k] = Worn(stones, package, json.loads(marble), seed)
    return got


def _kept(key: str, bake):
    """A field model from the kept ones, or baked and kept."""
    from ..unified import bricks as B
    from .skin_body import _prune

    d = cache_dir() / key
    try:
        st = B.open_store(d)
        os.utime(d)
        return st
    except (OSError, ValueError, KeyError):
        st = bake()
    tmp = d.with_name(f"{d.name}.{os.getpid()}.tmp")
    try:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.parent.mkdir(parents=True, exist_ok=True)
        B.save(st, tmp)
        shutil.rmtree(d, ignore_errors=True)
        os.replace(tmp, d)
        _prune(cache_dir(), 4, room=KEEP_BYTES)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)  # nowhere to keep it: made again next time
    return st


def cell_for(s: S.Stones, detail: float) -> float:
    return detail or float(np.clip(np.sqrt(np.median(s.area) / np.pi) / CELLS, FINEST, COARSEST))


def lay(body: H.Body, full: dict, pat: dict) -> S.Stones:
    """The stones ``full`` (``hide.settings_of``) asks for."""
    from scipy.spatial import KDTree

    kinds = P.kinds(pat, mixed=full["mixed"])
    copied = S.Stones.none()
    if full["copies"]:
        from . import hide_copy

        if full["copies"].get("placed"):
            copied = hide_copy.placed(body, pat, full["seed"], full["corner"])
        else:
            copied = hide_copy.copied(body, pat, full["copies"], full["seed"], full["corner"])
    # a sculpted ridge is as hard to grow by as a brow plate, and as whole
    hard = copied.bend.any(1)
    ridges, copied = copied.take(hard), copied.take(~hard)
    grown = S.Stones.none()
    if "brows" in full["areas"]:
        from .hide_copy import brows

        own = brows(body, full["areas"]["brows"], list(full["areas"]).index("brows"), kinds, full["seed"])
        copied = S.clear_of(copied, own)
        ridges = S.Stones.joined([ridges, S.clear_of(own, ridges)])
    if full["areas"]:
        copied, grown = _grown(body, full, pat, kinds, copied, ridges)
        grown = S.clear_of(grown, ridges)
    out = S.Stones.joined([ridges, copied, grown])  # (the sculpted ridges first)
    if full["rubbed"] and len(out):
        out = out.take(H._dabbed(out.centre, full["rubbed"]) <= 0)
    if not len(out):
        return out
    out = _by_hand(body, out, full["edits"])
    if not len(out):
        return out
    r = np.sqrt(out.area / np.pi)
    around, nn, _t, _w = S.spread(body.points, body.tris, min(4e-6, max(float(np.median(r)) ** 2 / 6, 1.5e-6)), 2)
    tree = KDTree(around)
    whole = int((out.bend.any(1) & (out.layer < 0)).sum())
    return F.eased(_seated(body, S.fitted(out, tree, around), whole), full["full"], whole=whole)


def _seated(body: H.Body, s: S.Stones, whole: int = 0) -> S.Stones:
    """The stones with their rims drawn in where one would stand clear of the skin; the first ``whole`` stay as they were sculpted."""
    from .skin_surface import MeshDistance

    mesh = MeshDistance(body.points, body.tris)
    line, todo = s.outline.copy(), np.arange(whole, len(s))
    for _ in range(10):
        if not len(todo):
            break
        t = replace(s.take(todo), outline=line[todo])
        k = np.repeat(np.arange(len(t)), S.SIDES)
        x = (S.AROUND[None] * t.outline[..., None]).reshape(-1, 2)
        rim = np.einsum("mji,mj->mi", t.frame[k], np.c_[x, F.sag(t, k, x[:, 0], x[:, 1])]) + t.centre[k]
        c, f, w = mesh.closest(rim)
        up = np.einsum("ij,ij->i", rim - c, _smooth_normals(body, np.asarray(f), np.asarray(w, float))).reshape(-1, S.SIDES)
        clear = up > 0.8 * t.deep[:, None]
        soft = np.maximum(clear, 0.6 * (np.roll(clear, 1, 1) | np.roll(clear, -1, 1)))
        line[todo] *= 1 - 0.09 * soft
        todo = todo[clear.any(1)]
    keep = np.ones(len(s), bool)
    keep[todo] = False  # nothing holds it there
    return replace(s, outline=line).take(keep)


def _grown(body: H.Body, full: dict, pat: dict, kinds: S.Kinds, copied: S.Stones, ridges: S.Stones) -> tuple[S.Stones, S.Stones]:
    """(what was copied, its rims kept off the rest; the stones of the areas). None grows under ``ridges``, and they grow right up to them."""
    from concurrent.futures import ThreadPoolExecutor

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import KDTree

    from .skin_surface import MeshDistance

    names = list(full["areas"])
    on = lambda t, w: lambda v: np.einsum("nk,nk->n", w, v[body.tris[t]])  # noqa: E731
    # where they lie at all is found on a coarse spread first: the whole body as fine as a finger's stones need is too much
    rough, n0, t0, w0 = S.spread(body.points, body.tris, 1e-5, 1)
    area = H.places(body, full, rough, n0, on(t0, w0))[0]
    if not (area >= 0).any():
        return copied, S.Stones.none()
    rough = rough[area >= 0]
    # parts of the body that don't touch are laid side by side
    pairs = KDTree(rough).query_pairs(0.025, output_type="ndarray")
    count, part = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), (len(rough), len(rough))), directed=False)
    order = np.lexsort([[rough[part == k].mean(0)[i].round(3) for k in range(count)] for i in range(3)])
    part = np.argsort(order)[part]
    middle = body.points[body.tris].mean(1)
    reach = 0.01 + np.linalg.norm(body.points[body.tris[:, 0]] - middle, axis=1)
    far, near = KDTree(rough).query(middle)
    there = far < reach
    fine = float(np.median(kinds.size)) * min((full["areas"][x]["size"] * 0.5 * (1 + full["areas"][x]["small_edge"])) ** 2 for x in names) / S.PER_STONE
    skins = []
    mesh = MeshDistance(body.points, body.tris)
    for k in range(count):
        sub = np.nonzero(there & (part[near] == k))[0]
        if not len(sub):
            continue
        p, _n, t, w = S.spread(body.points, body.tris[sub], fine, full["seed"] + k)
        n = _smooth_normals(body, sub[t], w)
        area, way, size, _in = H.places(body, full, p, n, on(sub[t], w))
        # fewer points where the stones are large
        share = np.clip(fine / (np.median(kinds.size) * size**2 / S.PER_STONE), 0, 1)
        ok = (area >= 0) & (np.random.default_rng(full["seed"] + k).random(len(p)) < share)
        if body.cloth is not None:  # stones are on skin, not on a shirt
            ok &= ~body.cloth[body.tris[sub[t]]].all(1)
        ok[ok] &= ~_covered(body, mesh, p[ok], n[ok])
        ok[ok] &= ~S.under(ridges, p[ok])
        if "face" in names:  # not in the mouth and the nostrils (further off: the nose is before the skin between the brows)
            on_face = np.nonzero(ok & (area == names.index("face")))[0]
            ok[on_face] = np.asarray(mesh.ray(p[on_face] + 1e-4 * n[on_face], n[on_face], 0.015)[1]) < 0
        if ok.sum() > 8:
            skins.append(S.Skin(p[ok], n[ok], way[ok], size[ok], area[ok], fine / share[ok]))
    about = sum(float((x.each / x.size**2).sum()) for x in skins) / float(np.mean(kinds.size))
    if about > MOST:
        raise ValueError(f"that is about {about:,.0f} stones and {MOST:,} is the most: make them larger, or grow them on fewer places")
    every = [full["areas"][x] for x in names]
    gap = pat["gap"] * pat["across"] * np.array([a["gap"] for a in every])
    even = np.array([a["even"] for a in every])
    tilt = np.array([a["tilt"] for a in every])
    on_head = np.array([x in ("face", "crown") for x in names])
    held = [KDTree(x.p).query(copied.centre, distance_upper_bound=0.08)[0] < 0.08 if len(copied) else np.zeros(0, bool) for x in skins]

    def one(i: int) -> S.Stones:
        fixed = copied.take(held[i]) if held[i].any() else None
        s = S.grow(skins[i], kinds, gap, full["corner"], even, full["seed"] + 100 * i, fixed)
        if not len(s):
            return s
        # what is behind: further along a limb or down the back; on the head, to the back of it
        way = skins[i].along[KDTree(skins[i].p).query(s.centre)[1]]
        way = np.where(on_head[s.layer][:, None], [0.0, 1.0, 0.35], way)
        flat = np.einsum("nij,nj->ni", s.frame[:, :2], way)
        s.lean = np.where((s.layer >= 0)[:, None], tilt[s.layer][:, None] * flat / np.maximum(np.linalg.norm(flat, axis=1), 0.3)[:, None], s.lean)
        return s

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        got = list(pool.map(one, range(len(skins))))
    if len(copied):
        copied = copied.take(slice(None))
        for h, g in zip(held, got, strict=True):
            m = int(h.sum())
            copied.cell[h] = np.minimum(copied.cell[h], g.cell[:m])
            copied.outline[h] = np.minimum(copied.outline[h], g.outline[:m])
        got = [g.take(slice(int(h.sum()), None)) for h, g in zip(held, got, strict=True)]
    out = S.Stones.joined(got)
    out = out.take(_in_company(out, copied))
    cover, high = (np.array([a[k] for a in every]) for k in ("cover", "height"))
    out = out.take(np.random.default_rng(full["seed"] + 1).random(len(out)) < cover[out.layer])
    big = np.array([a["size"] * min(a["small_edge"], 0.6) for a in every])
    out = out.take(out.area > 0.08 * np.median(kinds.size) * big[out.layer] ** 2)  # no slivers between larger ones
    out.height = high[out.layer] * np.sqrt(out.area / np.pi)
    return copied, out


def _in_company(s: S.Stones, others: S.Stones, least: int = 5) -> np.ndarray:
    """Which stones belong to a group of at least ``least`` that lie side by side: a few by themselves look forgotten."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import KDTree

    if not len(s):
        return np.zeros(0, bool)
    c, r = np.concatenate([s.centre, others.centre]), np.sqrt(np.concatenate([s.area, others.area]) / np.pi)
    i, j = KDTree(c).query_pairs(2.8 * float(r.max()), output_type="ndarray").T
    near = np.linalg.norm(c[i] - c[j], axis=1) < 1.25 * (r[i] + r[j])
    of = connected_components(coo_matrix((np.ones(near.sum()), (i[near], j[near])), (len(c), len(c))), directed=False)[1]
    many = np.bincount(of)
    return many[of[: len(s)]] >= min(least, int(np.max(many)))


def _covered(body: H.Body, mesh, p, n) -> np.ndarray:
    """Which skin points lie just under more of the body's own mesh, such as a shirt that is part of it."""
    if not len(p):
        return np.zeros(0, bool)
    _t, f, _w = mesh.ray(p + 5e-4 * n, n, 0.015)
    f = np.asarray(f)
    q = body.points[body.tris[np.maximum(f, 0)]]
    return (f >= 0) & (np.einsum("ij,ij->i", np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), n) > 0)


def _smooth_normals(body: H.Body, t, w) -> np.ndarray:
    q = body.points[body.tris]
    fn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    vn = np.stack([np.bincount(body.tris.ravel(), np.repeat(fn[:, k], 3), len(body.points)) for k in range(3)], 1)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
    n = np.einsum("nk,nkc->nc", w, vn[body.tris[t]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def _by_hand(body: H.Body, s: S.Stones, edits: list[dict]) -> S.Stones:
    """Single stones changed. Each edit means the stone nearest to its place as the stones were laid."""
    if not edits or not len(s):
        return s
    from scipy.spatial import KDTree

    from .skin_surface import MeshDistance

    s = s.take(slice(None))
    s = replace(s, **{k: getattr(s, k).copy() for k in ("centre", "frame", "outline", "cell", "height", "colour")})
    far, who = KDTree(s.centre).query(np.array([e["at"] for e in edits], float))
    keep = np.ones(len(s), bool)
    moved = np.zeros(len(s), bool)
    for e, d, k in zip(edits, far, who, strict=True):
        if d > 2 * s.outline[k].max():
            continue  # that stone is no longer there
        if e["do"] == "remove":
            keep[k] = False
            continue
        s.outline[k] *= e.get("size", 1.0)
        s.height[k] *= e.get("height", 1.0) * e.get("size", 1.0)
        if "turn" in e:
            s.outline[k] = S.turned(s.outline[k][None], np.radians(e["turn"]))[0]
        if "colour" in e:
            c = np.asarray(e["colour"], float)
            lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
            s.colour[k] *= lin / np.maximum(s.colour[k, 0], 1e-3)
            s.colour[k] = np.clip(s.colour[k], 0, 1)
        if "move" in e:
            s.centre[k] += np.asarray(e["move"], float) @ s.frame[k, :2]
        moved[k] = True
    if moved.any():
        # it and what lies beside it; ridges keep the place and the length their bend was measured for
        room = 3 * s.outline.max()
        near = (KDTree(s.centre[moved]).query(s.centre)[0] < room) & ~s.bend.any(1)
        dist = MeshDistance(body.points, body.tris)
        p, f, b = dist.closest(s.centre)
        n = _smooth_normals(body, f, np.asarray(b, float))
        s.centre = np.where(near[:, None], np.asarray(p, float), s.centre)
        s.frame = np.where(near[:, None, None], S.frames(n, s.frame[:, 0]), s.frame)
    s = s.take(keep)
    if moved.any() and len(s):  # a stone made larger pushes its neighbours' rims in, not through them
        asp = np.ones(len(s))
        cell, _line = S.cells(s.centre, s.frame, asp, 2.2 * s.area, s.area, 0.0)
        cell = np.minimum(np.maximum(s.cell, 1.06 * s.outline), cell)
        near = near[keep][:, None]
        s.cell = np.where(near, cell, s.cell)
        s.outline = np.where(near, np.minimum(s.outline, 0.97 * cell), s.outline)
    return s


def make(package: str, hide: dict) -> Hide | None:
    """The hide of a character's package, or None for one without stones. ValueError when this body can't wear it."""
    full = H.settings_of(hide)
    if not full or not (full["areas"] or full["copies"]):
        return None
    return _make(str(package), Path(package).stat().st_mtime_ns, json.dumps(full, sort_keys=False), P.stamp(full["pattern"]))


@lru_cache(maxsize=4)
def _body(package: str, _stamp: int) -> H.Body:
    from .core.package import read_character

    from .body_look import find

    body = H.Body.of(read_character(package))
    look = find(package, body.tris)
    return body if look is None else replace(body, cloth=look.cloth_points)


def on_another_body(hide: dict, old: str, new: str) -> dict:
    """``Character.hide`` for a person whose body was made again: its places move along with the joints and the features of the face
    they were among, onto the new skin. Changes to single stones go, as other stones lie there now. ValueError for bodies that share no joints."""
    from scipy.interpolate import RBFInterpolator

    from .hide_copy import landmarks
    from .skin_surface import MeshDistance

    if not any(hide.get(k) for k in ("painted", "rubbed", "copies", "edits")):
        return hide
    a, b = (_body(p, Path(p).stat().st_mtime_ns) for p in (old, new))
    marks = [{**x.joints, **landmarks(x)} for x in (a, b)]
    both = [n for n in marks[0] if n in marks[1]]
    _p, one = np.unique(np.round([marks[0][n] for n in both], 4), axis=0, return_index=True)  # (joints that lie on each other count once)
    if len(one) < 10:
        raise ValueError("the bodies differ too much")
    at0, at1 = (np.array([m[both[i]] for i in one], float) for m in marks)
    way = RBFInterpolator(at0, at1 - at0, kernel="linear")
    near, there = MeshDistance(a.points, a.tris), MeshDistance(b.points, b.tris)
    k = float(np.ptp(b.points[:, 2]) / np.ptp(a.points[:, 2]))

    def moved(at) -> np.ndarray:
        at = np.asarray(at, float).reshape(-1, 3)
        off = at - np.asarray(near.closest(at)[0], float)
        return np.asarray(there.closest(at + way(at))[0], float) + k * off

    out = {q: v for q, v in hide.items() if q != "edits"}
    for q in ("painted", "rubbed"):
        if out.get(q):
            d = np.asarray(out[q], float)
            out[q] = np.c_[moved(d[:, :3]), np.clip(k * d[:, 3], 1e-4, 0.5)].round(6).tolist()
    if pins := out.get("copies", {}).get("pins"):
        d = np.asarray(pins, float)
        out["copies"] = {**out["copies"], "pins": np.c_[d[:, :2], moved(d[:, 2:]).round(6)].tolist()}
    return out


def _laid(file: Path) -> S.Stones | None:
    try:
        with np.load(file) as z:
            return S.Stones(**{f.name: z[f.name] for f in fields(S.Stones)})
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


def _keep_laid(file: Path, s: S.Stones) -> None:
    tmp = file.with_name(f"{file.stem}.{os.getpid()}.tmp.npz")
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(tmp, **{f.name: getattr(s, f.name) for f in fields(S.Stones)})
        os.replace(tmp, file)
        old = sorted(file.parent.glob("laid-*.npz"), key=lambda f: f.stat().st_mtime)
        for f in old[:-60]:
            f.unlink(missing_ok=True)
    except OSError:
        tmp.unlink(missing_ok=True)


@lru_cache(maxsize=16)
def _make(package: str, stamp: int, said: str, pattern: str) -> Hide | None:
    full = json.loads(said)
    body = _body(package, stamp)
    said_ = json.dumps([VERSION, package, stamp, {k: v for k, v in full.items() if k not in ("marble", "gloss", "clear", "agate", "band", "vivid", "detail", "rough")}, pattern])
    file = cache_dir() / f"laid-{hashlib.sha256(said_.encode()).hexdigest()[:24]}.npz"
    s = _laid(file)
    if s is None:
        s = lay(body, full, P.find(full["pattern"]))
        _keep_laid(file, s)
    if not len(s):
        return None
    cell = cell_for(s, full["detail"])
    h = hashlib.sha256(json.dumps([VERSION, cell, full["full"], full["agate"], full["band"], full["rough"], full["vivid"]]).encode())
    for a in (s.centre, s.frame, s.outline, s.height, s.bend, s.colour, s.seed, s.lean, s.crisp):
        h.update(np.ascontiguousarray(a, "<f8").tobytes())
    return Hide(full, F.Carried.on(s, body.points, body.tris), cell, h.hexdigest()[:24], body.tris)
