# SPDX-License-Identifier: GPL-3.0-or-later
"""What a building is made of while it is being made: pieces (a shape's name, a place, a turn, a tone), sheets (plaster, mortar, earth)
and members (a wall, a post, a floor), each member naming what holds it up. Shapes are made once for everyone (docs/VILLAGES.md)."""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from ..core import instances as I
from ..core.geometry import Geometry
from . import looks as K
from . import parts as S

GROUND = -1  # the member everything stands on in the end
STONES = {"wide": (0.32, 0.20, 0.125, 4), "mid": (0.21, 0.20, 0.125, 4), "small": (0.135, 0.20, 0.12, 3), "thin": (0.27, 0.20, 0.062, 3), "quoin": (0.44, 0.24, 0.15, 3)}
OAK_OUT, OAK_IN = np.array([0.150, 0.125, 0.096]), np.array([0.135, 0.084, 0.047])


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / math.sqrt(float(v @ v))


def frame(x, y) -> np.ndarray:
    """Columns x, y, z from an x direction and a rough y."""
    x = unit(x)
    z = unit(np.cross(x, y))
    return np.column_stack([x, np.cross(z, x), z])


def rot(axis: int, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m = np.eye(3)
    m[i, i] = m[j, j] = c
    m[i, j], m[j, i] = -s, s
    return m


def named_rng(*what) -> np.random.Generator:
    """Chance numbers of one part, from its name: leaving another part out never changes them."""
    return np.random.default_rng(zlib.crc32(repr(what).encode()))


# -- the shapes ------------------------------------------------------------------------------------------------------------------
def _shapes() -> dict[str, tuple[Callable, str]]:
    """{name: (how to make it at a detail, its look)}."""
    cell = lambda f: 0.0042 / f  # noqa: E731
    out: dict[str, tuple[Callable, str]] = {}
    for i, (n, (w, d, h, many)) in enumerate(STONES.items()):
        for j in range(many):
            out[f"stone_{n}{j}"] = (lambda f, s=(w, d, h), q=10 * i + j + 1, r=0.008 if n in ("thin", "quoin") else 0.012: S.stone(s, q, cell(f), rounding=r), "walling")
    for j in range(3):
        out[f"block{j}"] = (lambda f, j=j: S.stone((0.60, 0.26, 0.30), 70 + j, cell(f) * 1.5, rounding=0.007, rough=0.35, chips=5), "walling")
        out[f"flag{j}"] = (lambda f, j=j: S.stone((0.62, 0.46, 0.10), 90 + j, cell(f) * 1.6, rounding=0.007, rough=0.35, chips=4), "flag")
        out[f"eave{j}"] = (lambda f, j=j: S.eave(j + 1, n=int(8000 * f)), "straw")
        out[f"ridge{j}"] = (lambda f, j=j: S.ridge(j + 1, n=int(5200 * f)), "straw")
        out[f"rod{j}"] = (lambda f, j=j: S.rod(j + 1), "rod")
        out[f"tile{j}"] = (lambda f, j=j: S.tile(j + 1), "tile")
        out[f"cloth{j}"] = (lambda f, j=j: S.cloth(j + 1, nx=int(60 * f) + 12, ny=int(100 * f) + 16), "cloth")
    for j in range(2):
        out[f"kerb{j}"] = (lambda f, j=j: S.stone(STONES["mid"][:3], 60 + j, cell(f), rounding=0.012), "flag")
        out[f"brace{j}"] = (lambda f, j=j: S.beam(j + 21, length=1.0, thick=0.15, bow=0.14, along=int(120 * f) + 10, around=int(160 * f) + 24), "beam")
    for j in range(4):
        out[f"brick{j}"] = (lambda f, j=j: S.stone((0.235, 0.112, 0.066), 40 + j, cell(f) * 0.8, rounding=0.004, rough=0.35, chips=5), "brick")
    for j in range(5):
        out[f"beam{j}"] = (lambda f, j=j: S.beam(j + 1, along=int(230 * f) + 30, around=int(160 * f) + 24), "beam")
        out[f"board{j}"] = (lambda f, j=j: S.board(j + 1, nx=int(180 * f) + 20, ny=int(38 * f) + 6), "board")
    for j in range(6):
        out[f"slate{j}"] = (lambda f, j=j: S.slate(j + 1, nx=int(48 * f) + 8, ny=int(76 * f) + 12), "slate")
        out[f"shingle{j}"] = (lambda f, j=j: S.board(j + 31, (0.42, 0.14, 0.014), int(60 * f) + 10, int(26 * f) + 6), "board")
        out[f"thatch{j}"] = (lambda f, j=j: S.thatch(j + 1, n=int(3400 * f)), "straw")
        out[f"log{j}"] = (lambda f, j=j: S.log(j + 1), "bark")
    for j in range(3):
        out[f"scale{j}"] = (lambda f, j=j: S.scale(j + 1), "board")
        out[f"leaves{j}"] = (lambda f, j=j: S.leaves(j + 1, int(170 * f) + 30), "leaf")
    out["skull"], out["beastskull"] = (lambda f: S.skull(1), "bone"), (lambda f: S.skull(2, True), "bone")
    out["bonebar"] = (lambda f: S.lying(S.lathe([(0, 0), (0.030, 0.004), (0.036, 0.025), (0.017, 0.07), (0.014, 0.18), (0.018, 0.29), (0.034, 0.335), (0.028, 0.358), (0, 0.36)], 10)), "bone")
    out["stake"] = (lambda f: S.lying(S.lathe([(0, 0), (0.5, 0), (0.48, 0.3), (0.46, 0.80), (0.44, 0.86), (0.0, 1.0)], 14)), "board")
    out["lamp"] = (lambda f: S.lathe([(0, 0), (0.45, 0.28), (0.52, 0.62), (0.30, 1.05), (0.0, 1.5)], 14), "glow")
    out["strap"] = (lambda f: S.board(77, (0.6, 0.045, 0.007), 60, 10), "iron")
    out["nail"] = (lambda f: S.dome(0.011, 0.006), "iron")
    out["bar"] = (lambda f: S.rod(9, 1.0, 0.007, 0.0), "iron")
    pot = [(0.0, 0.0), (0.10, 0.004), (0.146, 0.05), (0.162, 0.12), (0.150, 0.188), (0.158, 0.205), (0.160, 0.218), (0.146, 0.215), (0.140, 0.19), (0.150, 0.12), (0.135, 0.06), (0.09, 0.016), (0.0, 0.012)]
    bowl = [(0.0, 0.0), (0.045, 0.0), (0.05, 0.006), (0.095, 0.045), (0.108, 0.072), (0.103, 0.073), (0.088, 0.047), (0.045, 0.012), (0.0, 0.010)]
    plate = [(0.0, 0.0), (0.06, 0.0), (0.115, 0.012), (0.117, 0.017), (0.06, 0.008), (0.0, 0.007)]
    jar = [(0, 0), (0.07, 0), (0.105, 0.05), (0.125, 0.12), (0.11, 0.21), (0.075, 0.26), (0.07, 0.28), (0.082, 0.30), (0.075, 0.30), (0.062, 0.28), (0.066, 0.26), (0.10, 0.20), (0.115, 0.12), (0.06, 0.012), (0, 0.012)]
    cask = [(0, 0.02), (0.255, 0.02), (0.262, 0.0), (0.285, 0.0), (0.318, 0.22), (0.328, 0.43), (0.318, 0.64), (0.285, 0.86), (0.262, 0.86), (0.262, 0.83), (0, 0.83)]
    out["pot"] = (lambda f: S.lathe(pot), "iron")
    out["bowl"], out["plate"], out["jar"] = (lambda f: S.lathe(bowl), "pottery"), (lambda f: S.lathe(plate), "pottery"), (lambda f: S.lathe(jar), "pottery")
    out["cask"] = out["tub"] = (lambda f: S.lathe(cask, 36), "board")
    out["chimneypot"] = out["jar"]
    out["wheel"] = (lambda f: _ring(1.0, 0.07, 0.05), "board")
    out["hoop"] = out["caskhoop"] = (lambda f: _ring(1.0, 0.012, 0.04), "iron")
    out["candle"] = (lambda f: S.lathe([(0, 0), (0.014, 0), (0.013, 0.12), (0.004, 0.125), (0, 0.13)], 14), "cloth")
    for n, look in (("panel", "paint"), ("ironbox", "iron"), ("mudbox", "earth"), ("limebox", "mortar"), ("cut", "walling"), ("claybox", "pottery"), ("strawbox", "heap"), ("pane", "glass"), ("woodbox", "board")):
        out[n] = (lambda f, e=0.02 if n in ("panel", "mudbox", "strawbox") else 0.008: S.box((1, 1, 1), e), look)
    out["pipe"] = (lambda f: S.lathe([(0, 0), (0.5, 0), (0.5, 1), (0, 1)], 24), "paint")
    return out


def _ring(r, wide, high) -> Geometry:
    return S.lathe([(r - wide, -high / 2), (r, -high / 2), (r, high / 2), (r - wide, high / 2), (r - wide, -high / 2)], 56)


@lru_cache(1)
def shapes() -> dict[str, tuple[Callable, str]]:
    return _shapes()


@lru_cache(512)
def shape(name: str, fine: float = 1.0) -> Geometry:
    """One of the shapes with its look on it, kept for every building that uses it."""
    from ..core.look_nodes import put

    make, look = shapes()[name]
    return put(make(fine), K.look(look))


# the Library's free models that can stand for a shape of ours; "": it is part of the model beside it
MODELS = {"cask": "wooden_barrels_01_barrel01", "caskhoop": "", "jar": "ceramic_vase_02", "bowl": "wooden_bowl_01", "plate": "carved_wooden_plate"}
MODEL_TINT = {"jar": (0.52, 0.27, 0.14)}  # white glaze to brown clay
MODEL_DETAIL = "1k"  # they are small and there are many of them


def stand_ins() -> dict[str, Geometry | None]:
    """The models on this computer that take the place of our own shapes, as large as those; None: the shape is left out."""
    from ..core.model_nodes import dressed, model
    from ..library import props as LP

    out: dict[str, Geometry | None] = {}
    for name, key in MODELS.items():
        got = LP.nearest(key, MODEL_DETAIL) if key else None
        if got is not None:
            m = model(got[1], LP.prop(key), "")
            g = m.at(0.0, np.eye(3), 1.0, (0.0, 0.0, 0.0))
            P = np.asarray(g.P, float)
            lo, hi = P.min(0), P.max(0)
            a, b = extent(name)
            s = min(max(b[0] - a[0], b[1] - a[1]) / max(hi[0] - lo[0], hi[1] - lo[1]), (b[2] - a[2] + 0.02) / (hi[2] - lo[2]))
            g.attribs["point"]["P"] = ((P - [*(0.5 * (lo + hi)[:2]), lo[2]]) * s + [0.0, 0.0, a[2]]).astype(np.asarray(g.P).dtype)
            out[name] = dressed(m, g, MODEL_TINT.get(name, (1.0, 1.0, 1.0)))
    if "cask" in out:
        out["caskhoop"] = None
    return out


@lru_cache(512)
def extent(name: str) -> np.ndarray:
    """The low and high corner of a shape, (2, 3)."""
    p = np.asarray(shape(name, 0.25).P)
    return np.array([p.min(0), p.max(0)])


# -- members ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Member:
    """Something that bears load. ``holds``: groups of members; it stands while every group has one that stands (a joist needs the wall at
    each end: two groups; a wall over a floor needs any of what is below: one group)."""

    name: str
    kind: str  # wall, post, beam, floor, rafter, roof, stair, thing
    holds: tuple[tuple[int, ...], ...] = ((GROUND,),)
    at: tuple[float, float, float] = (0.0, 0.0, 0.0)
    weak: float = 0.5  # how soon time takes it: 0 last, 1 first


# -- sheets ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Sheet:
    look: str
    geo: Geometry
    tone: tuple
    member: int


def plate(top: np.ndarray, bot: np.ndarray, keep: np.ndarray, steps: int = 2):
    """A closed solid between two lattices of points, (nu, nv, 3) each, over the cells ``keep`` (nu-1, nv-1): its face on the side of
    ``top``, its other face and its edges, as (points, triangles) each. Their points agree where they meet, so no light gets in."""
    nu, nv = top.shape[:2]
    if not keep.any():
        return None
    i, j = np.nonzero(keep)
    a, b, c, d = i * nv + j, i * nv + j + 1, (i + 1) * nv + j + 1, (i + 1) * nv + j
    T = np.concatenate([np.stack([a, d, c], 1), np.stack([a, c, b], 1)])
    t, u = top.reshape(-1, 3), bot.reshape(-1, 3)
    n = np.cross(t[T[:, 1]] - t[T[:, 0]], t[T[:, 2]] - t[T[:, 0]]).sum(0)
    turned = float(n @ (t[T[:, 0]] - u[T[:, 0]]).sum(0)) < 0
    pad = np.zeros((nu + 1, nv + 1), bool)
    pad[1:-1, 1:-1] = keep
    E = []
    q, r = np.nonzero(pad[1:, 1:-1] & ~pad[:-1, 1:-1])
    E.append(np.stack([q * nv + r + 1, q * nv + r], 1))  # the cell's low-u side
    q, r = np.nonzero(~pad[1:, 1:-1] & pad[:-1, 1:-1])
    E.append(np.stack([q * nv + r, q * nv + r + 1], 1))
    q, r = np.nonzero(pad[1:-1, 1:] & ~pad[1:-1, :-1])
    E.append(np.stack([q * nv + r, (q + 1) * nv + r], 1))
    q, r = np.nonzero(~pad[1:-1, 1:] & pad[1:-1, :-1])
    E.append(np.stack([(q + 1) * nv + r, q * nv + r], 1))
    E = np.concatenate(E)
    s = np.linspace(0, 1, steps + 1)[:, None, None]
    ring = (t[E] * (1 - s[..., None]) + u[E] * s[..., None]).transpose(1, 0, 2, 3)  # (edges, steps + 1, 2, 3)
    m = 2 * (steps + 1)
    one = np.concatenate([[[2 * k, 2 * k + 2, 2 * k + 3], [2 * k, 2 * k + 3, 2 * k + 1]] for k in range(steps)])
    side = (one[None] + (np.arange(len(E)) * m)[:, None, None]).reshape(-1, 3)
    if turned:
        T, side = T[:, ::-1], side[:, ::-1]
    return (t, T), (u, T[:, ::-1]), (ring.reshape(-1, 3), side)


def tidy(P, T, weld=False):
    """Without the points nobody uses and the triangles that are nothing."""
    ar = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)
    T = T[ar > 1e-10]
    used, T = np.unique(T, return_inverse=True)
    P, T = P[used], T.reshape(-1, 3)
    if weld and len(P):
        _, first, same = np.unique(np.round(P, 5), axis=0, return_index=True, return_inverse=True)
        P, T = P[first], same.reshape(-1)[T]
        T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
    return P, T


# -- the kit ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Kit:
    """A building while it is made. ``cell``: how fine its sheets are, metres; ``rooms``: whether its inside is made."""

    seed: object = 1
    cell: float = 0.05
    rooms: bool = True
    names: list = field(default_factory=list)
    A: list = field(default_factory=list)
    P: list = field(default_factory=list)
    tone: list = field(default_factory=list)
    dims: list = field(default_factory=list)
    member: list = field(default_factory=list)
    sheets: list[Sheet] = field(default_factory=list)
    members: list[Member] = field(default_factory=list)
    hinges: list = field(default_factory=list)  # (first piece, last piece, place, axis, how far it opens, name)
    now: int = GROUND
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(1))
    gone: Callable | None = None  # (member) -> bool: what an old building has lost

    def __post_init__(self):
        self.part("start")

    def part(self, *name) -> np.random.Generator:
        """Starts a part with chance numbers of its own."""
        self.rng = named_rng(self.seed, *name)
        return self.rng

    def bear(self, name, kind, holds=((GROUND,),), at=(0, 0, 0), weak=0.5) -> int:
        """A new member; what is added next belongs to it."""
        self.members.append(Member(name, kind, tuple(tuple(h) for h in holds), (float(at[0]), float(at[1]), float(at[2])), weak))
        self.now = len(self.members) - 1
        return self.now

    def add(self, name, place, turn=None, scale=(1.0, 1.0, 1.0), tone=(0.4, 0.4, 0.4), moss=0.0, dims=None) -> None:
        """``turn``: columns are where the part's own x, y and z point."""
        s = (scale, scale, scale) if isinstance(scale, (int, float)) else scale
        t = np.eye(3) if turn is None else turn
        self.names.append(name)
        self.A.append(t * np.asarray(s, float))
        self.P.append(place)
        self.tone.append((tone[0], tone[1], tone[2], moss))
        self.dims.append((*(s if dims is None else dims), self.rng.random()))
        self.member.append(self.now)

    def sheet(self, look, P, T, tone=(0.5, 0.45, 0.35, 0.0), weld=False, **attrs) -> None:
        if not len(T):
            return
        if weld:
            P, T, attrs = *tidy(P, T, True), {}
        else:
            ar = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)
            used, T = np.unique(T[ar > 1e-10], return_inverse=True)
            P, T, attrs = P[used], T.reshape(-1, 3), {k: v[used] for k, v in attrs.items()}
        if len(T):
            if look == "lime_in":  # (always there: without it the same look would be another program for the renderer)
                attrs.setdefault("soot", np.zeros(len(P)))
            self.sheets.append(Sheet(look, S.solid(P, T, **attrs), (*tone, 0.0)[:4], self.now))

    # ---- timber
    def beam(self, a, b, wide, high=None, up=(0, 0, 1), tone=OAK_OUT, moss=0.02) -> None:
        """A beam from a to b; ``high`` is its size along ``up``."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        high = wide if high is None else high
        d = b - a
        L = math.sqrt(float(d @ d))
        if L < 1e-4:
            return
        x = d / L
        r = self.rng
        side = np.cross(np.asarray(up, float), x)
        t = frame(x, side if side @ side > 1e-8 else np.cross((0.0, 1.0, 0.0), x))  # (a post with its height asked for upwards)
        if r.random() < 0.5:
            t = t * (1.0, -1.0, -1.0)
        if r.random() < 0.5:
            t = t * (-1.0, -1.0, 1.0)
        self.add(f"beam{r.integers(5)}", 0.5 * (a + b), t, (L / 2.0, wide / 0.2, high / 0.2), np.asarray(tone) * r.uniform(0.80, 1.22) * r.uniform(0.96, 1.04, 3), moss, (L / 2.0, 2 * (wide + high) / 0.8, 1))

    def plank(self, centre, along, face, size, tone=OAK_OUT, moss=0.02, shape="board") -> None:
        """A board of ``size`` (long, wide, thick) whose broad side looks along ``face``."""
        r = self.rng
        x, z = unit(along), unit(face)
        t = np.column_stack([x, np.cross(z, x), z])
        if r.random() < 0.5:
            t = t * (-1.0, -1.0, 1.0)
        if r.random() < 0.5:
            t = t * (1.0, -1.0, -1.0)
        self.add(f"board{r.integers(5)}", np.asarray(centre, float), t, (size[0], size[1] / 0.2, size[2] / 0.03), np.asarray(tone) * r.uniform(0.78, 1.25) * r.uniform(0.96, 1.04, 3), moss, (size[0], size[1] / 0.2, 1))

    def block(self, name, centre, size, turn=None, tone=(0.4, 0.4, 0.4), moss=0.0) -> None:
        """A plain box of ``size``, of the kind ``name`` (panel, ironbox, mudbox ...)."""
        self.add(name, np.asarray(centre, float), turn, tuple(size), tone, moss, tuple(size))

    def peg(self, p, out, tone=OAK_OUT) -> None:
        self.add(f"rod{self.rng.integers(3)}", np.asarray(p, float), frame(out, (0.13, 0.2, 1.0)), (0.09, 1.9, 1.9), np.asarray(tone) * 1.25)

    def pegs(self, p, across, out) -> None:
        for s in (-0.035, 0.035):
            self.peg(np.asarray(p, float) + np.asarray(across, float) * s + self.rng.normal(0, 0.004, 3), out)

    def built(self) -> Built:
        n = len(self.names)
        names, which = np.unique(np.asarray(self.names, object).astype(str), return_inverse=True) if n else (np.zeros(0, str), np.zeros(0, int))
        return Built(list(names), which.reshape(-1).astype(np.int64), np.array(self.A, float).reshape(n, 3, 3), np.array(self.P, float).reshape(n, 3), np.array(self.tone, float).reshape(n, 4),
                     np.array(self.dims, float).reshape(n, 4), np.array(self.member, np.int64), self.sheets, self.members, self.hinges)


@dataclass
class Built:
    """A finished building, about its own middle: pieces as arrays, sheets, members."""

    names: list[str]
    which: np.ndarray
    A: np.ndarray
    P: np.ndarray
    tone: np.ndarray
    dims: np.ndarray
    member: np.ndarray
    sheets: list[Sheet]
    members: list[Member]
    hinges: list
    merged: list | None = None

    def boxes(self) -> np.ndarray:
        """The low and high corner of every piece, (n, 2, 3)."""
        e = np.array([extent(n) for n in self.names]).reshape(-1, 2, 3)[self.which]
        mid, half = e.mean(1), 0.5 * (e[:, 1] - e[:, 0])
        c = self.P + np.einsum("nij,nj->ni", self.A, mid)
        h = np.einsum("nij,nj->ni", np.abs(self.A), half)
        return np.stack([c - h, c + h], 1)

    def only(self, keep: np.ndarray) -> Built:
        """These pieces, and all the sheets."""
        return Built(self.names, self.which[keep], self.A[keep], self.P[keep], self.tone[keep], self.dims[keep], self.member[keep], self.sheets, self.members, [])

    def opened(self, share) -> Built:
        """Doors and shutters turned about their hinges: 0 shut, 1 open. ``share``: a number, or a function of the hinge's name."""
        A, P = self.A.copy(), self.P.copy()
        for a, b, at, axis, far, name in self.hinges:
            R = _about(np.asarray(axis, float), far * float(share(name) if callable(share) else share))
            A[a:b] = R @ A[a:b]
            P[a:b] = (P[a:b] - at) @ R.T + at
        return Built(self.names, self.which, A, P, self.tone, self.dims, self.member, self.sheets, self.members, self.hinges, self.merged)

    def cloths(self) -> list[tuple[Geometry, tuple]]:
        """The sheets, one for each look and tone."""
        if self.merged is None:
            from ..core.look_nodes import put

            by: dict = {}
            for s in self.sheets:
                by.setdefault((s.look, tuple(round(float(x), 5) for x in s.tone)), []).append(s.geo)
            self.merged = [(put(Geometry.merge(v) if len(v) > 1 else v[0].copy(), K.look(k[0])), k[1]) for k, v in by.items()]
        return self.merged


def _about(axis, a) -> np.ndarray:
    x, y, z = unit(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)


def assemble(items, fine: float = 1.0, models: bool = False) -> Geometry:
    """Buildings as one geometry of copies. ``items``: (built, turn 3x3, place) each; ``fine``: how detailed the shared shapes are;
    ``models``: jars, bowls, plates and casks are the Library's models where those are on this computer."""
    swap = stand_ins() if models else {}
    refs, number = [], {}
    A, P, tone, dims, which, org, bld = [], [], [], [], [], [], []

    def ref(key, make):
        if key not in number:
            number[key] = len(refs)
            refs.append(make())
        return number[key]

    for i, (b, R, p) in enumerate(items):
        R, p = np.asarray(R, float), np.asarray(p, float)
        many = len(b.which)
        if many:
            out = {j for j, n in enumerate(b.names) if n in swap and swap[n] is None}
            ids = np.array([-1 if j in out else ref(n, lambda n=n: swap[n] if n in swap else shape(n, fine)) for j, n in enumerate(b.names)])
            w = ids[b.which]
            on = w >= 0 if out else slice(None)
            A.append(R @ b.A[on])
            P.append(b.P[on] @ R.T + p)
            tone.append(b.tone[on])
            dims.append(b.dims[on])
            which.append(w[on])
            many = len(which[-1])
        for g, t in b.cloths():
            which.append(np.array([ref(id(g), lambda g=g: g)]))
            A.append(R[None])
            P.append(p[None])
            tone.append(np.array([t], float))
            dims.append(np.array([[1.0, 1.0, 1.0, (i * 0.6180339) % 1.0]]))
            many += 1
        org.append(np.broadcast_to(p, (many, 3)))
        bld.append(np.full(many, i))
    if not which:
        return Geometry()
    A, w = np.concatenate(A), np.concatenate(which)
    g = Geometry.from_points(np.concatenate(P))
    g.set_attrib("point", "tone", np.concatenate(tone), type="float")
    g.set_attrib("point", "dims", np.concatenate(dims), type="float")
    g.set_attrib("point", "building", np.concatenate(bld), type="int")
    C = np.linalg.inv(A).transpose(0, 2, 1)
    C /= np.abs(C).max((1, 2), keepdims=True)
    org = np.concatenate(org)
    for k in range(3):
        g.set_attrib("point", f"c{k}", np.column_stack([C[:, :, k], org[:, k]]), type="float")
    return I.make(g, refs, w, A)
