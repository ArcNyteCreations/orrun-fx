# SPDX-License-Identifier: GPL-3.0-or-later
"""A character's skin as a list of layers (docs/characters/SKIN.md): what a ``skin`` wire carries.

A :class:`Skin` is made by the skin nodes (``skin_nodes``) and by a people (``peoples``). ``values`` works it out at points
of a body: tone layers set the inherited skin, the anatomy of ``skin_maps`` (palms, lips, cheeks, veins, unevenness) is
laid over it, and marks and pigment come last. Every layer can be kept to one part of the body (``PARTS``), thinned by an
amount, and masked by a value.

Marks are single things with a place: ``place`` draws them from a stream of candidates that depends only on the seed and
on a body all characters share, so a mark keeps its place when the count or the body's shape changes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Any

import numpy as np

from . import skin_optics as SO
from .regions import smoothstep
from .skin_maps import NAMES, value_noise, values_at

# -- tone -----------------------------------------------------------------------------------------------------------
# The tone slider follows one path through the skin model: melanin from the least the model takes to the most published
# (Jacques's 0.43), its brown-black share rising with it, then a thicker epidermis, which holds more of it.
PATH_MELANIN = (0.005, 0.43)
PATH_EUMELANIN = (0.6, 0.95)
PATH_EPIDERMIS_MM = (0.06, 0.16)
PATH_TURN = 0.8  # where along the path the melanin is at its most and the epidermis starts to thicken
TONE_L = (74.0, 20.0)  # lightness (L*) at tone 0 and at tone 1; even steps between
UNDERTONE_EUMELANIN = 0.35  # how far undertone 1 takes the brown-black share down (golden, red), -1 up (olive, cool)


def _path(s) -> np.ndarray:
    """(n, 3) melanin, eumelanin share and epidermis (mm) at places ``s`` (0..1) along the tone path."""
    s = np.clip(np.asarray(s, np.float64).reshape(-1), 0.0, 1.0)
    up, on = np.clip(s / PATH_TURN, 0, 1), np.clip((s - PATH_TURN) / (1 - PATH_TURN), 0, 1)
    lo, hi = PATH_MELANIN
    return np.stack([lo * (hi / lo) ** up, PATH_EUMELANIN[0] + (PATH_EUMELANIN[1] - PATH_EUMELANIN[0]) * up,
                     PATH_EPIDERMIS_MM[0] + (PATH_EPIDERMIS_MM[1] - PATH_EPIDERMIS_MM[0]) * on], 1)  # fmt: skip


@cache
def _path_lightness() -> tuple[np.ndarray, np.ndarray]:
    s = np.linspace(0.0, 1.0, 513)
    m = _path(s)
    base = np.tile(SO.Skin().as_array(), (len(s), 1))
    base[:, 0], base[:, 1], base[:, 4] = m.T
    return s, SO.lab(base)[:, 0]


def tone_values(tone: float, undertone: float = 0.0, redness: float = 1.0) -> SO.Skin:
    """The skin of a tone (0 lightest .. 1 darkest)."""
    s, light = _path_lightness()
    want = TONE_L[0] + (TONE_L[1] - TONE_L[0]) * float(np.clip(tone, 0.0, 1.0))
    mel, eu, epi = _path(np.interp(-want, -light, s))[0]
    sk = SO.Skin()
    lo, hi = SO.RANGES["blood"]
    return sk.with_(melanin=float(mel), eumelanin=float(np.clip(eu - UNDERTONE_EUMELANIN * undertone, 0.0, 1.0)),
                    epidermis_mm=float(epi), blood=float(np.clip(sk.blood * redness, lo, hi)))  # fmt: skip


def tone_of(skin: SO.Skin) -> float:
    """The tone whose lightness is this skin's."""
    return float(np.clip((SO.lab(skin)[0] - TONE_L[0]) / (TONE_L[1] - TONE_L[0]), 0.0, 1.0))


# -- parts of the body ------------------------------------------------------------------------------------------------
def _limb(w, *names):
    return np.max(np.stack([w[n] for n in names]), axis=0)


def _face(w):
    return np.clip(np.maximum(w["face"], _limb(w, "ear", "cheek", "nose", "lips", "eyelid")), 0, 1)


PARTS: dict[str, Callable[[dict], np.ndarray]] = {
    "whole body": lambda w: np.ones(len(w["face"])),
    "all but the face": lambda w: 1 - _face(w),
    "head": lambda w: w["head"],
    "face": _face,
    "cheeks": lambda w: w["cheek"],
    "nose": lambda w: w["nose"],
    "nose and cheeks": lambda w: _limb(w, "nose", "cheek"),
    "lips": lambda w: w["lips"],
    "eyelids": lambda w: w["eyelid"],
    "ears": lambda w: w["ear"],
    "scalp": lambda w: w["scalp"],
    "neck": lambda w: smoothstep(0.08, 0.3, w["neck"]),  # its joints share it with the chest and the jaw
    "torso": lambda w: w["torso"],
    "chest and shoulders": lambda w: np.minimum(w["upper_trunk"] / 0.85, 1),
    "arms": lambda w: w["arm"] * (1 - w["hand"]),
    "elbows": lambda w: np.minimum(w["elbow"] / 0.7, 1),
    "hands": lambda w: w["hand"],
    "backs of the hands": lambda w: w["hand"] * (1 - w["palm"]),
    "palms": lambda w: w["palm"],
    "fingertips": lambda w: w["fingertip"],
    "knuckles": lambda w: np.minimum(w["knuckle"] / 0.75, 1),
    "nail beds": lambda w: w["nail_bed"],
    "legs": lambda w: w["leg"] * (1 - w["foot"]),
    "knees": lambda w: w["knee"],
    "feet": lambda w: w["foot"],
    "soles": lambda w: w["sole"],
    "sun-exposed skin": lambda w: w["sun"],
}
# joints whose skin weights make up the parts ``regions`` has no weight for
_EXTRA = {"head": ("c_head", "c_jaw", "c_teeth", "c_tongue", "l_eye", "r_eye"), "neck": ("c_neck",),
          "torso": ("body_world", "c_spine", "root", "l_clavicle", "r_clavicle"),
          "arm": ("l_uparm", "r_uparm", "l_lowarm", "r_lowarm", "l_wrist", "r_wrist"),
          "leg": ("l_upleg", "r_upleg", "l_lowleg", "r_lowleg", "l_foot", "r_foot", "l_talocrural", "r_talocrural",
                  "l_subtalar", "r_subtalar", "l_transversetarsal", "r_transversetarsal", "l_ball", "r_ball")}  # fmt: skip


def part_weights(src, probe, normals, nail_list=None) -> dict[str, np.ndarray]:
    """Every weight ``PARTS`` and ``values`` read, at points of the skin."""
    from .regions import regions

    w = regions(src, probe, normals, nail_list)
    for k, joints in _EXTRA.items():
        w[k] = src.group_weight(probe, joints)
    return w


# -- layers -----------------------------------------------------------------------------------------------------------
MARKS = ("freckles", "moles", "age spots")
KINDS = ("tone", "shine", "pigment", *MARKS)


@dataclass(frozen=True)
class Layer:
    """One thing done to the skin. ``p``: its settings. ``mask``: a value (``core.values.Value``) of 0..1, or None."""

    kind: str
    p: dict
    part: str = "whole body"
    amount: float = 1.0
    mask: Any = None


@dataclass(frozen=True)
class Skin:
    """What a ``skin`` wire carries: layers from the first to the last, and the settings the whole body has one of."""

    layers: tuple[Layer, ...] = ()
    surface: dict = field(default_factory=dict)  # SURFACE, over its defaults
    eyes: dict = field(default_factory=dict)  # EYES
    hair: dict = field(default_factory=dict)  # melanin, redness, curl
    who: dict = field(default_factory=dict)  # what a people drew (for the panel and for reading back)

    def with_layer(self, layer: Layer, over: bool = True) -> Skin:
        """``over`` False: in place of the earlier layers of its kind."""
        if over:
            return replace(self, layers=(*self.layers, layer))
        own = [y for y in self.layers if y.kind == layer.kind and y.p.get("detail")]  # a people's details go over any base
        return replace(self, layers=(*(y for y in self.layers if y.kind != layer.kind), layer, *own))

    def base(self, kind: str) -> Layer | None:
        """The whole body's own layer of a kind: the last one in full that is not a people's detail."""
        return next((y for y in reversed(self.layers) if y.kind == kind and y.part == "whole body"
                     and y.amount >= 1.0 and y.mask is None and not y.p.get("detail")), None)  # fmt: skip

    @property
    def masked(self) -> bool:
        return any(y.mask is not None for y in self.layers)

    def to_json(self) -> dict:
        """As a package keeps it. Masks belong to a graph and stay behind (``masked`` says there were some)."""
        return {"version": 1, "surface": self.surface, "eyes": self.eyes, "hair": self.hair, "who": self.who,
                "layers": [{"kind": y.kind, "part": y.part, "amount": y.amount, "p": y.p} for y in self.layers]}  # fmt: skip

    @classmethod
    def from_json(cls, d: dict) -> Skin:
        if not isinstance(d, dict) or d.get("version") != 1:
            raise ValueError("not a skin this version reads")
        out = []
        for y in d["layers"]:
            if y["kind"] not in KINDS or y["part"] not in PARTS:
                raise ValueError(f"unknown skin layer {y['kind']!r} on {y['part']!r}")
            out.append(Layer(y["kind"], dict(y["p"]), y["part"], float(y["amount"])))
        return cls(tuple(out), dict(d["surface"]), dict(d["eyes"]), dict(d["hair"]), dict(d.get("who", {})))

    def key(self, extra: str = "") -> str:
        """Names what is baked: the layers, not the surface settings. ``extra``: what tells masks apart."""
        d = self.to_json()["layers"]
        return hashlib.sha256((json.dumps(d, sort_keys=True) + (extra if self.masked else "")).encode()).hexdigest()[:20]


# what a layer's settings start at
TONE: dict[str, Any] = {"by": "tone", "tone": 0.3, "undertone": 0.0, "redness": 1.0, "tan": 0.3, "age": 30.0, "unevenness": 1.0, "veins": 1.0,
        "melanin": 0.049, "eumelanin": 0.7, "blood": 0.029, "oxygenation": 0.75, "epidermis_mm": 0.06, "scatter": 1.0}  # fmt: skip
MARK = {"freckles": {"density": 2.0, "size": 1.6, "variation": 1.0, "darkness": 1.0, "clumping": 0.6, "sun": 1.0, "irregular": 0.3, "seed": 0},
        "moles": {"count": 28, "size": 2.8, "variation": 1.0, "darkness": 1.0, "clumping": 0.0, "sun": 0.0, "irregular": 0.12, "seed": 0},
        "age spots": {"count": 40, "size": 6.0, "variation": 1.0, "darkness": 1.0, "clumping": 0.3, "sun": 1.0, "irregular": 0.45,
                      "seed": 0}}  # fmt: skip
PIGMENT = {"colour": (0.36, 0.62, 0.27), "strength": 1.0, "patches": 0.0, "patch_mm": 40.0, "seed": 0}
SHINE = {"roughness": 0.4}
SETTINGS: dict[str, dict] = {"tone": TONE, "pigment": PIGMENT, "shine": SHINE, **MARK}
# the surface settings of the whole skin, with Blender's names where it has them
SURFACE: dict[str, Any] = {"pores": 1.0, "wrinkles": 1.0, "definition": 0.0, "roughness": 0.5, "oiliness": 1.0, "ior": 1.44, "specular": 0.5, "specular_tint": (1.0, 1.0, 1.0),
           "anisotropic": 0.0, "coat": 0.05, "coat_roughness": 0.5, "coat_ior": 1.44, "coat_tint": (1.0, 1.0, 1.0),
           "sheen": 0.0, "sheen_roughness": 0.5, "sheen_tint": (1.0, 1.0, 1.0), "film": 0.0, "film_ior": 1.33,
           "scatter": 1.0}  # fmt: skip
EYES: dict[str, Any] = {"colour": (0.20, 0.11, 0.05), "white": (0.86, 0.82, 0.77), "pupil_mm": 3.6}


# -- marks -----------------------------------------------------------------------------------------------------------
_SALT = {"freckles": 11, "moles": 23, "age spots": 37}
_BLOCK = 4096


@dataclass
class Reference:
    """The body marks are placed on: its smooth skin's triangles, how big they are and what part they are on. All
    creator characters share one (their skins have the same triangles)."""

    area: np.ndarray  # (F,) m2
    centre: np.ndarray  # (F, 3) m
    weights: dict[str, np.ndarray]  # at the centres


def _takes(kind: str, w: dict, p: dict) -> np.ndarray:
    """How readily a place takes a mark of this kind, 0..1."""
    bare = (1 - w["lips"]) * (1 - w["nail_bed"]) * (1 - np.maximum(w["palm"], w["sole"])) * (1 - w["scalp"])
    if kind == "moles":
        return bare
    sun = np.clip(np.maximum(w["sun"], 0.45 * w["upper_trunk"] + 0.3 * w["arm"]), 0, 1)
    if kind == "freckles":  # densest over the nose and the cheeks
        sun = np.clip(0.6 * sun + 0.5 * np.maximum(w["nose"], w["cheek"]), 0, 1)
    s = float(p.get("sun", 1.0))
    return bare * (1 - s + s * sun)


@dataclass
class Placed:
    face: np.ndarray
    bary: np.ndarray
    radius: np.ndarray  # m
    strength: np.ndarray
    seed: int

    def __len__(self) -> int:
        return len(self.face)

    def points(self, surface) -> np.ndarray:
        return np.einsum("mk,mkc->mc", self.bary, surface.points[surface.faces[self.face]])


def wanted(layer: Layer, ref: Reference) -> int:
    """How many marks a layer asks for: a count, or so many a square centimetre where they are densest."""
    if layer.kind != "freckles":
        return int(round(layer.p["count"] * layer.amount))
    w = PARTS[layer.part](ref.weights) * _takes(layer.kind, ref.weights, layer.p)
    return int(round(layer.p["density"] * layer.amount * 1e4 * float((w * ref.area).sum())))


def place(layer: Layer, ref: Reference, mask: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None) -> Placed:
    """The layer's marks. ``mask(face, bary)``: the layer's mask at places on the skin."""
    p, n = layer.p, wanted(layer, ref)
    seed = [int(p["seed"]) & 0xFFFFFFFF, _SALT[layer.kind]]
    share = np.cumsum(PARTS[layer.part](ref.weights) * _takes(layer.kind, ref.weights, p) * ref.area)
    if n < 1 or share[-1] <= 0:
        return Placed(np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0), np.zeros(0), seed[0])
    share /= share[-1]
    got, have = [], 0
    clump = float(p.get("clumping", 0.0))
    for block in range(64 + 8 * n // _BLOCK):  # a mask that leaves nearly nothing gives fewer
        u = np.random.default_rng([*seed, block]).random((_BLOCK, 7))
        face = np.minimum(np.searchsorted(share, u[:, 0], side="right"), len(share) - 1)
        r = np.sqrt(u[:, 1])
        bary = np.stack([1 - r, r * (1 - u[:, 2]), r * u[:, 2]], 1)
        keep = np.ones(_BLOCK)
        if clump > 0:  # drifts a centimetre or two across
            drift = smoothstep(-0.25, 0.5, value_noise(ref.centre[face], 0.014, seed[0], _SALT[layer.kind]))
            keep = keep * (1 - clump + clump * drift)
        if mask is not None:
            keep = keep * np.clip(mask(face, bary), 0, 1)
        ok = np.nonzero(u[:, 3] < keep)[0][: n - have]
        spread = float(p["variation"])
        z = np.sqrt(-2 * np.log(np.maximum(u[ok, 4], 1e-12))) * np.cos(2 * np.pi * u[ok, 5])  # a normal draw
        size = np.exp(np.clip(z, -2.5, 2.5) * 0.5 * spread)
        got.append((face[ok], bary[ok], 0.5e-3 * p["size"] * size, 1 - 0.6 * spread * u[ok, 6]))
        have += len(ok)
        if have >= n:
            break
    f, b, rad, st = (np.concatenate(x) for x in zip(*got, strict=True))
    return Placed(f, b, rad, st, seed[0])


# -- working it out ---------------------------------------------------------------------------------------------------
# Palms and soles hold far fewer pigment cells, so their pigment (melanin fraction x epidermis in mm) levels off:
# fitted to palm against ventral forearm L* of 15 people (docs/plans/skin-traits.md, Sources)
PALM_PIGMENT = 0.0030
# what a mark adds to the pigment (melanin fraction, share of the skin's own) at darkness 1, and how brown-black it is
# At definition 1 a freckle on light skin loses this share of its brown-black pigment and has this much more blood: a rendered one
# was darker than the skin but no redder, and looked gray-green beside it (judged).
FRECKLE_RED = (0.7, 0.6)
MARK_LOOK = {"freckles": (0.09, 0.8), "moles": (0.28, 0.5), "age spots": (0.06, 0.45)}
# The face's unevenness 1 to 7 mm across at definition 1: how far ln melanin and ln blood swing, the median of forehead, cheek,
# nose and chin on three scanned heads. The heads differ by 2 to 3 times.
FACE_FINE = {"melanin_1200um": 0.276, "melanin_3mm": 0.201, "blood_1200um": 0.211, "blood_3mm": 0.22}
# Lips are "strongly redder" than the skin round them (914 women of four groups, mdedge.com/content/lips-color-characteristics-appear-
# vary-ethnicity-age; no figures given). At definition 1 their epidermis is this thin, a* 16 where the
# face has 11 (15 without); at 0.02 mm, a* 18, a rendered mouth looked like lipstick.
LIPS_MM = 0.028
ROUGH_LOOK = {"sebum": -0.22, "sweat": -0.12, "dryness": 0.22}  # what the skin's film does to its roughness
# Oil lies in patches, so a highlight breaks up instead of ending in one clean edge (the idea is Humanoit's "oil variation",
# github.com/azakhary/humanoit, MIT; nothing is copied). How far roughness swings at definition 1, by patch size in m: judged.
OIL_PATCHES = {0.0025: 0.07, 0.007: 0.05}
_ROUGH_MEAN = -0.22 * 0.15 - 0.12 * 0.08 + 0.22 * 0.15  # at the film of plain skin


@dataclass
class Values:
    """Skin at m points: ``v`` (m, 9) in ``skin_maps.NAMES``' order, ``roughness`` (m,) and ``pigment`` (m, 3), the share of
    each colour the added pigment lets through (linear, 1: none)."""

    v: np.ndarray
    roughness: np.ndarray
    pigment: np.ndarray


@dataclass
class Points:
    """Points of a body's skin with all that ``values`` reads there. ``reference`` and ``marks_at`` place marks;
    ``mask(value)`` works a mask out at the points and ``mask_on(value)`` on the reference."""

    p: np.ndarray
    n: np.ndarray
    weights: dict[str, np.ndarray]
    vein: tuple | None
    reference: Reference
    marks_at: Callable[[Placed], np.ndarray]
    mask: Callable[[Any], np.ndarray] | None = None
    mask_on: Callable[[Any], Callable] | None = None
    tree: Any = None


def _weight(layer: Layer, at: Points) -> np.ndarray:
    w = PARTS[layer.part](at.weights) * np.clip(layer.amount, 0.0, 1.0)
    if layer.mask is not None and at.mask is not None:
        w = w * np.clip(at.mask(layer.mask), 0, 1)
    return w


def _patches(p: dict, at: np.ndarray) -> np.ndarray:
    """How much of a pigment is where: 1 everywhere, or blotches of ``patch_mm`` with soft, ragged edges."""
    k = float(p.get("patches", 0.0))
    if k <= 0:
        return np.ones(len(at))
    size, seed = max(float(p["patch_mm"]), 0.5) * 1e-3, int(p["seed"])
    n = value_noise(at, size, seed, 71) + 0.5 * value_noise(at, size / 2.6, seed, 72) + 0.25 * value_noise(at, size / 6.5, seed, 73)
    return 1 - k + k * smoothstep(-0.25, 0.45, n)


def layer_skin(layer: Layer) -> SO.Skin:
    """The skin a tone layer asks for."""
    p = layer.p
    if p["by"] == "pigments":
        return SO.Skin(*(float(p[k]) for k in SO.NAMES))
    return tone_values(p["tone"], p["undertone"], p["redness"])


def _cover(at: Points, marks: Placed, irregular: float) -> np.ndarray:
    """How much marks cover each point, 0..1."""
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    out = np.zeros(len(at.p))
    if not len(marks) or not len(at.p):
        return out
    if at.tree is None:
        at.tree = cKDTree(at.p)
    c = at.marks_at(marks)
    lists = at.tree.query_ball_point(c, marks.radius * (1 + irregular) * 1.15, workers=-1)
    n = np.array([len(x) for x in lists])
    if not n.sum():
        return out
    i, k = np.concatenate(lists).astype(np.int64), np.repeat(np.arange(len(c)), n)
    d = np.linalg.norm(at.p[i] - c[k], axis=1) / marks.radius[k]
    if irregular > 0:
        size = float(np.median(marks.radius))
        d = d * (1 + irregular * value_noise(at.p[i], 0.8 * size, marks.seed, 61))
    np.maximum.at(out, i, (1 - smoothstep(0.65, 1.1, d)) * marks.strength[k])
    return out


def values(skin: Skin, at: Points, seed: int = 0) -> Values:
    """The skin at points of a body."""
    m, w = len(at.p), at.weights
    lay = {k: [y for y in skin.layers if y.kind == k] for k in KINDS}
    # the inherited skin: each tone layer over the last
    own = np.tile(SO.Skin().as_array(), (m, 1))
    extra = {"sun": np.full(m, 0.3), "old": np.zeros(m), "uneven": np.ones(m), "veins": np.ones(m)}
    for y in lay["tone"]:
        t, a = _weight(y, at), layer_skin(y).as_array()
        own[:, 0] = own[:, 0] ** (1 - t) * a[0] ** t
        own[:, 1:] += (a[1:] - own[:, 1:]) * t[:, None]
        for k, v in (("sun", y.p["tan"]), ("old", np.clip((y.p["age"] - 40.0) / 40.0, 0, 1)), ("uneven", y.p["unevenness"]),
                     ("veins", y.p["veins"])):  # fmt: skip
            extra[k] += (v - extra[k]) * t
    # The anatomy sets how thick the epidermis is on the face, the lips, the eyelids and the nails. A darker skin's thicker
    # epidermis stands for more pigment, so it scales those too; on palms and soles it goes into the melanin.
    thick = own[:, 4] / SO.Skin().epidermis_mm
    own[:, 4] = SO.Skin().epidermis_mm
    sk = SO.Skin(*own.T)  # values_at takes one number a point
    v = values_at(sk, w, at.p, seed, extra["old"], extra["sun"], at.vein, 0.0, 0.0, extra["uneven"], extra["veins"]).base  # ty: ignore[invalid-argument-type]
    v = v.astype(np.float64)
    mel, eu, blood, epi = v[:, 0], v[:, 1], v[:, 2], v[:, 4]
    much = float({**SURFACE, **skin.surface}["definition"])
    if much > 0 and np.any(w["face"] > 0):  # the unevenness the shipped maps leave out, a few millimetres across
        f = much * w["face"] * (1 - w["lips"]) * extra["uneven"]
        mel *= np.exp(f * (FACE_FINE["melanin_1200um"] * value_noise(at.p, 0.0012, seed, 8) + FACE_FINE["melanin_3mm"] * value_noise(at.p, 0.003, seed, 9)))
        blood *= np.exp(f * (FACE_FINE["blood_1200um"] * value_noise(at.p, 0.0012, seed, 10) + FACE_FINE["blood_3mm"] * value_noise(at.p, 0.003, seed, 11)))
    if much > 0:
        epi += (LIPS_MM - epi) * min(much, 1.0) * w["lips"]
    pad = np.maximum(w["palm"], w["sole"])
    epi *= thick ** (1 - pad)
    mel *= thick**pad
    # palms and soles level off
    q = mel * epi
    mel *= 1 + (1 / np.sqrt(1 + (q / PALM_PIGMENT) ** 2) - 1) * pad
    # marks
    for kind in MARKS:
        add, share = MARK_LOOK[kind]
        for y in lay[kind]:
            on = at.mask_on(y.mask) if y.mask is not None and at.mask_on is not None else None
            c = _cover(at, place(y, at.reference, on), float(y.p["irregular"])) * y.p["darkness"]
            hit = c > 0
            more = c[hit] * (add * (0.06 / np.maximum(epi[hit], 0.06)) + share * mel[hit])
            if kind == "freckles":  # redder than the skin where it is light
                fair = np.minimum(c[hit], 1) * (1 - smoothstep(0.1, 0.25, mel[hit]))
                eu[hit] -= (0.25 + (FRECKLE_RED[0] - 0.25) * min(much, 1.0)) * fair
                blood[hit] *= 1 + FRECKLE_RED[1] * min(much, 1.0) * fair
            else:
                eu[hit] += (0.92 - eu[hit]) * np.minimum(c[hit], 1) * (1.0 if kind == "moles" else 0.6)
            mel[hit] += more
    # the model takes melanin up to a limit; what is over it goes into thickness
    top = SO.RANGES["melanin"][1]
    over = np.maximum(mel / top, 1.0)
    epi[:] = np.minimum(epi * over, SO.RANGES["epidermis_mm"][1])
    mel[:] = np.clip(mel, SO.RANGES["melanin"][0], top)
    np.clip(eu, 0.0, 1.0, out=eu)
    s = {**SURFACE, **skin.surface}
    v[:, 5] /= max(float(s["scatter"]), 1e-3)  # further scattering is weaker scattering
    np.clip(v[:, 5], *SO.RANGES["scatter"], out=v[:, 5])
    film = sum(a * v[:, NAMES.index(k)] for k, a in ROUGH_LOOK.items()) - _ROUGH_MEAN
    rough = float(s["roughness"]) + float(s["oiliness"]) * film
    if much > 0:
        dull = 1 - np.max(np.stack([w["nail_bed"], w["lips"]]), axis=0)
        for k, (size, a) in enumerate(OIL_PATCHES.items()):
            rough = rough + much * a * dull * (0.4 + 0.6 * w["face"]) * value_noise(at.p, size, seed, 12 + k)
    for y in lay["shine"]:
        rough = rough + (y.p["roughness"] - rough) * _weight(y, at)
    pig = np.zeros((m, 3))
    much = np.zeros(m)  # how much added pigment there is so far
    for y in lay["pigment"]:
        a = _weight(y, at) * float(y.p["strength"]) * _patches(y.p, at.p)
        if y.p.get("detail"):  # what a people's pigment does here or there goes when that pigment goes
            a = a * much
        else:
            much += (1 - much) * a
        t = a[:, None]
        pig += (np.log(np.maximum(np.asarray(y.p["colour"], float), 0.004)) - pig) * t
    return Values(v.astype(np.float32), np.clip(rough, 0.05, 1.0).astype(np.float32), np.exp(pig).astype(np.float32))


def shown(got: Values) -> np.ndarray:
    """(m, 3) linear display colour of worked-out skin: the live view's, and what a panel's swatch shows."""
    m = len(got.v)
    if not m:
        return np.zeros((0, 3), np.float32)
    out = np.concatenate([_linear(SO.lab(got.v[a : a + 20000, :6])) for a in range(0, m, 20000)])
    return (out * got.pigment).astype(np.float32)


def _linear(lab) -> np.ndarray:
    c = SO.lab_to_srgb(lab)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
