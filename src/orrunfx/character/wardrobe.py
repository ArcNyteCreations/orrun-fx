# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready outfits for a character (docs/plans/outfits-hair-ages.md): made from the body they go on, moved with it.

``make(package, settings)`` cuts the pieces of an outfit from the character's body at rest; ``Outfit.pose`` is where they
are at one frame. Two ways to make a piece: a *layer* over the body's surface that spans its hollows as cloth does (tops,
trousers), and *rings* round the cut of the body that fall straight from its widest place (skirts, cloaks, shoes, belts).
Points take the joint weights of the body under them; what can swing into a leg or an arm is pushed out of it.

``Outfit.hidden`` are the points of the body that lie well under it: what draws the character leaves them out, so no skin
pokes through. The body itself is never changed: a person under 18 has their base layer (``person.py``) under every outfit,
and with none."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..core.limits import index32
from .outfits import FABRICS, OUTFITS, PIECES, colour_of

HEM = 2.5e-3  # metres a hem is folded in
LAYER = 3.5e-3  # between one piece and the next
TALL = 1.7  # the body all sizes in metres are given for; smaller bodies get smaller ones
SPAN = 0.045  # how far cloth spans the hollows of a trunk
SETTINGS = ("outfit", "colours", "fabrics", "fit", "without", "pieces")
FITS = {"slim": 0.55, "regular": 1.0, "loose": 1.7}
JOINTS = ("root", "c_neck", "c_head", *(f"{s}_{n}" for s in "lr" for n in ("uparm", "lowarm", "wrist", "upleg", "lowleg", "foot", "ball")))


def settings_of(raw: dict) -> dict:
    """``raw`` checked (``Character.outfit``); {} for no outfit."""
    if not raw:
        return {}
    bad = sorted(set(raw) - set(SETTINGS))
    if bad:
        raise ValueError(f"an outfit has no setting {bad}; there is {', '.join(SETTINGS)}")
    name = raw.get("outfit")
    if name not in OUTFITS:
        raise ValueError(f"no outfit {name!r}; there is {', '.join(OUTFITS)}")
    own = OUTFITS[name]["pieces"]
    fit = raw.get("fit", "regular")
    if fit not in FITS:
        raise ValueError(f"fit must be one of {', '.join(FITS)}")
    more = dict(raw.get("pieces") or {})
    without = list(raw.get("without") or [])
    names = [*own, *(p for p in more if p not in own)]
    out: dict = {"outfit": name, "fit": fit, "pieces": {}}
    without += [f"{p} skirt" for p in without if f"{p} skirt" in names]  # a dress and its skirts go together
    for part in without:
        if part not in names:
            raise ValueError(f"{name} has no {part!r}; it is made of {', '.join(names)}")
    for part in names:
        if part in without:
            continue
        p = dict(own.get(part, {}))
        p |= dict(more.get(part) or {})
        kind = p.pop("kind", part)
        if kind not in PIECES:
            raise ValueError(f"{part}: no piece {kind!r}; there is {', '.join(PIECES)}")
        full = {"colour": "white", "fabric": "cotton", **PIECES[kind]}
        odd = sorted(set(p) - set(full))
        if odd:
            raise ValueError(f"{part}: a {kind} has no setting {odd}; there is {', '.join(full)}")
        full |= p
        for k, v in full.items():
            if k in ("colour", "fabric", "make", "neck"):
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise ValueError(f"{part}: {k} must be a number")
            lo, hi = LIMITS[k]
            if not lo <= v <= hi:
                raise ValueError(f"{part}: {k} must be {lo:g} to {hi:g}")
        if full["make"] != PIECES[kind]["make"]:
            raise ValueError(f"{part}: how a {kind} is made can't be changed")
        if "neck" in full and full["neck"] not in NECKS:
            raise ValueError(f"{part}: neck must be one of {', '.join(NECKS)}")
        out["pieces"][part] = {**full, "kind": kind}
    for what, group in (("colours", raw.get("colours") or {}), ("fabrics", raw.get("fabrics") or {})):
        for part, v in group.items():
            if part not in names:
                raise ValueError(f"{name} has no {part!r}; it is made of {', '.join(names)}")
            for p in (part, f"{part} skirt"):
                if p in out["pieces"] and (p == part or p not in group and what[:-1] not in (more.get(p) or {})):
                    out["pieces"][p][what[:-1]] = v
    for part, p in out["pieces"].items():
        p["colour"] = colour_of(p["colour"])
        if p["fabric"] not in FABRICS:
            raise ValueError(f"{part}: no fabric {p['fabric']!r}; there is {', '.join(FABRICS)}")
    return out


# sleeve: 0 the shoulder, 1 the elbow, 2 the wrist; leg and boot the same from the hip; hem: below the waist (tops), in neck-to-hip lengths
LIMITS = {"sleeve": (0.0, 1.97), "leg": (0.25, 1.95), "hem": (0.0, 0.42), "ease": (0.0, 0.08), "flare": (0.0, 1.2), "to": (0.3, 1.97),
          "folds": (0.0, 1.0), "top": (0.02, 1.0), "wide": (0.01, 0.12), "open": (0.0, 320.0), "rise": (-0.15, 0.25), "sole": (0.0, 0.03)}  # fmt: skip
NECKS = {"round": (0.065, 0.45), "low": (-0.08, 0.6), "high": (0.13, 0.25), "v": (0.05, 0.45), "wide": (0.0, 0.3)}


@dataclass
class Body:
    """A character's body at rest, as cloth sees it."""

    points: np.ndarray  # (n, 3)
    tris: np.ndarray
    normal: np.ndarray
    W: np.ndarray  # (n, J)
    names: list
    joints: dict

    def __post_init__(self):
        p, j = self.points, self.joints
        of = {n: i for i, n in enumerate(self.names)}

        def share(*starts):
            return self.W[:, [i for n, i in of.items() if n.startswith(starts)]].sum(1)

        self.hand = share(*(f"{s}_{n}" for s in "lr" for n in ("wrist", "thumb", "index", "middle", "ring", "pinky")))
        self.arm = share("l_uparm", "r_uparm", "l_lowarm", "r_lowarm") + self.hand
        self.head = share("c_neck", "c_head", "c_jaw", "l_eye", "r_eye", "c_tongue", "c_teeth")
        self.foot = share(*(f"{s}_{n}" for s in "lr" for n in ("foot", "talocrural", "subtalar", "transversetarsal", "ball")))
        self.side = np.where(p[:, 0] > 0, 1.0, -1.0)

        def along(a, b):
            t = np.empty(len(p))
            for s, sign in (("l", 1.0), ("r", -1.0)):
                k = self.side == sign
                u = j[f"{s}_{b}"] - j[f"{s}_{a}"]
                t[k] = (p[k] - j[f"{s}_{a}"]) @ u / (u @ u)
            return t

        self.down_arm = np.minimum(along("uparm", "lowarm"), 1.0) + np.maximum(along("lowarm", "wrist"), 0.0)
        self.down_leg = np.minimum(along("upleg", "lowleg"), 1.0) + np.maximum(along("lowleg", "foot"), 0.0)
        self.size = float(np.linalg.norm(j["c_neck"] - j["root"]))
        self.scale = float(np.ptp(p[:, 2])) / TALL
        self.waist = float(j["root"][2] + 0.10 * self.size)
        self.trunk = share("root", "c_spine")
        self.skin, self.points = self.points, p + 0.0
        self.base: list = []
        self._plain()

    def _plain(self) -> None:
        """``points`` and ``normal`` become the body's broad form: cloth is cut from that, so no detail of the trunk shows in
        it. ``skin`` keeps the body itself, to stay clear of where it shows."""
        from ..core.character_view import vertex_normals
        from .person import _spreader

        spread = _spreader(self.skin, self.tris, np.zeros(0, int))
        r = SPAN * self.scale
        hips = np.clip((0.55 - self.down_leg) / 0.3, 0.0, 1.0) * (self.arm < 0.5)
        far = np.clip(spread(np.clip(3.0 * np.maximum(self.trunk, hips) - 1.0, 0.0, 1.0), 0.6 * r), 0.0, 1.0)
        far = (far * np.clip(1.0 - 2.0 * self.head, 0.0, 1.0))[:, None]
        y = spread(spread(self.skin, r), r)
        way = spread(spread(self.normal, r), r)
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        for _ in range(3):  # what the spreading shrank comes back, without the detail
            y += spread(spread(np.einsum("ij,ij->i", self.skin - y, way), r), r)[:, None] * way
        self.skin_normal = self.normal
        self.points = far * y + (1.0 - far) * self.skin
        self.normal = vertex_normals(self.points, self.tris).astype(float)
        self._hulls()

    def _hulls(self) -> None:
        """The trunk's cut every centimetre as cloth sees it: spanned like a string round it (``hull``), and hanging straight
        down from its widest place (``fall``), by height and angle."""
        k, j = self.scale, self.joints
        self.axis = np.array([j["root"][0], 0.5 * (j["root"][1] + j["c_neck"][1])])
        hip = 0.5 * (j["l_upleg"][2] + j["r_upleg"][2])
        self.levels = np.arange(hip - 0.45 * self.size, j["c_neck"][2], 0.01 * k)
        self.around = 2 * np.pi * np.arange(96) / 96
        x = self.points[self.arm < 0.25]
        rows = [_support(x[np.abs(x[:, 2] - z) < 0.009 * k][:, :2], self.axis, self.around) for z in self.levels]
        known = next((r for r in rows if r is not None), None)
        if known is None:
            raise ValueError("the body has too few points to cut clothes for")
        for i, r in enumerate(rows):
            rows[i] = known = known if r is None else r
        self.hull = _round(np.array(rows), 3)
        for _ in range(3):
            self.hull[1:-1] = 0.25 * self.hull[:-2] + 0.5 * self.hull[1:-1] + 0.25 * self.hull[2:]
        self.fall = np.maximum.accumulate(self.hull[::-1], 0)[::-1]

    def hung(self, x: np.ndarray, loose: float) -> np.ndarray:
        """``x`` out to where cloth round the trunk at its height hangs: 0 spans it, 1 falls straight from the widest place."""
        from scipy.ndimage import map_coordinates

        d = x[:, :2] - self.axis
        r = np.linalg.norm(d, axis=1)
        at = np.stack([(x[:, 2] - self.levels[0]) / (self.levels[1] - self.levels[0]),
                       np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360.0 / 360.0 * len(self.around)])  # fmt: skip
        table = (1.0 - loose) * self.hull + loose * self.fall
        want = map_coordinates(np.concatenate([table, table[:, :1]], 1), at, order=1, mode="nearest")
        return want / np.maximum(r, 1e-6)


def body_of(package: str) -> Body:
    """The body a package's clothes are cut from. For a person it is the whole surface their base layer was cut from, too:
    it is worked out again here and not kept or drawn."""
    from splatchar.package import read_character

    from ..core.character_view import vertex_normals
    from ..scene.usd_character import triangulate
    from . import person as P
    from .body_look import welded

    ch = read_character(package)
    names = list(ch.skeleton.joints)
    missing = [n for n in JOINTS if n not in names]
    if missing:
        raise ValueError(f"its skeleton has no {', '.join(missing[:4])}: ready outfits need our own skeleton")
    joints = {n: np.asarray(ch.skeleton.bind[i], float)[:3, 3].copy() for i, n in enumerate(names)}
    p = np.asarray(ch.body.points, float)
    W = np.zeros((len(p), len(names)), np.float32)
    np.add.at(W, (np.arange(len(p))[:, None], np.asarray(ch.body.joint_indices)), np.asarray(ch.body.joint_weights, np.float32))
    spec = P.spec_of(package)
    if spec is not None:
        from scipy.spatial import KDTree

        S, quads, _corner, part = P._fine()
        d = P.data()
        body = quads[part == list(d["part_names"]).index("body")]
        q = S @ P.shape(spec)
        far, near = KDTree(p).query(q, k=6)
        k = 1.0 / np.maximum(far, 1e-5) ** 2
        k /= k.sum(1, keepdims=True)
        W = np.einsum("nk,nkj->nj", k.astype(np.float32), W[near])
        p, t = q, P.triangles(body)
    else:
        rep = welded(p)
        t = rep[triangulate(ch.body.face_counts, ch.body.face_indices)]
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
        t = _biggest(t, len(p))
    used, inv = np.unique(t, return_inverse=True)
    p, t, W = p[used], inv.reshape(-1, 3), W[used]
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    b = Body(p, t, vertex_normals(p, t).astype(float), W, names, joints)
    if spec is not None and spec.base_layer:  # what is worn over it stays clear of it
        x = np.asarray(ch.body.points, float)
        n = vertex_normals(x, triangulate(ch.body.face_counts, ch.body.face_indices)).astype(float)
        worn = (KDTree(b.skin).query(x)[0] > 2.5e-4) & (x[:, 2] < joints["c_neck"][2] + 0.08 * b.size) & (x[:, 2] > joints["l_lowleg"][2])
        b.base = [(x[worn], n[worn], 2.0e-3 * b.scale)]
    return b


def _biggest(t: np.ndarray, n: int) -> np.ndarray:
    """The triangles of the largest connected piece: the skin, without eyes, teeth and the like."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    m = sp.csr_matrix((np.ones(2 * len(t)), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), (n, n))
    lab = connected_components(m, directed=False)[1][t[:, 0]]
    return t[lab == int(np.argmax(np.bincount(lab)))]


@dataclass
class Made:
    """One piece at rest."""

    name: str
    points: np.ndarray
    tris: np.ndarray
    weights: np.ndarray  # (n, J)
    parts: np.ndarray  # (t,) 0 the cloth, 1 its trim (sole, buckle)
    outer: int  # the first ``outer`` points are the outside; the rest are folded hems
    loose: np.ndarray | None = None  # (outer,) 0..1 how far a point may be pushed by a limb
    on: np.ndarray | None = None  # (outer,) the body point under each, for a layer


# -- a layer over the body ------------------------------------------------------------------------------------------
def _region(b: Body, p: dict) -> np.ndarray:
    z = b.points[:, 2]
    if p["make"] == "legs":
        return (z < b.waist + p["rise"] * b.size) & (b.down_leg < p["leg"]) & (b.arm < 0.5) & (b.foot < 0.6)
    neck, (up, tilt) = b.joints["c_neck"], NECKS[p["neck"]]
    y = b.points[:, 1] - neck[1]
    line = neck[2] + up * b.size + tilt * y
    if p["neck"] == "v":  # cut down the front
        line = line - np.maximum(0.26 * b.size - 1.6 * np.abs(b.points[:, 0]), 0.0) * (y < 0)
    if p["neck"] == "wide":
        line = line - 0.02 * b.size
    return ((z < line) & (b.head < 0.9) & (b.hand < 0.5) & ((b.down_arm < p["sleeve"]) | (b.arm < 0.5))
            & (z >= b.waist - p["hem"] * b.size))  # fmt: skip


def _drop_scraps(tris: np.ndarray, n: int) -> np.ndarray:
    return _biggest(tris, n) if len(tris) else tris


def layer(b: Body, part: str, p: dict, fit: float, under: list) -> Made:
    """A top or trousers. ``under``: (points, normals, gap) of the pieces it goes over."""
    import scipy.sparse as sp
    from scipy.spatial import KDTree

    from .person import _spreader, _umbrella

    region = _region(b, p)
    q = _drop_scraps(b.tris[region[b.tris].all(1)], len(b.points))
    if len(q) < 50:
        raise ValueError(f"{part}: nothing of this body is there to cover")
    used = np.unique(q)
    lut = np.full(len(b.points), -1)
    lut[used] = np.arange(len(used))
    q, n = lut[q], len(used)
    skin, nrm, w = b.points[used], b.normal[used], b.W[used].astype(float)
    k = b.scale
    ease = p["ease"] * fit * k
    limb = b.down_leg[used] if p["make"] == "legs" else np.where(b.arm[used] > 0.3, np.maximum(b.down_arm[used], 0.0), 0.0)
    end = p["leg"] if p["make"] == "legs" else max(p["sleeve"], 0.3)
    body_gap = 4e-3 * k + ease * (0.35 + 0.65 * np.clip(limb / end, 0.0, 1.0))
    if p["make"] == "top":  # wider towards the hem, close at the neck and shoulders
        fall = np.clip((b.joints["c_neck"][2] - skin[:, 2]) / b.size, 0.0, 1.2)
        body_gap = np.where(b.arm[used] > 0.5, body_gap, 4e-3 * k + ease * np.clip(0.25 + 0.75 * fall, 0.0, 1.0))
    body_gap = body_gap + p["flare"] * k * 0.10 * np.clip(limb - 0.8, 0.0, 1.0)
    rim = _umbrella(q, n)[1]
    e = np.stack([q, np.roll(q, -1, 1)], 2).reshape(-1, 2)
    _u, back, count = np.unique(np.sort(e, 1) @ np.array([n, 1]), return_inverse=True, return_counts=True)
    open_edge = e[count[back.ravel()] == 1]
    ij = np.r_[open_edge, open_edge[:, ::-1]]
    along = sp.csr_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), (n, n))[rim][:, rim]
    along = sp.diags(1.0 / np.asarray(along.sum(1)).ravel()) @ along
    tree = KDTree(b.points)
    edge = skin[rim]
    for _ in range(40):  # even hems: the open edge slides along the body until its steps are gone
        edge = 0.5 * edge + 0.5 * (along @ edge)
        near = tree.query(edge)[1]
        edge -= np.einsum("ij,ij->i", edge - b.points[near], b.normal[near])[:, None] * b.normal[near]
    if p["make"] == "top":  # the bottom hem hangs level
        level = b.waist - p["hem"] * b.size
        low = (b.arm[used][rim] < 0.3) & (skin[rim, 2] < level + 0.035 * k)
        edge[low, 2] = level + 0.25 * (edge[low, 2] - edge[low, 2].mean()) if low.any() else 0.0
    else:  # and the waistband
        level = b.waist + p["rise"] * b.size
        high = np.abs(skin[rim, 2] - level) < 0.035 * k
        edge[high, 2] = level
    out = b.normal[tree.query(edge)[1]]
    for _ in range(10):
        out = 0.5 * out + 0.5 * (along @ out)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    spread = _spreader(skin, q, np.zeros(0, int))
    held = _spreader(skin, q, rim)
    reach = SPAN * k
    gap = spread(body_gap, 0.3 * reach)
    x = skin + 0.0
    x[rim] = edge + gap[rim, None] * out
    trunk = np.clip(spread(np.clip(3.0 * b.trunk[used] - 1.0, 0.0, 1.0), 0.5 * reach), 0.0, 1.0)
    # loose cloth keeps less of the form under it
    wide = reach * (0.25 + 0.75 * trunk) * np.clip(0.6 + 14.0 * ease / k, 0.7, 1.6)

    def shaped(r):
        y = held(held(x, r), r)
        way = spread(spread(nrm, r), r)
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        for _ in range(3):
            short = gap - np.einsum("ij,ij->i", y - skin, way)
            short[rim] = 0.0
            y += held(held(short, r), r)[:, None] * way
        return y

    far = np.clip((wide - 0.25 * reach) / (0.85 * reach), 0.0, 1.0)[:, None]
    x = far * shaped(0.9 * reach) + (1.0 - far) * shaped(0.25 * reach)
    if p["make"] == "top":  # round the trunk it spans hollows and hangs; the shoulders carry it, so nothing changes there
        chest = b.joints["l_uparm"][2] - 0.10 * b.size
        on = _smooth((chest - x[:, 2]) / (0.22 * b.size)) * np.clip(1.0 - 4.0 * b.arm[used], 0.0, 1.0)
        on = np.clip(spread(on, 0.5 * reach), 0.0, 1.0)
        out_by = b.hung(x, min(0.75, 30.0 * ease / k * 0.75))
        r0 = np.linalg.norm(x[:, :2] - b.axis, axis=1)
        more = on * np.maximum(out_by * r0 + gap - r0, 0.0)
        x[:, :2] += (spread(more, 0.3 * reach) / np.maximum(r0, 1e-6))[:, None] * (x[:, :2] - b.axis)
    if p["make"] == "legs":
        x = _legs_apart(b, x, used)
    x = _creases(b, x, nrm, used, ease, spread, reach)
    shown = ~region
    bare = [(b.skin[shown], b.skin_normal[shown], 2.5e-3 * k), *b.base]
    x = push_out(x, [*bare, *((a, m, g) for a, m, g, _s in under)], k, spread, 0.12 * reach)
    for _ in range(8):  # what cleared the body point by point left the edge uneven
        x[rim] = 0.5 * x[rim] + 0.5 * (along @ x[rim])
    if p["make"] == "legs":
        x = _legs_apart(b, x, used)
    w = np.maximum(spread(w, 0.35 * reach), 0.0)
    got = _folded(part, x, q, w, rim, open_edge, out, HEM * k)
    got.on = used
    return got


def _legs_apart(b: Body, x: np.ndarray, used: np.ndarray) -> np.ndarray:
    """Neither trouser leg goes over to the other side."""
    leg = b.down_leg[used] > 0.12
    x = x.copy()
    s = b.side[used][leg]
    x[leg, 0] = s * np.maximum(s * x[leg, 0], 1.0e-3 * b.scale)
    return x


def _creases(b: Body, x, nrm, used, ease: float, spread, reach: float):
    """Soft folds where cloth has room to spare: round the elbow and wrist, the knee and ankle, the waist."""
    from .skin_maps import value_noise

    s = b.scale
    arm, leg = b.down_arm[used], b.down_leg[used]
    bend = np.where(b.arm[used] > 0.5, np.exp(-(((arm - 1.0) / 0.35) ** 2)) + 0.8 * np.exp(-(((arm - 1.8) / 0.25) ** 2)), 0.0)
    bend += np.where((b.arm[used] < 0.3) & (leg > 0.1), np.exp(-(((leg - 1.0) / 0.3) ** 2)) + np.exp(-(((leg - 1.85) / 0.2) ** 2)), 0.0)
    bend += np.where((b.arm[used] < 0.3) & (leg <= 0.1), 0.6 * np.exp(-(((x[:, 2] - b.waist) / (0.25 * b.size)) ** 2)), 0.0)
    a = value_noise(x * [1.0, 1.0, 2.6], 0.05 * s, 31) - 0.5  # longer across the limb than down it
    c = value_noise(x * [1.0, 1.0, 2.2], 0.10 * s, 37) - 0.5
    h = (0.30 * ease + 1.2e-3 * s) * (0.35 + bend) * (a + 1.2 * c)
    return x + spread(h, 0.08 * reach)[:, None] * nrm


def push_out(x: np.ndarray, over: list, k: float, spread=None, smooth: float = 0.0, rounds: int = 6) -> np.ndarray:
    """``x`` moved until it clears every (points, normals, gap) it lies right on (``k``: the body's scale)."""
    from scipy.spatial import KDTree

    trees = [(KDTree(a), a, m, g) for a, m, g in over if len(a)]
    for r in range(rounds):
        if spread is not None and r % 2 == 0 and r:
            x = spread(x, smooth)
        for t, a, m, g in trees:
            i = t.query(x)[1]
            gone = x - a[i]
            up = np.einsum("ij,ij->i", gone, m[i])
            beside = np.linalg.norm(gone - up[:, None] * m[i], axis=1)
            x = x + np.where((beside < 9e-3 * k) & (up > -0.045 * k), np.maximum(g - up, 0.0), 0.0)[:, None] * m[i]
    return x


def _folded(part, x, q, w, rim, open_edge, out, hem) -> Made:
    """The piece with its open edges folded in."""
    n = len(x)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    fold = np.full(n, -1)
    fold[rim] = n + np.arange(len(rim))
    a, b = open_edge.T
    band = np.concatenate([np.stack([b, a, fold[a]], 1), np.stack([b, fold[a], fold[b]], 1)])
    inner = x[rim] - hem * out
    tris = np.concatenate([q, band])
    return Made(part, np.concatenate([x, inner]), tris, np.concatenate([w, w[rim]]).astype(np.float32), np.zeros(len(tris), int), n)


# -- rings round the body -------------------------------------------------------------------------------------------
def _support(pts: np.ndarray, centre: np.ndarray, angles: np.ndarray) -> np.ndarray | None:
    """How far the hull of (n, 2) ``pts`` reaches from ``centre`` at each angle."""
    from scipy.spatial import ConvexHull, QhullError

    if len(pts) < 8:
        return None
    try:
        h = ConvexHull(pts - centre)
    except QhullError:
        return None
    way = np.stack([np.cos(angles), np.sin(angles)], 1)
    a = way @ h.equations[:, :2].T  # along each side's normal
    with np.errstate(divide="ignore"):
        r = np.where(a > 1e-9, -h.equations[None, :, 2] / np.maximum(a, 1e-9), np.inf).min(1)
    return np.maximum(r, 0.0)


def _reach(part: str, pts: np.ndarray, centre: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """``_support``, where a piece can't be made without it."""
    got = _support(pts, centre, angles)
    if got is None:
        raise ValueError(f"{part}: the body has too few points there to fit it to")
    return got


def _round(r: np.ndarray, steps: int, closed: bool = True) -> np.ndarray:
    for _ in range(steps):
        if closed:
            r = 0.5 * r + 0.25 * (np.roll(r, 1, -1) + np.roll(r, -1, -1))
        else:
            pad = np.concatenate([r[..., :1], r, r[..., -1:]], -1)
            r = 0.5 * r + 0.25 * (pad[..., 2:] + pad[..., :-2])
    return r


def _sheet(rows: int, sides: int, closed: bool) -> np.ndarray:
    """Triangles of a grid of points, row after row, outside facing out for angles that go round counter-clockwise from
    above and rows that go down."""
    m = sides if closed else sides - 1
    i, j = np.meshgrid(np.arange(rows - 1), np.arange(m), indexing="ij")
    a, b = (i * sides + j).ravel(), (i * sides + (j + 1) % sides).ravel()
    c, d = a + sides, b + sides
    return np.concatenate([np.stack([a, c, d], 1), np.stack([a, d, b], 1)])


def _blend_weights(b: Body, x: np.ndarray, k: int = 24, skip=None) -> np.ndarray:
    from scipy.spatial import KDTree

    ok = np.flatnonzero(~skip) if skip is not None else np.arange(len(b.points))
    far, i = KDTree(b.points[ok]).query(x, k=k)
    s = 1.0 / np.maximum(far, 1e-4)
    return np.einsum("nk,nkj->nj", (s / s.sum(1, keepdims=True)).astype(np.float32), b.W[ok[i]])


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _hang_weights(b: Body, x: np.ndarray, top: str) -> np.ndarray:
    """Weights of cloth that hangs from the hips (``top`` "root") or the shoulders: the legs carry it more, the lower it is."""
    j, of = b.joints, {n: i for i, n in enumerate(b.names)}
    hip, knee, foot = (0.5 * (j[f"l_{n}"][2] + j[f"r_{n}"][2]) for n in ("upleg", "lowleg", "foot"))
    half = max(abs(j["l_upleg"][0] - j["r_upleg"][0]) * 0.5, 0.02)
    z = x[:, 2]
    legs = _smooth((hip + 0.1 * (hip - knee) - z) / (0.8 * (hip - knee))) * (0.92 if top == "root" else 0.35)
    left = _smooth(0.5 + 0.5 * x[:, 0] / (2.0 * half))
    low = 0.5 * _smooth((knee - z) / (knee - foot))
    W = np.zeros((len(x), len(b.names)), np.float32)
    if top == "root":
        W[:, of["root"]] = 1.0 - legs
    else:
        up = _smooth((z - hip) / (j["c_neck"][2] - hip))
        W[:, of["root"]] = (1.0 - legs) * (1.0 - up)
        W[:, of["c_spine3" if "c_spine3" in of else "c_neck"]] = (1.0 - legs) * up
    for s, share in (("l", left), ("r", 1.0 - left)):
        W[:, of[f"{s}_upleg"]] = legs * share * (1.0 - low)
        W[:, of[f"{s}_lowleg"]] = legs * share * low
    return W


def _all_points(b: Body, keep: np.ndarray, under: list) -> np.ndarray:
    """The body's points ``keep`` and those of the clothes on it, without sleeves."""
    base = [x[np.abs(x[:, 0]) < 1.05 * np.abs(b.points[b.arm < 0.2, 0]).max()] for x, _n, _g in b.base]
    return np.concatenate([b.points[keep], *base, *(a[s < 0.3] for a, _m, _g, s in under)])


def skirt(b: Body, part: str, p: dict, fit: float, under: list) -> Made:
    """Rings from the waist down, falling straight from the widest place above: a skirt, the lower half of a dress, an apron
    (``open`` degrees left out at the back), a robe's skirts."""
    from .skin_maps import value_noise

    k = b.scale
    j = b.joints
    z0 = b.waist + p["rise"] * b.size
    hip, knee, foot = (0.5 * (j[f"l_{n}"][2] + j[f"r_{n}"][2]) for n in ("upleg", "lowleg", "foot"))
    z1 = np.interp(p["to"], [0.0, 1.0, 2.0], [hip, knee, foot])
    rows = max(int((z0 - z1) / (0.016 * k)), 6)
    zs = np.linspace(z0, z1, rows)
    closed = p["open"] <= 0
    m = 128
    around = 2 * np.pi * np.arange(m) / m if closed else np.radians(np.linspace(-90 - (180 - p["open"] / 2), -90 + (180 - p["open"] / 2), m))
    pts = _all_points(b, b.arm < 0.35, under)
    ring = pts[np.abs(pts[:, 2] - z0) < 0.012 * k]
    centre = 0.5 * (ring[:, :2].min(0) + ring[:, :2].max(0))
    r = np.zeros((rows, m))
    last = _reach(part, pts[np.abs(pts[:, 2] - z0) < 0.028 * k][:, :2], centre, around)
    gap = LAYER * k + 1.5e-3
    for i, z in enumerate(zs):
        s = _support(pts[np.abs(pts[:, 2] - z) < (0.028 if i < 2 else 0.012) * k][:, :2], centre, around)
        s = last if s is None else _round(s, 4, closed)
        r[i] = s + gap + p["ease"] * fit * k * min(1.0, 3.0 * (z0 - z) / b.size)
        last = s
    drop = (z0 - z1) / (rows - 1)
    for i in range(1, rows):  # it falls straight, and out by the flare
        r[i] = np.maximum(r[i], r[i - 1] * (1.0 if i > 2 else 0.0) + 0.30 * p["flare"] * drop)
    for _ in range(3):
        r[1:-1] = np.maximum(0.25 * r[:-2] + 0.5 * r[1:-1] + 0.25 * r[2:], r[1:-1])
    r = _round(r, 6, closed)
    t = np.linspace(0, 1, rows)[:, None]
    count = np.round(9 + 9 * p["flare"])
    turn = value_noise(np.stack([np.cos(around), np.sin(around), np.zeros(m)], 1), 0.6, 5)[None]
    wave = 0.5 + 0.5 * np.cos(count * around[None] + 5.0 * turn + 0.6 * t)
    r = r + p["folds"] * k * (0.004 + 0.05 * _smooth(t) * min(1.0, (z0 - z1) / (0.6 * k)) * (0.5 + p["flare"])) * wave * _smooth(3 * t)
    x = np.stack([centre[0] + r * np.cos(around), centre[1] + r * np.sin(around), np.broadcast_to(zs[:, None], r.shape)], 2).reshape(-1, 3)
    got = _grid(part, x, rows, m, closed, _hang_weights(b, x, "root"), HEM * k)
    top = _smooth((z0 - x[:, 2]) / (0.08 * b.size))[:, None]  # its waistband goes with what is under it
    near = _blend_weights(b, x, 48, b.arm > 0.2)
    got.weights[: len(x)] = (1 - top) * near + top * got.weights[: len(x)]
    got.weights[len(x):] = got.weights[_rim(rows, m, closed)]
    got.loose = _smooth((z0 - x[:, 2]) / (0.07 * b.size))
    return got


def _rim(rows: int, m: int, closed: bool) -> np.ndarray:
    ids = [np.arange(m), (rows - 1) * m + np.arange(m)]
    if not closed:
        ids += [np.arange(rows) * m, np.arange(rows) * m + m - 1]
    return np.concatenate(ids)


def _grid(part, x, rows, m, closed, w, hem) -> Made:
    """A grid of points as a piece, its open edges folded in."""
    from ..core.character_view import vertex_normals

    tris = _sheet(rows, m, closed)
    n = vertex_normals(x, tris).astype(float)
    rim = _rim(rows, m, closed)
    inner = x[rim] - hem * n[rim]
    N = len(x)
    bands = []
    at = 0
    for size, loop, flip in ((m, closed, False), (m, closed, True), *(((rows, False, True), (rows, False, False)) if not closed else ())):
        i = np.arange(size if loop else size - 1)
        a, b = rim[at + i], rim[at + (i + 1) % size]
        c, d = N + at + i, N + at + (i + 1) % size
        t = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
        bands.append(t[:, ::-1] if flip else t)
        at += size
    tris = np.concatenate([tris, *bands])
    return Made(part, np.concatenate([x, inner]), tris, np.concatenate([w, w[rim]]).astype(np.float32), np.zeros(len(tris), int), N)


def cloak(b: Body, part: str, p: dict, fit: float, under: list) -> Made:
    """A cloak from the neck over the shoulders and down, open at the front by ``open`` degrees."""
    from .skin_maps import value_noise

    k, j = b.scale, b.joints
    neck = j["c_neck"]
    hip, knee, foot = (0.5 * (j[f"l_{n}"][2] + j[f"r_{n}"][2]) for n in ("upleg", "lowleg", "foot"))
    z0 = neck[2] + 0.06 * b.size
    z1 = np.interp(p["to"], [0.0, 1.0, 2.0], [hip, knee, foot])
    rows = int((z0 - z1) / (0.014 * k))
    zs = np.r_[np.linspace(z0, z1, rows)]
    half = np.pi - np.radians(p["open"]) / 2
    m = 144
    around = np.pi / 2 + np.linspace(-half, half, m)
    pts = _all_points(b, (b.arm < 0.5) | (b.down_arm < 0.12), [(a, None, 0, np.where(np.abs(a[:, 0]) < abs(j["l_uparm"][0]) + 0.03 * k, 0.0, 1.0)) for a, _m, _g, _s in under])
    centre = np.array([neck[0], neck[1] + 0.02 * k])
    r = np.zeros((rows, m))
    last = np.full(m, 0.05 * k)
    for i, z in enumerate(zs):
        s = _support(pts[np.abs(pts[:, 2] - z) < 0.012 * k][:, :2], centre, around)
        last = last if s is None else s
        r[i] = _round(last, 6, False) + LAYER * k + 0.006 * k + p["ease"] * fit * k * min(1.0, 2.5 * (z0 - z) / b.size)
    drop = (z0 - z1) / (rows - 1)
    for i in range(1, rows):
        r[i] = np.maximum(r[i], r[i - 1] + 0.28 * p["flare"] * drop)
    up = r.copy()  # over the shoulders it is a slope, not a step
    for _ in range(12):
        up[1:-1] = np.maximum(r[1:-1], 0.5 * up[1:-1] + 0.25 * (up[:-2] + up[2:]))
    r = _round(up, 8, False)
    t = np.linspace(0, 1, rows)[:, None]
    turn = value_noise(np.stack([np.cos(around), np.sin(around), np.zeros(m)], 1), 0.5, 9)[None]
    wave = 0.5 + 0.5 * np.cos(13 * around[None] + 6.0 * turn + 0.5 * t)
    r = r + p["folds"] * k * (0.003 + 0.06 * _smooth(1.3 * t)) * wave
    x = np.stack([centre[0] + r * np.cos(around), centre[1] + r * np.sin(around), np.broadcast_to(zs[:, None], r.shape)], 2).reshape(-1, 3)
    got = _grid(part, x, rows, m, False, _hang_weights(b, x, "neck"), HEM * k)
    got.loose = _smooth((neck[2] - 0.12 * b.size - x[:, 2]) / (0.2 * b.size))
    return got


def belt(b: Body, part: str, p: dict, fit: float, under: list) -> Made:
    """A band round the waist over what is there, with a buckle."""
    k = b.scale
    z0 = b.waist + (p["rise"] - 0.012) * b.size
    rows, m = 5, 120
    zs = np.linspace(z0 + 0.5 * p["wide"] * k, z0 - 0.5 * p["wide"] * k, rows)
    around = 2 * np.pi * np.arange(m) / m
    pts = _all_points(b, b.arm < 0.35, under)
    ring = pts[np.abs(pts[:, 2] - z0) < 0.5 * p["wide"] * k + 0.012 * k]
    centre = 0.5 * (ring[:, :2].min(0) + ring[:, :2].max(0))
    s = _round(_reach(part, ring[:, :2], centre, around), 3)
    r = np.stack([s + LAYER * k + 2e-3 * k * (1 if 0 < i < rows - 1 else 0.4) for i in range(rows)])
    x = np.stack([centre[0] + r * np.cos(around), centre[1] + r * np.sin(around), np.broadcast_to(zs[:, None], r.shape)], 2).reshape(-1, 3)
    got = _grid(part, x, rows, m, True, _blend_weights(b, x, 64, b.arm > 0.2), HEM * k)
    mid = got.points[got.tris].mean(1)
    front = (np.abs(mid[:, 0] - centre[0]) < 0.55 * p["wide"] * k) & (mid[:, 1] < centre[1])
    got.parts[front] = 1
    return got


def scarf(b: Body, part: str, p: dict, fit: float, under: list) -> Made:
    """A soft roll round the neck."""
    from .skin_maps import value_noise

    k, neck = b.scale, b.joints["c_neck"]
    thick = 0.5 * p["wide"] * k
    m, sides = 96, 16
    around = 2 * np.pi * np.arange(m) / m
    head = np.linalg.norm(b.joints["c_head"] - neck)
    z = neck[2] + 0.42 * head
    pts = _all_points(b, (b.arm < 0.2) & (b.points[:, 2] < neck[2] + 0.9 * head), under)
    ring = pts[(np.abs(pts[:, 2] - z) < 0.012 * k) & (np.linalg.norm(pts[:, :2] - neck[:2], axis=1) < 0.095 * k)]
    centre = 0.5 * (ring[:, :2].min(0) + ring[:, :2].max(0))
    s = _round(_reach(part, ring[:, :2], centre, around), 10)
    a = 2 * np.pi * np.arange(sides) / sides
    fold = value_noise(np.stack([4 * np.cos(around)[:, None] + 0 * a, 4 * np.sin(around)[:, None] + 0 * a, 1.2 * np.cos(a)[None] + 0 * around[:, None]], 2).reshape(-1, 3), 0.8, 3).reshape(m, sides)
    rr = thick * (0.88 + 0.22 * fold)
    out = s[:, None] + 0.9 * thick + rr * np.cos(a)
    x = np.stack([centre[0] + out * np.cos(around)[:, None], centre[1] + out * np.sin(around)[:, None],
                  z - 0.12 * thick - 0.35 * out * -np.sin(around)[:, None] * 0.35 + 1.25 * rr * np.sin(a)], 2)  # fmt: skip
    i, q = np.meshgrid(np.arange(m), np.arange(sides), indexing="ij")
    A, B = (i * sides + q).ravel(), (((i + 1) % m) * sides + q).ravel()
    C, D = (i * sides + (q + 1) % sides).ravel(), (((i + 1) % m) * sides + (q + 1) % sides).ravel()
    tris = np.concatenate([np.stack([A, B, D], 1), np.stack([A, D, C], 1)])
    x = x.reshape(-1, 3)
    W = np.zeros((len(x), len(b.names)), np.float32)
    of = {n: h for h, n in enumerate(b.names)}
    W[:, of["c_neck"]], W[:, of["c_spine3" if "c_spine3" in of else "root"]] = 0.5, 0.5
    return Made(part, x, tris, W, np.zeros(len(tris), int), len(x))


def shoes(b: Body, part: str, p: dict, fit: float, under: list) -> Made:
    """A pair of shoes or boots: rings along each foot from the toe back, round the heel and up the leg to ``top``
    (0.02 under the ankle bone, 1 the knee)."""
    k = b.scale
    m = 56
    out: list[Made] = []
    for s, sign in (("l", 1.0), ("r", -1.0)):
        ankle, ball, knee = (b.joints[f"{s}_{n}"] for n in ("foot", "ball", "lowleg"))
        ahead = np.array([ball[0] - ankle[0], ball[1] - ankle[1], 0.0])
        ahead /= np.linalg.norm(ahead)
        across = np.array([-ahead[1], ahead[0], 0.0])
        up = np.array([0.0, 0.0, 1.0])
        mine = (b.side == sign) & (b.down_leg > 0.9)
        pts = [b.points[mine], *(a[(a[:, 0] * sign > 0) & (a[:, 2] < knee[2])] for a, _m, _g, _s in under)]
        q = np.concatenate(pts) - ankle
        f, h, c = q @ ahead, q @ up, q @ across
        ground = b.points[mine][:, 2].min() - ankle[2]
        foot = h < 0.35 * abs(ground)
        toe, long = f[foot].max(), np.ptp(f[foot])
        pivot = np.array([0.24 * long, 0.45 * abs(ground)])  # in front of the ankle, where the shoe bends round (ahead, up)
        gap = (3.5e-3 + 0.5 * p["ease"] * fit) * k
        frames = []  # (origin (ahead, up), out direction in that plane)
        for a in np.r_[toe * 0.995, np.linspace(toe - 0.03 * long, pivot[0], 14)]:
            frames.append((np.array([a, pivot[1]]), np.array([0.0, -1.0])))
        for th in np.linspace(0, np.pi / 2, 14)[1:]:
            frames.append((pivot, np.array([-np.sin(th), -np.cos(th)])))
        top = p["top"] * (knee[2] - ankle[2])
        climb = max(top - pivot[1], 0.0)
        for a in np.linspace(0, climb, max(int(climb / (0.014 * k)), 1) + 1)[1:]:
            frames.append((np.array([pivot[0], pivot[1] + a]), np.array([-1.0, 0.0])))
        around = 2 * np.pi * np.arange(m) / m
        rings, prev = [], None
        for o, way in frames:
            side = np.array([way[1], -way[0]])  # across the plane
            u = (f - o[0]) * way[0] + (h - o[1]) * way[1]
            d = (f - o[0]) * side[0] + (h - o[1]) * side[1]
            near = (np.abs(d) < 0.007 * k) & (u > -0.03 * k)
            if way[0] == 0.0:  # over the foot the ring goes as high as the foot does
                near = (np.abs(d) < 0.007 * k) & (h < 0.9 * abs(ground))
            sec = np.stack([c[near], u[near]], 1)
            if len(sec) < 8:
                if prev is None:
                    continue
                r, mid = prev
            else:
                mid = 0.5 * (sec.min(0) + sec.max(0))
                got = _support(sec, mid, around)
                r, mid = prev if got is None and prev is not None else (got, mid)
                if r is None:
                    continue
            prev = (r, mid)
            ring = mid + (r + gap)[:, None] * np.stack([np.cos(around), np.sin(around)], 1)
            rings.append(ankle + ring[:, :1] * across + (o[0] + ring[:, 1:] * way[0]) * ahead + (o[1] + ring[:, 1:] * way[1]) * up)
        x = np.stack(rings)
        for _ in range(4):
            x[1:-1] = 0.5 * x[1:-1] + 0.25 * (x[:-2] + x[2:])
        tip = x[0].mean(0)
        nose = [tip + (x[0] - tip) * w + ahead * (d * k) for w, d in ((0.05, 0.011), (0.45, 0.010), (0.8, 0.0065))]
        x = np.concatenate([np.stack(nose), x])
        rows = len(x)
        floor = b.points[:, 2].min()
        x[..., 2] = np.where(x[..., 2] < floor + 6e-3 * k, floor, x[..., 2])  # flat underneath
        x = x.reshape(-1, 3)
        tris = _sheet(rows, m, True)
        from ..core.character_view import vertex_normals

        n = vertex_normals(x, tris).astype(float)
        if np.einsum("ij,ij->i", n, x - x.mean(0)).mean() < 0:
            tris, n = tris[:, ::-1], -n
        rim = (rows - 1) * m + np.arange(m)
        inner = x[rim] - 1.2 * HEM * k * n[rim]
        i = np.arange(m)
        a, bb, cc, dd = rim[i], rim[(i + 1) % m], len(x) + i, len(x) + (i + 1) % m
        tris = np.concatenate([tris, np.stack([a, bb, dd], 1), np.stack([a, dd, cc], 1)])
        cap = np.stack([np.zeros(m - 2, int), np.arange(1, m - 1), np.arange(2, m)], 1)
        w = _blend_weights(b, x, 32, ~mine)
        got = Made(part, np.concatenate([x, inner]), np.concatenate([tris, cap]), np.concatenate([w, w[rim]]).astype(np.float32),
                   np.zeros(len(tris) + len(cap), int), len(x))  # fmt: skip
        got.parts[got.points[got.tris][:, :, 2].max(1) < floor + p["sole"] * k] = 1
        out.append(got)
    a, c = out
    n = len(a.points)
    return Made(part, np.concatenate([a.points, c.points]), np.concatenate([a.tris, c.tris + n]),
                np.concatenate([a.weights, c.weights]), np.concatenate([a.parts, c.parts]), n + len(c.points))  # fmt: skip


MAKERS = {"top": layer, "legs": layer, "skirt": skirt, "cloak": cloak, "belt": belt, "scarf": scarf, "shoes": shoes}


# -- the outfit -----------------------------------------------------------------------------------------------------
@dataclass
class Outfit:
    settings: dict
    pieces: list  # Made
    names: list
    bind: np.ndarray
    capsules: list  # (joint a, joint b, radius at a, at b) of the limbs hanging cloth is kept off
    hidden: np.ndarray  # (V,) package points that lie well under the clothes

    def pose(self, world: np.ndarray, offset, moved=None) -> OutfitPose:
        """Where the pieces are with the joints at ``world`` (J, 4, 4). ``moved`` (points -> their extra move): how far the skin
        near them is from plain skinning."""
        m = (np.asarray(world, float) @ np.linalg.inv(self.bind))[:, :3]
        out = []
        for i, piece in enumerate(self.pieces):
            ji, jw = self.strong[i]
            h = np.concatenate([piece.points, np.ones((len(piece.points), 1))], 1)
            x = np.einsum("nk,nkab,nb->na", jw, m[ji], h, optimize=True)
            if piece.loose is not None:
                x = self._clear(i, x, np.asarray(world, float))
            if moved is not None:
                x = x + moved(i)
            out.append((x + np.asarray(offset, float)).astype(np.float32))
        return OutfitPose(self, out)

    def near(self, skin: np.ndarray, k: int = 6) -> list:
        """Per piece the points of the resting ``skin`` next to each of its points, with their shares; what hangs free of the
        body takes less of its moves."""
        from scipy.spatial import KDTree

        tree, out = KDTree(np.asarray(skin, float)), []
        for piece in self.pieces:
            far, at = tree.query(piece.points, k=k)
            share = 1.0 / np.maximum(far, 1e-3)
            share /= share.sum(1, keepdims=True)
            if piece.loose is not None:
                free = np.r_[piece.loose, piece.loose[_nearest(piece)]]
                share *= (1.0 - free)[:, None]
            out.append((at, share))
        return out

    def __post_init__(self):
        from splatchar.bodyrig.weights import strongest

        self.strong = [strongest(np.asarray(p.weights, float)) for p in self.pieces]

    def _clear(self, i: int, x: np.ndarray, world: np.ndarray) -> np.ndarray:
        """Hanging cloth ``i`` out of the legs and arms, what is next to it going along."""
        size = np.linalg.norm(self.bind[self.names.index("c_neck"), :3, 3] - self.bind[self.names.index("root"), :3, 3])
        inside = sum(p.loose is not None for p in self.pieces[:i])  # the skirts it hangs over
        room = (0.014 + 0.008 * inside) * size / 0.5
        limbs = [(world[self.names.index(a), :3, 3], world[self.names.index(b), :3, 3], ra, rb) for a, b, ra, rb in self.capsules]
        return self._push(i, x, limbs, room)

    def _push(self, i: int, x: np.ndarray, limbs: list, room: float) -> np.ndarray:
        """Hanging cloth ``i`` at ``x``, ``room`` metres off tapered capsules (end, end, radius, radius)."""
        piece = self.pieces[i]
        n = piece.outer
        rim, spread = self._hanging(i)
        x0, y = x[:n], x[:n].copy()
        for turn in range(ROUNDS):
            for p, q, ra, rb in limbs:
                u = q - p
                t = np.clip((y - p) @ u / max(u @ u, 1e-12), 0.0, 1.0)
                d = y - (p + t[:, None] * u)
                far = np.linalg.norm(d, axis=1)
                short = np.maximum((1 - t) * ra + t * rb + room - far, 0.0) * piece.loose
                y += (short / np.maximum(far, 1e-6))[:, None] * d
            if turn == 0 and np.abs(y - x0).max(initial=0.0) < 1e-5:
                return x
            if turn < ROUNDS - 1:
                move = y - x0
                for _ in range(4):
                    move = 0.4 * move + 0.6 * (spread @ move)
                y = x0 + move * np.minimum(4.0 * piece.loose, 1.0)[:, None]
        x = x.copy()
        x[n:] += (y - x0)[rim]
        x[:n] = y
        return x

    def _hanging(self, i: int):
        """(the outside point by each folded-in one, the mean of each outside point's neighbours as a matrix)"""
        import scipy.sparse as sp

        kept = self.__dict__.setdefault("_kept", {})
        if i not in kept:
            piece = self.pieces[i]
            n = piece.outer
            t = piece.tris[(piece.tris < n).all(1)]
            e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
            m = sp.csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n))
            kept[i] = _nearest(piece), sp.diags(1.0 / np.maximum(np.asarray(m.sum(1)).ravel(), 1.0)) @ m
        return kept[i]


@dataclass
class OutfitPose:
    """A character's outfit at one frame."""

    outfit: Outfit
    points: list

    def over(self, limbs: list, room: float) -> OutfitPose:
        """The same with what hangs lying over ``limbs`` (as ``Outfit._push`` takes them), such as armored legs."""
        hangs = [p.loose is not None for p in self.outfit.pieces]
        if not limbs or not any(hangs):
            return self
        push = self.outfit._push
        return OutfitPose(self.outfit, [push(i, np.asarray(x, float), limbs, room * (1 + 0.5 * sum(hangs[:i]))).astype(np.float32) if hangs[i] else x
                                        for i, x in enumerate(self.points)])  # fmt: skip

    def cloth(self, name: str) -> dict[str, dict]:
        """The pieces as the views and the renderer draw cloth (``core.cloth_view``)."""
        out = {}
        for made, x in zip(self.outfit.pieces, self.points, strict=True):
            s = self.outfit.settings["pieces"][made.name]
            panels = [("", s["fabric"], np.flatnonzero(made.parts == 0))]
            colours = {"": s["colour"]}
            if (made.parts == 1).any():
                what, fabric, colour = TRIM[s["make"]]
                panels.append((what, fabric, np.flatnonzero(made.parts == 1)))
                colours[what] = colour
            out[f"{name}.{made.name}"] = {"points": x, "triangles": index32(made.tris), "panels": panels, "colours": colours,
                                          "kind": "outfit", "of": name, "simulated": True}  # fmt: skip
        return out


ROUNDS = 4  # of pushing hanging cloth out of the limbs
TRIM = {"shoes": ("sole", "rubber", (0.045, 0.04, 0.036)), "belt": ("buckle", "brass", (0.72, 0.52, 0.22))}


def _capsules(b: Body) -> list:
    """Limbs as tapered capsules: radii reach most of the limb's skin from its line."""
    out = []
    for s in "lr":
        for a, c, t, share in (("upleg", "lowleg", b.down_leg, b.arm < 0.3), ("lowleg", "foot", b.down_leg - 1.0, b.arm < 0.3),
                               ("uparm", "lowarm", b.down_arm, b.arm > 0.6), ("lowarm", "wrist", b.down_arm - 1.0, b.arm > 0.6)):  # fmt: skip
            p, q = b.joints[f"{s}_{a}"], b.joints[f"{s}_{c}"]
            u = q - p
            mine = share & (b.side == (1.0 if s == "l" else -1.0))
            r = []
            for at in (0.2, 0.85):
                near = mine & (np.abs(t - at) < 0.08)
                x = b.points[near]
                d = x - (p + np.clip((x - p) @ u / (u @ u), 0, 1)[:, None] * u)
                r.append(float(np.quantile(np.linalg.norm(d, axis=1), 0.85)) if near.any() else 0.03 * b.scale)
            out.append((f"{s}_{a}", f"{s}_{c}", *r))
    return out


def _covers(b: Body, p: dict) -> np.ndarray | None:
    """Which points of the body a closed piece goes over; None for hanging pieces, which one can look under."""
    if p["make"] in ("top", "legs"):
        region = _region(b, p)
        on = np.zeros(len(region), bool)
        on[_drop_scraps(b.tris[region[b.tris].all(1)], len(region)).ravel()] = True
        return on
    if p["make"] == "shoes":
        ankle, knee = (np.where(b.side > 0, b.joints[f"l_{n}"][2], b.joints[f"r_{n}"][2]) for n in ("foot", "lowleg"))
        return (b.arm < 0.5) & (b.skin[:, 2] < ankle + p["top"] * (knee - ankle))
    return None


def _deep(b: Body, on: np.ndarray, margin: float = 0.022) -> np.ndarray:
    """The points of ``on`` further than ``margin`` from the body it leaves free."""
    from scipy.spatial import KDTree

    if on.all() or not on.any():
        return on.copy()
    out = on.copy()
    out[on] = KDTree(b.skin[~on]).query(b.skin[on], distance_upper_bound=margin * b.scale)[0] > margin * b.scale
    return out


def make(package: str, settings: dict) -> Outfit | None:
    """The outfit cut for a character's package, or None for no outfit. ValueError when its body can't wear one."""
    s = settings_of(settings)
    if not s or not s["pieces"]:
        return None
    return _make(str(package), Path(package).stat().st_mtime_ns, json.dumps(s, sort_keys=False))


def _nearest(piece: Made) -> np.ndarray:
    """For each folded-in point of a piece, the outside point next to it."""
    from scipy.spatial import KDTree

    n = piece.outer
    return KDTree(piece.points[:n]).query(piece.points[n:])[1] if len(piece.points) > n else np.zeros(0, int)


@lru_cache(maxsize=6)
def _body(package: str, _stamp: int) -> Body:
    return body_of(package)


@lru_cache(maxsize=12)
def _make(package: str, stamp: int, settings: str) -> Outfit:
    from splatchar.package import read_character

    from ..core.character_view import vertex_normals

    s = json.loads(settings)
    b = _body(package, stamp)
    fit = FITS[s["fit"]]
    made: list[Made] = []
    under: list = []
    there: list = []  # which points of each are still there
    everywhere = np.zeros(len(b.skin), bool)
    order = list(s["pieces"])
    hangs = [i for i, part in enumerate(order) if s["pieces"][part]["make"] in ("skirt", "cloak")]
    if hangs:  # feet are shod before anything hangs over them
        late = [part for part in order[hangs[0] :] if s["pieces"][part]["make"] == "shoes"]
        order = [part for part in order[: hangs[0]]] + late + [part for part in order[hangs[0] :] if part not in late]
    for part in order:
        p = s["pieces"][part]
        on = _covers(b, p)
        if on is not None:
            everywhere |= on
            gone = _deep(b, on)  # what this piece hides of the ones inside it goes: a tucked-in shirt, a trouser leg in a boot
            for i, inner in enumerate(made):
                if inner.on is not None:
                    lost = np.zeros(len(inner.points), bool)
                    lost[: inner.outer] = gone[inner.on]
                    lost[inner.outer :] = lost[: inner.outer][_nearest(inner)]
                    keep = ~lost[inner.tris].all(1)
                    inner.tris, inner.parts = inner.tris[keep], inner.parts[keep]
                    there[i] &= ~lost[: inner.outer]
        got = MAKERS[p["make"]](b, part, p, fit, [(a[k], m[k], g, sl[k]) for (a, m, g, sl), k in zip(under, there, strict=True)])
        made.append(got)
        n = vertex_normals(got.points, got.tris)[: got.outer].astype(float)
        there.append(np.ones(got.outer, bool))
        arms = [i for i, name in enumerate(b.names) if name.startswith(("l_uparm", "r_uparm", "l_lowarm", "r_lowarm", "l_wrist", "r_wrist"))]
        under.append((got.points[: got.outer], n, LAYER * b.scale, got.weights[: got.outer][:, arms].sum(1)))
    ch = read_character(package)
    from scipy.spatial import KDTree

    hidden = _deep(b, everywhere)[KDTree(b.skin).query(np.asarray(ch.body.points, float))[1]]
    return Outfit(s, made, list(ch.skeleton.joints), np.asarray(ch.skeleton.bind, float), _capsules(b), hidden)
