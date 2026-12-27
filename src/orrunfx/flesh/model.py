# SPDX-License-Identifier: GPL-3.0-or-later
"""A character's tissue as a model of the unified solver: soft fat, muscles with fibres that pull, a thin skin that keeps out
of itself, and bones that carry it all."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ..solid.model import SolidModel
from .bust import Bust
from .parts import MUSCLE_USUAL, checked
from .pose import BonePose, carried
from .shapes import PARTS
from .tissue import EDGE, REGIONS

GAP, INSET = 0.002, 0.004  # [m] two touching skins open this much each; the solid bones sit this far inside the real ones
BELLY = (0.12, 0.35)  # along a muscle, from each end: no pull before the first, full pull after the second (tendon ends)
SHORTEST = 0.6  # a muscle pulls down to this share of its rest length
GRAVITY = np.array([0.0, 0.0, -9.81])  # [m/s^2]
PULL = 1.5e5  # [Pa] full effort at rest length pulls 0.4 x this


LIMITS = {"cell": (0.004, 0.02), "fat": (100, 1e5), "muscle": (100, 1e6), "passive": (0, 1e6), "volume": (1e4, 1e8), "skin": (0, 1e4), "strength": (0, 4),
          "flex": (0, 2), "gravity": (0, 2), "smooth": (0, 1), "substeps": (4, 64), "newton": (1, 16), "cg": (5, 500)}

KNUCKLES = 0.07  # [m] how much of the thigh bone's lower end is watched for coming through a bent knee
ELBOW = 0.06  # [m] round the elbow: the ends of its bones, which lie right under the skin


@dataclass
class TissueSettings:
    """What the FLESH screen's sliders set. The defaults pass the shoulder test."""

    cell: float = 0.008  # [m] size of a piece of tissue
    region: str = "body"
    fat: float = 2.0e3  # [Pa] shear stiffness
    muscle: float = 8.0e3
    passive: float = 3.0e4  # [Pa] how hard a stretched muscle resists
    volume: float = 3.0e6  # [Pa] how strongly volume is kept
    skin: float = 300.0  # [N/m] skin tension
    strength: float = 1.0  # of the muscles' pull
    flex: float = 1.0  # how much of the rig's effort shows
    gravity: float = 1.0  # how much the flesh shifts when the body leans or lies down
    floor: bool = True  # the ground (z = 0) flattens the flesh that lies on it
    smooth: float = 1.0  # smoothing of squeezed skin folds, 0..1
    substeps: int = 8  # per frame
    newton: int = 2
    cg: int = 50
    parts: dict = field(default_factory=dict)  # name of a muscle or breast -> its own settings (parts.py), where not the usual ones

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def of(cls, values: dict) -> TissueSettings:
        s = cls(**{k: v for k, v in values.items() if k != "before"})  # "before": what switching the flesh off goes back to
        for k, (lo, hi) in LIMITS.items():
            if not lo <= getattr(s, k) <= hi:
                raise ValueError(f"flesh setting {k} must be between {lo:g} and {hi:g}, not {getattr(s, k)!r}")
        if not isinstance(s.floor, bool):
            raise ValueError(f"flesh setting floor is true or false, not {s.floor!r}")
        for k in ("substeps", "newton", "cg"):
            if getattr(s, k) != int(getattr(s, k)):
                raise ValueError(f"flesh setting {k} is a whole number, not {getattr(s, k)!r}")
            setattr(s, k, int(getattr(s, k)))
        side, _, joint = str(s.region).partition(" ")
        if s.region != "body" and not (side in ("left", "right") and joint in REGIONS):
            raise ValueError(f"flesh setting region is body, or left or right and one of {', '.join(REGIONS)}, not {s.region!r}")
        s.parts = checked(s.parts)
        return s


def _tied(tet, live, held) -> np.ndarray:
    """Which pieces hang together with a bone or the rim. One that is cut off all round would stay behind when the body moves."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = np.concatenate([tet[live][:, [0, k]] for k in (1, 2, 3)])
    group = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(held),) * 2), directed=False)[1]
    return np.isin(group[tet[:, 0]], group[held])


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _sheet(z, skin: float) -> np.ndarray:
    """tri_p rows of a skin sheet at rest."""
    e1, e2 = z[:, 1] - z[:, 0], z[:, 2] - z[:, 0]
    n = np.cross(e1, e2)
    ln = np.linalg.norm(n, axis=1)
    u = e1 / np.linalg.norm(e1, axis=1)[:, None]
    v = np.cross(n / ln[:, None], u)
    D = np.stack([(e1 * u).sum(1), (e2 * u).sum(1), (e1 * v).sum(1), (e2 * v).sum(1)], 1).reshape(-1, 2, 2)
    return np.concatenate([np.linalg.inv(D).reshape(-1, 4), 0.5 * ln[:, None], np.tile([skin, skin, 0.0], (len(z), 1))], 1).astype(np.float32)


class TissueModel:
    """``tissue``: tissue.build's arrays; ``shapes``: the fitted bones; ``joints``, ``bind``: the rig;
    ``rim_w`` (n_rim, J): the rig's own weights of the region's rim."""

    def __init__(self, tissue: dict, shapes: dict, joints, bind, rim_w, settings: TissueSettings | None = None):
        s = self.settings = settings or TissueSettings()
        d = tissue
        self.names = [str(n) for n in d["names"]]
        self.x = x = d["x"].astype(np.float64) + GAP * d["apart"]
        self.born = x  # before any change of size
        self.carry, self.hold = d["carry"].astype(np.float64), d["hold"].astype(int)
        self.rim, self.rim_w = d["rim"].astype(int), np.asarray(rim_w, float)
        self.inv = np.linalg.inv(np.asarray(bind, float))
        h = np.where(self.hold == EDGE, 0, self.hold)[d["tet"]]
        held = (self.hold > 0)[d["tet"]].all(1)
        # joint space: a piece held by two bones slides in life, so it is left out instead of being crushed between them
        live = ~held & (np.where(h > 0, h, 999).min(1) >= h.max(1))
        live &= _tied(d["tet"], live, self.hold > 0)
        self.tet, self.muscle, fill = d["tet"][live], d["muscle"][live].astype(int), d["fill"][live].astype(np.float64)
        self.bust = Bust(d, live, self, s.parts) if "breast" in d and np.any(d["breast"]) else None
        firm, strong, grow = self._own(s.parts)
        soft, keep = s.fat + fill * (firm * s.muscle - s.fat), s.volume
        if self.bust:
            self.x = x = self.bust.sized
            soft, keep = self.bust.soften(soft, s.volume)
        m = self.m = SolidModel(np.zeros((0, 3)), np.zeros(0))
        m.add_tets(x, self.tet, 1050.0, soft, keep)
        fibre = d["fibre"][live].astype(np.float64)
        w = np.nonzero((self.muscle >= 0) & (np.linalg.norm(fibre, axis=1) > 0.5))[0]
        a = d["along"][live][w].astype(np.float64)
        belly = _smooth((np.minimum(a, 1 - a) - BELLY[0]) / (BELLY[1] - BELLY[0]))
        m.set_fibres(w, fibre[w], self.muscle[w], PULL * s.strength * strong[w] * belly * fill[w], SHORTEST, s.passive * firm[w] * fill[w])
        self._grow(m, fibre, grow)
        m.tet_f = m.tet_f.astype(np.float32)
        self.groups = int(self.muscle[w].max()) + 1 if len(w) else 1
        m.mass[self.hold > 0] = 0.0
        m.gravity = (0.0, 0.0, 0.0)  # the body's shape already hangs under gravity
        m.self_contact, m.radius = True, 0.001
        m.contact_rest = x + 0.03 * d["apart"]
        used = np.zeros(len(x), bool)
        used[self.tet] = True
        tri = d["tri"]
        self.tri = tri[(self.hold[tri] == 0).any(1) & used[tri].all(1)]
        m.tri, m.tri_p = self.tri.astype(np.int32), _sheet(x[self.tri], s.skin)
        if self.bust:
            self.bust.hang(m, self.tri)
        self.bones = BonePose(shapes, joints, bind, {k[5:]: d[k] for k in d if k.startswith("ball ")})
        self.forearms = {n: v for n, (v, _f) in shapes.items() if n.endswith((" radius", " ulna"))}
        self.elbows = {}  # the bones' ends that meet there: part they move with -> points
        for s_, k in self.bones.side.items():
            for n, part in ((" radius", "forearm"), (" ulna", "forearm"), (" humerus", "humerus")):
                v = np.asarray(shapes[s_.title() + n][0], float)
                self.elbows[s_.title() + n] = (f"{s_} {part}", v[np.linalg.norm(v - k["elbow"], axis=1) < ELBOW])
        self.points = list(self.elbows.values())  # where bones lie under thin skin
        for s_ in self.bones.side:
            v = np.asarray(shapes[f"{s_.title()} femur"][0], float)
            self.points += [(f"{s_} thigh", v[v[:, 2] < v[:, 2].min() + KNUCKLES]), (f"{s_} kneecap", shapes[f"{s_.title()} patella"][0])]
        self._solid(shapes)
        self.shape, self.swell = self.x, None  # what the tissue wants to be now; how a breath changes that

    def _own(self, parts: dict):
        """Per piece: its muscle's own firmness, strength and size."""
        of = np.array([[{**MUSCLE_USUAL, **parts.get(n, {})}[k] for k in ("firmness", "strength", "size")] for n in self.names] + [[1.0] * 3])
        return of[self.muscle].T  # -1, no muscle: the last row

    def _grow(self, m, fibre, grow) -> None:
        """Muscles made thicker or thinner: their pieces want another size across the fibre, and push the fat and skin out."""
        w = np.nonzero(grow != 1.0)[0]
        self.grown = bool(len(w))
        self.wanted = np.ones(len(grow))  # a piece's volume against its shape in ``x``, once it has grown
        if not len(w):
            return
        d, g = fibre[w], grow[w][:, None, None]
        dd = np.einsum("ta,tb->tab", d, d)  # no fibre: it grows every way
        back = (np.eye(3) - dd) / g + dd
        m.tet_p[w, :9] = (m.tet_p[w, :9].reshape(-1, 3, 3).astype(float) @ back).reshape(-1, 9)
        self.wanted[w] = 1 / np.linalg.det(back)
        m.tet_p[w, 9] *= self.wanted[w]

    def _solid(self, shapes) -> None:
        """Long bones whose round end lies among the tissue: solid to it, so muscles slide over them instead of sinking in."""
        pts, tris, of, n = [], [], [], 0
        lo, hi = self.x.min(0), self.x.max(0)
        for side in ("left", "right"):
            for part, name, top in (("humerus", "humerus", "ball"), ("thigh", "femur", "hip")):
                c = self.bones.side[side][top]
                if not (np.all(c > lo) and np.all(c < hi)):
                    continue
                v, f = np.asarray(shapes[f"{side.title()} {name}"][0], float), shapes[f"{side.title()} {name}"][1]
                nf, vn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), np.zeros_like(v)
                for k in range(3):
                    np.add.at(vn, f[:, k], nf)
                pts.append(v - INSET * vn / np.maximum(np.linalg.norm(vn, axis=1), 1e-12)[:, None])
                tris.append(f + n)
                of.append(np.full(len(v), PARTS.index(f"{side} {part}")))
                n += len(v)
        self.bone_pts, self.bone_tris, self.bone_of = (np.concatenate(k) for k in (pts, tris, of)) if n else (np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0, int))

    # -- breathing (character/breath.py) -----------------------------------------------------------------------------------
    def breathes(self, swell) -> None:
        """Get ready to breathe. ``swell``: ``breath.Swell`` of the body. The ribs carry their nodes, and every piece of the trunk
        takes the shape it has with that much air as its shape at rest, so muscles and fat go along without being strained."""
        arms = self.carry[:, [i for i, p in enumerate(PARTS) if p.endswith(("humerus", "forearm", "hand"))]].sum(1)
        self.swell = swell.at(self.x, arms)
        on = np.abs(self.swell).max((1, 2)) > 1e-6
        self.air_tet, self.air_tri = np.flatnonzero(on[self.tet].any(1)), np.flatnonzero(on[self.tri].any(1))
        e = self._edges(self.x, self.air_tet)
        self.air_vol = np.linalg.det(e)
        p = self.m.tet_p[self.air_tet].astype(float)
        self.air_own, self.air_size = e @ p[:, :9].reshape(-1, 3, 3), p[:, 9]  # a grown muscle's own wish stays on top

    def _edges(self, x, w) -> np.ndarray:
        t = self.tet[w]
        return np.stack([x[t[:, k]] - x[t[:, 0]] for k in (1, 2, 3)], 2)

    def breathe(self, air) -> None:
        """Take the rest shape with ``air`` (litres in the chest, in the belly); ``SolidCore.set_rest`` tells the solver."""
        assert self.swell is not None
        self.shape = self.x + self.swell @ np.asarray(air, float)
        e, m = self._edges(self.shape, self.air_tet), self.m
        det = np.linalg.det(e)
        if (det <= 0).any():
            raise ValueError("this breath is deeper than the body can take; lower how much it moves the body")
        m.tet_p[self.air_tet, :9] = (np.linalg.inv(e) @ self.air_own).reshape(-1, 9)
        m.tet_p[self.air_tet, 9] = self.air_size * det / self.air_vol
        m.tri_p[self.air_tri, :5] = _sheet(self.shape[self.tri[self.air_tri]], 0.0)[:, :5]

    def pose(self, world, air=(0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
        """(every node as the bones carry it, the solid bones' points) for the rig's joint matrices and the ``air`` breathed in."""
        rest = self.x if self.swell is None else self.x + self.swell @ np.asarray(air, float)
        B = self.bones(world)
        self.down = sum(self.carry[:, i, None] * (B[p][0] @ GRAVITY) for i, p in enumerate(PARTS))
        x = carried(rest, self.carry, B)
        if len(self.rim):
            D = np.asarray(world, float) @ self.inv
            x[self.rim] = skinned(rest[self.rim], self.rim_w, D)
        bone = self.bone_pts.copy()
        for i in np.unique(self.bone_of):
            R, t = B[PARTS[i]]
            bone[self.bone_of == i] = self.bone_pts[self.bone_of == i] @ R.T + t
        return x, bone

    def lean(self, root, gravity=GRAVITY) -> np.ndarray:
        """The force on every node [N] in the pose of the last ``pose``, in the frame ``root``: the scene's ``gravity``, less the one its
        shape already hangs under (Earth's), which turned with the bones that carry it. Nothing while the body stands as it was made."""
        return self.settings.gravity * self.m.mass[:, None] * (root.T @ np.asarray(gravity, float) - self.down)

    def J(self, x) -> np.ndarray:
        """Volume of every piece against its rest volume, with the air it has."""
        e = lambda p: np.stack([p[self.tet[:, k]] - p[self.tet[:, 0]] for k in (1, 2, 3)], 2)  # noqa: E731
        return np.linalg.det(e(x)) / np.linalg.det(e(self.shape))

    def muscle_volumes(self, x) -> np.ndarray:
        """Volume of every muscle against the one it should have (1 for a number no muscle has)."""
        on, vol = self.muscle >= 0, self.m.tet_p[:, 9].astype(float)
        now, size = (np.bincount(self.muscle[on], v[on], self.groups)[: self.groups] for v in (vol * self.J(x) / self.wanted, vol))
        return np.where(size > 0, now / np.maximum(size, 1e-30), 1.0)

    def skin_stretch(self, x) -> np.ndarray:
        ar = lambda p: np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)  # noqa: E731
        return ar(x[self.tri]) / ar(self.shape[self.tri])


def skinned(p, w, D) -> np.ndarray:
    """Points moved by joint matrices ``D`` (J, 4, 4) with weights ``w`` (n, J)."""
    M = (w @ D[:, :3].reshape(len(D), 12)).reshape(-1, 3, 4)
    return np.einsum("nab,nb->na", M[:, :, :3], p) + M[:, :, 3]


def joint_weights(skin, ji, jw, joints: int, p, k: int = 40) -> np.ndarray:
    """(n, joints) weights of points from the skin round them."""
    from scipy.spatial import KDTree

    W = np.zeros((len(skin), joints))
    for c in range(ji.shape[1]):
        np.add.at(W, (np.arange(len(skin)), ji[:, c]), jw[:, c])
    r, i = KDTree(skin).query(p, k)
    a = 1 / np.maximum(r, 1e-3) ** 2
    out = np.einsum("pk,pkj->pj", a, W[i])
    return out / out.sum(1, keepdims=True)
