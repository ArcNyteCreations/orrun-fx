# SPDX-License-Identifier: GPL-3.0-or-later
"""Grown muscle, fat and the whole-body skin (P3, docs/plans/grown-tissue-p3.md).

A grown character's soft tissue comes from its genome like its bones do. The girth measures (ANSUR II neck, chest,
waist and belly depth at the navel, buttock, thigh, calf, upper arm and forearm) are the last measures of the
grown body's set (``grown.skeleton``): each is its regression on the skeleton and the girths before it plus its own
heritable part (``tissue_<measure>``). So a broad, tall body has bigger girths, and every girth inherits.

Each girth's **region** of the body then takes two things:

* **fat**, the subcutaneous layer: the published thickness per body segment (Störchle 2018, ultrasound) times the
  member's fat level, with women's pattern from the female/male ratios (Sengeis 2019). The fat level is the mean of
  the member's fat-depot girths (navel waist, belly depth, buttock, thigh) in SDs;
* **muscle**: whatever the girth needs beyond that fat. Each muscle of the region scales its radius.

The **skin** is the reference skin carried by the grown bones (P2), moved out along its normals by each region's
change of girth (smooth region weights from the skin's bone weights). A drag in the creator uses that alone (the
analytic proxy); the full build then keeps the skin at least ``MIN_COVER`` outside the member's muscle and bone
field. Girths are measured on the skin as a tape would: the convex hull perimeter of the cross-section.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cache
from importlib import resources

import numpy as np

TISSUE_FILE = "data/grown_body_tissue.json"
MIN_COVER = 0.0015  # skin at least this far outside muscle and bone (m)

# body parts of the skin, from its bone weights
LEFT, RIGHT = "l_", "r_"


def part_of(joint: str) -> str:
    """The body part a skin joint belongs to: trunk, neck, head, upperarm/forearm/hand/thigh/shank/foot + _l/_r."""
    side = "_l" if joint.startswith(LEFT) else "_r" if joint.startswith(RIGHT) else ""
    j = joint[2:] if side else joint
    if j.startswith(("uparm",)):
        return "upperarm" + side
    if j.startswith(("lowarm", "wrist_twist")):
        return "forearm" + side
    if j.startswith(("wrist", "pinky", "ring", "middle", "index", "thumb")):
        return "hand" + side
    if j.startswith("upleg"):
        return "thigh" + side
    if j.startswith("lowleg"):
        return "shank" + side
    if j.startswith(("foot", "talocrural", "subtalar", "transversetarsal", "ball")):
        return "foot" + side
    if j.startswith("clavicle"):
        return "trunk"
    if joint.startswith("c_neck"):
        return "neck"
    if joint.startswith(("c_head", "c_jaw", "c_teeth", "c_tongue", "l_eye", "r_eye")) or j.startswith("eye"):
        return "head"
    return "trunk"  # root, spine


@cache
def data() -> dict:
    return json.loads(resources.files("splatchar").joinpath(TISSUE_FILE).read_text())


# ------------------------------------------------------------------------------------------------ skin geometry
@dataclass
class Skin:
    """A skin mesh with what P3 needs to know about each point: its body part and its smooth part weights."""

    points: np.ndarray  # (N, 3)
    faces: np.ndarray  # (F, 3)
    part: np.ndarray  # (N,) dominant body part name per point
    weights: dict[str, np.ndarray] = field(default_factory=dict)  # part -> (N,) summed bone weight

    @classmethod
    def from_body(cls, body, joints: list[str], points: np.ndarray | None = None) -> Skin:
        pts = np.asarray(body.points if points is None else points, np.float64)
        n = len(pts)
        ji = np.asarray(body.joint_indices, np.int64).reshape(n, -1)
        jw = np.asarray(body.joint_weights, np.float64).reshape(n, -1)
        parts = [part_of(j) for j in joints]
        names = sorted(set(parts))
        pidx = np.array([names.index(p) for p in parts])
        M = np.zeros((n, len(names)))
        np.add.at(M, (np.repeat(np.arange(n), ji.shape[1]), pidx[ji.ravel()]), jw.ravel())
        M /= np.maximum(M.sum(1, keepdims=True), 1e-12)
        W = {p: M[:, i] for i, p in enumerate(names)}
        faces = np.asarray(body.face_indices, np.int64).reshape(-1, 3)
        return cls(pts, faces, np.array(names)[M.argmax(1)], W)

    def with_points(self, points: np.ndarray) -> Skin:
        return Skin(np.asarray(points, np.float64), self.faces, self.part, self.weights)

    def normals(self) -> np.ndarray:
        p, f = self.points, self.faces
        fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        vn = np.zeros_like(p)
        for k in range(3):
            np.add.at(vn, f[:, k], fn)
        return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)

    def volume(self) -> float:
        p, f = self.points, self.faces
        return float(np.einsum("ij,ij->i", p[f[:, 0]], np.cross(p[f[:, 1]], p[f[:, 2]])).sum() / 6.0)

    def vertex_areas(self) -> np.ndarray:
        p, f = self.points, self.faces
        a = 0.5 * np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1)
        out = np.zeros(len(p))
        for k in range(3):
            np.add.at(out, f[:, k], a / 3.0)
        return out

    @property
    def edges(self) -> np.ndarray:
        e = self.__dict__.get("_edges")
        if e is None:
            f = self.faces
            e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
            self.__dict__["_edges"] = e
        return e


def _cross2(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _hull_perimeter(q: np.ndarray) -> float:
    """Perimeter of the 2D convex hull (monotone chain)."""
    if len(q) < 3:
        return 0.0
    pts = np.unique(np.round(q, 7), axis=0)
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(ps):
        h: list = []
        for p in ps:
            while len(h) >= 2 and _cross2(h[-1] - h[-2], p - h[-2]) <= 0:
                h.pop()
            h.append(p)
        return h

    lower, upper = half(pts), half(pts[::-1])
    hull = np.array(lower[:-1] + upper[:-1])
    return float(np.linalg.norm(np.roll(hull, -1, 0) - hull, axis=1).sum())


def section(skin: Skin, origin: np.ndarray, normal: np.ndarray, parts: tuple[str, ...]) -> np.ndarray:
    """Points where the skin's edges cross a plane, on edges whose two ends both belong to ``parts`` (3D)."""
    e = skin.edges
    ok = np.isin(skin.part[e[:, 0]], parts) & np.isin(skin.part[e[:, 1]], parts)
    e = e[ok]
    d = (skin.points - origin) @ normal
    d0, d1 = d[e[:, 0]], d[e[:, 1]]
    cross = (d0 < 0) != (d1 < 0)
    e, d0, d1 = e[cross], d0[cross], d1[cross]
    t = d0 / (d0 - d1)
    return skin.points[e[:, 0]] + t[:, None] * (skin.points[e[:, 1]] - skin.points[e[:, 0]])


def girth_at(skin: Skin, origin, normal, parts, near: float | None = None) -> float:
    """Tape girth: the convex hull perimeter of the cross-section (only points within ``near`` of ``origin``)."""
    n = np.asarray(normal, np.float64)
    n = n / np.linalg.norm(n)
    q = section(skin, np.asarray(origin, np.float64), n, parts)
    if near is not None and len(q):
        q = q[np.linalg.norm(q - origin, axis=1) <= near]
    if len(q) < 3:
        return 0.0
    u = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    rel = q - origin
    return _hull_perimeter(np.stack([rel @ u, rel @ v], 1))


# ------------------------------------------------------------------------------------------------ girths
GIRTHS = (
    "neckcircumference",
    "chestcircumference",
    "waistcircumference",
    "waistdepth",
    "buttockcircumference",
    "thighcircumference",
    "calfcircumference",
    "bicepscircumferenceflexed",
    "forearmcircumferenceflexed",
)


THIGH_BELOW = 0.05  # the thigh girth is taken this far below crotch height (the gluteal furrow on the skin mesh)


def _lvl(sex: float, key: str) -> float:
    lv = data()["levels"]
    s = float(np.clip(sex, 0.0, 1.0))
    return lv["female"][key] + s * (lv["male"][key] - lv["female"][key])


def _max_along(skin, a, b, ts, parts, near, horizontal=False) -> float:
    a, b = np.asarray(a), np.asarray(b)
    n = np.array([0.0, 0.0, 1.0]) if horizontal else (b - a)
    return max(girth_at(skin, a + t * (b - a), n, parts, near) for t in ts)


def measure(skin: Skin, joints: dict[str, np.ndarray], stature: float, sex: float) -> dict[str, float]:
    """The nine ANSUR girth measures (m) on a skin at rest, the way ANSUR takes them (limbs: mean of both sides).

    Trunk girths are horizontal at the survey's landmark height (share of stature); limb girths are the largest
    across the limb segment (ANSUR's calf, biceps and forearm girths are maxima); the neck is the smallest across it.
    Belly depth is the front-to-back extent at the navel."""
    J = joints
    up = np.array([0.0, 0.0, 1.0])
    z0 = float(skin.points[:, 2].min())
    out: dict[str, float] = {}
    neck = [
        girth_at(
            skin,
            J["c_neck"] + t * (J["c_head"] - J["c_neck"]),
            J["c_head"] - J["c_neck"],
            ("neck", "trunk", "head"),
            0.15,
        )
        for t in np.linspace(0.25, 0.75, 5)
    ]
    out["neckcircumference"] = min(g for g in neck if g > 0) if any(g > 0 for g in neck) else 0.0
    mid = np.array([0.0, float(J["c_spine1"][1]), 0.0])

    def trunk(key, parts=("trunk",)):
        z = z0 + _lvl(sex, key) * stature
        return mid + up * z, girth_at(skin, mid + up * z, up, parts, 0.45)

    _o, out["chestcircumference"] = trunk("chestheight")
    o, out["waistcircumference"] = trunk("waistheightomphalion")
    q = section(skin, o, up, ("trunk",))
    q = q[np.linalg.norm(q - o, axis=1) <= 0.45]
    out["waistdepth"] = float(np.ptp(q[:, 1])) if len(q) else 0.0
    _o, out["buttockcircumference"] = trunk("buttockheight", ("trunk", "thigh_l", "thigh_r"))
    limbs = {k: [] for k in GIRTHS[5:]}
    for s in ("l", "r"):
        zc = z0 + _lvl(sex, "crotchheight") * stature - THIGH_BELOW
        hip = J[f"{s}_upleg"]
        knee = J[f"{s}_lowleg"]
        t = (hip[2] - zc) / max(hip[2] - knee[2], 1e-6)
        limbs["thighcircumference"].append(girth_at(skin, hip + t * (knee - hip), up, (f"thigh_{s}",), 0.2))
        limbs["calfcircumference"].append(
            _max_along(skin, knee, J[f"{s}_talocrural"], np.linspace(0.15, 0.6, 10), (f"shank_{s}",), 0.15, True)
        )
        limbs["bicepscircumferenceflexed"].append(
            _max_along(skin, J[f"{s}_uparm"], J[f"{s}_lowarm"], np.linspace(0.3, 0.8, 8), (f"upperarm_{s}",), 0.12)
        )
        limbs["forearmcircumferenceflexed"].append(
            _max_along(skin, J[f"{s}_lowarm"], J[f"{s}_wrist"], np.linspace(0.05, 0.45, 8), (f"forearm_{s}",), 0.1)
        )
    out.update({k: float(np.mean(v)) for k, v in limbs.items()})
    return {k: out[k] for k in GIRTHS}


# ------------------------------------------------------------------------------------------------ regions
# Each girth measure owns a region of the skin. Trunk regions share the trunk by height (hat functions between the
# landmark levels); the belly is the front of the navel band; limb regions are their parts.
REGION_PARTS = {
    "neckcircumference": ("neck",),
    "thighcircumference": ("thigh_l", "thigh_r"),
    "calfcircumference": ("shank_l", "shank_r"),
    "bicepscircumferenceflexed": ("upperarm_l", "upperarm_r"),
    "forearmcircumferenceflexed": ("forearm_l", "forearm_r"),
}
SMOOTH_PASSES = 4  # Laplacian passes over the displacement, so region borders leave no step


def _hat(z, lo, mid, hi):
    up = np.clip((z - lo) / max(mid - lo, 1e-6), 0.0, 1.0) if lo is not None else np.ones_like(z)
    dn = np.clip((hi - z) / max(hi - mid, 1e-6), 0.0, 1.0) if hi is not None else np.ones_like(z)
    return np.minimum(up, dn)


def regions(skin: Skin, joints: dict[str, np.ndarray], stature: float, sex: float) -> dict[str, np.ndarray]:
    """Smooth weight of every skin point in each girth's region (they sum to at most 1 per point)."""
    W = skin.weights
    z0 = float(skin.points[:, 2].min())
    z = skin.points[:, 2] - z0
    zc, zw, zb = (_lvl(sex, k) * stature for k in ("chestheight", "waistheightomphalion", "buttockheight"))
    trunk = W.get("trunk", np.zeros(len(z)))
    out = {
        "chestcircumference": trunk * _hat(z, zw, zc, None),
        "waistcircumference": trunk * _hat(z, zb, zw, zc),
        "buttockcircumference": trunk * _hat(z, None, zb, zw),
    }
    front = np.clip(-skin.normals()[:, 1], 0.0, 1.0) ** 1.5
    # a woman's chest girth is taken over the bustpoints (ANSUR): what her base body misses of it is breast, not
    # a thicker rib cage, so most of her chest region's change goes to the breasts
    share = BREAST_SHARE * (1.0 - float(np.clip(sex, 0.0, 1.0)))
    if share > 0:
        out["chestcircumference"] = (1.0 - share) * out["chestcircumference"] + share * _breasts(skin, z, zc, front)
    out["waistdepth"] = out["waistcircumference"] * front
    out["waistcircumference"] = out["waistcircumference"] - out["waistdepth"]
    for k, parts in REGION_PARTS.items():
        out[k] = sum(W.get(p, 0.0) for p in parts) * np.ones(len(z))
    # the thigh above crotch level belongs to the buttock (ANSUR's buttock girth runs round both, its thigh girth
    # is taken just below the gluteal furrow)
    zcr = _lvl(sex, "crotchheight") * stature
    share = np.clip((z - zcr) / 0.04, 0.0, 1.0)
    for s in ("l", "r"):
        tw = W.get(f"thigh_{s}", 0.0) * share
        out["buttockcircumference"] = out["buttockcircumference"] + tw
        out["thighcircumference"] = out["thighcircumference"] - tw
    return {k: out[k] for k in GIRTHS}


BREAST_SHARE = 0.8  # of a woman's chest region on her breasts (0-0.8 move her weight < 0.3 kg with the form on)
CORRECT_STEPS = 2  # Jacobian correction steps after the push
BREAST_RADIUS = 0.075  # m: the breast's footprint round its apex (base width about 15 cm)


def _breasts(skin: Skin, z: np.ndarray, zc: float, front: np.ndarray) -> np.ndarray:
    """Weight of each skin point on the breasts: a smooth mound round each side's apex (the most forward skin
    point 6-13 cm from the midline near chest height), front-facing skin only."""
    p = skin.points
    w = np.zeros(len(p))
    for sgn in (1.0, -1.0):
        x = p[:, 0] * sgn
        band = (x > 0.06) & (x < 0.13) & (np.abs(z - zc) < 0.08)
        if not band.any():
            continue
        apex = p[np.nonzero(band)[0][np.argmin(p[band, 1])]]
        r = np.hypot(p[:, 0] - apex[0], p[:, 2] - apex[2]) / BREAST_RADIUS
        w = np.maximum(w, np.clip(1.0 - r * r, 0.0, 1.0) ** 2)
    return w * front


def _neighbours(skin: Skin):
    from scipy import sparse

    e = skin.edges
    n = len(skin.points)
    A = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    return A, np.maximum(deg, 1)


def displacement(skin: Skin, R: dict[str, np.ndarray], delta: dict[str, float]) -> np.ndarray:
    """Outward distance per skin point for each region's change ``delta`` (m), smoothed over the mesh."""
    d = sum(R[k] * float(delta.get(k, 0.0)) for k in GIRTHS)
    A, deg = skin.__dict__.get("_adj") or skin.__dict__.setdefault("_adj", _neighbours(skin))
    for _ in range(SMOOTH_PASSES):
        d = 0.5 * d + 0.5 * (A @ d) / deg
    return d


def moved(skin: Skin, d: np.ndarray, normals: np.ndarray | None = None) -> Skin:
    n = skin.normals() if normals is None else normals
    return skin.with_points(skin.points + d[:, None] * n)


# ------------------------------------------------------------------------------------------------ the skin
STEP = 0.005  # metres of outward move per region for the girth Jacobian
MAX_MOVE = 0.12  # a region moves at most this far in (negative) or out


@dataclass
class GrownSkin:
    skin: Skin  # the member's skin
    base: Skin  # the reference skin carried by the member's bones (P2)
    joints: dict[str, np.ndarray]
    regions: dict[str, np.ndarray]
    delta: dict[str, float]  # each region's outward move (m)
    move: np.ndarray  # (N,) outward move per skin point
    targets: dict[str, float]  # girth measures the genome asks for (m)
    measured: dict[str, float]  # girths measured on the skin (m)


def _joints(gs) -> dict[str, np.ndarray]:
    sk = gs.skeleton
    return {n: sk.bind[i, :3, 3].copy() for i, n in enumerate(sk.joints)}


def _vec(m: dict[str, float]) -> np.ndarray:
    return np.array([m[k] for k in GIRTHS])


def jacobian(base: Skin, R, joints, stature, sex, normals) -> np.ndarray:
    """d(measures)/d(region move) by finite steps on the skin (9 x 9)."""
    m0 = _vec(measure(base, joints, stature, sex))
    J = np.zeros((len(GIRTHS), len(GIRTHS)))
    for c, k in enumerate(GIRTHS):
        s = moved(base, displacement(base, R, {k: STEP}), normals)
        J[:, c] = (_vec(measure(s, joints, stature, sex)) - m0) / STEP
    return J


@cache
def _reference_jacobian(sex: float) -> np.ndarray:
    """The girth Jacobian of the average member of a sex (0 or 1); others interpolate. Close to 2 pi on the
    diagonal for round sections; the off-diagonal terms are where regions meet."""
    from .creator import Genome

    gs = Genome(sex).skeleton()
    base, joints = carried_skin(gs)
    R = regions(base, joints, gs.stature, sex)
    return jacobian(base, R, joints, gs.stature, sex, base.normals())


# ------------------------------------------------------------------------------------------------ the base body
# P3b (docs/plans/grown-body-real-shape.md): every member starts from MHR's real-scan body at the identity whose
# body measures ANSUR's average woman or man (anchors, interpolated by sex), not from one neutral body.
MHR_FILE = "data/grown_body_mhr.npz"


@cache
def mhr_shape() -> dict[str, np.ndarray]:
    with resources.files("splatchar").joinpath(MHR_FILE).open("rb") as f, np.load(f) as z:
        return {k: z[k] for k in z.files if k != "license"}


# The adult breast (Coltman et al. 2022, Front Sports Act Living 4:821210, CC BY: 3D scans of 97 Australian Army women,
# 25.6 +- 7.4 years, in a fitted sports bra): per breast, straight-line width and length and anterior projection (m),
# volume (m^3). Avsar et al. 2010 (385 bare-breasted women 18-26) give 407 cc, 0.25 SD from this mean.
BREAST = {"width": (0.1579, 0.0173), "length": (0.1517, 0.0148), "projection": (0.0435, 0.0103),
          "volume": (0.0003652, 0.0001677),
          # Saudi young-women study (Plast Reconstr Surg Glob Open 2019, CC BY 4.0; 53 women aged 20-25)
          "internipple": (0.203, 0.023), "nipple_fold": (0.077, 0.016), "notch_nipple": (0.198, 0.025)}
BREAST_LOWER = 0.55  # the lower pole's share of the breast's height (its half axis is the nipple-to-fold distance)
# (Mallucci & Branford 2012: the nipple line splits the breast 45 upper : 55 lower)
BREAST_CHEST_REACH = 1.6  # the pectoral relief is smoothed this many breast radii round each breast
BREAST_UPPER_POWER = 1.25  # the upper pole's side profile: 1 straight, 2 round
BREAST_BLEND = (0.03, 0.012)  # m: blend radius of the join above and beside the breast (a sloping upper pole, a
# soft lateral edge) and under it (a tight inframammary fold)


@cache
def breast_form() -> dict[str, np.ndarray]:
    """The adult female breast on MHR's base woman, per LOD: the moved points and their move (m). The skin field
    draws the breasts as field shapes (``breast_shapes``, merged by ``splatchar.grown.sex``); the meshes carry the
    same surface (points pushed onto it) for the measures, the weight and the tissue layer."""
    out = {}
    for lod in (4, 1):
        p = base_points(0.0, lod, form=False)
        f = mhr_shape()["lod1_faces"] if lod == 1 else _lod4_faces()
        u = breast_push(p, f.astype(np.int64), breast_footprint())
        keep = np.nonzero(np.linalg.norm(u, axis=1) > 1e-6)[0]
        out[f"lod{lod}_index"], out[f"lod{lod}_move"] = keep, u[keep]
    return out


@cache
def breast_footprint() -> float:
    """The breast's footprint as a share of the published one (base width, nipple-to-fold distance): at the
    published projection, the footprint the two breasts need to add the published volume to MHR's base woman.
    The published means (bra-scanned projection and width, volume) do not fit one shape: the full base at the full
    projection holds about 530 cc, the full base at the volume stands 27 mm (a pancake). Projection and volume
    are kept; the base narrows."""
    p = base_points(0.0, 1, form=False)
    f = mhr_shape()["lod1_faces"].astype(np.int64)
    base = mesh_volume(p, f)
    lo, hi = 0.5, 1.2
    for _ in range(16):
        k = 0.5 * (lo + hi)
        vol = (mesh_volume(p + breast_push(p, f, k), f) - base) / 2.0
        lo, hi = (lo, k) if vol > BREAST["volume"][0] else (k, hi)
    return 0.5 * (lo + hi)


def breast_shapes(p: np.ndarray, scale: float = 1.0, footprint: float | None = None) -> list[dict]:
    """Each breast as a field shape on a rest skin ``p`` (feet on Z = 0, -Y front): two half ellipsoids round a
    chest point at the ANSUR bustpoint height (the nipple line), of the published base width, the
    published nipple-to-fold distance below the nipple and 45:55 of it above, the nipples at the published spacing
    (Coltman et al. 2022; the Saudi study in ``BREAST``;
    Mallucci & Branford 2012), joined to the chest by ``breast_blend``. ``scale`` (0-1) shrinks it with sex."""
    h = float(np.ptp(p[:, 2]))
    z0 = float(p[:, 2].min())
    zc = z0 + 0.7194 * h  # ANSUR chest height = bustpoint height
    sc = max(scale, 1e-3)
    fp = breast_footprint() if footprint is None else footprint
    lower = BREAST["nipple_fold"][0] * fp
    r = np.array([BREAST["width"][0] / 2.0 * fp, BREAST["projection"][0], lower]) * sc
    half = 0.5 * BREAST["internipple"][0] * h / 1.63  # the published spacing, for the survey woman's stature
    out = []
    for sg in (1.0, -1.0):
        # the front skin at the nipple line at the published spacing: the nearest front points across X and Z
        fr = np.nonzero(p[:, 1] < p[:, 1].mean())[0]
        dxz = np.hypot(p[fr, 0] - sg * half, p[fr, 2] - zc)
        near = fr[np.argsort(dxz)[:4]]
        w = 1.0 / (np.sort(dxz)[:4] + 1e-4)
        chest = np.array([sg * half, float(w @ p[near, 1] / w.sum()), zc])
        axes = np.eye(3)  # rows across (X), back (+Y), up (Z): it faces straight forward (no published divergence)
        c = chest.copy()
        out.append({"c": c, "r": r, "r_up": lower * (1.0 - BREAST_LOWER) / BREAST_LOWER * sc, "chest": chest,
                    "axes": axes, "z_fold": float(zc)})
    return out


def sternal_notch(p: np.ndarray) -> np.ndarray:
    """The suprasternal (jugular) notch on a rest skin: the deepest point of the front midline profile at the base
    of the neck (between 78 % and 86 % of stature)."""
    h, z0 = float(np.ptp(p[:, 2])), float(p[:, 2].min())
    sel = np.nonzero((np.abs(p[:, 0]) < 0.012) & (p[:, 1] < p[:, 1].mean())
                     & (p[:, 2] > z0 + 0.78 * h) & (p[:, 2] < z0 + 0.86 * h))[0]
    return p[sel[np.argmax(p[sel, 1])]]


def breast_blend(q: np.ndarray, c: np.ndarray, r: np.ndarray) -> np.ndarray:
    """The breast's blend radius (m) at points ``q`` round a breast centred at ``c`` with half axes ``r``: the
    tight inframammary fold only under the breast, a wide join above and at the sides (the breast's lateral edge
    runs out into the chest and armpit)."""
    rel = q - c
    down = -rel[:, 2] / np.maximum(np.hypot(rel[:, 0] * r[2] / r[0], rel[:, 2]), 1e-9)  # 1 straight below
    t = np.clip((down - 0.4) / 0.5, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    return BREAST_BLEND[0] + t * (BREAST_BLEND[1] - BREAST_BLEND[0])


def ellipsoid_distance(q: np.ndarray, c: np.ndarray, r: np.ndarray, r_up: float | None = None,
                       axes: np.ndarray | None = None) -> np.ndarray:
    """Approximate signed distance to an axis-aligned ellipsoid (exact on its surface). With ``r_up`` it is a
    breast: below the centre a half ellipsoid, above it a pole whose side profile runs straight from the top of
    the base (``r_up`` over the centre) to the front, as a superellipse of power ``BREAST_UPPER_POWER`` (a power
    near 1 is straight, Mallucci & Branford 2012; above 1 it still meets the lower pole without a crease), round
    across (X)."""
    loc = q - c if axes is None else (q - c) @ np.asarray(axes).T
    k0 = np.linalg.norm(loc / r, axis=1)
    k1 = np.maximum(np.linalg.norm(loc / (r * r), axis=1), 1e-12)
    d = k0 * (k0 - 1.0) / k1
    if r_up is None:
        return d
    # one formula for both poles (the same off-surface values on both sides of the nipple line, so the blends
    # meet without a crease): k = 1 on the surface, distance ~ (k - 1) times the projection
    up = loc[:, 2] > 0.0
    e = np.clip(loc[:, 2] / (0.4 * r_up), 0.0, 1.0)  # round at the nipple, easing to the straight upper pole
    n = 2.0 - (2.0 - BREAST_UPPER_POWER) * e * e * (3.0 - 2.0 * e)
    rz = np.where(up, r_up, r[2])
    s = ((np.abs(loc[:, 1]) / r[1]) ** n + (np.abs(loc[:, 2]) / rz) ** n) ** (1.0 / n)
    return (np.sqrt((loc[:, 0] / r[0]) ** 2 + s * s) - 1.0) * float(r[1])


def smooth_union(a: np.ndarray, b: np.ndarray, k) -> np.ndarray:
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def breast_push(p: np.ndarray, f: np.ndarray, footprint: float | None = None) -> np.ndarray:
    """The move (m) that puts a rest skin's points on its surface joined with the breasts: each point goes out
    along its smoothed normal to where the join's distance is zero (the chest's distance taken as the distance
    along the normal)."""
    nb = _ring_average(f, len(p))
    n = _normals(p, f)
    for _ in range(4):
        n = nb @ n
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    shapes = breast_shapes(p, footprint=footprint)
    near = np.nonzero(np.min([np.linalg.norm(p - s["chest"], axis=1) for s in shapes], axis=0) < 0.2)[0]
    q, nq = p[near], n[near]
    lo, hi = np.zeros(len(q)), np.full(len(q), 0.15)
    for _ in range(26):
        t = 0.5 * (lo + hi)
        x = q + t[:, None] * nq
        g = t.copy()
        for s in shapes:
            e = ellipsoid_distance(x, s["c"], s["r"], s["r_up"], s["axes"])
            g = smooth_union(g, e, breast_blend(x, s["c"], s["r"]))
        # g < 0: still inside the joined surface, keep going out
        lo, hi = np.where(g < 0.0, t, lo), np.where(g < 0.0, hi, t)
    u = np.zeros_like(p)
    u[near] = 0.5 * (lo + hi)[:, None] * nq
    return u


@cache
def _lod4_faces() -> np.ndarray:
    from ..full_body import mhr_neutral

    return np.asarray(mhr_neutral()[1].face_indices, np.int64).reshape(-1, 3)


def _normals(p: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.zeros_like(p)
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return -n if np.mean(np.sum(n * (p - p.mean(0)), 1)) < 0 else n


def _ring_average(f: np.ndarray, count: int):
    """Row-normalised vertex adjacency of a triangle mesh (sparse): `nb @ u` averages u over each vertex's ring."""
    import scipy.sparse as sp

    i = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    j = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    m = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(count, count))
    m.data[:] = 1.0
    return sp.diags(1.0 / np.maximum(np.asarray(m.sum(1)).ravel(), 1.0)) @ m


def mesh_volume(points: np.ndarray, faces: np.ndarray) -> float:
    """Volume (m^3) a closed triangle mesh holds."""
    a, b, c = (points[faces[:, k]] for k in range(3))
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


IDENTITY_BOUND = 3.0  # identity coefficients stay inside the scan space's well-sampled range


def identity(sex: float) -> np.ndarray:
    """MHR body identity coefficients (45) for a sex: the average woman's and man's anchors, blended."""
    d = mhr_shape()
    s = float(np.clip(sex, 0.0, 1.0))
    return (1.0 - s) * d["anchor_woman"].astype(np.float64) + s * d["anchor_man"].astype(np.float64)


def member_identity(gs, sex: float | None = None) -> np.ndarray:
    """A member's identity: the sex's anchor plus one step of the shape regression on what its own girth and chest
    measures still miss on the anchor body carried onto its skeleton. A heavier or broader member so starts from
    the real-scan body that has those girths (fat and build where the scans put them); the tissue layer only
    corrects what is left."""
    from . import skeleton as G

    d = mhr_shape()
    sx = gs.sex if sex is None else sex
    s = float(np.clip(sx, 0.0, 1.0))
    c = identity(s)
    if "reg_keys" not in d:
        return c
    keys = [str(k) for k in d["reg_keys"]]
    names = G.measure_names()
    _mean, sd = G.mean_sd(s)
    scale = np.array([sd[names.index(k)] for k in keys])
    miss = (_anchor_miss(gs, s, c, keys) - _average_miss(s)) / scale
    reg = (1.0 - s) * d["reg_woman"].astype(np.float64) + s * d["reg_man"].astype(np.float64)
    return np.clip(c + reg @ miss, -IDENTITY_BOUND, IDENTITY_BOUND)


def _anchor_miss(gs, s: float, c: np.ndarray, keys: list[str]) -> np.ndarray:
    """What the anchor body carried onto a member's skeleton misses of its own regression measures (m)."""
    from ..full_body import grown_skin

    sk = Skin.from_body(grown_skin(gs, base_body(s, 4, c)), gs.skeleton.joints)
    return np.array([gs.measures[k] for k in keys]) - _reg_measures(sk, _joints(gs), float(gs.stature), s, keys)


@cache
def _average_miss(s: float) -> np.ndarray:
    """The anchor's own miss on the sex's average member: the anchor is the fit of the average (with the breadths
    and bust too), so the regression only moves members away from it, and the average member keeps it."""
    from .creator import Genome

    gs = Genome(s).skeleton()
    keys = [str(k) for k in mhr_shape()["reg_keys"]]
    return _anchor_miss(gs, s, identity(s), keys)


def _reg_measures(sk, J, st: float, sex: float, keys: list[str]) -> np.ndarray:
    """The regression's measures on a skin: the girths (``measure``) and the chest's depth and breadth."""
    mm = measure(sk, J, st, sex)
    o = np.array([0.0, float(J["c_spine1"][1]), float(sk.points[:, 2].min()) + _lvl(sex, "chestheight") * st])
    q = section(sk, o, np.array([0.0, 0.0, 1.0]), ("trunk",))
    q = q[np.linalg.norm(q - o, axis=1) <= 0.45]
    mm["chestdepth"], mm["chestbreadth"] = float(np.ptp(q[:, 1])), float(np.ptp(q[:, 0]))
    return np.array([mm[k] for k in keys])


def base_points(sex: float, lod: int = 4, coeffs: np.ndarray | None = None, form: bool = True) -> np.ndarray:
    """MHR's rest body at a sex's identity (package frame, feet on Z = 0), LOD 4 or 1, with the adult breast
    (``breast_form``) fading out with sex."""
    d = mhr_shape()
    c = identity(sex) if coeffs is None else np.asarray(coeffs, np.float64)
    p = d[f"lod{lod}_base"].astype(np.float64) + np.einsum("k,kvd->vd", c, d[f"lod{lod}_shapes"].astype(np.float64))
    f = 1.0 - float(np.clip(sex, 0.0, 1.0))
    if form and f > 0.0:
        b = breast_form()
        p[b[f"lod{lod}_index"]] += f * b[f"lod{lod}_move"].astype(np.float64)
    p[:, 2] -= p[:, 2].min()
    return p


def base_body(sex: float, lod: int = 4, coeffs: np.ndarray | None = None, form: bool = True):
    from ..full_body import mhr_neutral
    from ..package import Body

    if lod == 4:
        _sk, b, _h = mhr_neutral()
        fc, fi, ji, jw = b.face_counts, b.face_indices, b.joint_indices, b.joint_weights
    else:
        d = mhr_shape()
        f = d["lod1_faces"].astype(np.int64)
        fc, fi = np.full(len(f), 3), f.ravel()
        ji, jw = d["lod1_joint_indices"].astype(np.int64), d["lod1_joint_weights"].astype(np.float64)
    return Body(points=base_points(sex, lod, coeffs, form), face_counts=fc, face_indices=fi, joint_indices=ji,
                joint_weights=jw)


def carried_skin(gs, sex: float | None = None) -> tuple[Skin, dict[str, np.ndarray]]:
    """The sex's real-scan base body carried onto the grown skeleton (each point rides its bones)."""
    from ..full_body import grown_skin

    sx = gs.sex if sex is None else sex
    carried = grown_skin(gs, base_body(sx, 4, member_identity(gs, sx)))
    return Skin.from_body(carried, gs.skeleton.joints), _joints(gs)


def dense_points(gs, skin_points: np.ndarray, sex: float | None = None) -> np.ndarray:
    """The release skin at LOD 1 (18,439 points): the dense base body carried onto the grown skeleton, plus the
    tissue layer's move of the LOD 4 skin (``skin_points`` minus the carried LOD 4 base), carried across by the
    closest point on the LOD 4 surface. What the skin field bakes; the LOD 4 skin stays the tissue layer's."""
    from scipy.spatial import cKDTree

    from ..full_body import grown_skin

    sx = gs.sex if sex is None else sex
    b4, _j = carried_skin(gs, sx)
    d4 = np.asarray(skin_points, np.float64) - b4.points
    # the breasts are field shapes in the skin field (``breast_shapes``): the dense skin is the chest under them
    c1 = np.asarray(grown_skin(gs, base_body(sx, 1, member_identity(gs, sx), form=False)).points)
    # closest LOD 4 triangle by its nearest vertices' faces: barycentric weights on the triangle plane
    tri = b4.faces
    cen = b4.points[tri].mean(1)
    _d, k = cKDTree(cen).query(c1, 6)
    best = np.zeros((len(c1), 3))
    bestd = np.full(len(c1), np.inf)
    out = np.zeros_like(c1)
    for col in range(k.shape[1]):
        t = tri[k[:, col]]
        a, b, c = b4.points[t[:, 0]], b4.points[t[:, 1]], b4.points[t[:, 2]]
        w = _barycentric(c1, a, b, c)
        q = w[:, 0:1] * a + w[:, 1:2] * b + w[:, 2:3] * c
        d = np.linalg.norm(c1 - q, axis=1)
        hit = d < bestd
        bestd[hit] = d[hit]
        best[hit] = w[hit]
        out[hit] = np.einsum("nk,nkd->nd", w[hit], d4[t[hit]])
    return fat_relief(c1 + out, sx, fat_thickness(sx, fat_level(sx, gs.measures)))


FAT_BLUR = 1.0  # relief under a fat layer is blurred over this many layer thicknesses (judged: 1.5 erased men's abs)


def fat_relief(points: np.ndarray, sex: float, fat: dict[str, float]) -> np.ndarray:
    """The skin relief seen through its fat: the scan base's muscle relief (abdominal blocks, the linea alba, the
    deltoid's and the limbs' muscle edges) blurred over ``FAT_BLUR`` times the member's own subcutaneous fat
    thickness where it lies (``fat``: ``fat_thickness``, per region by the skin's joints). A woman's layer is two to
    five times a man's (Sengeis et al. 2019), so her relief softens where his stays: the average woman's 11 mm at
    the belly hides the abdominal blocks (about 5-8 cm), the average man's 5 mm keeps them. Diffusion on the LOD 1
    skin with each edge's blur from its ends' thickness; a limb's or the trunk's radius loses under 1 mm to it."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    d = mhr_shape()
    f = d["lod1_faces"].astype(np.int64)
    n = len(points)
    ji, jw = d["lod1_joint_indices"], d["lod1_joint_weights"].astype(np.float64)
    region = _fat_regions()
    sig = FAT_BLUR * (jw * np.array([fat[r] for r in region])[ji]).sum(1) / np.maximum(jw.sum(1), 1e-9)
    e = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]
    e = np.unique(np.sort(e, 1), axis=0)
    h2 = np.sum((points[e[:, 0]] - points[e[:, 1]]) ** 2, 1)
    # implicit diffusion with each edge's time s^2 / (2 h^2): blur where the fat is, not past it
    w = (sig[e[:, 0]] * sig[e[:, 1]]) / (2.0 * np.maximum(h2, 1e-12))
    A = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    M = (sp.eye(n) + L).tocsc()
    out = np.stack([spsolve(M, points[:, k]) for k in range(3)], 1)
    h2 = float(np.mean(h2))
    female = 1.0 - float(np.clip(sex, 0.0, 1.0))
    if female <= 0.0:
        return out
    # a woman's chest: the breast (gland and fat) lies over the pectoral from the second rib to the fold, so the
    # scan base's pectoral relief under and round it is blurred over the breast's projection
    m = np.zeros(n)
    for b in breast_shapes(out, scale=female):
        rel = out - b["chest"]
        rz = np.where(rel[:, 2] > 0.0, b["r_up"], b["r"][2])
        dd = np.hypot(rel[:, 0] / b["r"][0], rel[:, 2] / rz) / BREAST_CHEST_REACH
        k = np.clip(1.0 - dd, 0.0, 1.0) * (rel[:, 1] < 0.06)
        m = np.maximum(m, k * k * (3.0 - 2.0 * k))
    # Taubin's shrink-free smoothing (lambda/mu passes of the ring average), as far as the breast's projection
    nb = _ring_average(f, n)
    passes = int(np.ceil((BREAST["projection"][0] * female) ** 2 / h2))
    for _ in range(passes):
        for step in (0.6, -0.63):
            out = out + (step * m)[:, None] * (nb @ out - out)
    return out


@cache
def _fat_regions() -> list[str]:
    """Each MHR joint's ``fat_thickness`` region (the fat its skin lies under)."""
    from ..full_body import mhr_neutral

    def region(j: str) -> str:
        if j in ("body_world", "root", "c_spine0", "c_spine1"):
            return "waistdepth"
        if j in ("c_spine2", "c_spine3") or "clavicle" in j:
            return "chestcircumference"
        if "neck" in j:
            return "neckcircumference"
        if "head" in j or any(k in j for k in ("eye", "jaw", "tongue", "teeth", "lip")):
            return "head"
        if "upleg" in j:
            return "thighcircumference"
        if "lowleg" in j:
            return "calfcircumference"
        if "uparm" in j:
            return "bicepscircumferenceflexed"
        if "lowarm" in j or "wrist_twist" in j:
            return "forearmcircumferenceflexed"
        if any(k in j for k in ("wrist", "thumb", "index", "middle", "ring", "pinky")):
            return "hand"
        return "foot"

    return [region(j) for j in mhr_neutral()[0].joints]


def _barycentric(p, a, b, c) -> np.ndarray:
    """Barycentric weights of each point's closest point on its triangle (clamped into the triangle)."""
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-20)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    w3 = np.stack([1.0 - v - w, v, w], 1)
    w3 = np.clip(w3, 0.0, None)
    return w3 / np.maximum(w3.sum(1, keepdims=True), 1e-12)


def grow_skin(
    sex: float, stature: float | None, traits: dict, iterations: int = 1, gs=None, measured: bool = True
) -> GrownSkin:
    """The member's skin: the carried reference skin with each girth region moved out (or in) until the girths are
    the ones the genome asks for. ``iterations`` = 1 is the creator's live proxy (one solve on the average body's
    Jacobian); the release uses more (each one re-measures). ``measured=False`` skips measuring the result (the live
    proxy needs only the skin)."""
    from . import skeleton as G

    gs = gs or G.grow_skeleton(sex, stature, traits)
    base, joints = carried_skin(gs)
    st = float(gs.stature)
    R = regions(base, joints, st, sex)
    s = float(np.clip(sex, 0.0, 1.0))
    J = (1 - s) * _reference_jacobian(0.0) + s * _reference_jacobian(1.0)
    m = G.measures_from(sex, st, traits)
    target = np.array([m[k] for k in GIRTHS])
    normals = base.normals()
    delta = np.zeros(len(GIRTHS))
    cur = _vec(measure(base, joints, st, sex))
    skin = base
    for it in range(max(1, iterations)):
        delta = np.clip(delta + np.linalg.solve(J, target - cur), -MAX_MOVE, MAX_MOVE)
        d = displacement(base, R, dict(zip(GIRTHS, delta, strict=True)))
        skin = moved(base, d, normals)
        if it < iterations - 1 or measured:
            cur = _vec(measure(skin, joints, st, sex))
        else:
            cur = np.full(len(GIRTHS), np.nan)  # the proxy does not measure its result
    return GrownSkin(
        skin,
        base,
        joints,
        R,
        dict(zip(GIRTHS, delta.tolist(), strict=True)),
        d,
        dict(zip(GIRTHS, target.tolist(), strict=True)),
        dict(zip(GIRTHS, cur.tolist(), strict=True)),
    )


# ------------------------------------------------------------------------------------------------ fat and muscle
# Each region's subcutaneous fat: Störchle's body segment (men) and Sengeis' female/male ratio at the matching
# standard sites. Hands, feet and head keep their own segments (no girth drives them).
FAT_SEGMENT = {
    "neckcircumference": (("neck",), None),
    "chestcircumference": (("anterior_trunk", "posterior_trunk"), ("upper_abdomen", "erector_spinae")),
    "waistcircumference": (("anterior_trunk", "posterior_trunk"), ("lower_abdomen", "erector_spinae")),
    "waistdepth": (("anterior_trunk",), ("lower_abdomen",)),
    "buttockcircumference": (("buttock",), ("lateral_thigh", "lower_abdomen")),
    "thighcircumference": (("thigh",), ("lateral_thigh", "front_thigh")),
    "calfcircumference": (("leg",), ("medial_calf",)),
    "bicepscircumferenceflexed": (("upper_arm",), ("distal_triceps",)),
    "forearmcircumferenceflexed": (("forearm",), ("brachioradialis",)),
}
OTHER_FAT = {"head": "head", "hand": "hand", "foot": "foot"}
FAT_DEPOTS = ("waistcircumference", "waistdepth", "buttockcircumference", "thighcircumference")
FAT_SPREAD = 0.35  # SD of log fat thickness per SD of fat level (Störchle's ten men: CV of mean SAT 0.33)
MIN_FAT = 0.001


def _ratio(sites) -> float:
    r = data()["sat_female_male_ratio"]["sites"]
    if sites is None:  # no matching site: the ratio of the eight-site sums
        return float(np.mean([v["ratio"] for v in r.values()]))
    return float(np.mean([r[s]["ratio"] for s in sites]))


def fat_level(sex: float, measures: dict[str, float]) -> float:
    """The member's fat level in SDs: the mean z-score of its fat-depot girths (navel waist, belly depth,
    buttock, thigh) for its sex."""
    from . import skeleton as G

    mean, sd = G.mean_sd(sex)
    names = G.measure_names()
    return float(np.mean([(measures[k] - mean[names.index(k)]) / sd[names.index(k)] for k in FAT_DEPOTS]))


def fat_thickness(sex: float, level: float) -> dict[str, float]:
    """Subcutaneous fat (m) per girth region and for head, hands and feet, for a sex and fat level."""
    seg = data()["sat_segments_male_mm"]["segments"]
    s = float(np.clip(sex, 0.0, 1.0))
    k = float(np.exp(FAT_SPREAD * level))
    out = {}
    for r, (segs, sites) in FAT_SEGMENT.items():
        male = float(np.mean([seg[x]["mean"] for x in segs])) / 1000.0
        out[r] = max(MIN_FAT, male * _ratio(sites) ** (1.0 - s) * k)
    for part, x in OTHER_FAT.items():
        out[part] = max(MIN_FAT * 0.2, seg[x]["mean"] / 1000.0 * _ratio(None) ** (1.0 - s) * k)
    return out


def owner_weights(ch, skin: Skin, R: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, str]]:
    """Each field owner's (muscle, ``bone:<joint>``, ``organ:<name>``) region weights (by GIRTHS) and body part:
    those of the skin point nearest the middle of its rows."""
    from scipy.spatial import cKDTree

    from ..muscles import MuscleField

    f = MuscleField(ch).at_pose()
    mids: dict[str, list] = {}
    for a, b, o in zip(f.a, f.b, f.owner, strict=True):
        mids.setdefault(o, []).append(0.5 * (a + b))
    owners = list(mids)
    centre = np.array([np.mean(mids[o], 0) for o in owners])
    _d, idx = cKDTree(skin.points).query(centre)
    M = np.stack([R[k] for k in GIRTHS], 1)
    return {o: (M[i], str(skin.part[i])) for o, i in zip(owners, idx, strict=True)}


def owner_fat(weights: dict[str, tuple[np.ndarray, str]], fat: dict[str, float]) -> dict[str, float]:
    """Fat (m) over each owner: its regions' fat, the rest from its body part (head, hands, feet) or the trunk's."""
    fr = np.array([fat[k] for k in GIRTHS])
    trunk = float(np.mean([fat["chestcircumference"], fat["waistcircumference"]]))
    out = {}
    for o, (w, part) in weights.items():
        rest = fat.get(part.split("_")[0], trunk)
        s = float(w.sum())
        out[o] = float(w @ fr + max(0.0, 1.0 - s) * rest) if s > 0 else rest
    return out


def set_fat(ch, by_owner: dict[str, float]) -> None:
    """Put the fat on the character's fat layer (deep organs keep none, as in ``zanatomy_body``)."""
    from ..anatomy import FatLayer

    old = ch.fat_layer
    by = dict(old.by_owner)
    deep = {o for o, v in old.by_owner.items() if o.startswith("organ:") and v == 0.0}
    by.update({o: v for o, v in by_owner.items() if o not in deep})
    ch.fat_layer = FatLayer(default=old.default, by_owner=by, skin_blend=old.skin_blend)


# ------------------------------------------------------------------------------------------------ the body
MUSCLE_RANGE = (0.5, 2.5)  # a muscle's radius scale against the reference body stays in this range
MUSCLE_GROW = (0.6, 1.8)  # a region's muscle against the average member's
SCULPT_LIMIT = 0.008  # L2 skin sculpt offsets are clamped to +-8 mm


@cache
def _average(sex: float) -> tuple[np.ndarray, dict[str, float]]:
    """Region moves and fat of the average member of a sex (0 or 1): a member's muscle grows by what its girths
    need beyond theirs."""
    from .creator import Genome

    g = Genome(sex)
    r = grow_skin(sex, g.stature, g.traits, iterations=3)
    return np.array([r.delta[k] for k in GIRTHS]), fat_thickness(sex, 0.0)


def _muscle_change(sex: float, delta: dict[str, float], fat: dict[str, float]) -> np.ndarray:
    """Outward move each region's muscle needs (m) relative to the average member: the skin's move beyond the
    average's minus the fat's."""
    s = float(np.clip(sex, 0.0, 1.0))
    (d0, f0), (d1, f1) = _average(0.0), _average(1.0)
    d_avg = (1 - s) * d0 + s * d1
    f_avg = np.array([(1 - s) * f0[k] + s * f1[k] for k in GIRTHS])
    return np.array([delta[k] for k in GIRTHS]) - d_avg - (np.array([fat[k] for k in GIRTHS]) - f_avg)


def sculpt_move(skin: Skin, sculpt: dict[int, float] | None) -> np.ndarray:
    """The L2 skin sculpt layer: outward offsets per skin point (clamped to +-``SCULPT_LIMIT``)."""
    d = np.zeros(len(skin.points))
    for i, v in (sculpt or {}).items():
        if 0 <= int(i) < len(d):
            d[int(i)] = float(np.clip(v, -SCULPT_LIMIT, SCULPT_LIMIT))
    return d


@dataclass
class GrownBody:
    character: object  # splatchar.package.Character
    skin: GrownSkin
    fat: dict[str, float]  # per region (m)
    fat_level: float  # SD
    muscle: dict[str, float]  # per region: muscle scale relative to the average member
    cover: np.ndarray  # (N,) skin to muscle/bone distance after the clamp (m)
    pushed: int  # skin points moved out to keep MIN_COVER
    mass: dict[str, float] = field(default_factory=dict)  # ``body_mass``


def grow_body(
    sex: float,
    stature: float | None,
    traits: dict,
    sculpt: dict[int, float] | None = None,
    name: str = "Grown",
    ligaments: bool = True,
) -> GrownBody:
    """The whole grown body: skeleton, muscle and fat sized from the genome, and the skin over them."""
    from ..body import BodyField
    from ..full_body import zanatomy_body
    from ..package import Body
    from . import skeleton as G

    gs = G.grow_skeleton(sex, stature, traits)
    r = grow_skin(sex, stature, traits, iterations=3, gs=gs)
    m = G.measures_from(sex, gs.stature, traits)
    level = fat_level(sex, m)
    fat = fat_thickness(sex, level)
    ch = zanatomy_body(name=name, grown=gs, ligaments=ligaments)
    w = owner_weights(ch, r.skin, r.regions)
    # muscle: grown by what the girths need beyond the average member's and beyond fat, over each region's mean
    # muscle radius
    need = _muscle_change(sex, r.delta, fat)
    radius = np.zeros(len(GIRTHS))
    wsum = np.zeros(len(GIRTHS))
    for mu in ch.muscles:
        wr = w.get(mu.name, (np.zeros(len(GIRTHS)), ""))[0]
        radius += wr * float(np.mean(mu.radii))
        wsum += wr
    radius = np.maximum(radius / np.maximum(wsum, 1e-9), 0.005)
    grow = np.clip(1.0 + need / radius, *MUSCLE_GROW)
    # what muscle cannot give within its range, fat takes (never below its floor)
    for i, k in enumerate(GIRTHS):
        fat[k] = max(MIN_FAT, fat[k] + need[i] - (grow[i] - 1.0) * radius[i])
    for mu in ch.muscles:
        wr, _part = w.get(mu.name, (np.zeros(len(GIRTHS)), ""))
        own = float(wr @ grow + max(0.0, 1.0 - wr.sum())) if wr.sum() > 0 else 1.0
        mu.radii = np.asarray(mu.radii) * float(np.clip(own, *MUSCLE_RANGE))
        mu.rest_volume = None
    set_fat(ch, owner_fat(w, fat))
    # the skin: the L2 sculpt on top. Where muscle comes through it, that region's muscles shrink (the girths are
    # the data, the muscles fit inside them); what is left pushes the skin out to keep MIN_COVER
    pts = r.skin.points + sculpt_move(r.skin, sculpt)[:, None] * r.skin.normals()
    inner = BodyField(ch).at_pose().inner_sdf(pts)
    push = np.maximum(0.0, MIN_COVER - inner)
    nrm = r.skin.normals()
    st = float(gs.stature)
    skin = r.skin.with_points(pts + push[:, None] * nrm)
    # the push moved some girths: up to two more solves on the regions' moves, re-checking only the points they move
    tgt = _vec(r.targets)
    s = float(np.clip(sex, 0.0, 1.0))
    Jac = (1 - s) * _reference_jacobian(0.0) + s * _reference_jacobian(1.0)
    for _ in range(CORRECT_STEPS):
        step = np.linalg.solve(Jac, tgt - _vec(measure(skin, r.joints, st, sex)))
        if np.abs(step).max() <= 0.0005:
            break
        extra = displacement(r.skin, r.regions, dict(zip(GIRTHS, step, strict=True)))
        pts = pts + extra[:, None] * nrm
        hit = np.abs(extra) > 0.0001
        inner[hit] = BodyField(ch).at_pose().inner_sdf(pts[hit])
        push = np.maximum(0.0, MIN_COVER - inner)
        skin = r.skin.with_points(pts + push[:, None] * nrm)
        r.delta = {k: r.delta[k] + float(v) for k, v in zip(GIRTHS, step, strict=True)}
    pts = skin.points
    body = ch.body
    ch.body = Body(
        points=pts,
        face_counts=body.face_counts,
        face_indices=body.face_indices,
        joint_indices=body.joint_indices,
        joint_weights=body.joint_weights,
    )
    keep_muscles_inside(ch)
    r = GrownSkin(
        skin,
        r.base,
        r.joints,
        r.regions,
        r.delta,
        np.einsum("ij,ij->i", pts - r.base.points, nrm),
        r.targets,
        measure(skin, r.joints, st, sex),
    )
    return GrownBody(
        ch,
        r,
        fat,
        level,
        dict(zip(GIRTHS, grow.tolist(), strict=True)),
        inner + push,
        int((push > 0).sum()),
        body_mass(skin, r.regions, fat, st, sex),
    )


def vertex_fat(skin: Skin, R: dict[str, np.ndarray], fat: dict[str, float]) -> np.ndarray:
    """Subcutaneous fat (m) under each skin point: its regions' fat, the rest from its body part."""
    M = np.stack([R[k] for k in GIRTHS], 1)
    w = M.sum(1)
    trunk = float(np.mean([fat["chestcircumference"], fat["waistcircumference"]]))
    rest = np.array([fat.get(str(p).split("_")[0], trunk) for p in skin.part])
    return M @ np.array([fat[k] for k in GIRTHS]) + np.maximum(0.0, 1.0 - w) * rest


def body_mass(skin: Skin, R, fat: dict[str, float], stature: float, sex: float) -> dict[str, float]:
    """Mass (kg) from the skin's volume: subcutaneous fat (area x thickness) is ``sat_share`` of all fat (the rest
    is inside, visceral and intramuscular), fat at Siri's 0.9007 kg/L, the rest at 1.100, less the lungs' air at
    rest (FRC, ECCS)."""
    d = data()
    V = skin.volume() * 1000.0  # litres
    sat = float(skin.vertex_areas() @ vertex_fat(skin, R, fat)) * 1000.0
    fat_l = sat / d["sat_share_of_body_fat"]["value"]
    s = float(np.clip(sex, 0.0, 1.0))
    fr = d["frc_l"]
    frc = [fr[k]["a"] * stature + fr[k]["b"] * fr["age"] + fr[k]["c"] for k in ("female", "male")]
    air = (1 - s) * frc[0] + s * frc[1]
    rho = d["density_kg_per_l"]
    mass = rho["fat"] * fat_l + rho["fat_free"] * max(V - fat_l - air, 0.0)
    return {"mass_kg": mass, "volume_l": V, "fat_l": fat_l, "air_l": air, "fat_share": rho["fat"] * fat_l / mass}


class InsideGrid:
    """Inside test for a closed skin: the winding number of a ray along +z from each query point, from signed
    crossings (overlapping shells such as an arm against the chest count as inside). Triangles are bucketed by xy
    column once, so a query only meets the few triangles over its own column. Same answer as the exact winding
    number for a closed skin, without its cost per point."""

    def __init__(self, points: np.ndarray, tris: np.ndarray, step: float = 0.01):
        self.step = step
        p = np.asarray(points, np.float64)
        self.A, self.B, self.C = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
        self.det = (self.B[:, 0] - self.A[:, 0]) * (self.C[:, 1] - self.A[:, 1]) - (self.C[:, 0] - self.A[:, 0]) * (
            self.B[:, 1] - self.A[:, 1]
        )
        self.lo = p[:, :2].min(0) - step
        self.n = np.ceil((p[:, :2].max(0) + step - self.lo) / step).astype(int) + 1
        lo = np.floor((np.minimum(np.minimum(self.A, self.B), self.C)[:, :2] - self.lo) / step).astype(int)
        hi = np.floor((np.maximum(np.maximum(self.A, self.B), self.C)[:, :2] - self.lo) / step).astype(int)
        buckets: dict[int, list[int]] = {}
        for t in range(len(tris)):
            if abs(self.det[t]) < 1e-14:  # edge-on to the ray: never crossed
                continue
            for i in range(lo[t, 0], hi[t, 0] + 1):
                for j in range(lo[t, 1], hi[t, 1] + 1):
                    buckets.setdefault(i * int(self.n[1]) + j, []).append(t)
        self.buckets = {k: np.array(v) for k, v in buckets.items()}

    def __call__(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, np.float64)
        ij = np.floor((q[:, :2] - self.lo) / self.step).astype(int)
        key = ij[:, 0] * int(self.n[1]) + ij[:, 1]
        out = np.zeros(len(q), bool)
        order = np.argsort(key, kind="stable")
        ks, starts = np.unique(key[order], return_index=True)
        ends = np.r_[starts[1:], len(order)]
        for k, a, b in zip(ks, starts, ends, strict=True):
            t = self.buckets.get(int(k))
            if t is None:
                continue
            idx = order[a:b]
            x, y, z = q[idx, 0:1], q[idx, 1:2], q[idx, 2:3]
            A, B, C, det = self.A[t], self.B[t], self.C[t], self.det[t]
            u = ((x - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (y - A[:, 1])) / det
            v = ((B[:, 0] - A[:, 0]) * (y - A[:, 1]) - (x - A[:, 0]) * (B[:, 1] - A[:, 1])) / det
            zz = A[:, 2] + u * (B[:, 2] - A[:, 2]) + v * (C[:, 2] - A[:, 2])
            hit = (u >= 0) & (v >= 0) & (u + v < 1) & (zz > z)  # half-open edges: a shared edge counts once
            out[idx] = np.abs((hit * np.sign(det)).sum(1)) > 0.5
        return out


TUCK_POINTS = 24  # samples along a muscle's path when it is tucked under the skin
TUCK_ROUNDS = 3  # tuck, re-check, tuck again: a moved path can expose the next stretch
TUCK_MAX = 0.08  # metres: the furthest a path point moves inward


def _tuck_paths(ch, f, names, depth, nrm, tree, cover: float) -> int:
    """Bend the paths of the named muscles under the skin: a straight path between attachments can leave the body
    where the surface is concave (an oblique across the waist, a pectoral strip over the ribs). Sample the path,
    move each sample shallower than its radius plus ``cover`` inward along the nearest skin normal, and keep the
    samples as via points on the nearest original path node's joint. Returns how many paths changed. (A muscle
    whose path is inside but whose cones' straight chords cut a corner, as the latissimus and serratus strips
    wrapping the chest, is left to the radius shrink: see docs/plans/grown-tissue-p3.md.)"""
    from ..muscles import path_points, pose_world, resample_path

    sk = ch.skeleton
    world = pose_world(ch)
    inv: dict[str, np.ndarray] = {}
    rows: dict[str, list[int]] = {}
    for r, o in enumerate(f.owner):
        rows.setdefault(o, []).append(r)
    changed = 0
    for mu in ch.muscles:
        if mu.name not in names or mu.name not in rows:
            continue
        chain = [(mu.origin_joint, mu.origin_offset), *mu.via, (mu.insertion_joint, mu.insertion_offset)]
        node = path_points(sk, mu, world)
        seg = np.linalg.norm(np.diff(node, axis=0), axis=1)
        tn = np.r_[0.0, np.cumsum(seg)] / max(seg.sum(), 1e-12)
        t = np.union1d(tn[1:-1], np.linspace(0.0, 1.0, TUCK_POINTS + 2)[1:-1])  # the attachments stay
        q = resample_path(node, t)
        need = np.interp(t, np.linspace(0, 1, len(mu.radii)), mu.radii) + cover - depth(q)
        if need.max() <= 0.0:
            continue
        _, near = tree.query(q)
        q = q - np.clip(need, 0.0, TUCK_MAX)[:, None] * nrm[near]
        via = []
        for ti, p in zip(t, q, strict=True):
            j = chain[int(np.abs(tn - ti).argmin())][0]
            if j not in inv:
                inv[j] = np.linalg.inv(world[sk.index(j)])
            via.append((j, tuple(float(v) for v in (inv[j] @ np.r_[p, 1.0])[:3])))
        mu.via = via
        mu.rest_volume = None
        changed += 1
    return changed


def keep_muscles_inside(ch, cover: float = MIN_COVER, passes: int = 3) -> int:
    """Shrink any muscle whose surface comes within ``cover`` of the skin (or through it) until it does not: the
    girths are the data and the muscles fit inside them. Uses the anatomy validator's own skin depth and muscle
    surface samples; paths that leave the body are tucked under the skin first. Returns how many shrank."""
    from scipy.spatial import cKDTree

    from ..anatomy_rules import SkinDepth, triangles
    from ..muscles import MuscleField, vertex_normals

    skin = SkinDepth(ch.body)
    pts = np.asarray(ch.body.points, np.float64)
    tree = cKDTree(skin.outer)  # the validator's distance: nearest outer skin vertex
    inside = InsideGrid(pts, triangles(ch.body))
    nrm_tree = cKDTree(pts)
    nrm = vertex_normals(pts, triangles(ch.body))

    def depth(q: np.ndarray) -> np.ndarray:
        dist, _near = tree.query(q)  # the validator's depth: nearest outer skin vertex, signed by inside
        return np.where(inside(q), dist, -dist)

    def poking(f) -> dict[str, float]:
        # the validator's samples (a ring round each cone's middle, as anatomy_rules._surface_samples), for every
        # muscle at once: one depth query
        A, B = np.asarray(f.a), np.asarray(f.b)
        ax = B - A
        ln = np.linalg.norm(ax, axis=1)
        ok = ln >= 1e-9
        ax = ax[ok] / ln[ok, None]
        up = np.where(np.abs(ax[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
        u = np.cross(ax, up)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.cross(ax, u)
        ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        rad = 0.5 * (np.asarray(f.ra) + np.asarray(f.rb))[ok]
        c = 0.5 * (A + B)[ok]
        q = c[:, None] + rad[:, None, None] * (
            np.cos(ang)[None, :, None] * u[:, None] + np.sin(ang)[None, :, None] * v[:, None]
        )
        d = depth(q.reshape(-1, 3)).reshape(len(c), 8).min(1)
        owner = np.asarray(f.owner, dtype=object)[ok]
        low: dict[str, float] = {}
        for o, x in zip(owner, d, strict=True):
            if x < low.get(o, np.inf):
                low[o] = float(x)
        return {n: x for n, x in low.items() if x < cover}

    # paths whose chord leaves the body bend under the skin first, so shrinking only takes what is left
    for _ in range(TUCK_ROUNDS):
        f = MuscleField(ch).at_pose()
        out = poking(f)
        if not out or not _tuck_paths(ch, f, set(out), depth, nrm, nrm_tree, cover):
            break
    shrunk: set[str] = set()
    for _ in range(passes):
        out = poking(MuscleField(ch).at_pose())
        if not out:
            break
        for mu in ch.muscles:
            if mu.name not in out:
                continue
            r = float(np.max(mu.radii))
            mu.radii = np.asarray(mu.radii) * max(0.3, (r - (cover - out[mu.name]) - 0.0005) / max(r, 1e-9))
            mu.rest_volume = None
            shrunk.add(mu.name)
    return len(shrunk)
