# SPDX-License-Identifier: GPL-3.0-or-later
"""C1: where on the body a skin point is, and the anatomy that rides under the skin (nails, superficial veins).

Every weight here is a smooth 0..1 field of rest-space position and normal, worked out from the member's own
joints, skin weights and the species' face-region masks, so it follows a family member's proportions and never
depends on a UV layout. The skin generator (``skin_maps``) and the store builder (``stores``) both read it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .skin_surface import FINGERS, HAND_JOINTS, CharacterSource, Probe, _unit

FOOT_JOINTS = ("ball", "foot", "talocrural", "subtalar", "transversetarsal")
SIDES = ("l", "r")


def smoothstep(e0: float, e1: float, x) -> np.ndarray:
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# -- nails -----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Nail:
    """One nail plate's rest frame: ``centre`` on the skin of the distal segment's back, ``axes`` rows (along the
    finger toward the tip, across it, out of the back), ``half`` (half length, half width) of the plate's visible
    outline, the finger's ``radius`` there, and how far the free edge runs past the fingertip (``overhang``)."""

    side: str
    finger: str
    centre: np.ndarray
    axes: np.ndarray
    half: tuple[float, float]
    radius: float
    tip: np.ndarray
    overhang: float = 0.0012  # a short-kept free edge (1-2 mm): at 0.5 mm the white edge read as a thin line

    def local(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p, np.float64) - self.centre) @ self.axes.T

    def outline(self, p: np.ndarray) -> np.ndarray:
        """Signed 2D distance (metres, negative inside) to the plate's outline in the finger's (along, across)
        plane: a squircle (exponent 4) whose distal end runs out to the free edge."""
        q = self.local(p)
        hl, hw = self.half
        u = q[:, 0] / hl
        v = q[:, 1] / hw
        r = (np.abs(u) ** 4 + np.abs(v) ** 4) ** 0.25
        return (r - 1.0) * min(hl, hw)


# the plate's visible outline on the distal segment: half length as a share of the segment, half width as a share
# of the finger's radius at the plate (fitted to Jung et al. 2015's nail sizes, D1; ``fit.nails``), and where
# its distal end sits along the segment (the free edge then runs ``Nail.overhang`` past the fingertip)
NAIL_HALF_LENGTH = 0.197  # was 0.30 (judged): fold to fingertip 20-40 % too long, W/L 0.6 against 0.91-0.95
NAIL_HALF_WIDTH = 0.925  # was 0.72 (judged): plates 1-3 mm too narrow
NAIL_END = 0.92


def nails(src: CharacterSource) -> list[Nail]:
    """The ten nail plates (fewer when the skeleton has no such finger). The plate covers the distal 60% of the
    last segment's back, about 1.5 finger radii wide, as hand anatomy has it (the nail is a little longer than
    half the distal phalanx and spans most of the finger's width)."""
    out = []
    for side in SIDES:
        if not src.has(f"{side}_wrist"):
            continue
        palm = src.palm_normal(side)
        for fg in FINGERS:
            j3, tip = f"{side}_{fg}3", f"{side}_{fg}_null"
            if not (src.has(j3) and src.has(tip)):
                continue
            a, b = src.joint(j3), src.joint(tip)
            seg = float(np.linalg.norm(b - a))
            u = _unit(b - a)
            w = -palm - u * (-palm @ u)
            if fg == "thumb":  # the thumb's nail faces away from the palm, turned about its axis
                w = w + 0.6 * np.cross(u, -palm)
            w = _unit(w - u * (w @ u))
            v = np.cross(w, u)
            mid = a + (NAIL_END - NAIL_HALF_LENGTH) * (b - a)
            radius = float(-src.distance(mid[None])[0])
            if getattr(src, "joints_in_bones", False):
                # a grown skeleton's joints are the bones' (the last one the bone's end, under the pulp; the axis
                # close under the back's skin), so the finger is measured on the skin itself: its tip along the
                # axis, and its half breadth and half depth at the plate's middle
                s = np.linspace(0.0, 0.02, 81)
                d = src.distance((b + s[:, None] * u).reshape(-1, 3))
                b = b + u * float(s[np.argmax(d > 0)] if (d > 0).any() else 0.0)
                seg = float(np.linalg.norm(b - a))
                mid = a + (NAIL_END - NAIL_HALF_LENGTH) * (b - a)

                def reach(direction, mid=mid, s=s):
                    d = src.distance(mid + s[:, None] * direction)
                    return float(s[np.argmax(d > 0)] if (d > 0).any() else s[-1])

                radius = 0.25 * (reach(v) + reach(-v) + reach(w) + reach(-w))
                top = mid + w * reach(w)  # the plate sits straight above its place on the axis
            else:
                top = src.distance.closest((mid + w * (radius + 0.02))[None])[0][0]
            hl = NAIL_HALF_LENGTH * seg
            hw = NAIL_HALF_WIDTH * radius
            out.append(Nail(side, fg, top, np.stack([u, v, w]), (hl, hw), radius, b))
    return out


# -- superficial veins --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Vein:
    """A vein as a rest-space polyline just under the skin (``points``) with its radius at each point."""

    name: str
    points: np.ndarray
    radius: np.ndarray


def veins(src: CharacterSource, seed: int = 0, depth: float = 0.0012) -> list[Vein]:
    """The dorsal venous network of each hand and the cephalic and basilic veins up the forearm: from each web
    between the fingers' knuckles toward the wrist, gathering into a trunk on the thumb side and one on the little
    finger side, and on to the elbow. Paths are drawn in the member's joint frame, meander by a seeded low-frequency
    offset (veins differ person to person), are laid onto the skin and sunk ``depth`` under it."""
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x7E145])
    out = []
    for side in SIDES:
        if not src.has(f"{side}_wrist") or not src.has(f"{side}_lowarm"):
            continue
        o, ax = src.hand_frame(side)
        back = -src.palm_normal(side)
        wrist, elbow = src.joint(f"{side}_wrist"), src.joint(f"{side}_lowarm")
        knuckles = [src.joint(f"{side}_{f}1") for f in ("index", "middle", "ring", "pinky") if src.has(f"{side}_{f}1")]
        thumb = src.joint(f"{side}_thumb1") if src.has(f"{side}_thumb1") else wrist
        across = ax[1]
        lat = 0.022
        radial = wrist + across * lat * 0.9  # thumb side of the wrist
        ulnar = wrist - across * lat * 0.9
        fore = elbow - wrist
        trunks = {
            "cephalic": [radial, radial + 0.35 * fore + across * 0.006, radial + 0.7 * fore + across * 0.012,
                         elbow + across * 0.025],
            "basilic": [ulnar, ulnar + 0.35 * fore - across * 0.006, ulnar + 0.7 * fore - across * 0.012,
                        elbow - across * 0.025],
        }
        paths = []
        for k in range(len(knuckles) - 1):  # the dorsal metacarpal veins from each web
            web = 0.5 * (knuckles[k] + knuckles[k + 1]) - (knuckles[k] - wrist) * 0.12
            end = radial if k == 0 else ulnar if k == len(knuckles) - 2 else 0.5 * (radial + ulnar)
            paths.append((f"{side}_dorsal_metacarpal_{k + 1}", [web, 0.55 * web + 0.45 * end, end], (0.0010, 0.0013)))
        paths.append((f"{side}_first_dorsal", [0.5 * (thumb + knuckles[0]), radial], (0.0011, 0.0014)))
        arch = [radial, 0.5 * (radial + ulnar) + (knuckles[1] - wrist) * 0.28, ulnar]  # the dorsal venous arch
        paths.append((f"{side}_dorsal_arch", arch, (0.0012, 0.0012)))
        for name, pts in trunks.items():
            paths.append((f"{side}_{name}", pts, (0.0015, 0.0020)))
        for name, ctrl, (r0, r1) in paths:
            ctrl = np.asarray(ctrl, np.float64)
            line = _resample(ctrl, 0.0015)
            t = np.linspace(0, 1, len(line))
            # meander: two seeded sine terms across the path, a few millimetres, fading at the ends
            tang = np.gradient(line, axis=0)
            tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
            side_dir = np.cross(tang, back)
            side_dir /= np.maximum(np.linalg.norm(side_dir, axis=1, keepdims=True), 1e-12)
            amp = rng.uniform(0.0015, 0.004)
            ph, fr = rng.uniform(0, 2 * np.pi, 2), rng.uniform(1.0, 2.6, 2)
            off = amp * (np.sin(fr[0] * np.pi * t + ph[0]) + 0.5 * np.sin(fr[1] * 2 * np.pi * t + ph[1]))
            line = line + side_dir * (off * np.sin(np.pi * t))[:, None]
            cp, _f, _b = src.distance.closest(line + back * 0.02)
            n = src.surface_normals(cp)
            out.append(Vein(name, cp - n * (depth + np.interp(t, [0, 1], [r0, r1]))[:, None],
                            np.interp(t, [0, 1], [r0, r1])))
    return out


def _resample(ctrl: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(ctrl, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(np.ceil(s[-1] / step)) + 1, 2)
    q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, ctrl[:, k]) for k in range(3)], 1)


def vein_field(vs: list[Vein], p: np.ndarray):
    """For points ``p``: distance to the nearest vein's centre line, that vein's radius there."""
    from scipy.spatial import KDTree

    if not vs:
        return np.full(len(p), np.inf), np.zeros(len(p))
    pts = np.concatenate([v.points for v in vs])
    rad = np.concatenate([v.radius for v in vs])
    d, i = KDTree(pts).query(np.asarray(p, np.float64), k=1)
    return d, rad[i]


# -- skin regions ----------------------------------------------------------------------------------------------------
REGIONS = ("palm", "sole", "fingertip", "knuckle", "nail_bed", "lips", "eyelid", "ear", "cheek", "nose", "tzone",
           "scalp", "face", "elbow", "knee", "heel", "sun", "upper_trunk", "hand", "foot", "lunula", "cuticle",
           "nail_fold")


def regions(src: CharacterSource, p, n: np.ndarray, nail_list: list[Nail] | None = None) -> dict:
    """Region weights (each (m,) 0..1) at skin points ``p`` (points or a ``Probe``) with outward normals ``n``."""
    pr = p if isinstance(p, Probe) else src.probe(p)
    p = pr.p
    n = np.asarray(n, np.float64)
    m = len(p)
    w = {k: np.zeros(m) for k in REGIONS}
    nail_list = nails(src) if nail_list is None else nail_list
    for side in SIDES:
        if src.has(f"{side}_wrist"):
            hand = src.group_weight(pr, HAND_JOINTS, side)
            palm = src.palm_normal(side)
            facing_palm = smoothstep(0.05, 0.45, n @ palm)
            w["hand"] = np.maximum(w["hand"], hand)
            w["palm"] = np.maximum(w["palm"], hand * facing_palm)
            back = smoothstep(0.1, 0.5, -(n @ palm))
            for fg in FINGERS:
                for k in ("1", "2", "3"):
                    jn = f"{side}_{fg}{k}"
                    if src.has(jn):
                        dj = np.linalg.norm(p - src.joint(jn), axis=1)
                        w["knuckle"] = np.maximum(w["knuckle"], back * (1 - smoothstep(0.004, 0.010, dj)) * hand)
                tn = f"{side}_{fg}_null"
                if src.has(tn):
                    dt = np.linalg.norm(p - src.joint(tn), axis=1)
                    w["fingertip"] = np.maximum(w["fingertip"], (1 - smoothstep(0.006, 0.016, dt)) * hand)
        if src.has(f"{side}_ball"):
            foot = src.group_weight(pr, FOOT_JOINTS, side)
            w["foot"] = np.maximum(w["foot"], foot)
            w["sole"] = np.maximum(w["sole"], foot * smoothstep(0.3, 0.7, -n[:, 2]))
            if src.has(f"{side}_foot"):
                heel = src.joint(f"{side}_foot")
                w["heel"] = np.maximum(w["heel"], foot * (1 - smoothstep(0.03, 0.06, np.linalg.norm(p - heel, axis=1))))
        if src.has(f"{side}_lowarm"):
            el = src.joint(f"{side}_lowarm")
            w["elbow"] = np.maximum(w["elbow"], 1 - smoothstep(0.015, 0.04, np.linalg.norm(p - el, axis=1)))
        if src.has(f"{side}_lowleg"):
            kn = src.joint(f"{side}_lowleg")
            front = smoothstep(0.2, 0.6, -n[:, 1])
            w["knee"] = np.maximum(w["knee"], front * (1 - smoothstep(0.03, 0.06, np.linalg.norm(p - kn, axis=1))))
    for nl in nail_list:
        q = nl.local(p)
        under = (nl.outline(p) < 0) & (np.abs(q[:, 2]) < 0.6 * nl.radius) & (n @ nl.axes[2] > 0.2)
        soft = 1 - smoothstep(-0.0008, 0.0002, nl.outline(p))
        bed = np.where(under | (soft > 0), soft, 0) * (n @ nl.axes[2] > 0.2)
        w["nail_bed"] = np.maximum(w["nail_bed"], bed)
        # the lunula: the pale half-moon at the bed's root (the matrix's thick, less transparent epithelium), its
        # convex edge about a fifth of the bed's length out from the fold at the middle, narrower at the sides
        hl, hw = nl.half
        d = q[:, 0] / hl + 0.55 - 0.3 * (q[:, 1] / hw) ** 2
        w["lunula"] = np.maximum(w["lunula"], bed * (1 - smoothstep(-0.06, 0.04, d)))
        # the cuticle: a thin band of dead, dry skin on the plate's root edge (white, matte), about 0.4 mm wide
        out = nl.outline(p)
        band = smoothstep(-0.0001, 0.0001, out) * (1 - smoothstep(0.0003, 0.0005, out))
        root = 1 - smoothstep(-0.2 * hl, 0.1 * hl, q[:, 0])
        w["cuticle"] = np.maximum(w["cuticle"], band * root * (n @ nl.axes[2] > 0.2))
        # the nail folds: the skin rolled round the plate's root and sides is thin and flushed (capillary loops run
        # parallel to the surface there), about 1.5 mm wide, fading toward the free edge
        fold = (1 - smoothstep(0.0003, 0.0015, out)) * smoothstep(-0.0002, 0.0, out)
        fold *= 1 - smoothstep(0.5 * hl, 0.95 * hl, q[:, 0])
        w["nail_fold"] = np.maximum(w["nail_fold"], fold * (n @ nl.axes[2] > 0.2))
    if src.has("c_head"):
        head = src.group_weight(pr, ("c_head", "c_jaw", "c_teeth", "c_tongue", "l_eye", "r_eye"))
        front = smoothstep(0.0, 0.5, -n[:, 1])
        w["face"] = head * front
        mk = {k: src.at_surface(pr, v) for k, v in src.masks.items() if k in ("lips", "ears", "nose_tip", "cheekbones",
                                                                         "brow", "nose_bridge", "hairline")}
        w["lips"] = np.clip(mk.get("lips", 0) * 1.6, 0, 1) * head
        w["ear"] = np.clip(mk.get("ears", 0) * 1.6, 0, 1) * head
        w["cheek"] = np.clip(mk.get("cheekbones", 0) * 1.6, 0, 1) * head
        w["nose"] = np.clip((mk.get("nose_tip", 0) + mk.get("nose_bridge", 0)) * 1.6, 0, 1) * head
        w["tzone"] = np.clip(w["nose"] + np.clip(mk.get("brow", 0) * 1.4, 0, 1), 0, 1) * front
        for side in SIDES:
            if src.has(f"{side}_eye"):
                e = src.joint(f"{side}_eye")
                d = p - e
                lid = (1 - smoothstep(0.016, 0.024, np.hypot(d[:, 0], d[:, 2] * 1.6))) * front
                w["eyelid"] = np.maximum(w["eyelid"], lid * smoothstep(-0.005, 0.0, -d[:, 1]))
        if src.has("l_eye"):
            eye_z = src.joint("l_eye")[2]
            top = smoothstep(eye_z + 0.035, eye_z + 0.06, p[:, 2])
            w["scalp"] = head * np.maximum(top, (1 - front) * smoothstep(eye_z - 0.02, eye_z + 0.02, p[:, 2]))
            w["scalp"] *= 1 - w["ear"]
    # sun: face, ears, the back of the neck, hands' backs and forearms (the parts clothes leave out)
    fore = np.zeros(m)
    for side in SIDES:
        if src.has(f"{side}_lowarm"):
            fore = np.maximum(fore, src.group_weight(pr, ("lowarm",), side))
    back_hand = w["hand"] * (1 - w["palm"])
    neck = src.group_weight(pr, ("c_neck",)) if src.has("c_neck") else np.zeros(m)
    w["sun"] = np.clip(np.max(np.stack([w["face"], w["ear"], back_hand, 0.8 * fore, 0.7 * neck * smoothstep(
        0.0, 0.5, n[:, 1])]), axis=0) * (1 - w["scalp"]), 0, 1)
    if src.has("c_spine3"):
        w["upper_trunk"] = src.group_weight(pr, ("c_spine2", "c_spine3"))
    return w
