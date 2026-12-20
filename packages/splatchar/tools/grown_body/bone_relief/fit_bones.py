"""Fit real bone groups inside a member's skin at CT-measured landmark depths."""

from functools import partial

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

GROUPS = {  # group: (name patterns, axes that may scale)
    "thorax": (("rib", "costal cartilage", "sternum", "vertebra t"), (0, 1)),
    "pelvis": (("hip bone", "sacrum", "coccyx"), (0, 1)),
    "lumbar": (("vertebra l",), ()),
    "neck": (("vertebra c", "hyoid", "thyroid cartilage"), ()),
    "clavicle_l": (("clavicle.l",), "rot"),
    "clavicle_r": (("clavicle.r",), "rot"),
    "scapula_l": (("scapula.l",), "rot"),
    "scapula_r": (("scapula.r",), "rot"),
    "femur_l": (("femur.l",), "rot"),
    "femur_r": (("femur.r",), "rot"),
    "arm_l": (("humerus.l",), "rot"),
    "arm_r": (("humerus.r",), "rot"),
    "forearm_l": (("radius.l", "ulna.l"), "rot"),
    "forearm_r": (("radius.r", "ulna.r"), "rot"),
    "shin_l": (("tibia.l", "fibula.l", "patella.l"), "rot"),
    "shin_r": (("tibia.r", "fibula.r", "patella.r"), "rot"),
    "foot_l": (
        (
            "talus.l",
            "calcaneus.l",
            "navicular bone.l",
            "cuboid bone.l",
            "cuneiform bone.l",
            "metatarsal bone.l",
            "of foot.l",
        ),
        (),
    ),
    "foot_r": (
        (
            "talus.r",
            "calcaneus.r",
            "navicular bone.r",
            "cuboid bone.r",
            "cuneiform bone.r",
            "metatarsal bone.r",
            "of foot.r",
        ),
        (),
    ),
}
BACK_COVER = {"thorax": "rib8_posterior_left", "lumbar": "l3_spinous"}
MIDLINE = ("thorax", "pelvis", "lumbar", "neck")
LOWER = ("rib8_posterior_left", "rib8_posterior_right", "l3_spinous")  # supine CT squashes the back


def group_of(n):
    low = n.lower()
    for g, (pats, _) in GROUPS.items():
        if any(low.startswith(p) or p in low for p in pats):
            return g
    return None


def landmarks(B):
    """landmark -> (bone, mask over its verts), picked like the CT tool picks them."""
    L = {}

    def top(v, mm):
        return v[:, 2] > v[:, 2].max() - mm / 1000

    def ant(v, mm):
        return -v[:, 1] > (-v[:, 1]).max() - mm / 1000

    def lat(v, mm, s):
        x = v[:, 0] * (1 if s == "l" else -1)
        return x > x.max() - mm / 1000

    for s, S in (("l", "left"), ("r", "right")):
        v = B[f"Clavicle.{s}"][0]
        L[f"clavicle_{S}"] = (f"Clavicle.{s}", np.ones(len(v), bool))
        v = B[f"Hip bone.{s}"][0]
        L[f"asis_{S}"] = (f"Hip bone.{s}", ant(v, 10))
        L[f"iliac_crest_{S}"] = (f"Hip bone.{s}", top(v, 15))
        v = B[f"Femur.{s}"][0]
        t = top(v, 80)
        L[f"greater_trochanter_{S}"] = (f"Femur.{s}", t & lat(np.where(t[:, None], v, v.mean(0)), 10, s))
        v = B[f"Eighth rib.{s}"][0]
        L[f"rib8_{S}"] = (f"Eighth rib.{s}", np.ones(len(v), bool))
        L[f"rib8_posterior_{S}"] = (f"Eighth rib.{s}", v[:, 1] >= np.percentile(v[:, 1], 80))
    v = B["Manubrium of sternum"][0]
    L["sternal_notch"] = ("Manubrium of sternum", top(v, 10))
    v = B["Hip bone.l"][0]
    low = (v[:, 2] < v[:, 2].min() + 0.06) & (np.abs(v[:, 0]) < 0.02)
    if low.any():
        L["pubic_symphysis"] = ("Hip bone.l", low & ant(np.where(low[:, None], v, v.mean(0)), 10))
    v = B["Vertebra L3"][0]
    L["l3_spinous"] = ("Vertebra L3", v[:, 1] > v[:, 1].max() - 0.010)
    return L


class Skin:
    def __init__(s, P, N):
        s.P, s.N, s.T = P, N, cKDTree(P)

    def signed(s, x):  # >0 outside
        d, k = s.T.query(x)
        return np.sign(((x - s.P[k]) * s.N[k]).sum(1)) * d


def fit(B, P, N, targets, cover=0.003, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    """B: name -> (world verts, faces). targets: landmark -> depth (m). Returns name -> moved verts, report."""
    sk = Skin(P, N)
    Lm = landmarks(B)
    out = {n: v for n, (v, f) in B.items()}
    rep = {}
    M = np.array([-1.0, 1.0, 1.0])
    trs = {}
    for g, (_pats, axes) in GROUPS.items():
        names = [n for n in B if group_of(n) == g]
        if g.endswith("_r") and g[:-2] + "_l" in rep:  # the right side mirrors the left (one shape, no drift)
            f = trs[g[:-2] + "_l"]
            for n in names:
                out[n] = f(B[n][0] * M) * M
            rep[g] = "mirror of " + g[:-2] + "_l"
            continue
        V = np.vstack([B[n][0] for n in names])
        c = V.mean(0)
        sub = V[rng.choice(len(V), min(4000, len(V)), replace=False)]
        lms = [(k, B[b][0][m]) for k, (b, m) in Lm.items() if b in names and k in targets and m.any()]
        rot = axes == "rot"
        # the ribcage narrows toward the waist differently in each body: its scale changes with height
        taper = g == "thorax"
        npar = 3 if rot else len(axes) * (2 if taper else 1)

        def tr(p, x, c=c, rot=rot, axes=axes, taper=taper):
            if rot:
                return c + (x - c) @ Rotation.from_rotvec(p[3:6]).as_matrix().T + p[:3]
            S = np.ones((len(x), 3))
            h = (x[:, 2:3] - c[2]) / 0.1
            for i, a in enumerate(axes):
                S[:, a] = np.exp(p[3 + i] + (p[3 + len(axes) + i] * h[:, 0] if taper else 0))
            return c + (x - c) * S + p[:3]

        cov = np.full(len(sub), cover)
        if g in BACK_COVER and BACK_COVER[g] in targets:  # the back half lies under the back muscles: at least the
            cov[sub[:, 1] > c[1]] = targets[BACK_COVER[g]]  # depth measured at the back (a lower bound, supine)

        def res(p, sub=sub, cov=cov, lms=lms, tr=tr, rot=rot):
            r = [np.maximum(sk.signed(tr(p, sub)) + cov, 0) / 0.001 / np.sqrt(len(sub)) * 4]
            for k, x in lms:
                dep = -sk.signed(tr(p, x))
                dmin = -0.002 * np.log(np.exp(-dep / 0.002).sum() + 1e-30)  # soft min
                dmin = max(dmin, dep.min() - 0.001)
                e = (dmin - targets[k]) / 0.002
                r.append([min(e, 0.0) if k in LOWER else e])
            r.append(p[:3] / 0.02)
            r.append(p[3:] / (0.15 if rot else 0.05))
            return np.concatenate([np.ravel(a) for a in r])

        p0 = np.zeros(3 + npar)
        lo = np.r_[[-0.025] * 3, [-0.3] * npar]
        hi = -lo
        if g in MIDLINE:
            lo[0], hi[0] = -1e-6, 1e-6  # midline bones stay on the midline
        sol = least_squares(res, p0, diff_step=1e-3, max_nfev=200, bounds=(lo, hi))
        p = sol.x
        for n in names:
            out[n] = tr(p, B[n][0])
        trs[g] = partial(tr, p)
        after = {k: round(float((-sk.signed(tr(p, x))).min()) * 1000, 1) for k, x in lms}
        before = {k: round(float((-sk.signed(x)).min()) * 1000, 1) for k, x in lms}
        poke = float((sk.signed(tr(p, sub)) > -cov + 0.0005).mean())
        rep[g] = dict(
            move_mm=(p[:3] * 1000).round(1).tolist(),
            scale=(np.degrees(p[3:]) if rot else np.exp(p[3:])).round(3).tolist(),
            before=before,
            after=after,
            target={k: round(targets[k] * 1000, 1) for k, _ in lms},
            poke_share=round(poke, 4),
        )
    return out, rep
