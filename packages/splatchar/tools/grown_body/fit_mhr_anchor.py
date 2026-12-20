"""Fit one MHR body identity per sex to the ANSUR II means (build-time tool).

The grown body starts from MHR's real-scan body shape space (Apache-2.0). For each sex this finds the
identity coefficients whose rest skin, carried onto that sex's average grown skeleton, measures the
survey means: the nine ANSUR girths, chest depth and breadth, hip and waist breadth and buttock depth. A
woman's prior is centred on ``FORM_WOMAN``, the identity of a real female reference body
(``fit_form_reference.py``), so her breasts, waist and hips keep a real woman's form while her sizes go to the
survey; a man's prior keeps his coefficients near the population mean. Women use all 45 components; men the
first 20 (with all 45 the fit drifts towards a female torso).

    python -I tools/grown_body/fit_mhr_anchor.py /path/to/mhr/assets anchors.npz

It also makes each sex's shape regression: the ridge least-squares map from a member's own girth and chest
z-scores (``REG_KEYS``) to the change of identity coefficients from the anchor, from the measures' Jacobian at
the anchor. A member then starts from the real-scan body that best has its own girths (fat and build go where
the scans put them), and the tissue layer only corrects what is left. The result feeds `build_mhr_shape.py`.
"""

from __future__ import annotations

import sys
import time

import numpy as np
from scipy.optimize import least_squares

from splatchar.full_body import grown_skin, mhr_neutral
from splatchar.grown import skeleton as G
from splatchar.grown import tissue as T
from splatchar.grown.creator import Genome
from splatchar.mhr import MHRModel
from splatchar.package import Body

# ANSUR II means and SDs (m) of the extra breadths and depths, per sex (0 woman, 1 man).
EXTRA = {
    0.0: {
        "hipbreadth": (0.3538, 0.0267),
        "buttockdepth": (0.2329, 0.0243),
        "waistbreadth": (0.2999, 0.033),
        "volume": (0.0678, 0.002),
    },
    1.0: {
        "hipbreadth": (0.3457, 0.0242),
        "buttockdepth": (0.2458, 0.0265),
        "waistbreadth": (0.3264, 0.0347),
        "bust": (-0.005, 0.01),
    },
}
SETUP = {0.0: (45, 1.5), 1.0: (20, 0.3)}  # components used, prior weight
# The female reference's identity (fit_form_reference.py on a private sculpt by the owner's friend, used with his
# written permission for building the creator; his meshes are never shipped or exported, only these numbers).
FORM_WOMAN = np.array(
    [
        -2.0467,
        0.9227,
        0.7380,
        -1.9732,
        -2.5000,
        -2.5000,
        -0.0079,
        2.0834,
        -2.5000,
        2.5000,
        -0.4810,
        2.5000,
        2.5000,
        -2.5000,
        -2.2080,
        1.3059,
        0.7159,
        2.5000,
        2.5000,
        -2.5000,
        *[0.0] * 25,
    ]
)  # body only: face and hands at the mean
PRIOR_CENTRE = {0.0: FORM_WOMAN, 1.0: np.zeros(45)}
UP = np.array([0.0, 0.0, 1.0])


def _measures(sk, J, st: float, sex: float) -> dict[str, float]:
    mm = T.measure(sk, J, st, sex)
    z0 = float(sk.points[:, 2].min())
    y = float(J["c_spine1"][1])
    o = np.array([0.0, y, z0 + T._lvl(sex, "chestheight") * st])
    q = T.section(sk, o, UP, ("trunk",))
    q = q[np.linalg.norm(q - o, axis=1) <= 0.45]
    mm["chestdepth"], mm["chestbreadth"] = float(np.ptp(q[:, 1])), float(np.ptp(q[:, 0]))
    best = None
    for dz in np.linspace(-0.06, 0.04, 6):
        o2 = o + np.array([0.0, 0.0, dz])
        q = T.section(sk, o2, UP, ("trunk",))
        q = q[np.linalg.norm(q - o2, axis=1) <= 0.3]
        side = q[(np.abs(q[:, 0]) > 0.04) & (np.abs(q[:, 0]) < 0.13)]
        mid = q[np.abs(q[:, 0]) < 0.015]
        if len(side) and len(mid):
            v = float(side[:, 1].min() - mid[:, 1].min())
            best = v if best is None else min(best, v)
    mm["bust"] = 0.0 if best is None else best
    mm["volume"] = T.mesh_volume(sk.points, sk.faces)
    # the breast's apex height over the floor as a share of stature: ANSUR's chest height is the bustpoint height
    # (women's 1.1716 m of 1.6285 m stature; SD of the share about 0.012)
    p = sk.points
    band = (np.abs(p[:, 0]) > 0.06) & (np.abs(p[:, 0]) < 0.13) & (p[:, 2] > z0 + 0.6 * st) & (p[:, 2] < z0 + 0.8 * st)
    mm["apex_height"] = float((p[band][np.argmin(p[band, 1]), 2] - z0) / st)
    for key, parts, (wide, deep) in (
        ("buttockheight", ("trunk", "thigh_l", "thigh_r"), ("hipbreadth", "buttockdepth")),
        ("waistheightomphalion", ("trunk",), ("waistbreadth", None)),
    ):
        o = np.array([0.0, y, z0 + T._lvl(sex, key) * st])
        q = T.section(sk, o, UP, parts)
        q = q[np.linalg.norm(q - o, axis=1) <= 0.45]
        mm[wide] = float(np.ptp(q[:, 0]))
        if deep:
            mm[deep] = float(np.ptp(q[:, 1]))
    return mm


REG_KEYS = [*T.GIRTHS, "chestdepth", "chestbreadth"]
REG_RIDGE = 0.3  # in z units (swept 0.3-3: 0.3 halves the women's girth miss on the carried body, 0.84 -> 0.45 SD)


def _problem(model: MHRModel, sex: float):
    """The residual function of the identity coefficients (first k) for a sex, and its keys."""
    k, prior = SETUP[sex]
    centre = PRIOR_CENTRE[sex][:k]
    _sk, ref4, _h = mhr_neutral()
    gs = Genome(sex).skeleton()
    J, st = T._joints(gs), float(gs.stature)
    mean, sd = G.mean_sd(sex)
    names = G.measure_names()
    keys = [*T.GIRTHS, "chestdepth", "chestbreadth"]
    idx = [names.index(n) for n in keys]
    ex = EXTRA[sex]
    tgt = np.r_[mean[idx], [v[0] for v in ex.values()]]
    scale = np.r_[sd[idx], [v[1] for v in ex.values()]]
    keys += list(ex)

    def body_at(c):
        idv = np.zeros(45)
        idv[: len(c)] = c
        pts = model.to_package_points(model.rest_vertices(idv), model.ground_lift(None))
        return Body(
            points=pts,
            face_counts=ref4.face_counts,
            face_indices=ref4.face_indices,
            joint_indices=ref4.joint_indices,
            joint_weights=ref4.joint_weights,
        )

    def measured(c):
        sk = T.Skin.from_body(grown_skin(gs, body_at(c)), gs.skeleton.joints)
        return _measures(sk, J, st, sex)

    def residual(c):
        mm = measured(c)
        return np.r_[(np.array([mm[n] for n in keys]) - tgt) / scale, prior * (c - centre)]

    return k, residual, measured, (mean, sd, names)


def fit(model: MHRModel, sex: float) -> np.ndarray:
    k, residual, _m, (_mean, _sd, names) = _problem(model, sex)
    keys = [*T.GIRTHS, "chestdepth", "chestbreadth", *EXTRA[sex]]
    t = time.time()
    r = least_squares(
        residual, np.clip(PRIOR_CENTRE[sex][:k], -2.99, 2.99), diff_step=0.05, max_nfev=80, bounds=(-3, 3)
    )
    print(f"sex {sex}: {time.time() - t:.0f} s, worst |z| {np.abs(r.fun[: len(keys)]).max():.2f}", flush=True)
    out = np.zeros(45)
    out[:k] = r.x
    return out


def regression(model: MHRModel, sex: float, anchor: np.ndarray, step: float = 0.1) -> np.ndarray:
    """(45, len(REG_KEYS)): identity change per member z-score of each REG_KEYS measure (ridge solve)."""
    k, _r, measured, (mean, sd, names) = _problem(model, sex)
    idx = [names.index(n) for n in REG_KEYS]

    def z(c):
        mm = measured(c)
        return (np.array([mm[n] for n in REG_KEYS]) - mean[idx]) / sd[idx]

    z0 = z(anchor)
    jac = np.zeros((len(REG_KEYS), 45))
    for i in range(k):  # men keep to the 20 components their anchor uses (all 45 poke muscle through the back)
        c = anchor.copy()
        c[i] += step
        jac[:, i] = (z(c) - z0) / step
    return np.linalg.solve(jac.T @ jac + REG_RIDGE**2 * np.eye(45), jac.T)


def main(assets: str, out: str, anchors_from: str | None = None) -> None:
    """Fit both anchors (or take them from an earlier ``anchors.npy``/``.npz``) and the regressions."""
    model = MHRModel.load(assets, lod=4)
    if anchors_from:
        a = np.load(anchors_from)
        anchors = a["anchors"] if isinstance(a, np.lib.npyio.NpzFile) else a
    else:
        anchors = np.stack([fit(model, 0.0), fit(model, 1.0)])
    reg = np.stack([regression(model, s, anchors[i]) for i, s in enumerate((0.0, 1.0))])
    np.savez(out, anchors=anchors, reg=reg, reg_keys=np.array(REG_KEYS))


if __name__ == "__main__":
    main(*sys.argv[1:4])
