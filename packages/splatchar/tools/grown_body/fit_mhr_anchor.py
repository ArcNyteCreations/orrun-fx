"""Fit one MHR body identity per sex to the ANSUR II means (build-time tool).

The grown body starts from MHR's real-scan body shape space (Apache-2.0). For each sex this finds the
identity coefficients whose rest skin, carried onto that sex's average grown skeleton, measures the
survey means: the nine ANSUR girths, chest depth and breadth, hip and waist breadth, buttock depth and,
for women, the bust projection (front of the breast ahead of the sternum line). A small prior keeps the
coefficients near the population mean. Women use all 45 components; men the first 20 (with all 45 the
fit drifts towards a female torso).

    python -I tools/grown_body/fit_mhr_anchor.py /path/to/mhr/assets anchors.npy

The result feeds `build_mhr_shape.py`.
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
    0.0: {"hipbreadth": (0.3538, 0.0267), "buttockdepth": (0.2329, 0.0243), "waistbreadth": (0.2999, 0.033),
          "bust": (-0.035, 0.01)},
    1.0: {"hipbreadth": (0.3457, 0.0242), "buttockdepth": (0.2458, 0.0265), "waistbreadth": (0.3264, 0.0347),
          "bust": (-0.005, 0.01)},
}
SETUP = {0.0: (45, 0.15), 1.0: (20, 0.3)}  # components used, prior weight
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
    for key, parts, (wide, deep) in (("buttockheight", ("trunk", "thigh_l", "thigh_r"), ("hipbreadth", "buttockdepth")),
                                     ("waistheightomphalion", ("trunk",), ("waistbreadth", None))):
        o = np.array([0.0, y, z0 + T._lvl(sex, key) * st])
        q = T.section(sk, o, UP, parts)
        q = q[np.linalg.norm(q - o, axis=1) <= 0.45]
        mm[wide] = float(np.ptp(q[:, 0]))
        if deep:
            mm[deep] = float(np.ptp(q[:, 1]))
    return mm


def fit(model: MHRModel, sex: float) -> np.ndarray:
    k, prior = SETUP[sex]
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
        idv[:k] = c
        pts = model.to_package_points(model.rest_vertices(idv), model.ground_lift(None))
        return Body(points=pts, face_counts=ref4.face_counts, face_indices=ref4.face_indices,
                    joint_indices=ref4.joint_indices, joint_weights=ref4.joint_weights)

    def residual(c):
        sk = T.Skin.from_body(grown_skin(gs, body_at(c)), gs.skeleton.joints)
        mm = _measures(sk, J, st, sex)
        return np.r_[(np.array([mm[n] for n in keys]) - tgt) / scale, prior * c]

    t = time.time()
    r = least_squares(residual, np.zeros(k), diff_step=0.05, max_nfev=80, bounds=(-3, 3))
    print(f"sex {sex}: {time.time() - t:.0f} s, worst |z| {np.abs(r.fun[:len(keys)]).max():.2f}", flush=True)
    out = np.zeros(45)
    out[:k] = r.x
    return out


def main(assets: str, out: str) -> None:
    model = MHRModel.load(assets, lod=4)
    np.save(out, np.stack([fit(model, 0.0), fit(model, 1.0)]))


if __name__ == "__main__":
    main(*sys.argv[1:3])
