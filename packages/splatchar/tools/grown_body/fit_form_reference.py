"""Fit MHR's identity to a reference body's rest form (build-time tool; the reference never ships).

The woman's anchor keeps the form of a real female reference: her waist, hips and breasts are where the
real-scan shape space puts them for that body, not shapes added on top. This tool reads the reference as a
dense signed distance grid (``.npz`` with ``sdf`` in cm, ``origin`` in voxels, ``voxel`` in cm, Y up, facing
+Z, as an OpenVDB level set copied to a dense array), poses MHR's rest body to it (root, arms and legs from
the wrists and ankles), then fits pose and the 45 identity coefficients to the surface. It prints the
coefficients for ``fit_mhr_anchor.FORM_WOMAN``. Only those numbers are kept: the reference's files stay
private (they may not be shipped or exported).

    python -I tools/grown_body/fit_form_reference.py /path/to/mhr/assets reference.npz
"""

from __future__ import annotations

import sys

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from splatchar.mhr import MHRModel

BOUND = 2.5  # identity coefficients stay inside the scan space's spread
BODY = 20  # MHR's first 20 identity components shape the body; 20-39 the head and face, 40-44 the hands
ARMS_LEGS = (
    "root_tx",
    "root_ty",
    "root_tz",
    "l_uparm_ry",
    "r_uparm_ry",
    "l_uparm_rz",
    "r_uparm_rz",
    "l_uparm_twist",
    "r_uparm_twist",
    "l_elbow_bend",
    "r_elbow_bend",
    "l_upleg_ry",
    "r_upleg_ry",
    "l_upleg_rz",
    "r_upleg_rz",
    "l_clavicle_rz",
    "r_clavicle_rz",
)


def reference(path: str):
    """The reference's signed distance (cm, exact Euclidean from its inside) and a sample of its surface."""
    z = np.load(path)
    vox, o = float(z["voxel"]), np.asarray(z["origin"])
    inside = ndimage.binary_fill_holes(z["sdf"] < 0)
    sdf = (ndimage.distance_transform_edt(~inside) - ndimage.distance_transform_edt(inside)) * vox
    surf = (np.argwhere(inside & ~ndimage.binary_erosion(inside)) + o) * vox
    hi = np.array(sdf.shape) - 1

    def at(p):
        g = p / vox - o
        gc = np.clip(g, 0, hi)  # outside the grid: plus the distance to it
        return ndimage.map_coordinates(sdf, gc.T, order=1, mode="nearest") + np.linalg.norm(g - gc, axis=1) * vox

    return at, surf


def fit(assets: str, ref: str) -> np.ndarray:
    m = MHRModel.load(assets, lod=4)
    names, joints = m.parameter_names, m.joint_names
    at, surf = reference(ref)
    sample = surf[np.random.default_rng(0).choice(len(surf), min(6000, len(surf)), replace=False)]
    hand_j = [
        i for i, j in enumerate(joints) if any(k in j for k in ("thumb", "index", "middle", "ring", "pinky", "wrist"))
    ]
    hand = (m.skin_weights * np.isin(m.skin_indices, hand_j)).sum(1) > 0.5
    w = np.where(hand, 0.3, 1.0)
    sel = np.array([names.index(k) for k in ARMS_LEGS])
    mp = np.zeros(204)
    mp[names.index("l_uparm_ry")] = mp[names.index("r_uparm_ry")] = -0.6
    rest0 = m.rest_vertices()
    mp[[0, 2]] = surf[:, [0, 2]].mean(0) - rest0[:, [0, 2]].mean(0)
    # 1: arms and legs to the reference's wrists and ankles, height to its top
    band = surf[(surf[:, 1] > 78) & (surf[:, 1] < 92)]
    cx = surf[:, 0].mean()
    ank = surf[(surf[:, 1] > 7) & (surf[:, 1] < 10)]
    tgt = {"l_wrist": band[np.argmax(band[:, 0])], "r_wrist": band[np.argmin(band[:, 0])]}
    anl, anr = ank[ank[:, 0] > cx].mean(0), ank[ank[:, 0] < cx].mean(0)
    jl, jr = joints.index("l_wrist"), joints.index("r_wrist")
    jal, jar = joints.index("l_talocrural"), joints.index("r_talocrural")
    top = surf[:, 1].max()

    def landmarks(z):
        p = mp.copy()
        p[sel] = z
        st = m.skeleton_state(p)
        v = m.skin(st, rest0)
        return np.r_[
            st[jl, :3] - tgt["l_wrist"],
            st[jr, :3] - tgt["r_wrist"],
            (st[jal, :3] - anl)[[0, 2]],
            (st[jar, :3] - anr)[[0, 2]],
            v[:, 1].max() - top,
            0.3 * z[3:],
        ]

    mp[sel] = least_squares(landmarks, mp[sel], max_nfev=200).x
    pose0 = mp.copy()

    # 2: pose (near step 1) and identity to the surface: its distance at our points, ours at its points
    def residual(z, idv_on):
        p = pose0.copy()
        p[sel] = z[: len(sel)]
        c = np.r_[z[len(sel) :], np.zeros(45 - BODY)] if idv_on else np.zeros(45)
        v = m.posed_vertices(c, p)
        d, _ = cKDTree(v).query(sample)
        return np.r_[at(v) * w, 0.5 * d, (p - pose0)[sel][3:], 0.5 * c]

    z = least_squares(
        lambda z: residual(z, False), pose0[sel], loss="soft_l1", max_nfev=40, x_scale="jac", diff_step=1e-3
    ).x
    lb = np.r_[np.full(len(sel), -np.inf), np.full(BODY, -BOUND)]
    z0 = np.r_[z, np.zeros(BODY)]
    z = least_squares(
        lambda z: residual(z, True), z0, bounds=(lb, -lb), loss="soft_l1", max_nfev=60, x_scale="jac", diff_step=1e-3
    ).x
    c = np.r_[z[len(sel) :], np.zeros(45 - BODY)]
    v = m.posed_vertices(c, _put(pose0, sel, z[: len(sel)]))
    print(f"rms gap {np.sqrt(np.mean(at(v)[~hand] ** 2)) * 10:.1f} mm", file=sys.stderr)
    return c


def _put(p, sel, z):
    out = p.copy()
    out[sel] = z
    return out


if __name__ == "__main__":
    print("[" + ", ".join(f"{v:.4f}" for v in fit(sys.argv[1], sys.argv[2])) + "]")
