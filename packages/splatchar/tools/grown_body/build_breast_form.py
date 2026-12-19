"""Build ``data/grown_body_form.npz``: the adult female breast form carried from MakeHuman (CC0) onto the MHR
real-scan base body, sized to the published adult mean volume.

MHR's identity space cannot make a breast of the published size without breaking the other ANSUR gates (it tops
out near 310 cc and flattens the chest), so the form comes from MakeHuman's adult breast targets instead: the
young-adult, average-muscle, average-weight woman's ``maxcup`` target at a weight ``w`` minus her ``mincup``
target (the flat chest) is a smooth displacement field over the breast. It is carried onto MHR's LOD 1 woman by
landmarks: the MakeHuman apex (largest move) lands on MHR's bustpoint (ANSUR chest height, the most forward point
0.07-0.15 stature/1.7 out from the midline), mirrored so both sides match, and faded where the skin turns away
from the front. ``w`` is bisected so the form adds the published adult mean, 407 cc per breast (Avsar et al.
2010: 385 women aged 18-26), to the body's closed volume: MHR's average woman has a flat chest (her bustpoint stands
6.5 mm proud of the sternum), so what the form adds is the breast. LOD 4
takes the move of its closest LOD 1 points. Only adult (young/old) targets are read; never child or baby ones.

    python -I tools/grown_body/build_breast_form.py MAKEHUMAN_DATA_DIR OUT.npz

``MAKEHUMAN_DATA_DIR`` is ``makehuman/data`` of https://github.com/makehumancommunity/makehuman (assets CC0 since
2020, see LICENSE.ASSETS.md there)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

WANT = 0.000407  # m^3 per breast, Avsar et al. 2010 (Aesthet Surg J 30:44), women 18-26
PRE = "female-young-averagemuscle-averageweight-"


def _obj(p: Path) -> tuple[np.ndarray, np.ndarray]:
    v, f, g = [], [], None
    for ln in p.open():
        if ln.startswith("v "):
            v.append([float(x) for x in ln.split()[1:4]])
        elif ln.startswith("g "):
            g = ln.split()[1]
        elif ln.startswith("f ") and g == "body":
            i = [int(t.split("/")[0]) - 1 for t in ln.split()[1:]]
            f += [[i[0], i[k], i[k + 1]] for k in range(1, len(i) - 1)]
    return np.array(v), np.array(f)


def _target(p: Path, n: int) -> np.ndarray:
    d = np.zeros((n, 3))
    for ln in p.open():
        if ln[0] != "#" and ln.strip():
            s = ln.split()
            d[int(s[0])] = [float(x) for x in s[1:4]]
    return d


def _frame(v: np.ndarray) -> np.ndarray:
    """MakeHuman (Y up, faces +Z, decimetres) to the package frame (Z up, faces -Y, metres)."""
    return np.c_[-v[:, 0], -v[:, 2], v[:, 1]] * 0.1


def _normals(p: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.zeros_like(p)
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return -n if np.mean(np.sum(n * (p - p.mean(0)), 1)) < 0 else n


def _smoother(f: np.ndarray, n: int) -> sp.csr_matrix:
    e = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]
    e = np.r_[e, e[:, ::-1]]
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    a.data[:] = 1.0
    return sp.diags(1.0 / np.asarray(a.sum(1)).ravel()) @ a


class MakeHumanBreast:
    def __init__(self, data: Path):
        v, f = _obj(data / "3dobjs/base.obj")
        n = len(v)
        t = data / "targets"
        fem = _target(t / "macrodetails/universal-female-young-averagemuscle-averageweight.target", n)
        for e in ("african", "asian", "caucasian"):
            fem += _target(t / f"macrodetails/{e}-female-young.target", n) / 3.0
        self.used = np.unique(f)
        self.base = _frame(v + fem + _target(t / f"breast/{PRE}mincup-averagefirmness.target", n))[self.used]
        self.cup = _frame(_target(t / f"breast/{PRE}maxcup-averagefirmness.target", n))[self.used]
        self.flat = _frame(_target(t / f"breast/{PRE}mincup-averagefirmness.target", n))[self.used]

    def move(self, w: float, height: float) -> tuple[np.ndarray, np.ndarray]:
        """The breast move at cup weight ``w`` and the flat-chest surface, scaled to ``height``."""
        s = height / np.ptp(self.base[:, 2])
        return (w * self.cup - self.flat) * s, self.base * s


def carry(p: np.ndarray, faces: np.ndarray, mh: MakeHumanBreast, w: float) -> np.ndarray:
    """The breast move on MHR points ``p`` (LOD 1 woman), landmark-aligned per side."""
    h = float(np.ptp(p[:, 2]))
    z0 = float(p[:, 2].min())
    d, q = mh.move(w, h)
    dn = np.linalg.norm(d, axis=1)
    pn = _normals(p, faces)
    front = np.clip(-pn[:, 1] / 0.5, 0.0, 1.0)
    front = front * front * (3.0 - 2.0 * front)
    zc = z0 + 0.7194 * h
    u = np.zeros_like(p)
    left = q[:, 0] > 0.0
    j = np.nonzero(left)[0][np.argmax(dn[left])]
    tree = cKDTree(q[left][:, [0, 2]] - q[j, [0, 2]])
    for sg in (1.0, -1.0):
        x = p[:, 0] * sg
        k = (np.abs(p[:, 2] - zc) < 0.01) & (x > 0.07 * h / 1.7) & (x < 0.15 * h / 1.7)
        apex = p[np.nonzero(k)[0][np.argmin(p[k, 1])]]
        rel = p[:, [0, 2]] - apex[[0, 2]]
        rel[:, 0] *= sg
        dd, ii = tree.query(rel, k=4)
        wt = 1.0 / (dd + 2e-3)
        wt /= wt.sum(1, keepdims=True)
        v = np.einsum("vk,vkd->vd", wt, d[left][ii])
        v[:, 0] *= sg
        u += v * (front * np.exp(-((dd[:, 0] / 0.02) ** 2)) * (x > -0.01))[:, None]
    avg = _smoother(faces, len(p))
    for _ in range(4):
        u = 0.5 * u + 0.5 * (avg @ u)
    return u


def main(data: str, out: str) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from splatchar.grown import tissue as T

    mh = MakeHumanBreast(Path(data))
    m = T.mhr_shape()
    f1 = m["lod1_faces"].astype(np.int64)
    p = T.base_points(0.0, 1, None, form=False)

    def volume(w: float) -> float:
        return (T.mesh_volume(p + carry(p, f1, mh, w), f1) - T.mesh_volume(p, f1)) / 2.0

    lo, hi = 0.2, 1.5
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if volume(mid) < WANT else (lo, mid)
    w = 0.5 * (lo + hi)
    u1 = carry(p, f1, mh, w)
    p4 = T.base_points(0.0, 4, None, form=False)
    dd, ii = cKDTree(p).query(p4, k=3)
    wt = 1.0 / (dd + 1e-3)
    u4 = np.einsum("vk,vkd->vd", wt / wt.sum(1, keepdims=True), u1[ii])
    keep1 = np.nonzero(np.linalg.norm(u1, axis=1) > 1e-5)[0]
    keep4 = np.nonzero(np.linalg.norm(u4, axis=1) > 1e-5)[0]
    np.savez_compressed(out, lod1_index=keep1.astype(np.int32), lod1_move=u1[keep1].astype(np.float32),
                        lod4_index=keep4.astype(np.int32), lod4_move=u4[keep4].astype(np.float32),
                        cup_weight=np.float32(w), volume=np.float32(volume(w)))
    print(f"cup weight {w:.3f}, breast volume {volume(w) * 1e6:.0f} cc (want {WANT * 1e6:.0f}), "
          f"LOD1 points moved {len(keep1)}, LOD4 {len(keep4)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
