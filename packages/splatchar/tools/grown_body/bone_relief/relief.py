import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree


def normals(P, F):
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    return N / np.linalg.norm(N, axis=1, keepdims=True)


def cotan(P, F):
    sp.coo_matrix((len(P), len(P)))
    rows = []
    cols = []
    W = []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        a, b, c = P[F[:, i]], P[F[:, j]], P[F[:, k]]
        u, v = a - c, b - c
        cot = (u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12)
        rows += [F[:, i], F[:, j]]
        cols += [F[:, j], F[:, i]]
        W += [0.5 * cot, 0.5 * cot]
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    W = np.clip(np.concatenate(W), 0, None)
    A = sp.csr_matrix((W, (rows, cols)), shape=(len(P),) * 2)
    Lc = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    area = np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1) / 6
    M = np.zeros(len(P))
    for k in range(3):
        np.add.at(M, F[:, k], area)
    return Lc.tocsc(), M


class Smoother:
    """Gaussian-like smoothing on the surface: one implicit heat step, t = sigma^2/2."""

    def __init__(s, P, F):
        s.Lc, s.M = cotan(P, F)
        s.cache = {}

    def __call__(s, f, sigma):
        if sigma not in s.cache:
            s.cache[sigma] = factorized((sp.diags(s.M) + 0.5 * sigma**2 * s.Lc).tocsc())
        return s.cache[sigma](s.M * f)


def bone_distance(P, B, names=None, soft=0.003, k=48):
    """Distance to the union of the bone surfaces, blended (soft minimum over the k nearest bone points, scale
    `soft`) so the field has no creases where two bones' nearest regions meet."""
    # the bone SURFACE, sampled at about 1 mm (its vertices alone are sparse on long flat stretches: beads)
    pts, lab = [], []
    rng = np.random.default_rng(0)
    for n, (v, f) in B.items():
        if names is not None and n not in names:
            continue
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        ar = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        m = max(len(v), int(ar.sum() / 1e-6))
        t = rng.choice(len(f), m, p=ar / ar.sum())
        u, w = rng.random((2, m))
        fl = u + w > 1
        u[fl], w[fl] = 1 - u[fl], 1 - w[fl]
        pts.append(np.vstack([v, a[t] + u[:, None] * (b[t] - a[t]) + w[:, None] * (c[t] - a[t])]))
        lab += [n] * (len(v) + m)
    pts = np.vstack(pts)
    lab = np.array(lab)
    d, kk = cKDTree(pts).query(P, k)
    dm = d[:, 0]
    ds = dm - soft * np.log(np.exp(-(d - dm[:, None]) / soft).sum(1))
    return ds, lab[kk[:, 0]]


CAP = 0.003


def relief(P, F, B, t, sm, k=0.5, s_lo=0.002, s_hi=0.020, near=(0.030, 0.060), levels=(0.004, 0.008, 0.016, 0.032)):
    """Skin relief from the real bone surfaces: the bone's offset shape (-distance), low-passed by the soft tissue
    over it (sigma = k*t, thicker tissue smooths more) minus its 2 cm trend; only where bone is near."""
    d, lab = bone_distance(P, B)
    f = -d
    if t is None:
        t = sm(d, 0.004)  # the tissue over the bone here (bones sit at measured depths)
    sig = np.clip(k * t, levels[0], levels[-1])
    sm_l = [sm(f, s) for s in levels]
    lo = np.zeros_like(f)
    li = np.interp(sig, levels, np.arange(len(levels)))
    for i in range(len(levels)):
        w = np.clip(1 - np.abs(li - i), 0, None)
        lo += w * sm_l[i]
    hi = sm(f, s_hi)
    r = lo - hi
    w = np.clip((near[1] - d) / (near[1] - near[0]), 0, 1)
    w = w * w * (3 - 2 * w)
    out = sm(r * w, s_lo)
    return CAP * np.tanh(out / CAP), d, lab  # skin is compliant: a point of bone lifts it a few mm at most
