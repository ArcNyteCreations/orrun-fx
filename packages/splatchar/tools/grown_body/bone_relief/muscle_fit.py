"""Place each superficial muscle under the member's fat: its outer side at the fat depth (smooth shift, so the
muscle keeps its own shape), and nothing of it closer to the skin than the fat allows."""

import numpy as np
from scipy.spatial import cKDTree


def conform(M, P, N, fat, outer=0.025, reach=0.03, skin=0.0015):
    T = cKDTree(P)
    out = {}
    # superficial muscles: the nearest muscle for some skin; only these are pulled out to the fat (deeper ones
    # under them are only kept from poking)
    allv = np.vstack([v for v, f in M.values()])
    lab = np.concatenate([[n] * len(v) for n, (v, f) in M.items()])
    _d, kk = cKDTree(allv).query(P)
    top = set(lab[kk][_d < 0.05])
    for n, (v, _f) in M.items():
        d, k = T.query(v)
        s = ((v - P[k]) * N[k]).sum(1)  # >0 outside the skin
        cov = fat[k] + skin
        e = s + cov  # >0: too close to the skin (or out); <0: deeper than the fat
        if n not in top:
            e = np.maximum(e, 0)
        o = -s < cov + outer  # the muscle's side that faces the skin
        if not o.any():
            out[n] = v
            continue
        # smooth shift from the outer side's misfit (reach), so the muscle keeps its own form
        to = cKDTree(v[o])
        nb = to.query_ball_point(v, reach)
        sh = np.array([np.mean(e[o][i]) if len(i) else 0.0 for i in nb])
        w = np.array([len(i) for i in nb]) > 0
        nrm = N[k]
        v2 = v - (sh * w)[:, None] * nrm
        # what still pokes into the fat: pushed in locally
        d2, k2 = T.query(v2)
        s2 = ((v2 - P[k2]) * N[k2]).sum(1)
        e2 = np.maximum(s2 + fat[k2] + skin, 0)
        out[n] = v2 - e2[:, None] * N[k2]
    return out
