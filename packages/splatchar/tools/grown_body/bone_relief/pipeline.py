import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from fit_bones import fit
from PIL import Image
from relief import Smoother, normals, relief
from view import render

which = sys.argv[1]
k = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
D = pickle.load(open(f"/tmp/p3/{which}.pkl", "rb"))
P, F, B = D["P"], D["F"], D["B"]
FIT = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ct_depth_fit.json")))
girth = D["waist"] * 100
tg = {}
for lm, c in FIT.items():
    v = max(c["floor"], c["a"] + c["b"] * girth) / 1000
    for side in ("_left", "_right"):
        tg[lm + side] = v
    tg[lm] = v
tg["presternal_median"] = tg["presternal"]
N = normals(P, F)
out, rep = fit(B, P, N, tg)
for g, r in rep.items():
    print(g, r if isinstance(r, str) else {x: r[x] for x in ("move_mm", "after", "target", "poke_share")})
SKIP = (
    "skull",
    "frontal",
    "parietal",
    "occipital",
    "temporal",
    "zygomatic",
    "maxilla",
    "nasal bone",
    "mandible",
    "of hand",
    "metacarpal",
)
Bf = {n: (out[n], f) for n, (v, f) in B.items() if not any(s in n.lower() for s in SKIP)}
sm = Smoother(P, F)
r, d, lab = relief(P, F, Bf, None, sm, k=k, near=(0.006, 0.014))
print("relief mm p1 p99 max", np.percentile(r * 1000, [1, 99]).round(2), round(float(np.abs(r).max() * 1000), 1))
Q = P + r[:, None] * N
NQ = normals(Q, F)
np.save(f"/tmp/p3/{which}_relief.npy", r)
views = {"front": ((0, 1, 0), (0, 0, 1)), "side": ((-1, 0, 0), (0, 0, 1)), "back": ((0, -1, 0), (0, 0, 1))}
c = 0.5 * (P.min(0) + P.max(0))
ext = 0.5 * np.ptp(P[:, 2]) * 1.03
imgs = [render(Q, F, NQ, v, 800, center=c, extent=ext) for v in views.values()]
Image.fromarray(np.concatenate(imgs, 1)).save(f"/tmp/p3/{which}_views.png")
top = P[:, 2].max()
ct = np.array([0, 0, top - 0.40])
rows = []
for v in ("front", "back"):
    rows.append(
        np.concatenate(
            [
                render(P, F, N, views[v], 700, center=ct, extent=0.25),
                render(Q, F, NQ, views[v], 700, center=ct, extent=0.25),
            ],
            1,
        )
    )
Image.fromarray(np.concatenate(rows, 0)).save(f"/tmp/p3/{which}_torso.png")
cl = np.array([0.1 * (1 if True else -1), 0, top - 1.2])
Image.fromarray(
    np.concatenate(
        [
            render(P, F, N, views["front"], 600, center=cl, extent=0.2),
            render(Q, F, NQ, views["front"], 600, center=cl, extent=0.2),
        ],
        1,
    )
).save(f"/tmp/p3/{which}_knee.png")
