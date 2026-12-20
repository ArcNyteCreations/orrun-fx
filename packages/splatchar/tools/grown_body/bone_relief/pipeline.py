import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import relief as RL
from fit_bones import fit
from muscle_fit import conform
from PIL import Image
from relief import Smoother, bone_distance, normals, relief
from view import render

which = sys.argv[1]
t0 = time.time()
D = pickle.load(open(f"/tmp/p3/{which}.pkl", "rb"))
P, F, B, M = D["P"], D["F"], D["B"], D["M"]
FIT = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ct_depth_fit.json")))
girth = D["waist"] * 100
tg = {}
for lm, c in FIT.items():
    v = max(c["floor"], c["a"] + c["b"] * girth) / 1000
    tg[lm + "_left"] = tg[lm + "_right"] = tg[lm] = v
N = normals(P, F)
out, rep = fit(B, P, N, tg)
# fat under each skin point: the tissue model's regional pattern, scaled so the belly matches the CT fat at this waist
k = tg["sat_l3"] / max(D["vfat_front"], 1e-4)
fat = np.maximum(D["vfat"] * k, 0.002)
print(
    which,
    "belly fat mm",
    round(tg["sat_l3"] * 1000, 1),
    "scale",
    round(k, 2),
    "fat p10/50/90",
    np.percentile(fat * 1000, [10, 50, 90]).round(1),
)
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
headz = P[:, 2].max() - 0.13 * np.ptp(P[:, 2])  # below the chin: the face has its own phase
M = {n: m for n, m in M.items() if m[0][:, 2].mean() < headz and "hand" not in n.lower()}

db, _l = bone_distance(P, Bf)
fat = np.minimum(
    fat, np.maximum(db - 0.003, 0.002)
)  # over a bone the fat can't be thicker than the tissue the CT measured there (muscle at least 3 mm)
Mf = conform(M, P, N, fat)
print("muscles conformed", round(time.time() - t0))
deep = dict(Bf)
deep.update({"m:" + n: (Mf[n], M[n][1]) for n in M})
sm = Smoother(P, F)
RL.CAP = 0.001  # owner 2026-12-20: subtle detail only
r, d, lab = relief(P, F, deep, None, sm, k=1.0, near=(0.006, 0.014))
r[P[:, 2] > headz] = 0.0
# lumpiness gate: curvature (Laplacian along the normal) away from the bones that sit just under the skin
SHOW = ("clavicle", "manubrium", "sternum", "patella", "ulna", "tibia", "fibula", "vertebra c7", "scapula", "hip bone")
allowed = np.array([any(k in str(lb).lower() for k in SHOW) and not str(lb).startswith("m:") for lb in lab]) & (
    d < 0.014
)
# owner 2026-12-20: subtle only. Relief stays on the bones that sit just under the skin; muscles only shield
w = np.clip(sm(allowed.astype(float), 0.008) * 2.0, 0, 1)
r = sm(r * w, 0.004)
Lc, Mm = sm.Lc, sm.M


def curv(X, NN):
    return np.abs((Lc @ X) / Mm[:, None] * NN).sum(1)


Nq = normals(P + r[:, None] * N, F)
c0 = curv(P, N)
c1 = curv(P + r[:, None] * N, Nq)
body = (P[:, 2] < headz) & ~allowed
print(
    "GATE lumpiness outside bone landmarks: rms curvature ratio",
    round(float(np.sqrt((c1[body] ** 2).mean() / (c0[body] ** 2).mean())), 3),
    "| inside landmarks",
    round(float(np.sqrt((c1[allowed] ** 2).mean() / (c0[allowed] ** 2).mean())), 3),
    "| landmark share",
    round(allowed.mean(), 3),
)
print("relief mm p1 p99", np.percentile(r * 1000, [1, 99]).round(2), round(time.time() - t0))
np.save(f"/tmp/p3/{which}_relief2.npy", r)
Q = P + r[:, None] * N
NQ = normals(Q, F)
views = {"front": ((0, 1, 0), (0, 0, 1)), "side": ((-1, 0, 0), (0, 0, 1)), "back": ((0, -1, 0), (0, 0, 1))}
c = 0.5 * (P.min(0) + P.max(0))
ext = 0.5 * np.ptp(P[:, 2]) * 1.03
Image.fromarray(np.concatenate([render(Q, F, NQ, v, 800, center=c, extent=ext) for v in views.values()], 1)).save(
    f"/tmp/p3/{which}_views2.png"
)
top = P[:, 2].max()
ct = np.array([0, 0, top - 0.45])
rows = [
    np.concatenate(
        [render(P, F, N, views[v], 600, center=ct, extent=0.3), render(Q, F, NQ, views[v], 600, center=ct, extent=0.3)],
        1,
    )
    for v in ("front", "back")
]
Image.fromarray(np.concatenate(rows, 0)).save(f"/tmp/p3/{which}_torso2.png")
pickle.dump({n: v for n, (v, f) in deep.items()}, open(f"/tmp/p3/{which}_deep.pkl", "wb"))
