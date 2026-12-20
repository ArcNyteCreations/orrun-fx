import json as _j
import pickle
import sys

import numpy as np
from orrunfx.character.grown_body import grown_source
from scipy.spatial import cKDTree

from splatchar.grown import creator as C
from splatchar.grown import tissue as T

which = sys.argv[1]
if which == "woman":
    g = C.default_genome(0.0)
elif which == "man":
    g = C.default_genome(1.0)
else:  # lean / heavy: the population member (seeded draws) with the smallest / largest waist z
    sx = 1.0 if which == "lean" else 0.0
    draws = sorted((C.random_genome(seed, sx).skeleton().measures["waistcircumference"], seed) for seed in range(60))
    # lean: the 10th percentile of 60 draws (the very slimmest draw's skin cuts through its own spine: see report)
    g = C.random_genome(draws[6][1] if which == "lean" else draws[-1][1], sx)
src, gb, shapes = grown_source(g)
gs = g.skeleton()
s = src.surface
d = np.load("/tmp/p3/bones.npz")
B = {}
for i, (n, j) in enumerate(zip(d["names"], d["joints"], strict=False)):
    v = d["verts"][d["vert_offsets"][i] : d["vert_offsets"][i + 1]].astype(float)
    k = gs.skeleton.index(str(j))
    bw = gs.skeleton.bind[k]
    B[str(n)] = (
        gs.points(k, v) @ bw[:3, :3].T + bw[:3, 3],
        d["faces"][d["face_offsets"][i] : d["face_offsets"][i + 1]],
    )
# muscles: rest world points carried like the skin (weights of the nearest reference skin point)
mj = _j.load(open("packages/splatchar/src/splatchar/data/mhr_neutral.json"))
RP = np.array(mj["points"])
ji = np.array(mj["joint_indices"]).reshape(len(RP), -1)
jw = np.array(mj["joint_weights"]).reshape(len(RP), -1)
mz = np.load("/tmp/p3/muscles.npz")
MV = mz["verts"].astype(float)
_d, kk = cKDTree(RP).query(MV)
t0 = gs.reference.bind[:, :3, 3]
t1 = gs.skeleton.bind[:, :3, 3]
CV = np.zeros_like(MV)
for c in range(ji.shape[1]):
    j = ji[kk, c]
    CV += jw[kk, c : c + 1] * (t1[j] + np.einsum("nij,nj->ni", gs.scales[j], MV - t0[j]))
CV /= np.maximum(jw[kk].sum(1, keepdims=True), 1e-12)
M = {
    str(n): (
        CV[mz["vert_offsets"][i] : mz["vert_offsets"][i + 1]],
        mz["faces"][mz["face_offsets"][i] : mz["face_offsets"][i + 1]],
    )
    for i, n in enumerate(mz["names"])
}

fat = T.fat_thickness(g.sex, T.fat_level(g.sex, gs.measures))
sk4, J4 = T.carried_skin(gs)
Rg = T.regions(sk4, J4, float(gs.stature), g.sex)
vf4 = T.vertex_fat(sk4, Rg, fat)
_d, k4 = cKDTree(sk4.points).query(np.asarray(s.points))
vfat = vf4[k4]
vfat_front = fat["waistdepth"]
print(which, "sex", g.sex, "waist", round(gs.measures["waistcircumference"], 3), "stature", round(float(gs.stature), 3))
pickle.dump(
    dict(
        P=np.asarray(s.points),
        F=np.asarray(s.faces),
        B=B,
        M=M,
        fat=fat,
        vfat=vfat,
        vfat_front=vfat_front,
        sex=g.sex,
        waist=gs.measures["waistcircumference"],
    ),
    open(f"/tmp/p3/{which}.pkl", "wb"),
)
