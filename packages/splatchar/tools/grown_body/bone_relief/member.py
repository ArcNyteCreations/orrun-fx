import pickle
import sys

import numpy as np
from orrunfx.character.grown_body import grown_source

from splatchar.grown import creator as C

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
print(which, "sex", g.sex, "waist", round(gs.measures["waistcircumference"], 3), "stature", round(float(gs.stature), 3))
pickle.dump(
    dict(P=np.asarray(s.points), F=np.asarray(s.faces), B=B, sex=g.sex, waist=gs.measures["waistcircumference"]),
    open(f"/tmp/p3/{which}.pkl", "wb"),
)
