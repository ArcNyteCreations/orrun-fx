# SPDX-License-Identifier: GPL-3.0-or-later
"""A bent scan's skin pulled into the grown skeleton's rest space through its bones, against the same person's
open hand, with each joint's turn from the open hand (rotation vectors in the rest frame).
Usage: pull_back.py joints.npz reg.X.npz reg.rest_sd.npz bones.npz palm.npz skin_sd.npy out.npz [bones_score.npz]
(joints, reg.*: the person's open-hand scan from bone_ends.py and register.py at 0.5 mm; bones, palm: the bent
scan's from fit_bones.py and find_palm.py; skin_sd: the bent scan's skin level set, 0.5 mm voxels, metres;
bones_score: fit_bones.py's scores, so skin on a bone that was not found, or on one further out, counts as unseen)"""

import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation as Rot

from orrunfx.character.core.grown import GrownHand
from orrunfx.character.core.grown.skin_field import POSE_JOINTS, bone_weights

VOX = 0.0005
J = dict(np.load(sys.argv[1]))
X1 = dict(np.load(sys.argv[2]))
ref = np.load(sys.argv[3])
Xk = dict(np.load(sys.argv[4]))
Mp = np.load(sys.argv[5])["M"]
sd = np.load(sys.argv[6], mmap_mode="r")
out = sys.argv[7]
score = dict(np.load(sys.argv[8])) if len(sys.argv) > 8 else {}
FOUND = 0.4  # a bone whose patch correlates less than this with the open hand's was not found

h = GrownHand.grow()
names = list(h.bones)
lo, cell = ref["lo"], float(ref["cell"]) * 2
own = ref["sd"][::2, ::2, ::2].astype(np.float32)

# the scan's size against the grown hand's (the open-hand registration's similarity), so distances are the rest's
A = np.concatenate(
    [np.stack([f.centre - f.axes[0] * f.length, f.centre + f.axes[0] * f.length]) for f in (h.frames[b] for b in J)]
)
Bq = np.concatenate([J[b] for b in J])
ca, cb = A.mean(0), Bq.mean(0)
sv = np.linalg.svd((A - ca).T @ (Bq - cb))[1]
size = float(sv.sum() / ((A - ca) ** 2).sum())

# grown rest -> this scan (metres): the open hand's per-bone map, then the bone's own move (carpals and forearm
# follow the palm)
aff = np.stack([(Xk[b] if b in Xk else Mp) @ X1[b] for b in names])
# bones not found, and the bones further out on the same finger (they were fitted from it)
lost = np.zeros(len(names), bool)
for b in POSE_JOINTS:
    chain, k = [b], h.joint_bone.index(b)
    while h.joint_bone[h.parent[k]] != "palm":
        k = h.parent[k]
        chain.append(h.joint_bone[k])
    lost[names.index(b)] = any(float(score.get(c, 1.0)) < FOUND for c in chain + ["mc_" + b.split("_")[1]])
g = np.argwhere(np.abs(own) < 0.005)
x = lo + g * cell
val = np.empty(len(x), np.float32)
inside = np.empty(len(x), bool)
vol = np.asarray(sd, np.float32)
for i in range(0, len(x), 200_000):
    xs = x[i : i + 200_000]
    wk = bone_weights(h, xs)
    m = np.einsum("nk,kij->nij", wk, aff[:, :3, :])
    q = (np.einsum("nij,nj->ni", m[:, :, :3], xs) + m[:, :, 3]) / VOX
    val[i : i + 200_000] = ndi.map_coordinates(vol, q.T, order=1, mode="nearest") / size
    inside[i : i + 200_000] = ~((q < 1) | (q > np.array(sd.shape) - 2)).any(1) & (wk[:, lost].sum(1) < 0.2)
change = np.full(own.shape, np.nan, np.float32)
change[tuple(g[inside].T)] = val[inside] - own[tuple(g[inside].T)]

# each joint's turn from the open hand, in the rest frame (a mirrored scan's turns mirror with it)
turns = {}
for b in POSE_JOINTS:
    a = h.joint_bone[h.parent[h.joint_bone.index(b)]]
    ra = Mp[:3, :3] if a == "palm" else Xk[a][:3, :3]
    u, _s, vt = np.linalg.svd(X1[b][:3, :3])
    q = u @ vt
    turns[b] = np.linalg.det(q) * q.T @ Rot.from_matrix(ra.T @ Xk[b][:3, :3]).as_rotvec()
np.savez_compressed(
    out,
    change=change.astype(np.float16),
    own=own.astype(np.float16),
    lo=lo,
    cell=cell,
    **{"turn_" + b: v for b, v in turns.items()},
)
d = change[np.abs(own) < 0.0007]
ok = np.isfinite(d)
print(
    "skin against the open hand's, at its surface, mm: median",
    round(float(np.median(np.abs(d[ok]))) * 1e3, 2),
    "p90",
    round(float(np.percentile(np.abs(d[ok]), 90)) * 1e3, 2),
    "| seen",
    round(float(ok.mean()), 2),
    "| bones lost",
    [n for n, bad in zip(names, lost, strict=True) if bad],
)
