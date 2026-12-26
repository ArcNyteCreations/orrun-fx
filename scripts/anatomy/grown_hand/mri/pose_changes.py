# SPDX-License-Identifier: GPL-3.0-or-later
"""The skin's change with pose, learned per joint from every bent scan: at each rest point near the skin, the
level set's change in a bent scan (against the same person's open hand) is explained by the nearby joints' turns,
    change(x) = sum over joints j near x of  a_j(x) (1 - cos flex_j) + b_j(x) sin flex_j + c_j(x) sideways_j
(``orrunfx.character.core.grown.skin_field.turn_features``), fitted over all scans with a ridge and with outliers (skin pressed
on skin has no surface of its own) weighted down. The result goes into the skin field file as ``pose``.
Usage: pose_changes.py field.npz out.npz rest1.npz rest2.npz ... [--hold NAME]
(rest files from pull_back.py; ``--hold``: a rest file's stem left out of the fit, its error printed)"""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from orrunfx.character.core.grown import GrownHand
from orrunfx.character.core.grown.skin_field import POSE_JOINTS, bone_weights, turn_features

BAND = 0.003  # the fit runs this close to each person's open-hand skin (m)
CLIP = 0.006  # changes beyond this are contact or a missed bone, not skin
SMOOTH = 0.001  # the coefficient fields are smoothed, per-voxel fits being noisy (m)
SHIP = 2  # stored every 2 mm
UNIT = 5e-5  # stored as int8 multiples of this (m)

args = sys.argv[1:]
hold = ""
if "--hold" in args:
    k = args.index("--hold")
    hold = args[k + 1]
    del args[k : k + 2]
field_path, out, files = args[0], args[1], sorted(args[2:])
h = GrownHand.grow()
names = list(h.bones)
nf = 3 * len(POSE_JOINTS)

tags, changes, nears, phi = [], [], [], []
for f in files:
    d = np.load(f)
    lo, cell = d["lo"], float(d["cell"])
    tags.append(Path(f).stem)
    changes.append(d["change"])
    nears.append(np.abs(d["own"].astype(np.float32)) < BAND)
    phi.append(turn_features(h, {b: d["turn_" + b] for b in POSE_JOINTS}))
phi = np.array(phi, np.float32)
train = np.array([t != hold for t in tags])
print("scans", len(tags), "fitted on", int(train.sum()), flush=True)

band = np.any(nears, axis=0)
g = np.argwhere(band)
x = lo + g * cell
# where each joint acts: rest points whose smooth bone weight for the joint's bone or its parent is noticeable
wb = np.concatenate([bone_weights(h, x[i : i + 200_000]) for i in range(0, len(x), 200_000)])
act = np.empty((len(x), len(POSE_JOINTS)), np.float32)
for j, b in enumerate(POSE_JOINTS):
    a = h.joint_bone[h.parent[h.joint_bone.index(b)]]
    w = wb[:, names.index(b)] + (0.0 if a == "palm" else wb[:, names.index(a)])
    act[:, j] = np.clip(w / 0.25, 0.0, 1.0)
act3 = np.repeat(act, 3, 1)
y_all = np.stack([c[tuple(g.T)].astype(np.float32) for c in changes], 1)  # (N, scans), nan where unseen
seen = np.isfinite(y_all) & np.stack([n[tuple(g.T)] for n in nears], 1)
y_all = np.nan_to_num(np.clip(y_all, -CLIP, CLIP))
coef = np.zeros((len(g), nf), np.float32)
eye = np.eye(nf, dtype=np.float32)[None]
for i in range(0, len(g), 20_000):
    sl = slice(i, i + 20_000)
    a = act3[sl][:, None, :] * phi[None]  # (n, scans, nf)
    y = y_all[sl]
    ok = (seen[sl] & train[None]).astype(np.float32)
    w = ok
    for _ in range(3):
        ata = np.einsum("nsf,ns,nsg->nfg", a, w, a) + 0.02 * eye * (1.0 + 0.01 * w.sum(1)[:, None, None])
        c = np.linalg.solve(ata, np.einsum("nsf,ns,ns->nf", a, w, y)[..., None])[..., 0]
        r = y - np.einsum("nsf,nf->ns", a, c)
        w = ok / (1.0 + (r / 0.0015) ** 2)
    coef[sl] = c * act3[sl]

pred = coef @ phi.T
for k, tag in enumerate(tags):
    m = seen[:, k]
    e0, e1 = np.abs(y_all[m, k]), np.abs(y_all[m, k] - pred[m, k])
    print(
        tag,
        "HELD OUT" if tag == hold else "",
        "skin error mm without pose changes: median",
        round(float(np.median(e0)) * 1e3, 2),
        "p90",
        round(float(np.percentile(e0, 90)) * 1e3, 2),
        "| with: median",
        round(float(np.median(e1)) * 1e3, 2),
        "p90",
        round(float(np.percentile(e1, 90)) * 1e3, 2),
    )

# onto the stored grid: smoothed inside the fitted band (normalised, so the band's edge does not fade the values)
shape = band.shape
wsum = np.maximum(ndi.gaussian_filter(band.astype(np.float32), SMOOTH / cell), 1e-3)
pose = np.zeros(tuple(-(-n // SHIP) for n in shape) + (nf,), np.int8)
vol = np.zeros(shape, np.float32)
for f in range(nf):
    vol[:] = 0.0
    vol[tuple(g.T)] = coef[:, f]
    sm = ndi.gaussian_filter(vol, SMOOTH / cell) / wsum
    pose[..., f] = np.clip(np.round(sm[::SHIP, ::SHIP, ::SHIP] / UNIT), -127, 127)
d = dict(np.load(field_path))
d.update(pose=pose, pose_lo=lo, pose_cell=cell * SHIP, pose_unit=UNIT)
np.savez_compressed(out, **d)
print("wrote", out, "pose grid", pose.shape, round(Path(out).stat().st_size / 1e6, 2), "MB")
