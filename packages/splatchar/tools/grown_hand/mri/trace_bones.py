# SPDX-License-Identifier: GPL-3.0-or-later
"""SAM 2 video tracking of the five finger rays' bones through axial MRI slices (1 mm steps).
Usage: trace_bones.py vol.npy sd.npy out.npz  (SAM2_WEIGHTS=path to sam2.1_hiera_small.pt)"""

import os
import shutil
import sys
import time

import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor
from scipy import ndimage as ndi

vol = np.load(sys.argv[1], mmap_mode="r")
sd = np.load(sys.argv[2], mmap_mode="r")
out = sys.argv[3]
CFG, W = "configs/sam2.1/sam2.1_hiera_s.yaml", os.environ.get("SAM2_WEIGHTS", "sam2.1_hiera_small.pt")
_i = np.argwhere(np.asarray(sd[::4, ::4, ::4]) < 0) * 4
Z0, Z1, UP, STEP = max(int(_i[:, 2].min()) - 12, 0), min(int(_i[:, 2].max()) + 16, sd.shape[2]), 3, 2
print("crop axis 2:", Z0, Z1, flush=True)
ys = list(range(20, vol.shape[1] - 10, STEP))


def frame(y):
    sl = np.asarray(vol[:, y, Z0:Z1]).astype(np.float32)
    g = (np.clip(sl / 10000.0, 0, 1) ** 0.7 * 255).astype(np.uint8)
    return Image.fromarray(g).convert("RGB").resize((g.shape[1] * UP, g.shape[0] * UP), Image.BICUBIC)


fd = out + ".frames"
shutil.rmtree(fd, ignore_errors=True)
os.makedirs(fd)
for k, y in enumerate(ys):
    frame(y).save(f"{fd}/{k:05d}.jpg", quality=95)
torch.set_num_threads(4)
ip = SAM2ImagePredictor(build_sam2(CFG, W, device="cpu"))


# starting clicks come from the scan itself: slices where four finger cross-sections are separate, and
# slices below them where the thumb is a separate small piece beside the palm
def comps(y):
    m = np.asarray(sd[:, y, Z0:Z1])
    lab, n = ndi.label(m < 0)
    out = []
    for i in range(1, n + 1):
        a = int((lab == i).sum())
        if a < 150:
            continue
        out.append(
            (
                a,
                np.array(ndi.center_of_mass(lab == i)),
                np.unravel_index(np.argmin(np.where(lab == i, m, 1.0)), m.shape),
            )
        )
    return out


table = {k: comps(y) for k, y in enumerate(ys)}
F = [k for k, c in table.items() if len(c) == 4 and all(200 < a < 4000 for a, _, _ in c)]
T = [
    k
    for k, c in table.items()
    if k < min(F) and len(c) == 2 and 300 < min(a for a, _, _ in c) < 4000 and max(a for a, _, _ in c) > 4000
]
cen = np.array([c for _, c, _ in table[F[len(F) // 2]]])
across = int(np.argmax(np.ptp(cen, 0)))
thumb_at = np.mean([min(table[k], key=lambda t: t[0])[1][across] for k in T])
order = ["index", "middle", "ring", "pinky"]
if thumb_at < cen[:, across].mean():
    pass
else:
    order = order[::-1]  # the finger nearest the thumb's side is the index
print(
    "finger slices y",
    ys[F[0]],
    ys[F[-1]],
    "thumb slices y",
    ys[T[0]],
    ys[T[-1]],
    "across axis",
    across,
    "order low to high",
    order,
    flush=True,
)
seeds = {}


def try_seed(ray, k, click):
    ip.set_image(np.asarray(frame(ys[k])))
    mk, sc, _ = ip.predict(
        point_coords=np.array([[click[1] * UP + 1.0, click[0] * UP + 1.0]], np.float32),
        point_labels=np.array([1]),
        multimask_output=True,
    )
    j = int(np.argmin([a.sum() for a in mk]))
    return abs(np.log(max(mk[j].sum() / UP**2, 1) / 280.0)), k, mk[j] > 0


with torch.inference_mode():
    picks = sorted(set(F[int(round(t * (len(F) - 1)))] for t in (0.2, 0.4, 0.6, 0.8)))
    for r_i, ray in enumerate(order):
        cand = []
        for k in picks:
            c = sorted(table[k], key=lambda t: t[1][across])[r_i]
            cand.append(try_seed(ray, k, c[2]))
        cand.sort(key=lambda t: t[0])
        seeds[ray] = [(k, m_) for _, k, m_ in cand[:2]]
        print("seed", ray, [(ys[k], int(m_.sum() / UP**2)) for k, m_ in seeds[ray]], flush=True)
    cand = [
        try_seed("thumb", k, min(table[k], key=lambda t: t[0])[2])
        for k in sorted(set(T[int(round(t * (len(T) - 1)))] for t in (0.3, 0.5, 0.7)))
    ]
    cand.sort(key=lambda t: t[0])
    seeds["thumb"] = [(k, m_) for _, k, m_ in cand[:2]]
    print("seed thumb", [(ys[k], int(m_.sum() / UP**2)) for k, m_ in seeds["thumb"]], flush=True)
pred = build_sam2_video_predictor(CFG, W, device="cpu")
rays = list(seeds)
t = time.time()
shape = (vol.shape[0], Z1 - Z0)
masks = np.zeros((len(rays), len(ys)) + shape, bool)
with torch.inference_mode():
    st = pred.init_state(video_path=fd)
    for oid, r in enumerate(rays):
        for k, m_ in seeds[r]:
            pred.add_new_mask(st, frame_idx=k, obj_id=oid, mask=m_)
    ks = [k for r in rays for k, _ in seeds[r]]
    for rev, start in ((False, min(ks)), (True, max(ks))):
        for f, ids, logits in pred.propagate_in_video(st, start_frame_idx=start, reverse=rev):
            for j, oid in enumerate(ids):
                masks[oid, f] = (logits[j, 0] > 0).numpy()[UP // 2 :: UP, UP // 2 :: UP][: shape[0], : shape[1]]
            if f % 10 == 0:
                print("y", ys[f], "areas", masks[:, f].sum((1, 2)), round(time.time() - t), "s", flush=True)
np.savez_compressed(out, masks=masks, ys=np.array(ys), z0=Z0, rays=np.array(rays))
print("done", round(time.time() - t), "s")
