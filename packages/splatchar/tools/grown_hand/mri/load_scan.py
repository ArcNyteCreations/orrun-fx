# SPDX-License-Identifier: GPL-3.0-or-later
import glob
import sys

import numpy as np
from PIL import Image

d = sys.argv[1]
out = sys.argv[2]
fs = sorted(glob.glob(d + "/*.png"))
vol = np.stack([np.asarray(Image.open(f)) for f in fs]).astype(np.uint16)
print(vol.shape, vol.dtype, vol.min(), vol.max(), "pcts", np.percentile(vol, [50, 90, 99, 99.9]))
np.save(out, vol)


# three mid slices and max projections as a picture
def norm(a):
    a = a.astype(np.float32)
    return np.clip(a / np.percentile(vol, 99.7), 0, 1)


z, y, x = (s // 2 for s in vol.shape)
tiles = [norm(vol[z]), norm(vol[:, y]), norm(vol[:, :, x]), norm(vol.max(0)), norm(vol.max(1)), norm(vol.max(2))]
h = max(t.shape[0] for t in tiles)
row = np.concatenate([np.pad(t, ((0, h - t.shape[0]), (0, 4))) for t in tiles], 1)
Image.fromarray((row * 255).astype(np.uint8)).save(out.replace(".npy", ".png"))
