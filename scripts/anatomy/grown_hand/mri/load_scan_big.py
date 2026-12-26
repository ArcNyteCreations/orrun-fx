# SPDX-License-Identifier: GPL-3.0-or-later
"""Load a 1674x1644 8-bit palm-plane scan (0.1557 mm pixels = 256 mm / 1644, 0.5 mm slices; pixel size
calibrated 2026-12-15 from finger cross-section shape against subjects 1-2) as a 0.5 mm volume scaled to the
16-bit scans' range. Usage: load_big.py dir out.npy"""

import glob
import sys

import numpy as np
from PIL import Image

fs = sorted(glob.glob(sys.argv[1] + "/*.png"))
P = 256.0 / 1644.0
im0 = Image.open(fs[0])
w, h = round(im0.size[0] * P / 0.5), round(im0.size[1] * P / 0.5)
vol = np.zeros((len(fs), h, w), np.float32)
for i, f in enumerate(fs):
    vol[i] = np.asarray(Image.open(f).resize((w, h), Image.LANCZOS), np.float32)
tissue = vol[::2, ::2, ::2]
med = float(np.median(tissue[tissue > 28]))
vol = np.clip(vol * (4200.0 / med), 0, 65535).astype(np.uint16)
np.save(sys.argv[2], vol)
print(vol.shape, "tissue median before scaling", med)
