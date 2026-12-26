# SPDX-License-Identifier: GPL-3.0-or-later
"""Our terrain presets beside the real places they were made after (the ``like`` of terrain/presets.py), at the same size and in the same
light: left ours, right the US Geological Survey's heights. Prints the slopes of both, and how strongly each leans to the
directions of a grid (terrain/metrics.py).

    python scripts/terrain/preset_sheet.py OUT.jpg [NAME ...] [--colour]
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

SIDE = 560


def shade(h, step, sun=(-0.5, 0.5, 0.6)):
    gy, gx = np.gradient(h, step)
    s = np.asarray(sun) / np.linalg.norm(sun)
    lit = np.clip((s[2] - gx * s[0] - gy * s[1]) / np.sqrt(1 + gx * gx + gy * gy), 0, 1)
    return np.repeat((np.clip(0.12 + 0.85 * lit, 0, 1) * 255).astype(np.uint8)[::-1, :, None], 3, -1)


def main() -> int:
    from PIL import Image, ImageDraw
    from scipy.ndimage import map_coordinates

    from orrunfx.terrain import metrics, places
    from orrunfx.terrain import presets as TP
    from orrunfx.terrain.geotiff import Survey
    from orrunfx.terrain.preview import preview

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("names", nargs="*")
    ap.add_argument("--colour", action="store_true", help="also our land in its colours")
    a = ap.parse_args()
    names = [n for n in a.names or TP.names() if TP.PRESETS[n].get("like")]
    cols = 3 if a.colour else 2
    sheet = Image.new("RGB", (cols * SIDE, len(names) * SIDE))
    draw = ImageDraw.Draw(sheet)
    for i, n in enumerate(names):
        t = TP.preset(n)
        x0, _y0, x1, _y1 = t.extent()
        wide = x1 - x0
        step = wide / (SIDE - 1)
        lo = round(x0 / step)
        R = t.raster(lo, lo, SIDE, SIDE, step, surface=False)
        land = np.where(np.isfinite(R["water"]), R["water"], R["height"])
        whole, _step = Survey.open(places.fetch(*TP.PRESETS[n]["like"], wide)).land(None, wide)
        k = np.arange(SIDE) * (len(whole) - 1) / (SIDE - 1)
        real = map_coordinates(whole, np.meshgrid(k, k, indexing="ij"), order=1)
        for j, h in enumerate((land, real)):
            sheet.paste(Image.fromarray(shade(h, step)), (j * SIDE, i * SIDE))
            gy, gx = np.gradient(h, step)
            slope = np.degrees(np.arctan(np.hypot(gx, gy)))
            print(f"{n:16s} {'ours' if j == 0 else 'real'} relief {np.ptp(h):5.0f} m, slope median {np.median(slope):4.1f}, steepest tenth {np.quantile(slope, 0.9):4.1f}, "
                  f"grid bias {' / '.join(f'{v:.3f}' for v in metrics.direction_bias(h, step))}", flush=True)
        if a.colour:
            sheet.paste(Image.fromarray(preview(t, SIDE).plan[::-1]).resize((SIDE, SIDE)), (2 * SIDE, i * SIDE))
        draw.text((6, i * SIDE + 4), f"{TP.PRESETS[n]['label']}: ours", fill="yellow")
        draw.text((SIDE + 6, i * SIDE + 4), "real place " + ", ".join(map(str, TP.PRESETS[n]["like"])), fill="yellow")
    sheet.save(a.out, quality=88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
