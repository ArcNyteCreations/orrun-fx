# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure real landscapes for the terrain gates (docs/plans/terrain.md, acceptance 4).

Fetches 2 x 2 zoom-12 tiles (about 27-31 m a pixel) of the AWS open terrain tiles (terrarium PNGs: SRTM,
GMTED, NED and others, assembled by Mapzen; free use with attribution, see
https://github.com/tilezen/joerd/blob/master/docs/attribution.md) for a few named regions, computes
``orrunfx.terrain.metrics.stats`` on each and writes ``tests/terrain/dem_stats.json``. Run by hand; the tests
read only the JSON (no download at test time).

    PYTHONPATH=src python scripts/terrain/dem_stats.py
"""

from __future__ import annotations

import io
import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from orrunfx.terrain.metrics import stats

URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
Z = 12
REGIONS = {
    "alpine": {"where": "Bernese Alps, Switzerland", "lat": 46.52, "lon": 7.98},
    "rockies": {"where": "Sawatch Range, Colorado", "lat": 39.10, "lon": -106.42},
    "hills": {"where": "Appalachian Plateau, West Virginia", "lat": 38.40, "lon": -81.30},
    "canyon": {"where": "Grand Canyon, Arizona", "lat": 36.10, "lon": -112.10},
}


def tile_xy(lat: float, lon: float, z: int) -> tuple[int, int]:
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)
    return x, y


def fetch(x: int, y: int) -> np.ndarray:
    with urllib.request.urlopen(URL.format(z=Z, x=x, y=y), timeout=60) as r:
        a = np.asarray(Image.open(io.BytesIO(r.read())).convert("RGB"), np.float64)
    return a[..., 0] * 256.0 + a[..., 1] + a[..., 2] / 256.0 - 32768.0


def main() -> int:
    out = {"source": URL, "zoom": Z, "attribution": "AWS Terrain Tiles (Mapzen/Tilezen): SRTM, GMTED2010, NED, "
           "ETOPO1 and others; https://github.com/tilezen/joerd/blob/master/docs/attribution.md", "regions": {}}
    for name, r in REGIONS.items():
        x, y = tile_xy(r["lat"], r["lon"], Z)
        tiles = [[fetch(x + i, y + j) for i in (0, 1)] for j in (0, 1)]
        h = np.block(tiles)[::-1]  # row 0 = south
        dx = 40075016.686 * math.cos(math.radians(r["lat"])) / (2 ** Z) / 256.0
        s = stats(h, dx)
        out["regions"][name] = dict(r, tiles=[[Z, x, y], [Z, x + 1, y + 1]], cell_m=round(dx, 2),
                                    **{k: round(v, 4) for k, v in s.items()})
        print(name, out["regions"][name])
    p = Path(__file__).resolve().parents[2] / "tests" / "terrain" / "dem_stats.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
