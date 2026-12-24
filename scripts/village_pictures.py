# SPDX-License-Identifier: GPL-3.0-or-later
"""The surface pictures the village's looks use (src/orrunfx/village/pictures), made again from Poly Haven's CC0 scans.

Each file is a scan's colour, brought to an even grey, with its height as alpha. Shipping them small keeps a village the same on every
computer and lets it be built with no network. ``python scripts/village_pictures.py``"""

from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "src" / "orrunfx" / "village" / "pictures"
SCANS = {"rock": ("rock_boulder_dry", 1024), "wood": ("rough_wood", 1280), "thatch": ("thatch_roof_angled", 768), "plaster": ("beige_wall_001", 1024),
         "slate": ("slate_floor_02", 768), "soil": ("brown_mud_leaves_01", 1024), "bark": ("tree_bark_03", 768), "grain": ("rock_surface", 768)}  # fmt: skip
GREY = 0.4


def get(url: str) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "asset-fetch/1.0"}), timeout=120).read()


def one(name: str) -> int:
    asset, size = SCANS[name]
    files = json.loads(get(f"https://api.polyhaven.com/files/{asset}"))
    colour, height = (Image.open(io.BytesIO(get(files[k]["2k"]["jpg"]["url"]))).resize((size, size), Image.LANCZOS) for k in ("Diffuse", "Displacement"))
    c = (np.asarray(colour.convert("RGB"), np.float32) / 255) ** 2.2
    c = np.clip(c * (GREY / c.mean((0, 1))), 0, 1) ** (1 / 2.2)
    h = np.asarray(height.convert("F"), np.float32)
    lo, hi = np.percentile(h, (0.5, 99.5))
    rgba = np.concatenate([c, np.clip((h - lo) / (hi - lo), 0, 1)[..., None]], -1)
    f = OUT / f"{name}.webp"
    Image.fromarray((rgba * 255 + 0.5).astype(np.uint8), "RGBA").save(f, quality=70, alpha_quality=60, method=6, exact=True)
    return f.stat().st_size


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for n in SCANS:
        print(n, one(n) // 1024, "KB")
