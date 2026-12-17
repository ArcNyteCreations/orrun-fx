"""Scratch (film thread, not for merge): the grown fingertip pad's relief cost by ray kind and footprint cone.
Each variant: seconds per sample (8 spp) and, at the same seed and 64 spp, how far its picture is from the full
relief one (MAE; same seed keeps the noise mostly shared). Prints RELIEF lines and a crop strip."""

from __future__ import annotations

import base64
import os
import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experimental/orrun-render/src"), str(ROOT / "packages/splatchar/src")]

import numpy as np  # noqa: E402

from orrunrender.slang import film as F  # noqa: E402

OUT = ROOT / "slang-out"
orig_render = F.FilmRenderer.render
orig_program = F.FilmRenderer._program
VARIANTS = [
    ("default", {}),
    ("walk_tiles_only", {"RELIEF_WALK_PARTS": 1}),
    ("walk_creases_only", {"RELIEF_WALK_PARTS": 2}),
    ("walk_no_h", {"RELIEF_WALK_PARTS": 0}),
    ("walk_2steps", {"RELIEF_WALK_STEPS": 2, "RELIEF_WALK_BISECT": 1}),
    ("walk_off", {"RELIEF_RAYS": 7}),
]
SPP = int(os.environ.get("RELIEF_SPP", "16"))
DEFS: dict = {}


def program(self):
    feats = dict(self.features(), **DEFS)
    src = "".join(f"#define {k} {v}\n" for k, v in feats.items()) + '#include "film.slang"\n'
    name = "film_abl_" + "_".join(f"{k}{v}" for k, v in feats.items()).replace(".", "p")
    mod = self.dev.load_module_from_source(name, src)
    return self.link([mod], ["film_main"])


def ridge_band(img):
    """the furrows' contrast: luminance band-passed between 1 and 4 pixels (difference of Gaussians), its RMS over
    the centre crop; noise adds to it, so compare against the second seed"""
    from scipy.ndimage import gaussian_filter

    g = img.mean(-1)
    dog = gaussian_filter(g, 1.5) - gaussian_filter(g, 5.0)
    h, w = g.shape
    return float(dog[h // 3: 2 * h // 3, w // 3: 2 * w // 3].std())


def patched(self, spp, seed=0, chunk=16, _image=True):
    from splatchar.preview import write_png

    name = next((f.name for f in self.scene.fields if not f.name.endswith(("_nail", "_edge"))), "shot")
    pics, base = {}, None
    for key, defs in VARIANTS:
        DEFS.clear()
        DEFS.update(defs)
        F.FilmRenderer._program = program
        r = F.FilmRenderer(self.scene, device=self.dev)
        F.FilmRenderer._program = orig_program
        try:
            orig_render(r, 1, seed=9, chunk=1)
            r.reset()
            t = time.perf_counter()
            orig_render(r, 8, seed=1, chunk=chunk, _image=False)
            sps = (time.perf_counter() - t) / 8
            r.reset()
            orig_render(r, SPP, seed=2 if key.endswith("seed2") else 1, chunk=chunk, _image=False)
            img = np.clip(np.asarray(r.image("srgb"), np.float64), 0, 1)
        finally:
            r.close()
        base = img if base is None else base
        pics[key] = img
        band = ridge_band(img)
        print(f"RIDGES {name} {key} band {band:.4f} vs full {band / ridge_band(base):.3f}", flush=True)
        print(f"RELIEF {name} {key} {self.width}px {sps:.3f} s/spp mae_vs_full_{SPP}spp {np.abs(img - base).mean():.4f} "
              f"max {np.abs(img - base).max():.3f}", flush=True)
    h, w = base.shape[:2]
    cy, cx, k = h // 2, w // 2, h // 6
    crop = (slice(cy - k, cy + k), slice(cx - k, cx + k))
    keys = [q for q, _ in VARIANTS]
    strip = np.hstack([pics[q][crop] for q in keys]).repeat(3, 0).repeat(3, 1)
    p = OUT / f"relief_{name}.png"
    write_png(p, strip)
    data = base64.b64encode(p.read_bytes()).decode()
    print(f"PICTURE-BEGIN relief_{name} {' '.join(keys)}", flush=True)
    for i in range(0, len(data), 4000):
        print(data[i: i + 4000])
    print(f"PICTURE-END relief_{name}", flush=True)
    self.reset()
    return orig_render(self, 1, seed=seed, chunk=chunk, _image=_image)


F.FilmRenderer.render = patched
os.environ["GROWN_FILM_ONLY"] = os.environ.get("RELIEF_SHOTS", "grown_fingertip_pad")
sys.argv = ["pod_grown_hand_film.py", os.environ.get("AB_PX", "512"), "1"]
runpy.run_path(str(HERE / "pod_grown_hand_film.py"), run_name="__main__")
