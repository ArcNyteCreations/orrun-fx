"""The grown hand in film mode on a 4090 pod (slang-render.yml target=runpod, cmd=this file, checkout_ref=the grown
hand branch): the rest hand's skin store and the index fingertip's hero store (skin detail recipe, nail, veins),
rendered by the Slang film renderer with biophysical skin under a key light, a fill and a dim sky. The look check
for the judges; no gate.

The branch predates the Slang film renderer on main, so the script first lays main's renderer
(experimental/orrun-render) over the checkout; the hand, its skin field and the recipe stay the branch's.
Writes PNGs to slang-out/ (the workflow uploads it). Args (optional): px spp.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "slang-out"


def overlay_main_renderer() -> None:
    if os.environ.get("GROWN_FILM_NO_OVERLAY"):
        return
    subprocess.run(["git", "fetch", "-q", "--depth", "1", "origin", "main"], cwd=ROOT, check=True)
    subprocess.run(["git", "checkout", "FETCH_HEAD", "--", "experimental/orrun-render"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(ROOT / "packages/splatchar")],
                   check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scipy"], check=True)  # the hand and its stores


def main() -> None:
    px = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    spp = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    overlay_main_renderer()
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experimental/orrun-render/src"), str(ROOT / "packages/splatchar/src")]
    import numpy as np
    from orrunfx.character import grown_bench, recipe_maps as RM, stores as S
    from orrunfx.character import grown_hand as G

    from orrunrender.bench import c2_recipe as C2
    from orrunrender.scene import Camera, Scene
    from orrunrender.skin import PRESETS
    from orrunrender.slang.film import FilmRenderer
    from splatchar.preview import write_png

    OUT.mkdir(exist_ok=True)
    src = grown_bench.founder()
    src.seed = 0
    model = G.grow_member_hand(src)
    gs = G.grown_source(src, model)
    gs.seed = 0
    t0 = time.time()
    rs = RM.recipe_source(gs)
    xf_t, box_t = C2.fingertip_box(gs)
    tip = C2.fingertip_store(gs, rs, xf_t, box_t)
    xf_h, box_h = S.hero_regions(gs)["hand_l"]
    hand = S.skin_store(gs, "hand_l", 0.0005, S.TILE_R["hero"], xf_h, box_h)
    print("stores baked", round(time.time() - t0, 1), "s", flush=True)

    nl = next(n for n in S.nails(gs) if n.side == "l" and n.finger == "index")
    u, v, w = nl.axes
    j3 = gs.joint("l_index3")
    c_tip = j3 + 0.5 * (nl.tip - j3)
    ax = np.asarray(xf_h, np.float64)[:, :3].T  # rows: along the hand, across it, through the palm (world)
    c_hand = np.asarray(xf_h, np.float64) @ np.r_[0.5 * (box_h[0] + box_h[1]), 1.0]

    def scene(cam: Camera) -> Scene:
        s = Scene(camera=cam, environment=(0.08, 0.09, 0.1), max_bounces=12)
        key = cam.position - np.asarray(cam.target)
        key = key / np.linalg.norm(key)
        side = np.cross(key, np.asarray(cam.up, np.float64))
        p_key = np.asarray(cam.target) + 0.5 * (key + 0.8 * side + 0.6 * np.asarray(cam.up))
        p_fill = np.asarray(cam.target) + 0.6 * (key - 0.9 * side)
        s.add_lamp("point", power=20.0, color=(1.0, 0.95, 0.88), position=tuple(p_key), radius=0.05, name="key")
        s.add_lamp("point", power=5.0, color=(0.85, 0.9, 1.0), position=tuple(p_fill), radius=0.15, name="fill")
        return s

    def shoot(name: str, store, xf, eye, target, up, fov: float) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bs = C2.to_render(store, Path(tmp))
            cam = Camera(position=tuple(eye), target=tuple(target), up=tuple(up), fov_deg=fov, width=px, height=px)
            s = scene(cam)
            m = s.add_material(albedo=(0.8, 0.6, 0.5), skin=PRESETS["fair"])
            s.add_field(name, bs, m, matrix=xf)
            t = time.time()
            r = FilmRenderer(s)
            try:
                r.render(spp, seed=1)
                img = np.clip(r.image("srgb"), 0.0, 1.0)
            finally:
                r.close()
        write_png(OUT / f"{name}.png", img)
        print(name, px, "px", spp, "spp", round(time.time() - t, 1), "s", flush=True)

    d = -(0.75 * w + 0.5 * v + 0.35 * u)
    d /= np.linalg.norm(d)
    shoot("grown_fingertip_nail_side", tip, xf_t, c_tip - d * 0.12, c_tip, u, 14.0)
    shoot("grown_fingertip_pad", tip, xf_t, c_tip + w * 0.12 + u * 0.02, c_tip, u, 14.0)
    size = float(np.ptp(box_h, 0)[:2].max())
    for name, dd in (("grown_hand_back", ax[2] + 0.3 * ax[1]), ("grown_hand_palm", -ax[2] + 0.3 * ax[1])):
        dd = dd / np.linalg.norm(dd)
        shoot(name, hand, xf_h, c_hand - dd * 0.6, c_hand, ax[0], np.degrees(2 * np.arctan(0.55 * size / 0.6)))


if __name__ == "__main__":
    main()
