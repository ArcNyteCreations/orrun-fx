"""Grown founder's face in film mode (slang-render.yml cmd=this file, target=obelisk, gpu=4090, checkout_ref=<branch>;
HEAD_LOCAL=1 on lavapipe): the C1/C2 face hero store (biophysical skin with the face's melanin/blood detail, pores,
microrelief) plus brows and stubble, under the same portrait light as ``head_check.py``, so a shot sits beside the scan
heads' shots. Writes PNGs to slang-out/grown_face/ and logs them (PICTURE-BEGIN/END).

    python grown_face_shots.py [px] [spp]      env: GF_VIEWS=cheek,mouth,brow  GF_STUBBLE=1  HEAD_LOCAL=1  GF_CELL_MM=0.25
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(os.environ.get("HEAD_OUT", ROOT / "slang-out")) / "grown_face"
CACHE = os.environ.get("HEAD_CACHE", str(Path.home() / ".orrun-head-cache"))
LIGHT = float(os.environ.get("HEAD_LIGHT", "1"))
CHUNK = int(os.environ.get("HEAD_CHUNK", "4"))
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experimental/orrun-render/src"), str(ROOT / "packages/splatchar/src")]
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    import numpy as np
    from PIL import Image

    px = int(sys.argv[1]) if len(sys.argv) > 1 else 768
    spp = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    local = bool(os.environ.get("HEAD_LOCAL"))
    if not local:
        import head_check as H

        H.install_extras()
        import importlib.util
        import subprocess

        if importlib.util.find_spec("warp") is None:  # the grown source's meshes use Warp (as fr7_grown_shots installs)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "warp-lang==1.20.1"], check=True)
    from orrunfx.character import grown_bench
    from orrunfx.character import recipe_maps as RM
    from orrunfx.character import stores as S
    from orrunrender import field_store
    from orrunrender.bench import c2_recipe as C2
    from orrunrender.bench import grown_face as GF
    from orrunrender.display import to_display
    from orrunrender.envmap import default_hdri
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera, Scene
    from orrunrender.skin import PRESETS
    from orrunrender.slang.film import FilmRenderer
    from splatchar.preview import write_png

    OUT.mkdir(parents=True, exist_ok=True)
    src = grown_bench.founder()
    src.seed = 0
    xf, _box = S.hero_regions(src)["face"]
    nose = src.surface.points[src.surface.carry(src.masks["nose_tip"]) > 0.5].mean(0)
    eye = 0.5 * (src.joint("l_eye") + src.joint("r_eye"))
    # one store over the right half of the lower face and brow (x > 0), at the hero cell: cheek, nose, lips, chin, brow
    boxes = {
        "lower": (np.array([-0.004, nose[1] - 0.045, nose[2] - 0.085]), np.array([0.082, nose[1] + 0.05, nose[2] + 0.02])),
        "cheek": (np.array([0.012, nose[1] - 0.04, nose[2] - 0.035]), np.array([0.078, nose[1] + 0.03, nose[2] + 0.035])),
        "brow": (np.array([-0.004, nose[1] - 0.03, eye[2] - 0.005]), np.array([0.075, nose[1] + 0.06, eye[2] + 0.04])),
    }
    views = {  # name: (box, camera direction from target, target, fov, distance)
        "cheek": ("cheek", np.array([-0.55, -0.83, 0.05]), nose + np.array([0.04, 0.02, -0.005]), 7.5, 0.6),
        "mouth": ("lower", np.array([-0.35, -0.93, 0.05]), nose + np.array([0.012, 0.012, -0.045]), 7.5, 0.6),
        "brow": ("brow", np.array([-0.4, -0.9, 0.08]), eye + np.array([0.03, 0.0, 0.02]), 7.5, 0.6),
    }
    want = [v for v in os.environ.get("GF_VIEWS", "cheek,mouth,brow").split(",") if v]
    rs = RM.recipe_source(src)
    cell = float(os.environ.get("GF_CELL_MM", "0.25")) * 1e-3
    hdri = default_hdri()
    for bname in dict.fromkeys(views[v][0] for v in want):
        box = boxes[bname]
        key = f"grown-face-{bname}-c{cell * 1e3:g}-{GF.__name__}-{SM_hash()}"
        d = Path(CACHE) / key
        if (d / ".done").is_file():
            bs = field_store.open_store(d).bricks
        else:
            t = time.time()
            st = S.skin_store(src, "face", cell, S.TILE_R["hero"], xf, box, None, None, None, codec="f16", rs=rs)
            shutil.rmtree(d, ignore_errors=True)
            bs = C2.to_render(st, d)
            (d / ".done").write_text("ok")
            print(f"face store {bname}: {len(st.levels[0]):,} bricks, {time.time() - t:.0f} s", flush=True)
        hair = GF.face_hair(src, bs, xf, stubble=float(os.environ.get("GF_STUBBLE", "1")),
                            log=lambda s: print(s, flush=True)) if os.environ.get("GF_HAIR", "1") != "0" else None
        for name in (v for v in want if views[v][0] == bname):
            _b, dirn, tgt, fov, dist = views[name]
            dirn = dirn / np.linalg.norm(dirn)
            cam = Camera(position=tuple(tgt + dirn * dist), target=tuple(tgt), up=(0.0, 0.0, 1.0), fov_deg=fov,
                         width=px, height=px)
            s = Scene(camera=cam, max_bounces=12, environment=(0.02, 0.02, 0.022))
            if hdri is not None:
                s.set_env_map(hdri, strength=0.08)
            ctr = nose + np.array([0.0, 0.08, 0.01])
            for pos, power, size in (((-0.9, -0.9, 0.6), LIGHT * 20.0, (0.9, 0.7)),
                                     ((0.9, -0.7, 0.1), LIGHT * 4.0, (1.0, 1.0)),
                                     ((0.5, 0.9, 0.5), LIGHT * 6.0, (0.5, 0.5))):
                p = ctr + np.array(pos)
                s.add_lamp("area", power=power, color=(1.0, 0.98, 0.95), position=tuple(p), size=size,
                           rotation=look_quat(ctr - p))
            m = s.add_material(albedo=(0.8, 0.6, 0.5), skin=PRESETS["fair"],
                               bsdf=Principled(roughness=0.45, ior=1.44, coat_weight=0.25, coat_roughness=0.3,
                                               coat_ior=1.44))
            s.add_field("face", bs, m, matrix=xf)
            if hair is not None:
                s.add_strands(hair)
            t = time.time()
            r = FilmRenderer(s, guides=not local)
            den = None
            try:
                r.render(spp, seed=1, chunk=CHUNK)
                raw = np.asarray(r.image("srgb"), np.float64)
                if not local:
                    try:
                        den = np.asarray(r.denoised("srgb"), np.float64)
                    except Exception as e:  # noqa: BLE001
                        print("denoise failed:", type(e).__name__, e, flush=True)
            finally:
                r.close()
            write_png(OUT / f"{name}.png", to_display(np.maximum(np.nan_to_num(raw), 0.0)))
            np.save(OUT / f"{name}.npy", np.maximum(np.nan_to_num(den if den is not None else raw), 0).astype(np.float32))
            print(name, px, "px", spp, "spp", round(time.time() - t, 1), "s", flush=True)
            if not local:
                log_picture(OUT / f"{name}.png", name)
                if den is not None:
                    write_png(OUT / f"{name}_den.png", to_display(np.maximum(np.nan_to_num(den), 0.0)))
                    log_picture(OUT / f"{name}_den.png", name + "_den")


def SM_hash() -> str:
    import hashlib

    h = hashlib.sha256()
    for f in ("src/orrunfx/character/skin_maps.py", "src/orrunfx/character/recipe_maps.py",
              "src/orrunfx/character/stores.py"):
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:10]


def look_quat(d):
    import numpy as np

    d = np.asarray(d, np.float64) / np.linalg.norm(d)
    a = np.array([0.0, 0.0, -1.0])
    c = float(a @ d)
    if c < -0.999999:
        return (0.0, 1.0, 0.0, 0.0)
    q = np.array([1.0 + c, *np.cross(a, d)])
    q /= np.linalg.norm(q)
    return tuple(float(v) for v in q)


def log_picture(path: Path, name: str) -> None:
    import base64

    print(f"PICTURE-BEGIN {name}", flush=True)
    print(base64.b64encode(Path(path).read_bytes()).decode(), flush=True)
    print(f"PICTURE-END {name}", flush=True)


if __name__ == "__main__":
    main()
