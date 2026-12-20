"""Grown bodies P3 in film mode (docs/plans/grown-tissue-p3.md): whole grown bodies (skeleton, muscle, fat and skin
from the creator's genome) baked into the skin field on bricks and rendered by the Slang film renderer with
biophysical skin under an overcast sky and one soft key. The owner's look check; no gate.

Run by slang-render.yml (cmd=this file, target=obelisk, gpu=4090, checkout_ref=the P3 branch), or locally on CPU
(lavapipe) with small numbers. Writes slang-out/grown_body_<who>_<view>.png (and _den through OIDN when it loads)
and prints each PNG into the log as base64 between PICTURE-BEGIN/END lines.
Args (optional): px spp body_cell_mm. GROWN_BODY_ONLY (default woman,man) picks the bodies.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(os.environ.get("GROWN_BODY_OUT", ROOT / "slang-out"))
BODIES = (
    ("woman", 0.0, {}),
    ("man", 1.0, {}),
    ("muscular_man", 1.0, {"muscle": 2.0, "body_fat": -1.0}),
    ("heavy_woman", 0.0, {"body_fat": 2.0}),
)
CHUNK = int(os.environ.get("GROWN_FILM_CHUNK", "2"))  # samples per dispatch: short enough for the 4080 (a 4 spp
# dispatch with the detail skin hit the Windows GPU timeout on MoonHome, 2026-12-19)


def install_extras() -> None:
    import importlib.util

    # the render venv has the renderer only: the grown body needs scipy, Warp and OpenUSD (splatchar's package)
    want = (("scipy", "scipy"), ("warp", "warp-lang==1.20.1"), ("pxr", "usd-core>=26.3"))
    need = [p for m, p in want if importlib.util.find_spec(m) is None]
    if need:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-m", "orrunfx.components.cli", "install", "oidn"], env=env, check=False)
    print("oidn install exit", r.returncode, flush=True)


def grown_source(name: str, sex: float, sliders: dict):
    """The grown body as a C1 source (``orrunfx.character.grown_body``): the real-scan release skin with the sex
    characteristics merged into its distance."""
    from orrunfx.character.grown_body import grown_source as gsrc
    from splatchar.grown.creator import default_genome, solve

    g = default_genome(sex)
    if sliders:
        g = solve(g, sliders)["genome"]
    src, gb, _shapes = gsrc(g, name)
    src.seed = 0
    return src, gb


def _setup() -> None:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experimental/orrun-render/src"), str(ROOT / "packages/splatchar/src")]
    sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    """Bake each body once and save its stores; render each view in a fresh process. A second renderer in the
    same process lost the GPU device on both the 4080 and the 4090 (2026-12-19/20, after the first view's pictures),
    so every view gets its own process and device."""
    px = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    spp = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    cell = float(sys.argv[3]) / 1000.0 if len(sys.argv) > 3 else 0.002
    if not os.environ.get("GROWN_BODY_LOCAL"):
        install_extras()
    _setup()
    import json

    from orrunfx.character import stores as S
    from orrunrender.bench import c2_recipe as C2

    OUT.mkdir(parents=True, exist_ok=True)
    only = [b for b in os.environ.get("GROWN_BODY_ONLY", "woman,man").split(",") if b]
    failed = 0
    for name, sex, sliders in BODIES:
        if only and name not in only:
            continue
        t0 = time.time()
        src, gb = grown_source(name, sex, sliders)
        # the heads' skin model: the C2 detail recipe (region looks, pores, mottle) on the whole body;
        # GROWN_BODY_DETAIL=0 bakes the plain skin
        st = S.build(src, parts=("body",), cells={"body": cell}, detail=os.environ.get("GROWN_BODY_DETAIL", "1") != "0")
        print(name, "baked", round(time.time() - t0, 1), "s", f"{gb.mass['mass_kg']:.1f} kg", flush=True)
        folder = OUT / f"fields_{name}"
        parts = []
        for p in st.parts:
            C2.B.save(p.store, folder / p.name)
            parts.append({"name": p.name, "material": p.material, "xf": [list(map(float, r)) for r in p.xf]})
        lo, hi = src.surface.points.min(0), src.surface.points.max(0)
        (folder / "shot.json").write_text(json.dumps({"parts": parts, "lo": lo.tolist(), "hi": hi.tolist()}))
        del st, src, gb
        for view in ("front", "three_quarter"):
            r = subprocess.run([sys.executable, __file__, "--shot", name, view, str(px), str(spp)], check=False)
            if r.returncode:
                print(f"{name} {view}: render process failed ({r.returncode})", flush=True)
                failed += 1
    if failed:
        sys.exit(1)


def shot(name: str, view: str, px: int, spp: int) -> None:
    """One view of a baked body in this process (``main`` runs it in a fresh one)."""
    _setup()
    import json

    import numpy as np
    from orrunrender import field_store
    from orrunrender.display import to_display
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera, Scene
    from orrunrender.skin import PRESETS
    from orrunrender.slang.film import FilmRenderer
    from pod_grown_hand_film import _look_quat, hdri
    from splatchar.preview import write_png

    folder = OUT / f"fields_{name}"
    meta = json.loads((folder / "shot.json").read_text())
    lo, hi = np.array(meta["lo"]), np.array(meta["hi"])
    c = 0.5 * (lo + hi)
    height = float(hi[2] - lo[2])
    d = {"front": np.array([0.0, -1.0, 0.0]), "three_quarter": np.array([0.6, -0.8, 0.0])}[view]
    d = d / np.linalg.norm(d)
    fov = 30.0
    dist = 0.6 * height / np.tan(np.radians(fov / 2))
    eye = c + d * dist + np.array([0.0, 0.0, 0.05 * height])
    cam = Camera(position=tuple(eye), target=tuple(c), up=(0.0, 0.0, 1.0), fov_deg=fov, width=int(px * 0.6), height=px)
    s = Scene(camera=cam, max_bounces=8)
    s.set_env_map(hdri(), strength=0.6)
    side = np.cross(d, [0.0, 0.0, 1.0])
    p_key = c + 2.0 * (d + 0.8 * side + 0.6 * np.array([0.0, 0.0, 1.0]))
    s.add_lamp("area", power=400.0, color=(1.0, 0.98, 0.95), position=tuple(p_key), size=(1.2, 0.9),
               rotation=_look_quat(c - p_key), name="softbox")
    skin = s.add_material(albedo=(0.8, 0.6, 0.5), skin=PRESETS["fair"],
                          bsdf=Principled(roughness=0.5, ior=1.44, coat_weight=0.2, coat_roughness=0.35, coat_ior=1.44))
    for k, p in enumerate(meta["parts"]):
        m = skin if p["material"] == "skin" else s.add_material(albedo=(0.85, 0.85, 0.85), name=f"m{k}",
                                                                bsdf=Principled(roughness=0.1))
        s.add_field(f"{name}_{p['name']}", field_store.open_store(folder / p["name"]).bricks, m,
                    matrix=np.array(p["xf"]))
    t = time.time()
    r = FilmRenderer(s)
    try:
        r.render(spp, seed=1, chunk=CHUNK)
        raw = np.asarray(r.image("srgb"), np.float64)
        try:
            den = np.asarray(r.denoised("srgb", guide_spp=16), np.float64)
        except Exception as e:  # noqa: BLE001 - a missing denoiser leaves the raw shot
            print("denoise failed:", type(e).__name__, e, flush=True)
            den = None
    finally:
        r.close()
    name_ = f"grown_body_{name}_{view}"
    write_png(OUT / f"{name_}.png", to_display(np.maximum(np.nan_to_num(raw), 0.0)))
    print(name_, round(time.time() - t, 1), "s", flush=True)
    _log_picture(name_)
    if den is not None:
        write_png(OUT / f"{name_}_den.png", to_display(np.maximum(np.nan_to_num(den), 0.0)))
        _log_picture(name_ + "_den")


def _log_picture(name: str) -> None:
    import base64

    data = base64.b64encode((OUT / f"{name}.png").read_bytes()).decode()
    print(f"PICTURE-BEGIN {name}", flush=True)
    for i in range(0, len(data), 4000):
        print(data[i : i + 4000])
    print(f"PICTURE-END {name}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--shot":
        shot(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        main()
