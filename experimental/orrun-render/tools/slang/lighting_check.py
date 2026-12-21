"""Lighting check (orrun-fx docs/plans/lighting.md, acceptance 5): the lighting presets rendered by the film
renderer and by Blender Cycles from the same scene, the same lamps, sky, HDRI, sweep and fog, so a bad look can be
traced to the material (skin) rather than to the lights.

The subject is legal test geometry (no licensed bodies): a bust (a head sphere on a box torso, skin-coloured
Principled), a glossy grey ball and a matte card, on each preset's sweep or ground. For every case it writes
ours | Cycles side by side and a row of numbers: the mean-luminance ratio (gate: within ``--tol``, default 5%) and
FLIP on the displayed images (gate: below 0.1 where FLIP is installed; noise counts against it, so the GPU run
uses more samples).

    python tools/slang/lighting_check.py --size 64 --spp 256 --device CPU      # the CPU gate (lavapipe + Cycles CPU)
    python tools/slang/lighting_check.py --size 480 --spp 2048 --device GPU    # full size (slang-render.yml, MoonHome)

Cycles runs in this process when ``bpy`` imports, else in ``ORRUN_BPY_PYTHON`` (a Python with bpy) on a pickled scene.
Outputs go to slang-out/lighting/ (PNGs and lighting.json). Exit 1 when a gate fails.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
REN = ROOT / "experimental" / "orrun-render"
OUT = Path(os.environ.get("GITHUB_WORKSPACE", ".")) / "slang-out" / "lighting"

# (case, preset, needs, noisy) - needs: "hdri" skips the case when the HDRI is not installed. noisy: a narrow spot
# inside fog (a beam). Both renderers find its light by rare scattering paths, so at a few thousand samples the
# means still wander by several percent in either direction (measured: a lone spot beam in fog agrees within 2-5%
# at 1024 spp, blend 0 and 0.3; a spot on surfaces within 0.5%). Those cases get NOISY_TOL and NOISY_FLIP.
CASES = (
    ("portrait", "portrait", "", False),
    ("window", "window", "", False),
    ("candle", "candle", "", False),
    ("crystal_cave", "crystal_cave", "", True),
    ("golden_hour", "golden_hour", "", False),
    ("overcast", "overcast", "hdri", False),
    ("god_rays", "god_rays", "", True),
    ("misty_morning", "misty_morning", "", False),
)
NOISY_TOL, NOISY_FLIP = 0.10, 0.35
LUM = np.array([0.2126, 0.7152, 0.0722])


def subject(sc, Principled):
    """The bust, ball and card (metres; the bust's feet at the origin, 1.75 m tall like the presets' person)."""
    from orrunrender.scene import uv_sphere

    skin = sc.add_material(albedo=(0.62, 0.43, 0.34), name="skin", bsdf=Principled(roughness=0.5))
    grey = sc.add_material(albedo=(0.5, 0.5, 0.5), name="ball", bsdf=Principled(roughness=0.25))
    card = sc.add_material(albedo=(0.18, 0.18, 0.18), name="card")
    v, t = uv_sphere((0.0, 0.0, 1.62), 0.11, rings=24, segments=48)
    sc.add_mesh("head", v, t, skin)
    b = np.array([[-0.2, -0.12, 0.0], [0.2, -0.12, 0.0], [0.2, 0.12, 0.0], [-0.2, 0.12, 0.0],
                  [-0.2, -0.12, 1.48], [0.2, -0.12, 1.48], [0.2, 0.12, 1.48], [-0.2, 0.12, 1.48]])
    q = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6),
         (3, 0, 4), (3, 4, 7)]
    sc.add_mesh("torso", b, np.array(q), skin)
    v, t = uv_sphere((0.45, -0.2, 0.25), 0.25, rings=24, segments=48)
    sc.add_mesh("ball", v, t, grey)
    sc.add_mesh("card", [[-0.75, -0.25, 0.0], [-0.45, -0.25, 0.0], [-0.45, -0.25, 0.6], [-0.75, -0.25, 0.6]],
                [[0, 1, 2], [0, 2, 3]], card)


def scene_of(preset: str, size: int):
    """(orrunrender Scene, exposure, view) for ``preset`` around the test subject."""
    from orrunfx.look import lighting as LT
    from orrunrender.look import apply_look, material_from_look
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera, Scene

    lo, hi, eye = [-0.2, -0.12, 0.0], [0.2, 0.12, 1.75], [0.0, -4.5, 1.3]
    look = LT.build(preset, lo, hi, eye)
    d, notes = LT.render_dict(look)
    cam = Camera(position=tuple(eye), target=(0.0, 0.0, 1.0), fov_deg=40.0, width=size, height=size * 3 // 4)
    sc = Scene(camera=cam, max_bounces=8)
    sc.materials = []
    subject(sc, Principled)
    _, more = apply_look(sc, d, names=[])
    if d.get("floor"):
        sc.materials.append(material_from_look({**d["floor"], "name": "floor"}))
        r = 30.0
        sc.add_mesh("floor", [[-r, -r, 0.0], [r, -r, 0.0], [r, r, 0.0], [-r, r, 0.0]], [[0, 1, 2], [0, 2, 3]],
                    len(sc.materials) - 1)
    return sc, float(look.exposure), look.view, notes + [n for n in more if "exposure" not in n]


def ours(sc, spp: int) -> tuple[np.ndarray, float]:
    from orrunrender.slang import FilmRenderer

    with FilmRenderer(sc, os.environ.get("ORRUN_SLANG_DEVICE", "vulkan")) as r:
        t0 = time.perf_counter()
        r.render(spp, seed=1)
        sec = time.perf_counter() - t0
        return np.asarray(r.image("srgb"), np.float32), sec


def cycles(sc, spp: int, device: str) -> tuple[np.ndarray, float]:
    try:
        import bpy  # noqa: F401

        from orrunrender.bench import cycles as C

        res = C.render(sc, spp, device=device, seed=1)
        return res.image, res.seconds
    except ImportError:
        pass
    py = os.environ.get("ORRUN_BPY_PYTHON")
    if not py:
        raise SystemExit("Cycles: bpy does not import here; set ORRUN_BPY_PYTHON to a Python with bpy")
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "scene.pkl", Path(tmp) / "out.npz"
        src.write_bytes(pickle.dumps(sc))
        code = ("import pickle,sys,numpy as np;from orrunrender.bench import cycles as C;"
                "sc=pickle.load(open(sys.argv[1],'rb'));r=C.render(sc,int(sys.argv[3]),device=sys.argv[4],seed=1);"
                "np.savez(sys.argv[2],img=r.image,sec=r.seconds)")
        env = {**os.environ, "PYTHONPATH": str(REN / "src")}
        subprocess.run([py, "-c", code, str(src), str(dst), str(spp), device], check=True, env=env)
        z = np.load(dst)
        return z["img"], float(z["sec"])


def flip(a8: np.ndarray, b8: np.ndarray) -> float | None:
    """Mean LDR-FLIP of two displayed 8-bit images (NVIDIA, BSD-3; None when flip-evaluator is not installed)."""
    try:
        import flip_evaluator
    except (ImportError, OSError):
        return None
    a = np.ascontiguousarray(a8, np.float32) / 255.0
    b = np.ascontiguousarray(b8, np.float32) / 255.0
    return float(flip_evaluator.evaluate(b, a, "LDR", applyMagma=False)[1])


def display(img: np.ndarray, exposure: float, view: str) -> np.ndarray:
    from orrunrender.display import to_display8

    return to_display8(np.asarray(img, np.float64) * 2.0**exposure, "agx" if view == "AgX" else "standard")


def ci_setup() -> list[str]:
    """slang-render.yml runs this file with no arguments: install bpy and fetch the presets' HDRIs (components
    hdri-overcast and hdri-set, sha256-checked), then check at full size on the GPU."""
    import hashlib
    import tomllib
    import urllib.request

    try:
        import bpy  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bpy"], check=True)
    d = OUT / "hdri"
    d.mkdir(parents=True, exist_ok=True)
    comps = tomllib.loads((ROOT / "src" / "orrunfx" / "components" / "components.toml").read_text("utf-8"))
    for c in comps["component"]:
        if c["id"] not in ("hdri-overcast", "hdri-set"):
            continue
        for f in c["files"]:
            dst = d / f["path"]
            if not dst.exists():
                data = urllib.request.urlopen(f["url"], timeout=300).read()
                if hashlib.sha256(data).hexdigest() != f["sha256"]:
                    raise SystemExit(f"{f['path']}: sha256 mismatch")
                dst.write_bytes(data)
    os.environ["ORRUNFX_HDRI_DIR"] = str(d)
    return ["--size", "480", "--spp", "2048", "--device", "GPU"]


def main(argv=None) -> int:
    if argv is None and len(sys.argv) == 1 and os.environ.get("GITHUB_ACTIONS"):
        if sys.platform.startswith("linux") and "GLIBC_TUNABLES" not in os.environ:  # FLIP's libgomp + NVIDIA Vulkan
            os.environ["GLIBC_TUNABLES"] = "glibc.rtld.optional_static_tls=16384"     # (as slang-render.yml's Measure)
            os.execv(sys.executable, [sys.executable, *sys.argv])
        OUT.mkdir(parents=True, exist_ok=True)
        argv = ci_setup()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--cycles-spp", type=int, default=0, help="Cycles samples (default: --spp)")
    ap.add_argument("--device", default="CPU", help="Cycles device: CPU or GPU")
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--flip-max", type=float, default=0.1)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    from orrunfx.look import lighting as LT
    from orrunrender.metrics import write_png

    OUT.mkdir(parents=True, exist_ok=True)
    rows, ok = [], True
    for case, preset, needs, noisy in CASES:
        if a.only and case not in a.only:
            continue
        if needs == "hdri" and LT.hdri_path(LT.PRESETS[preset].world.hdri) is None:
            rows.append({"case": case, "skipped": "HDRI not installed (component hdri-set)"})
            print(case, "skipped: HDRI not installed")
            continue
        sc, exposure, view, notes = scene_of(preset, a.size)
        mine, t_ours = ours(sc, a.spp)
        ref, t_cy = cycles(sc, a.cycles_spp or a.spp, a.device)
        lm, lr = float((mine @ LUM).mean()), float((ref @ LUM).mean())
        ratio = lm / max(lr, 1e-12)
        d8m, d8r = display(mine, exposure, view), display(ref, exposure, view)
        f = flip(d8m, d8r)
        tol, fmax = (max(a.tol, NOISY_TOL), max(a.flip_max, NOISY_FLIP)) if noisy else (a.tol, a.flip_max)
        passed = abs(ratio - 1.0) <= tol and (f is None or f <= fmax)
        ok &= passed
        write_png(OUT / f"{case}.png", np.concatenate([d8m, d8r], 1))
        row = {"case": case, "preset": preset, "ratio": round(ratio, 4), "flip": None if f is None else round(f, 4),
               "ours_s": round(t_ours, 2), "cycles_s": round(t_cy, 2), "spp": a.spp, "size": a.size,
               "pass": bool(passed), "tol": tol, "flip_max": fmax, "notes": notes}
        rows.append(row)
        print(f"{case:14s} ratio {ratio:.3f}  flip {row['flip']}  ours {t_ours:.1f}s  cycles {t_cy:.1f}s  "
              f"{'ok' if passed else 'FAIL'}", flush=True)
    (OUT / "lighting.json").write_text(json.dumps({"rows": rows, "pass": ok, "device": a.device}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
