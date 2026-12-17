"""4090 check for the HDRI world + thin-lens camera (slang-render.yml, input cmd = this file).

1. The automated gates (tests/test_envmap_dof.py) on the hardware GPU.
2. Two look shots into slang-out/envmap_dof/ for the PR: skin spheres at finger scale under the default HDRI
   (component hdri-overcast; fetched here when not installed, sha256 from components.toml) with a 100 mm lens,
   pinhole vs f/2.8 focused on the near sphere, 256 spp + OIDN, AgX. Timings go to envmap_dof.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REN = ROOT / "experimental" / "orrun-render"
OUT = Path(os.environ.get("GITHUB_WORKSPACE", ".")) / "slang-out" / "envmap_dof"


def hdri() -> Path:
    from orrunrender import envmap

    p = envmap.default_hdri()
    if p is not None:
        return p
    comps = tomllib.loads((ROOT / "src" / "orrunfx" / "components" / "components.toml").read_text("utf-8"))
    f = next(c for c in comps["component"] if c["id"] == "hdri-overcast")["files"][0]
    dst = OUT / f["path"]
    if not dst.exists():
        data = urllib.request.urlopen(f["url"], timeout=120).read()
        if hashlib.sha256(data).hexdigest() != f["sha256"]:
            raise SystemExit("hdri-overcast: sha256 mismatch")
        dst.write_bytes(data)
    return dst


def shot(fstop: float, spp: int = 256, width: int = 768) -> tuple:
    import numpy as np

    from orrunrender.display import to_display8
    from orrunrender.metrics import write_png
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera, Scene, uv_sphere
    from orrunrender.skin import SkinParams
    from orrunrender.slang import FilmRenderer

    fov = 2 * math.degrees(math.atan(18 / 100))  # 100 mm on a 36 mm sensor
    cam = Camera(position=(0.0, -0.30, 0.03), target=(0.0, 0.0, 0.012), fov_deg=fov, width=width, height=width * 2 // 3,
                 fstop=fstop, focus_distance=0.0)
    s = Scene(camera=cam, max_bounces=6)
    # two-lobe skin specular = the base lobe plus OpenPBR's coat as the oily layer (d'Eon & Luebke 2007, two lobes)
    skin = s.add_material(albedo=(0.8, 0.6, 0.5), subsurface=1.0, skin=SkinParams(), name="skin",
                          bsdf=Principled(roughness=0.55, ior=1.44, coat_weight=0.25, coat_roughness=0.3,
                                          coat_ior=1.44))
    ground = s.add_material(albedo=(0.18, 0.18, 0.18), name="card")
    for i, (x, y) in enumerate(((0.0, 0.0), (0.03, 0.12), (-0.035, 0.25))):
        v, t = uv_sphere((x, y, 0.012), 0.012, rings=48, segments=96)
        s.add_mesh(f"ball{i}", v, t, skin)
    s.add_mesh("card", [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2], [0, 2, 3]], ground)
    s.set_env_map(hdri(), strength=1.0, rotation_deg=40.0)
    s.camera.focus_distance = float(np.dot(np.array((0.0, 0.0, 0.012)) - np.array(cam.position),
                                           s.camera.basis()[3]))
    with FilmRenderer(s, "vulkan") as r:
        t0 = time.perf_counter()
        r.render(spp, seed=0)
        sec = time.perf_counter() - t0
        try:
            img = r.denoised()
            tag = "den"
        except Exception as e:  # noqa: BLE001  (no oidn component: the raw mean)
            print("denoiser:", e)
            img, tag = r.image("srgb"), "raw"
    name = f"spheres_f{fstop:g}_{tag}.png"
    write_png(OUT / name, to_display8(img, "agx"))
    return name, sec / spp


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rc = 0 if os.environ.get("ENVMAP_DOF_NO_TESTS") else subprocess.call([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          str(REN / "tests" / "test_envmap_dof.py")])
    report = {"tests_rc": rc, "shots": {}}
    for fstop in (0.0, 2.8):
        name, s_per_spp = shot(fstop, int(os.environ.get("ENVMAP_DOF_SPP", 256)),
                               int(os.environ.get("ENVMAP_DOF_WIDTH", 768)))
        report["shots"][name] = {"s_per_spp": round(s_per_spp, 4)}
        print(f"ENVMAP_DOF {name} {s_per_spp:.4f} s/spp")
    (OUT / "envmap_dof.json").write_text(json.dumps(report, indent=1))
    print("ENVMAP_DOF_REPORT", json.dumps(report))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
