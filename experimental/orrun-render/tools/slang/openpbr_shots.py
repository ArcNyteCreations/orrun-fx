# SPDX-License-Identifier: GPL-3.0-or-later
"""Look sheet for the OpenPBR materials phase (owner review before merge): film mode, spectral, on the 4090.

Eight of the OpenPBR specification's example materials, each picked for a lobe this phase added (brushed aluminium:
anisotropy; soap bubble and pearl: thin film; diamond: dispersion; sand: EON rough diffuse; car paint: coat; velvet:
fuzz; gold: the F82 metal it all sits on), plus one ball whose store tiles drive emission, opacity and coat weight.
Every ball is a field store, sunlit over a grey floor. Writes ``openpbr_sheet.png`` (3 x 3, labelled) and one PNG per
ball, plus timings, to the folder given (default ``$GITHUB_WORKSPACE/slang-out``).

slang-render.yml: target=runpod (or obelisk), cmd=experimental/orrun-render/tools/slang/openpbr_shots.py.
Locally (lavapipe): ``python openpbr_shots.py /tmp/shots --size 48 --spp 4``.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from orrunrender import Camera, Scene
from orrunrender import field_tiles as FT
from orrunrender import openpbr as O
from orrunrender.bench import scenes as S
from orrunrender.display import to_display8

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "openpbr"
PANELS = [("aluminum_brushed", "anisotropy"), ("soapbubble", "thin film"), ("pearl", "thin film + coat"),
          ("diamond", "dispersion"), ("sand", "EON rough diffuse"), ("carpaint", "coat"),
          ("velvet", "fuzz"), ("gold", "F82 metal"), (None, "tiles: emission, opacity, coat")]


def _floor(s: Scene) -> None:
    m = s.add_material(albedo=(0.18, 0.18, 0.18))
    v = np.array([[-20, -20, -0.7], [20, -20, -0.7], [20, 20, -0.7], [-20, 20, -0.7]], np.float64)
    s.add_mesh("floor", v, np.array([[0, 1, 2], [0, 2, 3]]), m)


def _scene(size: int, material, tiles: bool) -> Scene:
    s = Scene(camera=Camera(position=(0.0, -4.2, 0.9), target=(0.0, 0.0, -0.05), fov_deg=26, width=size,
                            height=size), environment=(0.30, 0.36, 0.48), max_bounces=12)
    s.add_lamp("sun", power=3.5, rotation=_sun_quat(35.0, -40.0), angle=math.radians(1.5))
    _floor(s)
    m = len(s.materials)
    s.materials.append(material)
    bs = S.field_sphere((0, 0, 0), 0.7, 0.7 / 24)
    if tiles:
        p, n = FT.surface_samples(bs, 1)

        def emission(q, _n):  # glowing bands round the ball
            band = (np.sin(9.0 * q[:, 2]) > 0.85).astype(np.float64)[:, None]
            return band * np.array([[6.0, 2.2, 0.6]])

        def mask(q, _n):  # round holes on one side; coat on the upper half only
            holes = (np.sin(11 * q[:, 0]) * np.sin(11 * q[:, 2]) > 0.55) & (q[:, 1] < 0)
            return np.stack([np.where(holes, 0.0, 1.0), (q[:, 2] > 0).astype(np.float64), np.zeros(len(q))], 1)

        FT.bake(bs, FT.TileChannel("emission", "f16", 8, "physical", (0.0, 0.0, 0.0)), emission, p, n)
        FT.bake(bs, FT.TileChannel("openpbr_mask", "f16", 8, "physical", (1.0, 1.0, 0.0)), mask, p, n)
    s.add_field("ball", bs, m)
    return s


def _sun_quat(elev_deg: float, azim_deg: float):
    """A sun shining down at ``elev_deg`` from azimuth ``azim_deg`` (Blender: lamps shine along local -Z)."""
    d = np.array([math.cos(math.radians(elev_deg)) * math.sin(math.radians(azim_deg)),
                  math.cos(math.radians(elev_deg)) * math.cos(math.radians(azim_deg)),
                  -math.sin(math.radians(elev_deg))])
    z = np.array([0.0, 0.0, -1.0])
    axis = np.cross(z, d)
    s = np.linalg.norm(axis)
    if s < 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    ang = math.atan2(s, float(z @ d))
    axis = axis / s * math.sin(ang / 2)
    return (math.cos(ang / 2), *axis.tolist())


def _material(name: str | None):
    if name is None:
        o = O.OpenPBR(base_color=(0.75, 0.12, 0.08), specular_roughness=0.45, coat_weight=1.0, coat_roughness=0.02,
                      name="tiles")
    else:
        (mx,) = O.read_mtlx(DATA / f"open_pbr_{name}.mtlx")
        o = mx.surface
    return O.to_material(o)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=str(Path(os.environ.get("GITHUB_WORKSPACE", ".")) / "slang-out"))
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--spp", type=int, default=512)
    a = ap.parse_args()
    from PIL import Image, ImageDraw

    from orrunrender.slang.film import FilmRenderer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tiles, report = [], {}
    for name, what in PANELS:
        t0 = time.perf_counter()
        r = FilmRenderer(_scene(a.size, _material(name), name is None), "vulkan", spectral=True)
        img = r.render(a.spp, seed=7)
        dt = time.perf_counter() - t0
        rgb = to_display8(np.asarray(img)[..., :3])
        label = f"{name or 'tiles'}: {what}"
        im = Image.fromarray(rgb)
        im.save(out / f"openpbr_{name or 'tiles'}.png")
        ImageDraw.Draw(im).text((6, 4), label, fill=(255, 255, 255))
        tiles.append(im)
        report[name or "tiles"] = {"seconds": round(dt, 2), "spp": a.spp, "mean": float(np.mean(img[..., :3])),
                                   "finite": bool(np.isfinite(img).all())}
        print(f"{label}: {dt:.1f} s", flush=True)
    sheet = Image.new("RGB", (3 * a.size, 3 * a.size))
    for k, im in enumerate(tiles):
        sheet.paste(im, ((k % 3) * a.size, (k // 3) * a.size))
    sheet.save(out / "openpbr_sheet.png")
    # the sheet in the job log too (artifact downloads are not readable from every reviewer's machine)
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=92)
    print("VK_SHOT openpbr_sheet " + base64.b64encode(buf.getvalue()).decode(), flush=True)
    (out / "openpbr_shots.json").write_text(json.dumps(report, indent=1))
    print("OPENPBR_SHOTS " + json.dumps(report))
    return 0 if all(v["finite"] for v in report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
