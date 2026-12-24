# SPDX-License-Identifier: GPL-3.0-or-later
"""Film cameras and the anime look on a real card, no window (slang-render workflow: cmd = this file, app on). Not a pytest file:
``python tests/app/camera_shots.py [OUT]``.

A robot of boxes in a street: drawn, through a wide squeezed lens and in the IMAX shape, then a drawn push-in shaken by two
blows as a video. Then a small still of each without denoising, whose numbers are compared with ``data/camera_shots.json`` (written
on lavapipe with ``--write``), and the camera and render option tests on the card. Prints CAMERA <json>, and the pictures as VK_SHOT lines for the
owner's review (artifacts are not readable from every network)."""

from __future__ import annotations

import base64
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from orrunfx.core.commands import Engine

ROOT = Path(__file__).resolve().parents[2]
NUMBERS = Path(__file__).parent / "data" / "camera_shots.json"


def box(x, y, z, w, d, h):
    return ("box_mesh", {"size": [w, d, h], "center": [x, y, z]})


def ball(x, y, z, r):
    return ("sphere_mesh", {"radius": r, "rows": 48, "columns": 96, "center": [x, y, z]})


def both(name, f):
    return {name + "l": f(-1), name + "r": f(1)}


def robot():
    P = {"white": {}, "red": {}, "dark": {}, "glow": {}}
    W, R, D, G = P["white"], P["red"], P["dark"], P["glow"]
    R.update(both("foot", lambda s: box(1.5 * s, -0.5, 0.45, 1.7, 3.0, 0.9)))
    W.update(both("shin", lambda s: box(1.5 * s, 0, 2.7, 1.5, 1.6, 3.4)))
    D.update(both("knee", lambda s: ball(1.5 * s, -0.1, 4.7, 0.85)))
    R.update(both("cap", lambda s: box(1.5 * s, -0.85, 4.75, 1.1, 0.35, 1.2)))
    W.update(both("thigh", lambda s: box(1.35 * s, 0, 6.3, 1.3, 1.4, 2.4)))
    D["hip"] = box(0, 0, 7.9, 3.2, 1.5, 1.0)
    R["belt"] = box(0, -0.85, 7.7, 1.0, 0.4, 1.4)
    W["belly"] = box(0, 0, 9.0, 2.3, 1.6, 1.4)
    W["chest"] = box(0, -0.1, 11.0, 4.6, 2.6, 2.8)
    R["vent"] = box(0, -1.5, 10.6, 1.6, 0.35, 1.2)
    R["back"] = box(0, 1.7, 11.2, 3.2, 1.3, 3.0)
    G.update(both("lamp", lambda s: box(1.45 * s, -1.45, 11.7, 0.9, 0.2, 0.4)))
    D.update(both("shoulder", lambda s: ball(2.75 * s, 0, 11.7, 0.95)))
    W.update(both("pad", lambda s: box(3.35 * s, 0, 12.0, 1.8, 2.2, 2.0)))
    R.update(both("rim", lambda s: box(3.45 * s, 0, 13.15, 1.9, 1.4, 0.35)))
    W.update(both("arm", lambda s: box(3.4 * s, 0, 9.9, 1.1, 1.2, 2.2)))
    D.update(both("elbow", lambda s: ball(3.4 * s, 0, 8.6, 0.65)))
    W.update(both("fore", lambda s: box(3.4 * s, -0.2, 7.0, 1.35, 1.5, 2.7)))
    D.update(both("hand", lambda s: box(3.4 * s, -0.2, 5.2, 0.9, 1.0, 0.9)))
    D["neck"] = box(0, 0, 12.6, 1.0, 1.0, 0.6)
    W["head"] = box(0, -0.1, 13.7, 1.7, 1.8, 1.7)
    D["face"] = box(0, -1.0, 13.6, 1.2, 0.25, 0.9)
    G["eye"] = box(0, -1.12, 13.85, 1.0, 0.12, 0.22)
    R["fin"] = box(0, -0.9, 14.9, 0.3, 0.6, 1.1)
    return P


COL = {
    "white": [0.8, 0.8, 0.82],
    "red": [0.55, 0.03, 0.02],
    "dark": [0.05, 0.055, 0.065],
    "glow": [0.3, 0.9, 1.0],
    "city": [0.32, 0.3, 0.28],
    "city2": [0.2, 0.24, 0.3],
}
SHADE = {
    "white": [0.33, 0.36, 0.6],
    "red": [0.22, 0.01, 0.09],
    "dark": [0.015, 0.015, 0.05],
    "glow": [0.3, 0.9, 1.0],
    "city": [0.13, 0.12, 0.24],
    "city2": [0.07, 0.08, 0.2],
}


def city():
    r = random.Random(4)
    a, b = {}, {}
    for i, (x, y) in enumerate([(sx * (13 + 9 * k), -14 + 11 * j) for sx in (-1, 1) for k in range(2) for j in range(5)]):
        (a if r.random() < 0.5 else b)[f"b{i}"] = box(x, y, 0, 0, 0, 0)
        h = r.uniform(6, 14) + 9 * (abs(x) > 15)
        (a if f"b{i}" in a else b)[f"b{i}"] = box(x, y, h / 2, r.uniform(6, 8), r.uniform(6, 9), h)
    return {"city": a, "city2": b}


def scene(anime=0.0, light=None):
    e = Engine()
    e.new_scene()
    e.create_node("merge_geometry", "all", {})
    e.create_node("effect_output", "shown", {})
    for part, meshes in {**robot(), **city()}.items():
        e.create_node("merge_geometry", part, {})
        for n, (t, p) in meshes.items():
            e.create_node(t, n, p)
            e.connect(n, "geometry", part, "geometry")
        if part == "glow":
            e.create_node("look_lobe", part + "_l", {"kind": "glow", "colour": COL[part]})
        elif anime:
            e.create_node("look_cel", part + "_c", {"colour": COL[part], "shade": SHADE[part]})
            e.create_node("look_lines", part + "_l", {"width": anime if part not in ("city", "city2") else anime * 0.6, "crease": 40.0})
            e.connect(part + "_c", "shader", part + "_l", "shader")
        else:
            e.create_node(
                "look_surface",
                part + "_l",
                {"colour": COL[part], "roughness": 0.35 if part != "city" else 0.8, "coat": 0.4 if part in ("white", "red") else 0.0},
            )
        e.create_node("look_output", part + "_o", {})
        e.connect(part + "_l", "shader", part + "_o", "shader")
        e.connect(part, "geometry", part + "_o", "geometry")
        e.connect(part + "_o", "geometry", "all", "geometry")
    e.connect("all", "geometry", "shown", "geometry")
    e.set_node_flag("shown", "display", True)
    if light:
        e.apply_light_preset(name=light)
    return e


def ground(e):
    e.create_node("box_mesh", "street", {"size": [200, 200, 0.2], "center": [0, 0, -0.099]})
    e.create_node("look_cel", "street_c", {"colour": [0.55, 0.5, 0.46], "shade": [0.24, 0.22, 0.36]})
    e.create_node("look_output", "street_o", {})
    e.connect("street_c", "shader", "street_o", "shader")
    e.connect("street", "geometry", "street_o", "geometry")
    e.connect("street_o", "geometry", "all", "geometry")


def shot(what: str, width: int, spp: int, denoise: bool = True):
    drawn = what in ("anime", "clip")
    e = scene(7.0 if drawn else 0.0, None if drawn else "golden_hour" if what == "imax" else "sunset_battlefield")
    if drawn:
        ground(e)
        e.set_lighting(
            world={"kind": "gradient", "zenith": [0.07, 0.25, 0.7], "horizon": [0.75, 0.85, 0.95], "ground": [0.6, 0.7, 0.8], "strength": 1.0}
        )
    e.set_render_settings(width=width, height=width * 9 // 16, spp=spp, denoise=denoise, view="Standard" if drawn else "AgX")
    if what == "scope":
        e.create_camera("Scope", eye=[4.6, -15, 9.5], target=[0.2, 0, 12.6], fov=24)
        e.direct_camera("Scope", [{"do": "lens", "squeeze": 2.0, "k1": 0.04, "cats_eye": 0.5}])
        e.focus_camera("Scope", [0, -1.1, 13.8], fstop=0.05)
        e.set_render_settings(height=int(width / 2.39))
    elif what == "imax":
        e.create_camera("Imax", shot="imax", eye=[7.5, -19, 1.4], target=[0, 0, 8.4], fov=58)
        e.set_render_settings(percent=max(1, round(100 * width / 4096)))
    else:
        e.create_camera("Low", eye=[7.5, -19, 1.4], target=[0, 0, 8.2], fov=48)
    if what == "clip":
        e.direct_camera(
            "Low",
            [
                {"do": "move", "move": "push in", "amount": 4.0, "start": 0, "length": 48},
                {"do": "shake", "strength": 1.0},
                {"do": "impact", "frames": "16:3 34:5", "place": [0, -3, 0]},
            ],
        )
    return e


def tiles(path) -> list:
    """The picture as 16 x 9 averages of red, green and blue (0 to 255)."""
    from PIL import Image

    a = np.asarray(Image.open(path).convert("RGB"), float)
    return [[[round(float(x), 2) for x in c.mean((0, 1))] for c in np.array_split(r, 16, 1)] for r in np.array_split(a, 9, 0)]


def show(name: str, path: Path) -> None:
    data = path.read_bytes()
    if path.suffix == ".png":
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.open(path).convert("RGB").save(buf, "JPEG", quality=92)
        data = buf.getvalue()
    print(f"VK_SHOT {name} " + base64.b64encode(data).decode(), flush=True)


def main(argv: list[str]) -> int:
    write = "--write" in argv
    out = Path(next((a for a in argv if not a.startswith("--")), Path(os.environ.get("GITHUB_WORKSPACE", str(ROOT))) / "slang-out"))
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"seconds": {}, "off_by": {}}
    now, known = {}, {} if write else json.loads(NUMBERS.read_text())
    for what in ("anime", "scope", "imax"):
        shot(what, 320, 16, denoise=False).render_final(output=str(out / f"small-{what}.png"))
        now[what] = tiles(out / f"small-{what}.png")
        if not write:
            rep["off_by"][what] = round(float(np.abs(np.subtract(now[what], known[what])).max()), 2)  # the worst tile, of 255
    if write:
        NUMBERS.write_text(json.dumps(now) + "\n")
        return 0
    if "--small" not in argv:
        subprocess.run([sys.executable, "-m", "orrunfx.components.cli", "install", "oidn"], check=False, timeout=600)  # there already: nothing to do
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "hypothesis"], check=False, timeout=600)  # tests/conftest.py wants it
        for what, width in (("anime", 1920), ("scope", 1920), ("imax", 1640)):
            t = time.perf_counter()
            r = shot(what, width, 256).render_final(output=str(out / f"{what}.png"))
            rep["seconds"][what] = round(time.perf_counter() - t, 1)
            rep.setdefault("notes", {})[what] = r["notes"]
            show(what, out / f"{what}.png")
        t = time.perf_counter()
        shot("clip", 960, 32).render_final(frames="0-47", output=str(out / "clip.mp4"))
        rep["seconds"]["clip"] = round(time.perf_counter() - t, 1)
        show("clip.mp4", out / "clip.mp4")
    tests = [
        ("camera", "experimental/orrun-render", ["tests/test_film_camera.py"]),
        ("app", ".", ["tests/render/test_render_options.py", "tests/render/test_anime.py", "tests/render/test_object_settings.py"]),
    ]
    for name, where, files in tests if "--small" not in argv else []:
        got = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short", *files],
            cwd=ROOT / where,
            capture_output=True,
            text=True,
            encoding="utf-8", env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
            errors="replace",
            timeout=1800,
        )
        lines = [x for x in got.stdout.splitlines() if x.startswith(("FAILED", "ERROR", "E  ")) or " passed" in x or " failed" in x]
        rep[name] = {"code": got.returncode, "said": lines[-20:] or got.stderr[-600:]}
    rep["ok"] = all(v <= 6.0 for v in rep["off_by"].values()) and all(rep[n]["code"] == 0 for n, _, _ in tests if n in rep)
    print("CAMERA " + json.dumps(rep), flush=True)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
