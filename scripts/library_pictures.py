# SPDX-License-Identifier: GPL-3.0-or-later
"""Make the pictures of the built-in presets the Library shows (``src/orrunfx/library/pictures/<prefix>/<key>.jpg``).

    python scripts/library_pictures.py [light:portrait effect: ...]

Every picture is a small final render (``render_final``) of the preset put in a scene by the command a person's click
sends. It wants a GPU. Without arguments, every preset that has no picture yet; ``effect:`` makes a whole kind again. Run
it after adding a preset; tests/library checks that none is missing. ORRUNFX_PICTURE_SPP=4 makes quick rough ones.
"""

from __future__ import annotations

import base64
import math
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
TMP = Path(tempfile.mkdtemp(prefix="orrun-pictures-"))
os.environ["ORRUNFX_LIBRARY_DIR"] = str(TMP / "library")  # never the person's own

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402

from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.library import sources as SRC  # noqa: E402

W, H = 480, 320
SPP = int(os.environ.get("ORRUNFX_PICTURE_SPP", "128"))
SMOKE = ("smoke_column", "smoke_trail", "dust_puff", "steam_vent")  # seen by daylight; fire and spells by night
FRAMES = {"explosion": 20, "spell_burst": 14, "dust_puff": 18, "candle": 30, "torch": 36, "thruster": 24}


def shape(e: Engine, kind: str, name: str, **params) -> str:
    e.create_node(kind, name, params=params)
    return name


def join(e: Engine, name: str, a: str, bs: list[str], **params) -> str:
    def change(g):  # a boolean refuses to stand without its shapes: wired in the same step
        g.add_node("field_boolean", name, params)
        g.connect(a, "field", name, "a")
        for b in bs:
            g.connect(b, "field", name, "b")

    e._edit(f"join {name}", change)
    return name


def look(e: Engine, target, distance: float, yaw: float, pitch: float, fov: float = 30.0) -> list[float]:
    """Put the shot camera ``distance`` from ``target``, seen from ``yaw`` (0 = the front, -Y) and ``pitch`` degrees up."""
    y, p = math.radians(yaw), math.radians(pitch)
    eye = [target[0] + distance * math.cos(p) * math.sin(y), target[1] - distance * math.cos(p) * math.cos(y),
           target[2] + distance * math.sin(p)]
    e.set_render_settings(camera={"eye": eye, "target": list(target), "fov": fov})
    return eye


def light(e: Engine, key: str) -> None:
    """The plaster forms of a drawing class, a ball, a cone and a block: they show key, fill, rim and shadow."""
    ball = shape(e, "field_sphere", "ball", radius=0.3, center=[-0.12, -0.28, 0.3])
    cone = shape(e, "field_cone", "cone", bottom_radius=0.27, top_radius=0.0, height=1.0, center=[0.42, 0.18, 0.5])
    block = shape(e, "field_box", "block", size=[0.5, 0.5, 0.72], center=[-0.42, 0.3, 0.36], corner_radius=0.015,
                  rotation=[0, 0, 24])
    e.set_node_flag(join(e, "forms", ball, [cone, block], mode="union"), "display")
    look(e, [0.0, 0.0, 0.44], 3.1, 8.0, 10.0)
    e.library_place(f"light:{key}")


def smart(e: Engine, key: str) -> None:
    """A machined block with a bore and bolts: edges for wear, corners for dirt."""
    base = shape(e, "field_box", "base", size=[0.34, 0.24, 0.03], center=[0, 0, 0.015], corner_radius=0.005)
    body = shape(e, "field_box", "body", size=[0.22, 0.16, 0.13], center=[0, 0, 0.085], corner_radius=0.014)
    boss = shape(e, "field_cylinder", "boss", radius=0.06, height=0.05, edge_radius=0.004, center=[0, 0, 0.17])
    bolts = [shape(e, "field_cylinder", f"bolt{i}", radius=0.013, height=0.016, edge_radius=0.002, center=[x, y, 0.036])
             for i, (x, y) in enumerate([(-0.142, -0.092), (0.142, -0.092), (-0.142, 0.092), (0.142, 0.092)])]
    join(e, "casting", base, [body, boss, *bolts], mode="union", seam="round", radius=0.006)
    bore = shape(e, "field_cylinder", "bore", radius=0.036, height=0.09, center=[0, 0, 0.19])
    e.set_node_flag(join(e, "housing", "casting", [bore], mode="subtract"), "display")
    e.library_place(f"smart:{key}", target="housing")
    look(e, [0.0, 0.0, 0.085], 0.72, 28.0, 26.0)
    e.apply_light_preset("product")


def effect(e: Engine, key: str) -> None:
    from orrunfx.gas.presets import describe

    x, _y, z = next(d["size_m"] for d in describe() if d["name"] == key)
    e.create_pyro(key, key, detail=0.5)  # half the preset's detail: more than a small picture shows
    look(e, [0.0, 0.0, 0.4 * z], 1.7 * max(x, z), 20.0, 6.0)
    e.apply_light_preset("overcast" if key in SMOKE else "moonlit", lo=[-0.2 * x, -0.2 * x, 0.0], hi=[0.2 * x, 0.2 * x, 0.6 * z])
    e.step(FRAMES.get(key, 48))


def terrain(e: Engine, key: str) -> None:
    import numpy as np

    e.library_place(f"terrain:{key}")
    lo, hi = (np.asarray(v, float) for v in e.field(e.scene.graph["display"]).bounds())
    size, mid = float(max(hi[:2] - lo[:2])), 0.5 * (lo + hi)
    look(e, mid.tolist(), 1.55 * size, 32.0, 24.0)
    e.apply_light_preset("golden_hour")


def start(e: Engine, key: str) -> None:
    e.library_place(f"start:{key}")
    e.step(30)


MAKE = {"light": light, "smart": smart, "terrain": terrain, "start": start, "effect": effect}  # the quick ones first


def picture(ref: str, out: Path) -> None:
    prefix, _, key = ref.partition(":")
    e = Engine()
    MAKE[prefix](e, key)
    png = e.render_final(output=str(TMP / f"{prefix}-{key}.png"), spp=SPP, width=2 * W, height=2 * H)["image"]
    img = QImage(str(png)).convertToFormat(QImage.Format.Format_RGB888).scaled(
        W, H, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    out.parent.mkdir(parents=True, exist_ok=True)
    if img.isNull() or not img.save(str(out), "JPG", 88):
        raise RuntimeError(f"no picture at {png}")


def main(want: list[str]) -> int:
    rows = [r["ref"] for p in MAKE for r in SRC.find() if r["ref"].startswith(f"{p}:")]
    if want:
        rows = [r for r in rows if any(r == x or (x.endswith(":") and r.startswith(x)) for x in want)]
    else:
        rows = [r for r in rows if not SRC.lookup(r)["picture"]]
    bad = 0
    for ref in rows:
        t0 = time.monotonic()
        out = SRC.PICTURES / ref.replace(":", "/", 1)
        out = out.with_name(out.name + ".jpg")
        try:
            picture(ref, out)
        except Exception:  # noqa: BLE001 - said, and the others are still made
            traceback.print_exc()
            bad += 1
            continue
        if os.environ.get("GITHUB_ACTIONS"):  # made on a PC runner: the job log carries the picture out
            sys.stdout.write(f"VK_SHOT {out.parent.name}/{out.name} {base64.b64encode(out.read_bytes()).decode()}\n")
        sys.stdout.write(f"{ref}: saved in {time.monotonic() - t0:.0f} s\n")
        sys.stdout.flush()
    return 1 if bad else 0


if __name__ == "__main__":
    code = main(sys.argv[1:])
    sys.stdout.flush()
    os._exit(code)  # the GPU's worker threads are not waited for
