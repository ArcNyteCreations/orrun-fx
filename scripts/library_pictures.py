# SPDX-License-Identifier: GPL-3.0-or-later
"""Make the pictures of the built-in presets the Library shows (``src/orrunfx/library/pictures/<kind>/<key>.jpg``).

    python scripts/library_pictures.py [light:portrait effect: ...]

Every picture is the real app's own view of the preset put in a scene by the command a person's click sends, drawn
off screen (a GPU, or Mesa's lavapipe on the CPU: a few minutes per kind). Without arguments, every preset that has no
picture yet; ``effect:`` makes a whole kind again. Run it after adding a preset; tests/library checks that none is
missing.
"""

from __future__ import annotations

import base64
import math
import os
import sys
import tempfile
import time
import traceback

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.update(ORRUNFX_VIEWPORT="vulkan", ORRUNFX_UI_GEO_SYNC="1", ORRUNFX_SIM_PROCESS="0",
                  ORRUNFX_LIBRARY_DIR=tempfile.mkdtemp(prefix="orrun-pictures-"))  # never the person's own library

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.library import sources as SRC  # noqa: E402

W, H = 480, 320
PASSES = int(os.environ.get("ORRUNFX_PICTURE_PASSES", "48"))  # samples a pixel for the Rendered pictures


class Studio:
    def __init__(self):
        self.w = MainWindow(layout="stage")
        self.failed: list[str] = []
        self.w.worker.failed.connect(lambda message, *_a: self.failed.append(str(message)))
        self.w.autocook_btn.setChecked(False)
        self.w.resize(1280, 800)
        self.w.show()
        self.pump()

    def pump(self, seconds: float = 0.0) -> None:
        end = time.monotonic() + seconds
        while True:
            app.processEvents()
            if self.w.pending == 0 and time.monotonic() >= end:
                break
            time.sleep(0.005)
        if self.failed:
            why, self.failed = "; ".join(self.failed), []
            raise RuntimeError(why)

    def send(self, command: str, **args) -> None:
        self.w.send_args(command, args)
        self.pump()

    def look(self, lo, hi, yaw: float, pitch: float, zoom: float = 1.0) -> None:
        cam = self.w.viewport.camera
        cam.yaw, cam.pitch = math.radians(yaw), math.radians(pitch)
        cam.frame(np.asarray(lo, float), np.asarray(hi, float))
        cam.distance *= zoom

    def picture(self, shading: str) -> QImage:
        vp = self.w.viewport
        shading = os.environ.get("ORRUNFX_PICTURE_VIEW") or shading  # "lit": a quick check of the framing on a CPU
        self.w.set_shading(shading)
        self.pump(0.1)
        img = vp.render_to_image(2 * W, 2 * H) if shading != "rendered" else None
        for _ in range(PASSES if img is None else 0):
            img = vp.render_to_image(W, H)
            app.processEvents()
        assert img is not None
        return img.convertToFormat(QImage.Format.Format_RGB888).scaled(
            W, H, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)

    # -- things to look at -------------------------------------------------------------------------------------------
    def shape(self, kind: str, name: str, **params) -> str:
        self.send("create_node", type=kind, name=name, params=params)
        return name

    def join(self, name: str, a: str, bs: list[str], **params) -> str:
        self.send("create_node", type="field_boolean", name=name, params=params)
        self.send("connect", source=a, output="field", target=name, input="a")
        for b in bs:
            self.send("connect", source=b, output="field", target=name, input="b")
        return name

    def still_life(self) -> None:
        """The plaster forms of a drawing class: a ball, a cone and a block. They show key, fill, rim and shadow."""
        ball = self.shape("field_sphere", "ball", radius=0.3, center=[-0.12, -0.28, 0.3])
        cone = self.shape("field_cone", "cone", bottom_radius=0.27, top_radius=0.0, height=1.0, center=[0.42, 0.18, 0.5])
        block = self.shape("field_box", "block", size=[0.5, 0.5, 0.72], center=[-0.42, 0.3, 0.36],
                           corner_radius=0.015, rotation=[0, 0, 24])
        self.join("forms", ball, [cone, block], mode="union")
        self.shape("field_material", "plaster", material="plasterboard")
        self.send("connect", source="forms", output="field", target="plaster", input="field")
        self.send("set_node_flag", node="plaster", flag="display")


def light(s: Studio, key: str) -> QImage:
    s.send("new_scene")
    s.still_life()
    s.look([-0.7, -0.55, 0.0], [0.7, 0.55, 1.0], 98.0, 11.0, 0.62)  # the rig is set from where the camera is
    s.w.light_preset(key)
    s.pump()
    return s.picture("rendered")


def smart(s: Studio, key: str) -> QImage:
    """A machined block with a bore and bolts: edges for wear, corners for dirt."""
    s.send("new_scene")
    base = s.shape("field_box", "base", size=[0.34, 0.24, 0.03], center=[0, 0, 0.015], corner_radius=0.005)
    body = s.shape("field_box", "body", size=[0.22, 0.16, 0.13], center=[0, 0, 0.085], corner_radius=0.014)
    boss = s.shape("field_cylinder", "boss", radius=0.06, height=0.05, edge_radius=0.004, center=[0, 0, 0.17])
    bolts = [s.shape("field_cylinder", f"bolt{i}", radius=0.013, height=0.016, edge_radius=0.002, center=[x, y, 0.036])
             for i, (x, y) in enumerate([(-0.142, -0.092), (0.142, -0.092), (-0.142, 0.092), (0.142, 0.092)])]
    s.join("casting", base, [body, boss, *bolts], mode="union", seam="round", radius=0.006)
    bore = s.shape("field_cylinder", "bore", radius=0.036, height=0.09, center=[0, 0, 0.19])
    s.join("housing", "casting", [bore], mode="subtract")
    s.send("set_node_flag", node="housing", flag="display")
    s.send("paint_smart_material", node="housing", name=key, folder=True)
    s.look([-0.15, -0.11, 0.0], [0.15, 0.11, 0.19], 298.0, 26.0, 0.85)
    s.w.light_preset("product")
    s.pump()
    return s.picture("rendered")


def effect(s: Studio, key: str) -> QImage:
    from orrunfx.gas.presets import describe

    x, y, z = next(d["size_m"] for d in describe() if d["name"] == key)
    s.send("new_scene")
    s.send("library_place", ref=f"effect:{key}", position=[0.0, 0.0, 0.0])
    s.send("step", frames={"explosion": 22, "spell_burst": 16, "dust_puff": 20, "candle": 40}.get(key, 70))
    s.look([-0.3 * x, -0.3 * y, 0.0], [0.3 * x, 0.3 * y, 0.7 * z], 285.0, 8.0, 0.9)
    return s.picture("rendered")


def terrain(s: Studio, key: str) -> QImage:
    s.send("new_scene")
    s.send("library_place", ref=f"terrain:{key}")
    s.w.light_preset("golden_hour")
    s.pump()
    s.w.frame_all()
    return s.picture("rendered")


def start(s: Studio, key: str) -> QImage:
    s.w.load_preset(key)
    s.pump()
    s.send("step", frames=30)
    return s.picture("lit")


MAKE = {"light": light, "smart": smart, "effect": effect, "terrain": terrain, "start": start}


def main(want: list[str]) -> int:
    rows = [r["ref"] for r in SRC.find() if r["ref"].partition(":")[0] in MAKE]
    if want:
        rows = [r for r in rows if any(r == x or (x.endswith(":") and r.startswith(x)) for x in want)]
    else:
        rows = [r for r in rows if not SRC.lookup(r)["picture"]]
    s, bad = Studio(), 0
    for ref in rows:
        t0 = time.monotonic()
        prefix, _, key = ref.partition(":")
        out = SRC.PICTURES / prefix / f"{key}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            ok = MAKE[prefix](s, key).save(str(out), "JPG", 86)
        except Exception:  # noqa: BLE001 - said, and the others are still made
            traceback.print_exc()
            ok, bad = False, bad + 1
        if ok and os.environ.get("GITHUB_ACTIONS"):  # made on a PC runner: the job log carries the picture out
            sys.stdout.write(f"VK_SHOT {prefix}/{key}.jpg {base64.b64encode(out.read_bytes()).decode()}\n")
        sys.stdout.write(f"{ref}: {'saved' if ok else 'NOT SAVED'} in {time.monotonic() - t0:.0f} s\n")
        sys.stdout.flush()
    return 1 if bad else 0


if __name__ == "__main__":
    code = main(sys.argv[1:])
    sys.stdout.flush()
    os._exit(code)  # the window's workers are not waited for
