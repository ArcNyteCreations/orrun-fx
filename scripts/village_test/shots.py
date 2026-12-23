# SPDX-License-Identifier: GPL-3.0-or-later
"""Pictures of the test house through the app's own Render Image path: ``python scripts/village_test/shots.py OUT [shot ...]``.
VILLAGE_PROPS: folder of the prop .glb files. VILLAGE_FINE (1): detail. VILLAGE_SIZE (1600x1067), VILLAGE_SPP (256)."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "scripts"), str(HERE.parents[1] / "tests" / "app")]

import library_pictures as LP  # noqa: E402  (also keeps the person's own Library out of this)

import house as H  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.core.value_geo_nodes import geo_node  # noqa: E402
from vk_gate import _log_shot  # noqa: E402

MADE: dict = {}


@geo_node("village_test_house", "Test House", geos=(), category="plants", copies=True, wanted=False)
def _house(G, S, p, ctx):
    """The test house. Only this script knows it."""
    return MADE["geometry"]


SKY = float(os.environ.get("VILLAGE_SKY", "100"))  # degrees: the sun over the camera's left shoulder in "outside"
EXPOSURE = -0.07  # what the preset picks for "outside"

# eye, target, width of view in degrees, light, settings
SHOTS = {
    "outside": ((-7.6, -8.6, 1.65), (0.15, -0.2, 2.25), 44, "partly_cloudy", 0.75),
    "gable": ((-6.6, -3.9, 1.75), (-3.4, -0.7, 2.75), 42, "partly_cloudy", 0.75),
    "wall": ((-3.05, -4.7, 1.45), (-1.95, -2.3, 1.42), 38, "partly_cloudy", 0.75),
    "door": ((-0.35, -5.6, 1.6), (0.75, -2.3, 1.28), 40, "partly_cloudy", 0.75),
    "shed": ((5.6, -5.9, 1.7), (4.4, -1.0, 1.65), 42, "partly_cloudy", 0.75),
    "eaves": ((-2.6, -4.0, 1.55), (-3.3, -2.5, 2.35), 40, "partly_cloudy", 0.75),
    "hearth": ((-1.25, 0.55, 1.52), (2.6, -0.18, 0.98), 62, "partly_cloudy", 5.2),
    "room": ((1.55, 1.35, 1.6), (-2.0, -1.1, 0.95), 66, "partly_cloudy", 6.3),
}


def main(argv):
    out, want = Path(argv[0]), argv[1:] or list(SHOTS)
    out.mkdir(parents=True, exist_ok=True)
    LP.skies()
    fine = float(os.environ.get("VILLAGE_FINE", "1"))
    W, HH = (int(v) for v in os.environ.get("VILLAGE_SIZE", "1600x1067").split("x"))
    spp = int(os.environ.get("VILLAGE_SPP", "256"))
    only = os.environ.get("VILLAGE_ONLY")
    t0 = time.perf_counter()
    MADE["geometry"], rep = H.build(fine, os.environ.get("VILLAGE_PROPS"), only=only.split(",") if only else None)
    rep["build_s"] = round(time.perf_counter() - t0, 1)
    print("HOUSE " + json.dumps(rep, default=str), flush=True)
    e = Engine()
    e.create_node("village_test_house", "house", {})
    e.create_node("effect_output", "shown", {})
    e.connect("house", "geometry", "shown", "geometry")
    for name in want:
        eye, target, fov, light, lift = SHOTS[name]
        e.set_render_settings(camera={"eye": list(eye), "target": list(target), "fov": float(fov)}, denoise=True, max_bounces=8 if lift < 2 else 14, clamp_indirect=0.0 if lift < 2 else 20.0)
        e.apply_light_preset(light)
        e.set_lighting(no_floor=True, world={"rotation": SKY})  # one sun for every shot; the preset turns it with the camera
        e.set_lighting(exposure=EXPOSURE + lift)
        t = time.perf_counter()
        most, stop = [0], threading.Event()
        threading.Thread(target=watch, args=(most, stop), daemon=True).start()
        r = e.render_final(output=str(out / f"{name}.png"), width=W, height=HH, spp=spp if lift < 2 else spp * 4)  # a room lit by one door and a fire needs more
        stop.set()
        print("SHOT " + json.dumps({"name": name, "s": round(time.perf_counter() - t, 1), "notes": r.get("notes"), "gpu": gpu(), "most_mib": most[0]}, default=str), flush=True)
        if os.environ.get("GITHUB_ACTIONS"):
            from PySide6.QtGui import QImage

            _log_shot(name, QImage(str(out / f"{name}.png")))
    return 0


def watch(most, stop):
    """The most the whole card held while a picture was made, MiB."""
    while gpu() and not stop.wait(0.5):
        most[0] = max(most[0], int(gpu().split()[0]))


def gpu():
    import subprocess

    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except OSError:
        return None


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
