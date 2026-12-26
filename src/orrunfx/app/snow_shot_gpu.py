# SPDX-License-Identifier: GPL-3.0-or-later
"""Pictures of painted snow on land, final renders of scenes made with the same commands the app sends (slang-render.yml:
target=moonhome, app=true, cmd=src/orrunfx/app/snow_shot_gpu.py). Docs: docs/plans/painted-areas.md.

Pictures go to the log as base64 JPEG lines ("GROUND_SHOT <name> <part>/<parts> <data>"). ``--part NAME`` runs one;
``ORRUNFX_SHOT_DIR`` also writes files, ``ORRUNFX_SHOT_SIZE`` and ``ORRUNFX_SHOT_SPP`` set the render, ``ORRUNFX_SHOT_PARTS``
picks parts."""

from __future__ import annotations

import json
import math
import os
import sys
import time

from orrunfx.app import ground_shot_gpu as GS

# name -> (kind of snow, its settings, metres from the eye to the patch's middle, its half width and depth, the eye's height, the
# sun's height and way from the camera's back, vertical field of view)
SHOTS = {
    "old_edge": ("old", {}, 6.0, (4.0, 5.5), 1.5, (38.0, -75.0), 45.0),
    "old_low": ("old", {"depth": 0.7}, 3.2, (2.4, 3.5), 0.45, (36.0, -80.0), 40.0),
    "old_field": ("old", {"depth": 2.0, "edge": 4.0}, 45.0, (22.0, 30.0), 6.0, (38.0, -70.0), 45.0),
    "wind_low": ("wind-packed", {"depth": 0.6}, 5.0, (9.0, 12.0), 0.8, (24.0, -80.0), 45.0),
    "fresh_low": ("fresh", {"depth": 0.35, "fill": 0.5}, 5.0, (9.0, 12.0), 1.0, (38.0, -70.0), 45.0),
}


def outline(mid, ahead, half) -> list:
    """An uneven closed ring round ``mid``, ``half`` (along the view, across it) metres in size."""
    import numpy as np

    a = np.linspace(0, 2 * math.pi, 120, endpoint=False)
    r = 1 + 0.22 * np.sin(2 * a + 1) + 0.14 * np.sin(3 * a + 0.4) + 0.09 * np.sin(5 * a + 2) + 0.05 * np.sin(9 * a)
    side = np.array([-ahead[1], ahead[0]])
    return (np.asarray(mid) + np.outer(half[0] * r * np.cos(a), ahead) + np.outer(half[1] * r * np.sin(a), side)).round(3).tolist()


def shot(name: str) -> int:
    import numpy as np

    from orrunfx.core.commands import Engine
    from orrunfx.render import orrun as O
    from orrunfx.terrain import presets as TP
    from orrunfx.terrain.ground import reader

    kind, says, away, half, up, (sun, turn), fov = SHOTS[name]
    t0 = time.time()
    preset = "rocky_highlands"
    t = TP.preset(preset)
    eye, target = GS.stand(t, ("walk", 1.6, 5.0))
    ahead = np.array(target[:2]) - np.array(eye[:2])
    ahead /= np.linalg.norm(ahead)
    mid = np.array(eye[:2]) + away * ahead
    e = Engine()
    e.create_node(type="terrain_preset", name="land", params={"preset": preset})
    e.own_map_add("Snow")
    node = e.own_maps()["maps"][0]["node"]
    e.land_draw("Snow", {"kind": "area", "rings": [outline(mid, ahead, half)], "soft": 0.0})
    e.create_node(type="terrain_snow", name="laid", params={"type": kind, **says})
    e.connect("land", "terrain", "laid", "terrain")
    e.connect(node, "map", "laid", "map")
    snowy = e._terrain("laid")[1]
    at = lambda p: float(reader(snowy, 0.25)(np.array([p[0]]), np.array([p[1]]))[0])  # noqa: E731
    eye = (float(eye[0]), float(eye[1]), at(eye) + up)
    target = (float(mid[0]), float(mid[1]), at(mid) + 0.25 * up)
    e.set_render_settings(camera={"eye": list(eye), "target": list(target), "fov": fov})
    big = name.endswith("_field")
    e.terrain_build(size=512.0 if big else 256.0, cell=2.0, node="laid", fine=0.02 if big else 0.0125, follow_camera=True)
    rocks = TP.rocks_of(preset)
    if rocks:
        e.create_node(type="rock_preset", name="stones", params={"preset": rocks, "count": 6, "variants": 6, "detail": 1.4})
        e.connect("stones", "field", "terrain_build", "rocks")
    e.set_node_flag("terrain_build", "display", True)
    e.apply_light_preset(name="clear_noon", eye=(np.array(target) + 100 * (np.array(eye) - np.array(target))).tolist())
    world = e.get_lighting()["world"]
    e.set_lighting(world={**world, "sun_elevation": sun, "sun_rotation": world["sun_rotation"] + 130.0 + turn})
    d = np.array(eye) - np.array(target)
    cam = O.ShotCamera(eye=eye, target=target, fov=math.radians(fov))
    width, height = (int(v) for v in os.environ.get("ORRUNFX_SHOT_SIZE", "1600,900").split(","))
    spp = int(os.environ.get("ORRUNFX_SHOT_SPP", "192"))
    s = O.shot_from_engine(e, cam)
    sc, notes = O.build_scene(s, width, height)
    print(f"{name}: built in {time.time() - t0:.1f} s, {np.linalg.norm(d):.1f} m away, eye {eye}", flush=True)
    path = os.path.join(os.environ.get("ORRUNFX_SHOT_DIR") or os.environ.get("TEMP") or "/tmp", f"film_{name}.png")
    t0 = time.time()
    exposure = float(getattr(s.look, "exposure", 0.0) or 0.0) + float(os.environ.get("ORRUNFX_SHOT_EV", "1.0"))  # snow near white, as one photographs it
    out = O.render_scene(sc, O.Settings(width=width, height=height, spp=spp), png=path, exposure=exposure)
    print(f"{name}: final render {time.time() - t0:.1f} s, spp {spp}, exposure {exposure:.2f}, notes {json.dumps(notes + out['notes'])}", flush=True)
    from PySide6.QtGui import QImage

    GS._emit(QImage(path), name)
    return 0


def main() -> int:
    if "--part" in sys.argv:
        return shot(sys.argv[sys.argv.index("--part") + 1])
    return GS.main(tuple(SHOTS), __file__)


if __name__ == "__main__":
    sys.exit(main())
