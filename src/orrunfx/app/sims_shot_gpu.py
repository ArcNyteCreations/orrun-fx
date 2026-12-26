# SPDX-License-Identifier: GPL-3.0-or-later
"""Real-app look shots of the liquids and couplings of docs/plans/sims-together.md on a hardware GPU (slang-render's
cmd input, target=moonhome; app side, as it opens the main window): honey poured on a slab, a dam break with foam, a
crate in open sea, a gale's sea with whitecaps, a river that falls into a pool with a
crate, sand poured into water, and docs/plans/taps-and-hoses.md: a tap over a basin, the basin drained, a hose swung over crates,
a ring-shaped waterfall over a ball; and docs/MPM.md "Pouring": a sand heap, snow falling off a ring onto a ball; and a cloth
cut by a sword, a blast out of a doorway, a wall that breaks along a drawn line. Each is cooked in the app and shot in Lit and as the final render, printed
as base64 JPEG lines ("LIQUID_SHOT <name> <part>/<parts> <data>", liquid_shot_gpu.py). ``ORRUNFX_SHOT_ONLY``: names,
comma separated; ``ORRUNFX_SHOT_COARSE``: cell sizes times this (local tries on lavapipe)."""

from __future__ import annotations

import faulthandler
import math
import os
import subprocess
import sys
import time

from orrunfx.app.liquid_shot_gpu import _emit, _film
from orrunfx.app.mpm_shot_gpu import ROOT, _apt, _wait


def scenes(k: float) -> dict:
    """name -> (tank or None, objects, camera (target, distance, pitch, yaw), frames shot)"""
    return {
        "honey": (None, [
            ("rigid_box", "slab", dict(position=[0, 0, 0.03], half_extents=[0.12, 0.12, 0.03], density=2500.0)),
            ("liquid_body", "honey", dict(lo=[-0.012, -0.012, 0.12], hi=[0.012, 0.012, 0.42], cell=0.004 * k,
                                          viscosity=8.0, density=1400.0, velocity=[0, 0, -0.5]))],
            ((0, 0, 0.1), 0.7, 25.0), (12, 30)),
        "foam": (((0, 0, 0), (1.6, 0.6, 0.9)), [
            ("liquid_body", "water", dict(lo=[0, 0, 0], hi=[0.5, 0.6, 0.6], cell=0.0125 * k, foam=1.0, foam_life=4.0))],
            ((0.8, 0.3, 0.2), 2.6, 28.0), (16, 40)),
        "ocean": (None, [
            ("liquid_body", "sea", dict(lo=[-6, -6, -2.5], hi=[6, 6, 0], cell=0.125 * k, foam=1.0, foam_life=8.0,
                                        density=1025.0, ground=False, ocean_wind=11.0, ocean_fetch=8.0,
                                        ocean_extent=60.0)),
            ("rigid_box", "crate", dict(position=[0, 0, 1.6], half_extents=[0.7, 0.7, 0.7], density=450.0))],
            ((0, 0, 0), 17.0, 14.0), (24, 60)),
        "far_sea": (None, [
            ("liquid_body", "sea", dict(lo=[-6, -6, -2.5], hi=[6, 6, 0], cell=0.25 * k, foam=1.0, foam_life=8.0,
                                        density=1025.0, ground=False, ocean_wind=14.0, ocean_fetch=60.0,
                                        ocean_extent=400.0)),
            ("rigid_box", "crate", dict(position=[0, 0, 1.0], half_extents=[1.5, 1.0, 0.8], density=400.0))],
            ((0, 0, 0), 45.0, 9.0), (36,)),
        "river": (None, [
            ("liquid_body", "brook", dict(lo=[-5.6, -0.5, 1], hi=[-4.6, 0.5, 1.2], flow="spring", flow_rate=1.5,
                                          cell=0.075 * k, map_cell=0.3 * k, foam=1.0)),
            ("liquid_body", "pond", dict(lo=[0.1, -1.1, 0], hi=[5.9, 1.1, 0.6], flow="lake", cell=0.075 * k,
                                         map_cell=0.3 * k, foam=1.0)),
            ("rigid_box", "crate", dict(position=[2.5, 0, 0.8], half_extents=[0.25, 0.25, 0.25], density=400.0))],
            ((1.2, 0, 0.6), 12.0, 52.0), (72, 120)),
        "sand": (((0, 0, 0), (0.9, 0.5, 0.7)), [
            ("liquid_body", "water", dict(lo=[0, 0, 0], hi=[0.9, 0.5, 0.25], cell=0.0125 * k)),
            ("mpm_domain", "box", dict(lo=[0, 0, 0], hi=[0.9, 0.5, 0.9], cell=0.0125 * k)),
            ("mpm_body", "sand", dict(material="sand", lo=[0.33, 0.15, 0.4], hi=[0.57, 0.35, 0.68]))],
            ((0.45, 0.25, 0.18), 1.7, 20.0), (10, 30)),
        "tap": (None, [
            ("liquid_body", "tap", dict(flow="inflow", shape="cylinder", lo=[-0.012, -0.012, 0.226], hi=[0.012, 0.012, 0.24],
                                        rotation=[180, 0, 0], litres=1.0, speed=1.0, cell=0.005 * k, foam=0.5))],
            ((0, 0, 0.09), 0.75, 32.0), (18, 96)),
        "drain": (None, [
            ("liquid_body", "water", dict(lo=[-0.15, -0.11, 0.02], hi=[0.15, 0.11, 0.11], cell=0.005 * k, foam=0.5)),
            ("liquid_body", "drain", dict(flow="outflow", shape="cylinder", lo=[-0.02, -0.02, 0.005], hi=[0.02, 0.02, 0.03],
                                          cell=0.005 * k, foam=0.5))],
            ((0, 0, 0.09), 0.75, 40.0), (12, 48, 96)),
        "hose": (None, [
            ("liquid_body", "hose", dict(flow="inflow", shape="cylinder", lo=[-1.23, -0.03, 0.55], hi=[-1.17, 0.03, 0.65],
                                         rotation=[0, 82, 0], litres=9.0, speed=5.0, spread=1.5, cell=0.0125 * k, foam=1.0)),
            *(("rigid_box", f"crate{i}", dict(position=[0.2, y, z], half_extents=[0.1, 0.1, 0.1], density=150.0))
              for i, (y, z) in enumerate(((-0.35, 0.1), (0.0, 0.1), (0.35, 0.1), (-0.17, 0.305), (0.17, 0.305))))],
            ((-0.2, 0, 0.25), 2.9, 22.0), (24, 60)),
        "ring": (None, [
            ("liquid_body", "ring_water", dict(flow="inflow", shape="model", model="ring", lo=[-0.19, -0.19, 0.78], hi=[0.19, 0.19, 0.82],
                                               velocity=[0, 0, -0.8], cell=0.0125 * k, foam=1.0))],
            ((0, 0, 0.35), 2.2, 18.0), (10, 36)),
        "sand_pour": (None, [
            ("mpm_domain", "box", dict(lo=[-0.6, -0.6, 0], hi=[0.6, 0.6, 1.0], cell=0.0125 * k)),
            ("mpm_body", "sand", dict(material="sand", flow="inflow", shape="cylinder", lo=[-0.04, -0.04, 0.85], hi=[0.04, 0.04, 0.93],
                                      speed=-1.2, lasts=2.5))],
            ((0, 0, 0.35), 2.2, 18.0), (12, 60, 84)),
        "snow_pour": (None, [
            ("mpm_domain", "box", dict(lo=[-0.6, -0.6, 0], hi=[0.6, 0.6, 1.2], cell=0.0125 * k)),
            ("mpm_body", "snow", dict(material="powder_snow", flow="inflow", shape="model", model="ring", lo=[-0.19, -0.19, 0.78],
                                      hi=[0.19, 0.19, 0.82], litres=12.0, spread=6.0, uneven=0.2, lasts=2.5))],
            ((0, 0, 0.35), 2.2, 18.0), (12, 60, 84)),
        "sword_cut": (None, [
            ("garment", "flag", dict(resolution=0.03 * k, sew_time=0.0, tear=1.0, cut_by="sword", panels=[
                dict(name="f", outline=[[0, 0], [0.8, 0], [0.8, 0.8], [0, 0.8]], material="cotton", position=[-0.4, 0, 1.0],
                     rotation=[90, 0, 0])])),
            ("animated_box", "sword", dict(half_extents=[0.01, 0.4, 0.02], keys=[
                dict(time=0.0, position=[-0.75, 0, 1.6], rotation=[0, -25, 0]), dict(time=0.3, position=[0.75, 0, 1.25], rotation=[0, -25, 0])]))],
            ((0, 0, 1.2), 2.4, 8.0), (6, 12, 24)),
        "door_blast": (None, [], ((1.2, 0, 1.2), 8.0, 10.0), (6, 16, 36)),
        "drawn_crack": (None, [
            ("breakable", "wall", dict(position=[0, 0, 1.0], half_extents=[1.2, 0.08, 1.0], material="concrete", pieces=60)),
            ("rigid_box", "ram", dict(position=[0, -1.6, 1.0], half_extents=[0.15, 0.15, 0.15], density=7800.0, velocity=[0, 6, 1.2]))],
            ((0, 0, 0.9), 4.6, 12.0), (3, 8, 24)),
    }


def _pinned(send) -> None:
    send("attach", object="flag", where="f:2")


def _blast(send) -> None:
    """An explosion behind a doorway, blown out through it, with trails."""
    send("create_node", type="field_boolean", name="wall", params={"mode": "subtract"})
    send("create_node", type="field_box", name="whole", params={"size": [0.2, 4.2, 2.6], "center": [0.6, 0, 1.3]})
    send("create_node", type="field_box", name="door", params={"size": [0.6, 1.0, 2.0], "center": [0.6, 0, 1.0]})
    send("connect", source="whole", output="field", target="wall", input="a")
    send("connect", source="door", output="field", target="wall", input="b")
    send("set_node_flag", node="wall", flag="display", on=True)
    send("field_collider", node="wall", name="wall_stops")
    send("create_pyro", preset="explosion", name="blast", position=[-0.4, 0, 1.0], aim=[1, 0, 0.1], blast=12.0, trails=8)


def _crack(send) -> None:
    """A jagged line across the wall's front, and dust where the ram meets it."""
    line = ((-1.2, 0.5), (-0.7, 0.8), (-0.35, 0.7), (0.0, 1.05), (0.4, 1.1), (0.75, 1.5), (1.2, 1.6))
    send("crack_along", name="wall", points=[[x, -0.08, z] for x, z in line], strength=0.2)
    send("effect_at_hits", kind="dust", of="ram", against="wall", seconds=1.0, most=2)


def _banks(send) -> None:
    """The river's ground: a channel on a ledge, a pool under its fall and a weir, as a field that is seen and that the
    water runs over (Simulate > Use Field As Collider)."""
    parts = (("ledge", (-6, -1.8, -1), (0, 1.8, 1)), ("back", (-7.2, -2.4, -1), (-6, 2.4, 1.6)),
             ("left", (-6, 1.2, -1), (0, 2.4, 1.5)), ("right", (-6, -2.4, -1), (0, -1.2, 1.5)),
             ("pool_left", (0, 1.2, -1), (9, 2.4, 1.2)), ("pool_right", (0, -2.4, -1), (9, -1.2, 1.0)),
             ("weir", (6, -1.8, -1), (6.8, 1.8, 0.6)))
    send("create_node", type="field_boolean", name="banks", params={"mode": "union"})
    for i, (n, lo, hi) in enumerate(parts):
        send("create_node", type="field_box", name=n, params={
            "size": [b - a for a, b in zip(lo, hi, strict=True)], "center": [(a + b) / 2 for a, b in zip(lo, hi, strict=True)]})
        send("connect", source=n, output="field", target="banks", input="b" if i else "a")
    send("set_node_flag", node="banks", flag="display", on=True)
    send("field_collider", node="banks", name="ground")


def _basin(send, spout: bool = False) -> None:
    """A stone basin that holds water (its hollow 0.30 x 0.22 x 0.13 m), with a spout over it or not."""
    send("create_node", type="field_box", name="block", params={"size": [0.36, 0.28, 0.15], "center": [0, 0, 0.075], "corner_radius": 0.01})
    send("create_node", type="field_box", name="hollow", params={"size": [0.30, 0.22, 0.2], "center": [0, 0, 0.12], "corner_radius": 0.01})
    send("create_node", type="field_boolean", name="basin", params={"mode": "subtract"})
    send("connect", source="block", output="field", target="basin", input="a")
    send("connect", source="hollow", output="field", target="basin", input="b")
    send("field_collider", node="basin", name="basin_wall")
    if spout:
        send("create_node", type="field_cylinder", name="post", params={"radius": 0.016, "height": 0.24, "center": [0, 0.16, 0.13]})
        send("create_node", type="field_capsule", name="arm", params={"radius": 0.016, "length": 0.16, "center": [0, 0.08, 0.25],
                                                                      "rotation": [90, 0, 0]})
        send("create_node", type="field_boolean", name="all", params={"mode": "union"})
        for i, n in enumerate(("basin", "post", "arm")):
            send("connect", source=n, output="field", target="all", input="b" if i else "a")
    send("set_node_flag", node="all" if spout else "basin", flag="display", on=True)


def _swing(send) -> None:
    """The hose sweeps from one side to the other and back."""
    send("set_keyframes", node="hose", param="rotation", component="z", keys=[[0, -18.0, "ease"], [30, 18.0, "ease"], [60, -18.0, "ease"]])


def _ring(send) -> None:
    send("create_node", type="field_torus", name="ring", params={"major_radius": 0.17, "minor_radius": 0.02, "center": [0, 0, 0.8]})
    send("create_node", type="field_sphere", name="ball", params={"radius": 0.24, "center": [0, 0, 0.24]})
    send("set_node_flag", node="ball", flag="display", on=True)
    send("field_collider", node="ball", name="ball_wall")


BEFORE = {"river": _banks, "tap": lambda send: _basin(send, True), "drain": _basin, "ring": _ring, "snow_pour": _ring}  # what stands there, made first
AFTER = {"hose": _swing, "sword_cut": _pinned, "door_blast": _blast, "drawn_crack": _crack}


def shot(name: str) -> int:
    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow

    tank, objects, (target, distance, pitch), frames = scenes(float(os.environ.get("ORRUNFX_SHOT_COARSE", "1")))[name]
    if os.environ.get("ORRUNFX_SHOT_FRAMES"):
        frames = tuple(int(f) for f in os.environ["ORRUNFX_SHOT_FRAMES"].split(","))
    import numpy as np

    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=max(frames))
    w.resize(1400, 900)
    w.show()
    failures: list = []
    w.worker.failed.connect(failures.append)
    _wait(app, 5.0)
    w.send("new_scene")
    _wait(app, 2.0)
    if tank is not None:
        w.send("set_tank", lo=list(tank[0]), hi=list(tank[1]))
    if name in BEFORE:
        BEFORE[name](w.send)
    for kind, obj, params in objects:
        w.send("create_object", kind=kind, name=obj, **params)
    if name in AFTER:
        AFTER[name](w.send)
    if tank is not None:
        w.send("set_tank", lo=list(tank[0]), hi=list(tank[1]))
    _wait(app, 4.0)
    t0 = time.time()
    w.cook_to(max(frames))
    before, still = -1, 0
    for _ in range(15):  # a line a minute: a stuck cook shows in the log, and the cap ends it
        _wait(app, 60.0, lambda: w.cooking is None and w.last_cooked >= max(frames))
        print(f"{name}: cooked {w.last_cooked} / {max(frames)} in {time.time() - t0:.0f} s", failures[:2], flush=True)
        if w.last_cooked >= max(frames) or failures:
            break
        still = still + 1 if w.last_cooked == before else 0
        before = w.last_cooked
        if still:  # no frame in a minute: where every thread is
            faulthandler.dump_traceback(all_threads=True)
            if still == 3:
                break
        if w.cooking is None:  # the cook stopped short: go on from there
            w.cook_to(max(frames))
    cam = w.viewport.camera
    for f in (f for f in frames if f <= w.last_cooked):
        w.slider.setValue(f)
        _wait(app, 8.0)
        snap = w.viewport.snapshot
        print(name, f, getattr(snap, "stats", {}).get("liquid") if snap is not None else None, flush=True)
        cam.target, cam.distance, cam.pitch = np.array(target, float), distance, math.radians(pitch)
        w.set_shading("lit")
        _wait(app, 5.0)
        _emit(w.viewport.grab(), f"{name}_{f:03d}_lit")
        if not os.environ.get("ORRUNFX_SHOT_NO_FILM"):
            try:
                _film(w, f"{name}_{f:03d}_film")
            except Exception as e:  # noqa: BLE001 - the Lit shot is still worth having
                print(f"film {name} {f}: {type(e).__name__}: {e}", flush=True)
    w.close()
    return 1 if failures else 0


def main() -> int:
    if len(sys.argv) > 1:
        return shot(sys.argv[1])
    if not os.environ.get("ORRUNFX_SHOT_LOCAL"):
        if os.name != "nt":
            _apt()
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT)], check=True)
    only = os.environ.get("ORRUNFX_SHOT_ONLY", "").split(",") if os.environ.get("ORRUNFX_SHOT_ONLY") else scenes(1.0)
    codes = [subprocess.run([sys.executable, __file__, n], env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
                            check=False).returncode for n in only]
    return max(codes)


if __name__ == "__main__":
    sys.exit(main())
