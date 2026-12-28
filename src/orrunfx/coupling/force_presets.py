# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready-made force objects (``create_force``, the app's Add menu and the Library; docs/FORCES.md)."""

from __future__ import annotations

from dataclasses import dataclass

from ..scene.scene import ForceObject

ALONG_X = (0.0, 90.0, 0.0)  # a force points along its own Z


@dataclass(frozen=True)
class ForcePreset:
    label: str
    help: str
    force: ForceObject
    lift: float = 0.0  # m above the floor it is put at when nobody says where


FORCE_PRESETS: dict[str, ForcePreset] = {
    "wind": ForcePreset("Wind", "A gusty wind through the whole scene: cloth and hair stream, loose sand and light things fly",
                        ForceObject("", rotation=ALONG_X, speed=6.0, gusts=0.25, gust_size=2.0), 1.0),
    "fan": ForcePreset("Fan", "A jet of air from one spot, slowing as it widens",
                       ForceObject("", rotation=ALONG_X, shape="beam", speed=8.0, radius=0.25, reach=5.0, gusts=0.1, gust_size=0.3), 0.5),
    "whirlwind": ForcePreset("Vortex", "A small twister that draws things in, round and up",
                             ForceObject("", type="vortex", speed=14.0, radius=0.4, reach=4.0, height=4.0, inflow=5.0, lift=10.0,
                                         gusts=0.15, gust_size=0.5)),
    "whirlpool": ForcePreset("Water Vortex", "Turns the water it stands in; leaves everything else alone",
                             ForceObject("", type="vortex", speed=1.5, radius=0.12, reach=0.8, stir=6.0, solids=False,
                                         cloth=False, hair=False, sand=False, smoke=False, particles=False)),
    "magnet": ForcePreset("Magnetic", "Pulls iron and steel, and whatever you name as if it were iron",
                          ForceObject("", type="magnet", strength=1.3, radius=0.12, height=0.12, reach=2.0), 0.8),
    "turbulence": ForcePreset("Turbulence", "Swirling air with no direction of its own: smoke curls, light things tumble",
                              ForceObject("", type="turbulence", speed=4.0, gust_size=0.8, far=3.0), 1.0),
    "push": ForcePreset("Force", "Drives everything away from a point; below 0 it draws in",
                        ForceObject("", type="push", push=30.0, radius=0.1, falloff=1.0, far=3.0), 0.5),
    "drag": ForcePreset("Drag", "A ball of thick air that slows whatever crosses it",
                        ForceObject("", type="drag", damping=4.0, drag=0.5, far=1.0), 0.5),
    "spring": ForcePreset("Harmonic", "Holds things to a place: they swing about it and settle",
                          ForceObject("", type="spring", stiffness=40.0, damping=2.0, far=3.0), 1.0),
    "bend": ForcePreset("Bend", "Turns the path of what moves into circles, as a magnetic field turns charges",
                        ForceObject("", type="bend", bend=6.0, far=3.0), 1.0),
}


def describe() -> list[dict]:
    return [{"name": k, "label": p.label, "help": p.help} for k, p in FORCE_PRESETS.items()]
