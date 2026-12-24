# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready-made taps, hoses and drains (``create_tap``, the app's Add menu; docs/LIQUID.md "Taps, hoses and drains")."""

from __future__ import annotations

from dataclasses import dataclass, field

DOWN = (180.0, 0.0, 0.0)  # a tap's water leaves along its own Z


@dataclass(frozen=True)
class TapPreset:
    label: str
    help: str
    half: tuple[float, float, float]  # of the shape's box [m]
    lift: float  # m above the floor its middle is put at when nobody says where
    set: dict = field(default_factory=dict)  # Water settings


TAP_PRESETS: dict[str, TapPreset] = {
    "tap": TapPreset("Tap", "A tap pouring straight down, 1 litre a second",
                     (0.03, 0.03, 0.03), 0.6, {"shape": "cylinder", "rotation": DOWN, "litres": 1.0, "speed": 0.8}),
    "hose": TapPreset("Hose", "A jet at a slant, as from a hose held up; turn it, key it or let it ride on something",
                      (0.03, 0.03, 0.05), 0.5, {"shape": "cylinder", "rotation": (0.0, 50.0, 0.0), "litres": 6.0, "speed": 5.0, "spread": 2.0}),
    "shower": TapPreset("Shower", "A wide head that sprays down in a cone",
                        (0.1, 0.1, 0.01), 1.0, {"shape": "cylinder", "rotation": DOWN, "litres": 4.0, "speed": 3.0, "spread": 12.0}),
    "burst": TapPreset("Burst", "Water shooting out of a ball every way, as from a broken pipe",
                       (0.05, 0.05, 0.05), 0.5, {"shape": "sphere", "push_out": 3.0}),
    "spring": TapPreset("Overflow", "A box that is always full: its water falls and runs away, and more comes",
                        (0.1, 0.1, 0.1), 0.6, {"shape": "box"}),
    "drain": TapPreset("Drain", "Takes out all the water that reaches it, as a hole in the floor",
                       (0.05, 0.05, 0.03), 0.03, {"shape": "cylinder", "flow": "outflow"}),
    "pump": TapPreset("Pump", "Sucks 5 litres a second out of the water it stands in",
                      (0.05, 0.05, 0.05), 0.06, {"shape": "sphere", "flow": "outflow", "litres": 5.0}),
}


def describe() -> list[dict]:
    return [{"name": k, "label": p.label, "help": p.help} for k, p in TAP_PRESETS.items()]
