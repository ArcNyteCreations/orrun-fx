# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready-made weather: starting points in real units, every value of which stays editable on the Weather node."""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..scene.scene import Weather


@dataclass(frozen=True)
class Preset:
    label: str
    help: str
    weather: Weather


def _w(**kw) -> Weather:
    return Weather(name="", **kw)


WEATHER_PRESETS: dict[str, Preset] = {
    "fair": Preset(
        "Fair-weather clouds", "Small white cumulus over sunny ground, base about 700 m up.",
        _w(sky="fair", ground=False, ground_heat=250.0, ground_moisture=500.0)),
    "storm": Preset(
        "Thunderstorm", "A dark sky to the horizon with lightning, and in it a simulated cluster of storm towers 12 km high "
        "with the rain it drops.",
        _w(sky="storm", lo=(-32_000.0, -32_000.0, 0.0), hi=(32_000.0, 32_000.0, 16_000.0), cell=300.0, wind=0.0,
           wind_shear=12.0, ground_heat=0.0, ground_moisture=0.0, trigger_warm=2.5, trigger_radius=6000.0,
           trigger_height=1400.0, trigger_count=7, head_start=40.0, fall="clouds", darkness=0.15,
           cover="storm", cover_gap=0.4, lightning=12.0)),
    "storm_sky": Preset(
        "Storm sky (quick)", "Ready-made storm clouds to the horizon with lightning and rain. Nothing is simulated but the "
        "wet ground.",
        _w(sky="rain", clouds=False, fall="rain", fall_rate=15.0, wind=5.0, start_wet=10.0, darkness=0.15, cover="storm",
           lightning=12.0)),
    "clouds": Preset(
        "Moving clouds", "Ready-made clouds over the whole sky: pick the kind under Sky cover. Nothing is simulated.",
        _w(sky="fair", clouds=False, ground=False, cover="broken")),
    "rain": Preset(
        "Rain", "Steady rain on wet ground, with puddles in the hollows. No clouds are simulated.",
        _w(sky="rain", clouds=False, fall="rain", fall_rate=8.0, wind=2.0, start_wet=6.0)),
    "downpour": Preset(
        "Downpour", "Heavy, wind-driven rain; hollows fill and spill over.",
        _w(sky="rain", clouds=False, fall="rain", fall_rate=40.0, wind=6.0, start_wet=15.0)),
    "snowfall": Preset(
        "Snowfall", "Calm snowfall on a few centimetres of fresh snow, piling up as you watch (time runs 60 times faster "
        "on the ground).",
        _w(sky="snow", clouds=False, fall="snow", fall_rate=3.0, wind=0.7, start_snow=0.04, time_scale=60.0)),
    "blizzard": Preset(
        "Blizzard", "Wind-driven snow that drifts into the lee of whatever stands in its way.",
        _w(sky="snow", clouds=False, fall="snow", fall_rate=8.0, wind=11.0, start_snow=0.15, time_scale=60.0)),
    "after_rain": Preset(
        "After the rain", "Wet ground and puddles, nothing falling.",
        _w(sky="rain", clouds=False, fall="none", wind=1.0, start_wet=8.0)),
}


def build(preset: str, name: str) -> Weather:
    return replace(WEATHER_PRESETS[preset].weather, name=name)


def describe() -> list[dict]:
    return [{"name": k, "label": p.label, "help": p.help} for k, p in WEATHER_PRESETS.items()]
