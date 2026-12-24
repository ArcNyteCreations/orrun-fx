# SPDX-License-Identifier: GPL-3.0-or-later
"""Rock types: how each one breaks, beds, wears and looks. Lengths are shares of the rock's joint spacing or size, so a
type reads the same on a cobble and on a cliff.

Surface roughness follows measured Hurst exponents: 0.8 for granite and basalt, 0.46 for sandstone (Ponson et al. 2007
and the work it cites); the other types take the value of the kind of break they have (grain boundaries as sandstone,
through the grain as granite)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RockType:
    label: str
    help: str
    # joints: block proportions (long, middle, up), how uneven they are, how open the cracks are
    blocks: tuple = (1.0, 0.75, 0.6)
    irregular: float = 0.35
    crack: float = 0.03
    # beds: thickness as a share of the block's height (0: none), how unevenly thick, how far soft beds are cut back
    beds: float = 0.0
    bed_vary: float = 0.5
    bed_cut: float = 0.0
    bed_wave: float = 0.0  # folded beds (gneiss, marble)
    # broken faces: roughness size (share of size), Hurst exponent, 1 = flat facets .. 0 = worn
    rough: float = 0.05
    hurst: float = 0.8
    facet: float = 0.7
    pits: float = 0.0  # holes (gas bubbles, solution pits), share of size
    round: float = 0.25  # corners worn round
    columns: bool = False  # cooling columns in place of joint blocks
    # surface: the main layer, the bands' layer, their colour multipliers
    main: str = "granite"
    band: str = "granite"
    main_tint: tuple = (1.0, 1.0, 1.0)
    band_tint: tuple = (0.8, 0.8, 0.8)
    bands: float = 0.0  # share of the rock the bands take


TYPES: dict[str, RockType] = {
    "granite": RockType("Granite", "Big, few-sided blocks with rounded corners; coarse grain.",
                        blocks=(1.0, 0.85, 0.9), irregular=0.5, crack=0.03, rough=0.035, hurst=0.8, facet=0.35, round=0.5,
                        main="granite", band="grey rock", band_tint=(0.95, 0.93, 0.92), bands=0.15),
    "basalt": RockType("Basalt", "Dark, sharp and dense; cliffs and stacks stand in columns.",
                       blocks=(0.7, 0.6, 1.4), irregular=0.25, crack=0.035, rough=0.04, hurst=0.8, facet=0.85, round=0.12,
                       columns=True, main="basalt", band="basalt", band_tint=(0.75, 0.72, 0.72), bands=0.2),
    "sandstone": RockType("Sandstone", "Level beds, soft ones worn back into ledges and hollows.",
                          blocks=(1.3, 1.0, 0.55), irregular=0.35, crack=0.02, beds=0.35, bed_vary=0.7, bed_cut=0.11,
                          rough=0.028, hurst=0.46, facet=0.2, round=0.4, main="sandstone", band="limestone",
                          band_tint=(1.0, 0.72, 0.5), bands=0.35),
    "limestone": RockType("Limestone", "Pale regular beds, open joints and rain-cut pits.",
                          blocks=(1.0, 0.9, 0.5), irregular=0.2, crack=0.05, beds=0.5, bed_vary=0.35, bed_cut=0.05,
                          rough=0.035, hurst=0.6, facet=0.4, pits=0.035, round=0.3, main="limestone", band="grey rock",
                          band_tint=(1.05, 1.0, 0.92), bands=0.25),
    "slate": RockType("Slate", "Splits into thin flat sheets with ragged edges.",
                      blocks=(1.3, 1.0, 0.22), irregular=0.6, crack=0.02, beds=0.3, bed_vary=0.8, bed_cut=0.09,
                      rough=0.028, hurst=0.75, facet=0.9, round=0.06, main="slate", band="slate",
                      band_tint=(0.7, 0.72, 0.8), bands=0.4),
    "marble": RockType("Marble", "Pale, massive, with folded grey veins.",
                       blocks=(1.0, 0.9, 0.8), irregular=0.4, crack=0.02, bed_wave=0.8, beds=0.5, bed_vary=0.9, bed_cut=0.0,
                       rough=0.045, hurst=0.8, facet=0.75, round=0.25, main="marble", band="grey rock",
                       main_tint=(1.0, 1.0, 1.0), band_tint=(0.6, 0.62, 0.66), bands=0.18),
    "gneiss": RockType("Gneiss", "Hard rock with wavy light and dark bands.",
                       blocks=(1.1, 0.8, 0.6), irregular=0.4, crack=0.03, beds=0.25, bed_vary=0.8, bed_cut=0.025, bed_wave=0.6,
                       rough=0.045, hurst=0.8, facet=0.6, round=0.35, main="grey rock", band="granite",
                       band_tint=(0.4, 0.4, 0.44), bands=0.45),
    "tuff": RockType("Volcanic tuff", "Soft, crumbly and full of holes; wears into rounded towers.",
                     blocks=(1.2, 1.1, 0.9), irregular=0.5, crack=0.02, beds=0.6, bed_vary=0.8, bed_cut=0.05,
                     rough=0.05, hurst=0.5, facet=0.1, pits=0.06, round=0.65, main="tuff", band="limestone",
                     main_tint=(1.25, 1.15, 1.0), band_tint=(1.0, 0.85, 0.7), bands=0.2),
}
