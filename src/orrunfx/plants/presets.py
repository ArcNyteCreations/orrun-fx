# SPDX-License-Identifier: GPL-3.0-or-later
"""Species ready to use. Tree sizes are fitted to Tallo's measured trees (data/tallo.json); leaf sizes, arrangement and bark
are ordinary botany, as any flora gives them. Every number can be changed, and two species can be mixed."""

from __future__ import annotations

from functools import lru_cache

from .species import Branching, Crown, Flower, Herb, Leaf, Needs, PlantError, Species, Wood, check

TALLO = "size: Tallo tree database (Jucker et al. 2022, CC BY 4.0)"


def _t(name, latin, measured="", age=60.0, most=300.0, crown=(), branch=(), wood=(), leaf=(), flower=(), needs=(), rules=(), tags=("tree",)) -> Species:
    return Species(name=name, latin=latin, age=age, most_age=most, crown=Crown(**dict(crown)), branching=Branching(**dict(branch)), wood=Wood(**dict(wood)),
                   leaf=Leaf(**dict(leaf)), flower=Flower(**dict(flower)), needs=Needs(**dict(needs)), rules=dict(rules), measured=measured,
                   source=TALLO if measured else "", tags=tuple(tags))  # fmt: skip


def _broadleaves() -> dict[str, Species]:
    d = dict
    return {
        "oak": _t("Oak", "Quercus robur", "Quercus robur", 80, 700,
            d(height=24.0, height_rate=30, width=0.444, width_power=0.59, girth=0.55, clear=0.25, profile=(0.5, 0.9, 1.0, 0.95, 0.75, 0.2), uneven=0.2),
            d(angle=55, angle_top=40, gnarl=0.16, lead=0.51, fork=0.45),
            d(bark="furrowed", bark_depth=0.022, bark_size=0.05, bark_long=5, old=(0.15, 0.125, 0.10), flare=1.6),
            d(outline="lobed", lobes=4, lobe_depth=0.42, wide=0.6, length=0.10, stalk=0.006, per_shoot=6, shoot=0.10, area_index=4.6, chlorophyll=44, autumn=(3, 8, 1.5, 0.28), vein_pairs=5),
            d(kind="catkin", size=0.04, colour=(0.45, 0.5, 0.12), inner=(0.4, 0.4, 0.1), per_shoot=0.7, at=0.12, lasts=0.05, fruit="nut", fruit_size=0.026, fruit_colour=(0.20, 0.12, 0.035), fruit_per_shoot=0.25, fruit_at=0.8),
            d(warm=(5, 13), warm_most=(1, 17), wet=(0.35, 0.8), shade=0.35, bud_heat=190, turn_day=11.0)),
        "beech": _t("Beech", "Fagus sylvatica", "Fagus sylvatica", 80, 350,
            d(height=28.0, height_rate=20, width=0.85, width_power=0.42, girth=0.5, clear=0.35, profile=(0.55, 0.9, 1.0, 0.95, 0.75, 0.25)),
            d(order="two rows", angle=50, angle_top=30, gnarl=0.06, level=0.35, fork=0.7, shed=0.12),
            d(bark="smooth", bark_depth=0.002, bark_size=0.12, bark_long=0.6, old=(0.27, 0.26, 0.24), young=(0.16, 0.11, 0.08), crack=(0.12, 0.12, 0.11), rough=0.7, flare=1.7),
            d(outline="ellipse", wide=0.62, length=0.075, stalk=0.01, order="two rows", per_shoot=7, shoot=0.17, area_index=6.0, chlorophyll=40, wave=0.05, vein_pairs=8, autumn=(2.5, 9, 3, 0.22), gloss=0.45),
            d(fruit="nut", fruit_size=0.018, fruit_colour=(0.16, 0.09, 0.03), fruit_per_shoot=0.1, fruit_at=0.8),
            d(warm=(4, 12), warm_most=(1, 15), wet=(0.45, 0.8), shade=0.9, bud_heat=200, turn_day=11.0)),
        "birch": _t("Birch", "Betula pendula", "Betula pendula", 40, 120,
            d(height=28.0, height_rate=22, width=0.33, width_power=0.63, girth=0.7, clear=0.32, profile=(0.6, 0.95, 1.0, 0.85, 0.55, 0.12)),
            d(angle=42, angle_top=30, gnarl=0.06, lead=0.56, trunk_lead=0.56, fork=0.92, droop=2.4),
            d(tip=0.0013, bark="peeling", bark_depth=0.0015, bark_size=0.09, bark_long=0.3, old=(0.62, 0.60, 0.56), young=(0.13, 0.06, 0.035), crack=(0.05, 0.045, 0.04), flare=1.35, rough=0.6),
            d(outline="triangle", wide=0.75, length=0.048, stalk=0.018, teeth=0.18, per_shoot=6, shoot=0.16, hang=0.75, area_index=3.0, chlorophyll=35, autumn=(2.5, 10, 0.5, 0.03), vein_pairs=6),
            d(kind="catkin", size=0.05, colour=(0.4, 0.33, 0.10), per_shoot=0.4, at=0.08, lasts=0.05),
            d(warm=(-1, 10), warm_most=(-5, 14), wet=(0.35, 0.85), shade=0.1, bud_heat=120, turn_day=12.2)),
        "maple": _t("Maple", "Acer platanoides", "Acer saccharum", 60, 250,
            d(height=27.0, height_rate=22, width=0.60, width_power=0.51, girth=0.55, clear=0.25, profile=(0.5, 0.9, 1.0, 0.95, 0.75, 0.25)),
            d(order="opposite", angle=48, angle_top=30, gnarl=0.07, fork=0.5),
            d(bark="furrowed", bark_depth=0.009, bark_size=0.03, bark_long=7, old=(0.17, 0.15, 0.13)),
            d(outline="hand", lobes=2, lobe_depth=0.45, wide=1.12, length=0.115, stalk=0.09, order="opposite", per_shoot=6, shoot=0.13, area_index=5.0, hang=0.45, chlorophyll=40, autumn=(2.5, 9, 9, 0.03), vein_pairs=5),
            d(kind="star", size=0.009, petals=5, wide=0.4, colour=(0.55, 0.62, 0.12), per_shoot=2.0, at=0.05, lasts=0.05, fruit="winged", fruit_size=0.045, fruit_colour=(0.32, 0.30, 0.09), fruit_per_shoot=0.5, fruit_at=0.65),
            d(warm=(3, 12), warm_most=(-1, 16), wet=(0.4, 0.8), shade=0.75, bud_heat=150, turn_day=11.7)),
        "willow": _t("Weeping willow", "Salix babylonica", "", 35, 80,
            d(room=0.1, height=16.0, height_rate=30, width=0.95, width_power=0.47, girth=1.1, clear=0.2, profile=(0.95, 1.0, 1.0, 0.9, 0.65, 0.25)),
            d(how="rules", droop=0.6),
            d(tip=0.0013, bark="furrowed", bark_depth=0.02, bark_size=0.05, bark_long=6, young=(0.30, 0.27, 0.06), old=(0.17, 0.14, 0.10)),
            d(outline="spear", wide=0.13, length=0.11, stalk=0.006, teeth=0.05, per_shoot=12, shoot=0.26, hang=1.0, angle=32, area_index=3.6, chlorophyll=33, autumn=(3, 9, 0.5, 0.05), hair=0.35),
            d(), d(warm=(6, 18), warm_most=(2, 22), wet=(0.6, 1.0), wet_most=(0.4, 1.0), shade=0.1, bud_heat=70, turn_day=10.6),
            d(levels=4, shape="hemispherical", base=0.42, hang_to=0.13, branches=(0, 20, 24, 14), length=(0.8, 0.5, 1.3, 0.12), length_vary=(0, 0.2, 0.5, 0.2), joints=(14, 14, 18, 3),
              bend=(0, 40, 20, 0), bend_back=(0, 0, 0, 0), bend_vary=(60, 80, 25, 0), trunk_splits=1, splits=(0.1, 0.12, 0, 0), split_angle=(18, 25, 0, 0), split_angle_vary=(5, 8, 0, 0),
              up=(0, 0.6, -3.2, 0), down=(0, 38, 55, 40), down_vary=(0, 10, 15, 10), turn=(137.5, 137.5, 137.5, 137.5))),
        "poplar": _t("Lombardy poplar", "Populus nigra 'Italica'", "Populus nigra", 35, 100,
            d(height=30.0, height_rate=24.7, width=0.30, width_power=0.42, girth=1.2, clear=0.06, profile=(0.6, 0.9, 1.0, 0.95, 0.7, 0.2), uneven=0.08),
            d(how="rules", droop=0.3),
            d(bark="furrowed", bark_depth=0.018, bark_size=0.05, bark_long=6, old=(0.16, 0.145, 0.12)),
            d(outline="triangle", wide=0.95, length=0.065, stalk=0.04, teeth=0.08, per_shoot=7, shoot=0.13, area_index=6.5, hang=0.5, chlorophyll=38, autumn=(2.5, 10, 0.5, 0.04)),
            d(), d(warm=(6, 16), warm_most=(2, 20), wet=(0.5, 0.95), shade=0.05, bud_heat=130, turn_day=11.8),
            d(levels=4, shape="custom", custom=(0.7, 1.0, 0.4, 0.35), base=0.05, branches=(0, 90, 22, 8), length=(1.0, 0.3, 0.32, 0.35), joints=(26, 10, 5, 3), bend=(0, 22, 0, 0), bend_vary=(8, 20, 30, 20),
              up=(0, 2.2, 1.6, 0.5), down=(0, 32, 28, 35), down_vary=(0, 6, 8, 10))),
        "apple": _t("Apple", "Malus domestica", "", 25, 90,
            d(room=0.2, height=7.5, height_rate=14, width=0.62, width_power=0.55, girth=0.7, clear=0.22, profile=(0.6, 0.95, 1.0, 0.9, 0.65, 0.2), uneven=0.22),
            d(angle=60, angle_top=45, gnarl=0.22, fork=0.3, lead=0.48, segment=0.12, droop=1.6),
            d(bark="scaly", bark_depth=0.008, bark_size=0.03, bark_long=1.4, old=(0.16, 0.14, 0.12)),
            d(outline="egg", wide=0.6, length=0.075, stalk=0.022, teeth=0.1, per_shoot=6, shoot=0.10, area_index=3.4, hair=0.3, autumn=(6, 9, 1.0, 0.12)),
            d(kind="open", size=0.042, petals=5, wide=0.8, colour=(0.88, 0.74, 0.76), inner=(0.75, 0.62, 0.15), per_shoot=2.4, at=0.10, lasts=0.07, fruit="ball", fruit_size=0.072, fruit_colour=(0.42, 0.045, 0.025), fruit_per_shoot=0.16, fruit_at=0.75),
            d(warm=(5, 14), warm_most=(1, 18), wet=(0.4, 0.75), shade=0.2, bud_heat=130, turn_day=11.0)),
        "cherry": _t("Cherry", "Prunus avium", "Prunus avium", 35, 100,
            d(room=0.5, height=22.5, height_rate=18, width=0.45, width_power=0.60, girth=0.8, clear=0.25, profile=(0.55, 0.9, 1.0, 0.9, 0.65, 0.2)),
            d(angle=48, angle_top=35, gnarl=0.08, fork=0.65),
            d(bark="rings", bark_depth=0.003, bark_size=0.05, bark_long=0.25, old=(0.14, 0.07, 0.05), crack=(0.24, 0.16, 0.10), rough=0.45),
            d(outline="egg", wide=0.48, length=0.105, stalk=0.03, teeth=0.1, per_shoot=6, shoot=0.12, hang=0.6, area_index=4.0, autumn=(3, 9, 8, 0.03)),
            d(kind="open", size=0.032, petals=5, wide=0.85, colour=(0.90, 0.86, 0.86), per_shoot=5.0, at=0.08, lasts=0.06, fruit="ball", fruit_size=0.014, fruit_colour=(0.25, 0.012, 0.012), fruit_per_shoot=0.5, fruit_at=0.45),
            d(warm=(5, 13), warm_most=(2, 17), wet=(0.4, 0.75), shade=0.3, bud_heat=120, turn_day=11.6)),
        "acacia": _t("Umbrella acacia", "Vachellia tortilis", "Vachellia tortilis", 60, 200,
            d(room=0.0, height=8.0, height_rate=21, width=0.40, width_power=0.66, girth=0.45, clear=0.45, profile=(0.15, 0.35, 0.6, 0.85, 1.0, 0.95), uneven=0.1),
            d(angle=50, angle_top=60, gnarl=0.12, fork=0.35, lead=0.45, trunk_lead=0.45, level=0.35, droop=0.3, stems=1),
            d(bark="fibrous", bark_depth=0.012, bark_size=0.03, bark_long=6, old=(0.13, 0.10, 0.08), flare=1.2),
            d(outline="ellipse", compound="twice feather", leaflets=8, wide=0.3, length=0.04, stalk=0.006, per_shoot=6, shoot=0.09, area_index=1.6, chlorophyll=36, autumn=(8, 8, 1, 0.3), kept=0.8, fold=0, curl=0),
            d(kind="plume", size=0.016, colour=(0.85, 0.82, 0.62), per_shoot=0.8, at=0.4, fruit="pod", fruit_size=0.09, fruit_colour=(0.30, 0.18, 0.08), fruit_per_shoot=0.12),
            d(warm=(20, 29), warm_most=(15, 33), wet=(0.08, 0.35), wet_most=(0.03, 0.55), shade=0.0, bud_heat=10, turn_day=0.0)),
        "cedar": _t("Cedar", "Cedrus libani", "Cedrus deodara", 100, 900,
            d(height=27.0, height_rate=34, width=0.42, width_power=0.66, girth=0.6, clear=0.2, profile=(0.75, 0.95, 1.0, 0.9, 0.75, 0.45)),
            d(how="rules", droop=0.3),
            d(bark="plates", bark_depth=0.018, bark_size=0.05, bark_long=1.8, old=(0.14, 0.115, 0.095)),
            d(outline="needle", wide=0.045, length=0.027, stalk=0.0, compound="fascicle", leaflets=9, per_shoot=9, shoot=0.11, order="spiral", angle=72, hang=0.0, face_up=0.2, area_index=6.0, kept=4, chlorophyll=46, thick=2.2, veins=0),
            d(fruit="cone", fruit_size=0.09, fruit_colour=(0.20, 0.15, 0.09), fruit_per_shoot=0.02),
            d(warm=(8, 17), warm_most=(4, 21), wet=(0.3, 0.65), shade=0.3),
            d(levels=4, shape="custom", custom=(0.8, 1.0, 0.25, 0.4), base=0.14, branches=(0, 42, 40, 9), rings=11, length=(1.0, 0.45, 0.36, 0.28), joints=(20, 12, 5, 2), length_vary=(0, 0.3, 0.2, 0.1), bend=(0, -14, 0, 0), bend_vary=(30, 34, 25, 0), trunk_splits=0,
              up=(0, 0.1, 0, 0.2), down=(0, 66, 58, 50), down_vary=(0, -30, 14, 10), turn=(140, 100, -1, -1), turn_vary=(0, 60, 16, 10))),
    }  # fmt: skip


def _conifers() -> dict[str, Species]:
    d = dict
    needle = d(outline="needle", stalk=0.0, veins=0, hang=0.0, face_up=0.15, thick=2.2, fold=0, curl=8, wave=0, chlorophyll=50, autumn=(50, 10, 1, 0))
    return {
        "pine": _t("Scots pine", "Pinus sylvestris", "Pinus sylvestris", 90, 400,
            d(height=25.0, height_rate=25, width=0.208, width_power=0.72, girth=0.45, clear=0.5),
            d(how="rules", droop=0.5, keep_dead=0.3),
            d(bark="plates", bark_depth=0.018, bark_size=0.07, bark_long=2.2, old=(0.24, 0.125, 0.07), young=(0.33, 0.16, 0.07), crack=(0.05, 0.035, 0.028), flare=1.3),
            {**needle, **d(compound="fascicle", leaflets=2, wide=0.032, length=0.055, per_shoot=34, shoot=0.13, angle=42, area_index=3.2, kept=3, chlorophyll=46)},
            d(fruit="cone", fruit_size=0.05, fruit_colour=(0.20, 0.13, 0.08), fruit_per_shoot=0.10),
            d(warm=(-1, 11), warm_most=(-7, 16), wet=(0.2, 0.7), wet_most=(0.1, 0.95), shade=0.1),
            d(levels=4, shape="custom", custom=(0.55, 1.0, 0.5, 0.36), base=0.45, branches=(0, 48, 20, 8), rings=14, between=0.45, length=(1, 0.3, 0.45, 0.4), length_vary=(0, 0.35, 0.2, 0.1), joints=(24, 9, 6, 3), bend=(0, -30, -40, 0), bend_vary=(14, 50, 60, 30),
              down=(0, 75, 50, 45), down_vary=(0, -30, 10, 10), turn=(140, 72, 137, 137)), ("tree", "evergreen")),
        "spruce": _t("Norway spruce", "Picea abies", "Picea abies", 60, 350,
            d(height=45.0, height_rate=45, width=0.392, width_power=0.51, girth=0.6, clear=0.08),
            d(how="rules", droop=1.4, tips_up=0.25, keep_dead=0.3),
            d(bark="scaly", bark_depth=0.008, bark_size=0.03, bark_long=1.2, old=(0.17, 0.12, 0.095), young=(0.27, 0.14, 0.07)),
            {**needle, **d(wide=0.075, length=0.018, per_shoot=46, shoot=0.10, angle=52, area_index=7.0, kept=6, chlorophyll=54)},
            d(fruit="cone", fruit_size=0.13, fruit_colour=(0.27, 0.15, 0.07), fruit_per_shoot=0.02),
            d(warm=(-2, 8), warm_most=(-7, 12), wet=(0.45, 0.9), wet_most=(0.3, 1.0), shade=0.7),
            d(levels=4, shape="custom", custom=(0.93, 1.0, 0.12, 0.03), base=0.08, branches=(0, 150, 34, 7), rings=30, length=(1, 0.3, 0.42, 0.35), joints=(30, 9, 5, 2), bend=(0, -25, -10, 0), bend_vary=(4, 12, 20, 10),
              down=(0, 95, 55, 50), down_vary=(0, -35, 8, 10), turn=(140, 72, -1, -1), turn_vary=(0, 18, 10, 10), up=(0, 0.25, 0, 0)), ("tree", "evergreen")),
        "fir": _t("Silver fir", "Abies alba", "Abies alba", 70, 400,
            d(height=43.0, height_rate=44.5, width=0.385, width_power=0.52, girth=0.6, clear=0.12),
            d(how="rules", droop=0.4, keep_dead=0.2),
            d(bark="smooth", bark_depth=0.004, bark_size=0.05, bark_long=1.0, old=(0.26, 0.25, 0.235), young=(0.17, 0.13, 0.09), crack=(0.12, 0.11, 0.10)),
            {**needle, **d(wide=0.085, length=0.025, per_shoot=40, shoot=0.11, order="two rows", angle=70, area_index=7.5, kept=8, chlorophyll=56, face_up=0.6)},
            d(fruit="cone", fruit_size=0.14, fruit_colour=(0.24, 0.16, 0.08), fruit_per_shoot=0.004),
            d(warm=(3, 9), warm_most=(0, 13), wet=(0.55, 0.9), wet_most=(0.4, 1.0), shade=0.95),
            d(levels=4, shape="custom", custom=(0.9, 1.0, 0.18, 0.04), base=0.12, branches=(0, 130, 34, 7), rings=34, length=(1, 0.3, 0.42, 0.34), length_vary=(0, 0.14, 0.1, 0.1), joints=(28, 7, 4, 2), bend=(0, -6, 0, 0), bend_vary=(3, 8, 12, 8),
              down=(0, 82, 58, 52), down_vary=(0, -22, 8, 10), turn=(140, 72, -1, -1), turn_vary=(0, 12, 6, 6)), ("tree", "evergreen")),
    }  # fmt: skip


def _shrubs() -> dict[str, Species]:
    d = dict
    bush = d(angle=45, angle_top=35, gnarl=0.16, fork=0.1, lead=0.5, segment=0.07, cycles=16, stems=6, droop=0.6)
    return {
        "hazel": _t("Hazel", "Corylus avellana", "", 18, 80, d(room=0.2, height=5.0, height_rate=6, width=1.0, width_power=0.35, girth=0.6, clear=0.05, profile=(0.45, 0.8, 1.0, 1.0, 0.8, 0.3)),
            {**bush, **d(stems=9, segment=0.10)}, d(bark="smooth", bark_depth=0.001, old=(0.20, 0.16, 0.12), flare=1.1, tip=0.0016),
            d(outline="round", wide=0.85, length=0.085, stalk=0.012, teeth=0.16, order="two rows", per_shoot=5, shoot=0.14, area_index=3.6, hair=0.35, autumn=(4, 10, 0.5, 0.06), vein_pairs=7),
            d(kind="catkin", size=0.06, colour=(0.62, 0.50, 0.14), per_shoot=0.8, at=0.0, lasts=0.06, fruit="nut", fruit_size=0.018, fruit_colour=(0.28, 0.16, 0.07), fruit_per_shoot=0.2),
            d(warm=(4, 13), warm_most=(0, 17), wet=(0.4, 0.8), shade=0.75, bud_heat=90), (), ("shrub",)),
        "hawthorn": _t("Hawthorn", "Crataegus monogyna", "Crataegus monogyna", 30, 250, d(room=0.2, height=6.5, height_rate=10, width=0.31, width_power=0.66, girth=0.45, clear=0.12, profile=(0.5, 0.85, 1.0, 0.95, 0.7, 0.25)),
            {**bush, **d(stems=2, gnarl=0.25, angle=58, segment=0.08, cycles=20)}, d(bark="scaly", bark_depth=0.006, bark_size=0.025, bark_long=2.0),
            d(outline="lobed", lobes=2, lobe_depth=0.55, wide=0.85, length=0.042, stalk=0.014, per_shoot=6, shoot=0.06, area_index=3.6, gloss=0.55, autumn=(5, 8, 5, 0.12), vein_pairs=3),
            d(kind="open", size=0.013, petals=5, wide=0.95, colour=(0.90, 0.88, 0.84), inner=(0.6, 0.25, 0.25), per_shoot=5.0, at=0.18, lasts=0.08, fruit="ball", fruit_size=0.010, fruit_colour=(0.38, 0.02, 0.015), fruit_per_shoot=1.6, fruit_at=0.7),
            d(warm=(5, 14), warm_most=(1, 18), wet=(0.3, 0.8), shade=0.3, bud_heat=70), (), ("shrub",)),
        "heather": _t("Heather", "Calluna vulgaris", "", 8, 30, d(height=0.45, height_rate=1.5, width=0.40, width_power=0.3, girth=0.12, clear=0.0, profile=(0.6, 0.9, 1.0, 0.95, 0.8, 0.5)),
            {**bush, **d(stems=12, segment=0.022, cycles=13)}, d(bark="fibrous", bark_depth=0.0005, bark_size=0.004, tip=0.0005, flare=1.0),
            d(outline="scale", wide=0.4, length=0.004, stalk=0, per_shoot=16, shoot=0.03, order="opposite", angle=28, area_index=2.4, kept=3, veins=0, hang=0, autumn=(30, 8, 3, 0.05)),
            d(kind="bell", size=0.005, petals=4, colour=(0.50, 0.16, 0.42), inner=(0.6, 0.35, 0.5), per_shoot=5.0, at=0.55, lasts=0.2),
            d(warm=(2, 11), warm_most=(-3, 14), wet=(0.45, 0.95), shade=0.05), (), ("shrub", "evergreen")),
        "juniper": _t("Juniper", "Juniperus communis", "", 30, 200, d(room=0.2, height=3.5, height_rate=6, width=0.42, width_power=0.36, girth=0.25, clear=0.0, profile=(0.8, 1.0, 0.95, 0.8, 0.55, 0.15)),
            {**bush, **d(stems=4, angle=28, angle_top=20, up=0.25, segment=0.06, cycles=18)}, d(bark="fibrous", bark_depth=0.003, bark_size=0.012, bark_long=9, old=(0.20, 0.13, 0.09), tip=0.001),
            d(outline="needle", wide=0.11, length=0.012, stalk=0, order="whorl", per_shoot=27, shoot=0.06, angle=58, area_index=5.0, kept=4, veins=0, hang=0, chlorophyll=48, hair=0.3, autumn=(45, 9, 1, 0)),
            d(fruit="ball", fruit_size=0.007, fruit_colour=(0.045, 0.05, 0.11), fruit_per_shoot=0.8), d(warm=(-3, 11), warm_most=(-9, 16), wet=(0.15, 0.7), shade=0.15), (), ("shrub", "evergreen")),
        "sage": _t("Desert sage", "Artemisia tridentata", "", 20, 100, d(height=1.1, height_rate=4, width=0.38, width_power=0.4, girth=0.25, clear=0.0, profile=(0.6, 0.95, 1.0, 1.0, 0.8, 0.4)),
            {**bush, **d(stems=7, segment=0.04, gnarl=0.3)}, d(bark="fibrous", bark_depth=0.003, bark_size=0.01, bark_long=8, tip=0.0009),
            d(outline="wedge", wide=0.3, length=0.02, stalk=0.002, per_shoot=11, shoot=0.045, area_index=1.4, kept=2, hair=0.95, chlorophyll=22, carotenoid=6, veins=0, autumn=(18, 6, 1, 0.05)),
            d(kind="plume", size=0.07, colour=(0.62, 0.52, 0.16), per_shoot=0.35, at=0.6), d(warm=(4, 18), warm_most=(-2, 24), wet=(0.06, 0.35), wet_most=(0.02, 0.5), shade=0.0), (), ("shrub", "evergreen")),
    }  # fmt: skip


def _herbs() -> dict[str, Species]:
    d = dict

    def h(form, name, latin="", age=2.0, tags=(), crown=None, wood=None, **p) -> Species:
        return Species(name=name, latin=latin, form=form, age=age, most_age=age * 6, crown=Crown(**(crown or {})), wood=Wood(**(wood or {})), leaf=Leaf(**p.get("leaf", {})),
                       flower=Flower(**p.get("flower", {})), herb=Herb(**p.get("herb", {})), needs=Needs(**p.get("needs", {})), tags=tuple(tags))  # fmt: skip

    blade = d(outline="strap", stalk=0.0, veins=0, thick=1.4, chlorophyll=32, carotenoid=8, autumn=(4, 8, 0.5, 0.35), hang=0, vary=0.28)
    mild = d(warm=(2, 16), warm_most=(-5, 24), wet=(0.3, 0.85), shade=0.3)
    return {
        "date palm": h("palm", "Date palm", "Phoenix dactylifera", 45, ("tree", "palm"), d(height=16.0, height_rate=38, girth=0.9, width=1.1, width_power=0.35), d(bark="scaly", bark_depth=0.03, bark_size=0.11, bark_long=0.7, old=(0.19, 0.14, 0.09), lean=3, flare=1.25),
            leaf=d(outline="strap", compound="feather", leaflets=150, leaflet=0.15, length=3.4, wide=0.07, stalk=0.45, arch=62, fold=20, curl=25, chlorophyll=34, thick=2.0, hair=0.25, kept=5, autumn=(30, 8, 1, 0.1)), herb=d(count=52, lean=26),
            flower=d(fruit="drop", fruit_size=0.035, fruit_colour=(0.35, 0.13, 0.02), fruit_per_shoot=14), needs=d(warm=(18, 30), warm_most=(13, 34), wet=(0.05, 0.5), wet_most=(0.02, 0.8), shade=0.05)),
        "coconut palm": h("palm", "Coconut palm", "Cocos nucifera", 40, ("tree", "palm"), d(height=22.0, height_rate=22, girth=0.75, width=1.3, width_power=0.35), d(bark="rings", bark_depth=0.006, bark_size=0.07, bark_long=0.12, old=(0.27, 0.23, 0.19), lean=9, flare=1.7),
            leaf=d(outline="strap", compound="feather", leaflets=130, leaflet=0.19, length=4.2, wide=0.07, stalk=0.9, arch=85, fold=10, curl=70, chlorophyll=32, gloss=0.6, thick=1.8, kept=3, autumn=(28, 8, 1, 0.1)), herb=d(count=28, lean=22),
            flower=d(fruit="ball", fruit_size=0.24, fruit_colour=(0.22, 0.26, 0.05), fruit_per_shoot=1.4), needs=d(warm=(23, 30), warm_most=(20, 33), wet=(0.5, 1.0), wet_most=(0.35, 1.0), shade=0.05)),
        "meadow grass": h("grass", "Meadow grass", "Poa pratensis", 1.0, ("grass",), leaf={**blade, **d(wide=0.014)}, herb=d(count=46, spread=0.035, height=0.34, lean=26, arch=70, head="plume", head_size=0.075, leaves=3),
            flower=d(kind="plume", colour=(0.36, 0.31, 0.17), at=0.3, lasts=0.5), needs=mild),
        "lawn grass": h("grass", "Lawn grass", "Lolium perenne", 1.0, ("grass",), leaf={**blade, **d(wide=0.05, chlorophyll=38)}, herb=d(count=40, spread=0.03, height=0.07, lean=24, arch=45), needs=mild),
        "tall grass": h("grass", "Feather reed grass", "Calamagrostis", 2.0, ("grass",), leaf={**blade, **d(wide=0.009)}, herb=d(count=90, spread=0.09, height=1.0, lean=18, arch=95, head="plume", head_size=0.2, leaves=16),
            flower=d(kind="plume", colour=(0.50, 0.40, 0.24), at=0.35, lasts=0.6), needs=mild),
        "savanna grass": h("grass", "Red oat grass", "Themeda triandra", 1.0, ("grass",), leaf={**blade, **d(wide=0.008, chlorophyll=16, brown=0.10)}, herb=d(count=80, spread=0.06, height=0.7, lean=24, arch=80, head="ear", head_size=0.1, leaves=14),
            flower=d(kind="plume", colour=(0.42, 0.20, 0.09), at=0.3, lasts=0.7), needs=d(warm=(17, 28), warm_most=(12, 33), wet=(0.12, 0.45), wet_most=(0.05, 0.6), shade=0.05)),
        "wheat": h("grass", "Wheat", "Triticum aestivum", 0.6, ("grass", "crop"), leaf={**blade, **d(wide=0.03)}, herb=d(count=14, spread=0.03, height=0.62, lean=12, arch=95, head="ear", head_size=0.09, leaves=6),
            flower=d(kind="plume", colour=(0.55, 0.40, 0.16), at=0.45, lasts=0.55), needs=d(warm=(4, 20), warm_most=(0, 25), wet=(0.25, 0.7))),
        "reed": h("grass", "Common reed", "Phragmites australis", 2.0, ("grass", "water"), leaf={**blade, **d(wide=0.035, chlorophyll=36)}, herb=d(count=26, spread=0.16, height=1.7, lean=9, arch=50, head="plume", head_size=0.28, leaves=9),
            flower=d(kind="plume", colour=(0.30, 0.20, 0.15), at=0.5, lasts=0.5), needs=d(warm=(4, 22), warm_most=(-1, 27), wet=(0.85, 1.0), wet_most=(0.7, 1.0), shade=0.1)),
        "fern": h("rosette", "Male fern", "Dryopteris filix-mas", 5.0, ("fern",), leaf=d(outline="spear", compound="twice feather", leaflets=44, length=0.8, wide=0.42, stalk=0.12, fold=0, curl=10, chlorophyll=36, thick=1.3, veins=0, autumn=(3, 7, 1, 0.45)),
            herb=d(count=13, spread=0.03, height=0.8, lean=36, arch=88), needs=d(warm=(2, 15), warm_most=(-3, 20), wet=(0.55, 1.0), wet_most=(0.4, 1.0), shade=1.0)),
        "agave": h("rosette", "Agave", "Agave americana", 12.0, ("succulent",), leaf=d(outline="spear", length=1.0, wide=0.19, stalk=0.0, fold=22, curl=10, chlorophyll=17, carotenoid=4, thick=3.5, hair=0.45, veins=0, kept=8, autumn=(17, 4, 1, 0)),
            herb=d(count=34, spread=0.05, height=1.0, lean=62, arch=12), needs=d(warm=(14, 27), warm_most=(9, 33), wet=(0.05, 0.35), wet_most=(0.02, 0.5), shade=0.1)),
        "daisy": h("rosette", "Daisy", "Bellis perennis", 1.0, ("flower",), leaf=d(outline="wedge", length=0.04, wide=0.42, stalk=0.01, chlorophyll=36, hair=0.2, veins=0.2, vein_pairs=3), herb=d(count=11, spread=0.012, height=0.05, lean=74, arch=18),
            flower=d(kind="daisy", size=0.022, petals=36, wide=0.16, cup=6, colour=(0.90, 0.89, 0.87), inner=(0.80, 0.52, 0.02), per_shoot=4, at=0.1, lasts=0.75), needs=mild),
        "sunflower": h("stem", "Sunflower", "Helianthus annuus", 0.4, ("flower", "crop"), leaf=d(outline="heart", length=0.34, wide=0.85, stalk=0.12, teeth=0.08, chlorophyll=38, hair=0.4, hang=0.6, angle=70), herb=d(count=1, spread=0.0, height=1.55, lean=4, leaves=17),
            flower=d(kind="daisy", size=0.20, petals=34, wide=0.26, cup=8, colour=(0.90, 0.50, 0.01), inner=(0.12, 0.05, 0.015), per_shoot=1, nod=72, at=0.45, lasts=0.25), needs=d(warm=(8, 22), warm_most=(4, 28), wet=(0.25, 0.7), shade=0.0)),
        "poppy": h("stem", "Poppy", "Papaver rhoeas", 0.4, ("flower",), leaf=d(outline="lobed", lobes=4, lobe_depth=0.75, length=0.09, wide=0.45, stalk=0.01, hair=0.4), herb=d(count=5, spread=0.05, height=0.42, lean=22, leaves=5, arch=50),
            flower=d(kind="open", size=0.068, petals=4, wide=1.5, cup=22, nod=25, colour=(0.72, 0.022, 0.01), inner=(0.03, 0.02, 0.025), per_shoot=1, at=0.3, lasts=0.25), needs=mild),
        "bluebell": h("stem", "Bluebell", "Hyacinthoides non-scripta", 1.0, ("flower",), leaf=d(outline="strap", length=0.22, wide=0.05, stalk=0.0, veins=0, hang=0.8, gloss=0.6, angle=35), herb=d(count=3, spread=0.03, height=0.30, lean=16, leaves=3, arch=55),
            flower=d(kind="bell", size=0.018, petals=6, wide=0.42, colour=(0.16, 0.14, 0.62), inner=(0.6, 0.6, 0.5), per_shoot=8, at=0.12, lasts=0.12), needs=d(warm=(6, 12), warm_most=(3, 15), wet=(0.5, 0.85), shade=0.85)),
        "ivy": h("vine", "Ivy", "Hedera helix", 8.0, ("vine", "evergreen"), d(girth=0.1), leaf=d(outline="hand", lobes=2, lobe_depth=0.28, length=0.055, wide=0.95, stalk=0.035, gloss=0.75, chlorophyll=52, thick=2.0, kept=3, hang=0.5, autumn=(48, 9, 4, 0)),
            herb=d(count=5, spread=0.06, height=2.5, leaves=1), needs=d(warm=(6, 16), warm_most=(1, 21), wet=(0.4, 0.9), shade=0.95)),
        "liana": h("vine", "Liana", "", 15.0, ("vine", "evergreen"), d(girth=0.25), leaf=d(outline="heart", length=0.14, wide=0.8, stalk=0.06, gloss=0.7, chlorophyll=50, kept=2, hang=0.8, autumn=(48, 9, 1, 0)), herb=d(count=2, spread=0.10, height=9.0, leaves=1),
            needs=d(warm=(20, 29), warm_most=(16, 32), wet=(0.7, 1.0), wet_most=(0.55, 1.0), shade=0.9)),
        "fly agaric": h("mushroom", "Fly agaric", "Amanita muscaria", 0.05, ("mushroom",), herb=d(count=3, spread=0.09, height=0.11, lean=14, cap=0.055, cap_tall=0.55, stalk=0.2, warts=55),
            flower=d(colour=(0.55, 0.035, 0.01), inner=(0.80, 0.77, 0.70)), needs=d(warm=(0, 13), warm_most=(-4, 17), wet=(0.5, 0.95), shade=0.9)),
        "bracket fungus": h("mushroom", "Bracket fungus", "Fomes fomentarius", 4.0, ("mushroom", "on wood"), herb=d(count=4, spread=0.10, height=0.012, lean=10, cap=0.10, cap_tall=0.42, stalk=0.5),
            flower=d(colour=(0.30, 0.24, 0.18), inner=(0.42, 0.32, 0.21)), needs=d(warm=(0, 15), warm_most=(-5, 20), wet=(0.5, 1.0), shade=1.0)),
        "small mushroom": h("mushroom", "Honey fungus", "Armillaria mellea", 0.05, ("mushroom", "on wood"), herb=d(count=22, spread=0.07, height=0.075, lean=38, cap=0.026, cap_tall=0.5, stalk=0.16),
            flower=d(colour=(0.42, 0.25, 0.08), inner=(0.55, 0.42, 0.26)), needs=d(warm=(2, 16), warm_most=(-2, 20), wet=(0.5, 1.0), shade=1.0)),
        "moss": h("moss", "Cushion moss", "Leucobryum glaucum", 6.0, ("moss", "on wood", "on rock"), leaf=d(outline="spear", wide=0.22, length=0.006, shoot=0.014, per_shoot=11, angle=48, chlorophyll=20, carotenoid=7, thick=1.1, veins=0, autumn=(20, 7, 1, 0)),
            herb=d(count=700, spread=0.075, height=0.045, lean=60), needs=d(warm=(-4, 14), warm_most=(-12, 20), wet=(0.6, 1.0), wet_most=(0.45, 1.0), shade=1.0)),
    }  # fmt: skip


def _strange() -> dict[str, Species]:
    """Plants of no known world. Glow is in the look, so it lights what stands near."""
    d = dict
    oak, willow, fern = _broadleaves()["oak"], _broadleaves()["willow"], _herbs()["fern"]
    from .species import changed

    glow = changed(oak, name="Glowvein tree", latin="", measured="", source="invented", tags=("tree", "magical"), age=120.0,
        crown=d(height=15.0, height_rate=20, width=0.62, width_power=0.55, profile=(0.4, 0.85, 1.0, 1.0, 0.8, 0.3)), branching=d(gnarl=0.32, twist=9.0, angle=62, fork=0.3),
        wood=d(old=(0.055, 0.05, 0.07), young=(0.07, 0.06, 0.10), crack=(0.01, 0.01, 0.02), glow=(0.10, 0.55, 1.0), glow_strength=1.0, bark_depth=0.03, bark_size=0.07),
        leaf=d(outline="egg", lobes=0, lobe_depth=0.0, wide=0.55, length=0.11, tint=(0.30, 0.75, 2.2), chlorophyll=24, glow=(0.12, 0.65, 1.0), glow_strength=0.16, veins=0.8, vein_pairs=6, area_index=3.4, kept=2.0),
        flower=d(kind="lantern", size=0.05, petals=6, colour=(0.45, 0.80, 1.0), inner=(0.9, 0.95, 1.0), per_shoot=0.35, at=0.3, lasts=0.6, glow_strength=6.0, fruit="none", fruit_per_shoot=0.0))
    return {
        "glowvein tree": glow,
        "ember willow": changed(willow, name="Ember willow", latin="", source="invented", tags=("tree", "magical"), wood=d(old=(0.05, 0.03, 0.025), young=(0.12, 0.04, 0.02), glow=(1.0, 0.22, 0.03), glow_strength=3.5),
            leaf=d(chlorophyll=3, carotenoid=9, anthocyanin=14, glow=(1.0, 0.25, 0.04), glow_strength=0.10, veins=0.6)),
        "coil tree": changed(oak, name="Coil tree", latin="", measured="", source="invented", tags=("tree", "alien"), age=60.0, crown=d(height=11.0, height_rate=16, width=0.42, clear=0.5, profile=(0.2, 0.5, 0.85, 1.0, 0.95, 0.5)),
            branching=d(twist=34.0, gnarl=0.05, angle=70, turn=90.0, fork=0.5, droop=0.2), wood=d(bark="rings", bark_depth=0.02, bark_size=0.10, bark_long=0.25, old=(0.20, 0.13, 0.22), young=(0.30, 0.20, 0.33), crack=(0.07, 0.035, 0.09)),
            leaf=d(outline="fan", lobes=0, lobe_depth=0.0, wide=1.1, length=0.16, stalk=0.05, tint=(2.0, 0.55, 1.3), chlorophyll=22, thick=2.2, gloss=0.9, area_index=2.6, kept=3.0), flower=d(kind="none", fruit="drop", fruit_size=0.07, fruit_colour=(0.55, 0.20, 0.03), fruit_per_shoot=0.15)),
        "spire cap": Species(name="Spire cap", form="mushroom", age=8.0, most_age=60.0, source="invented", tags=("mushroom", "alien"), herb=Herb(count=5, spread=0.9, height=2.4, lean=10, cap=0.75, cap_tall=0.85, stalk=0.16),
            flower=Flower(colour=(0.16, 0.05, 0.28), inner=(0.25, 0.75, 0.68), glow_strength=0.25), needs=Needs(warm=(5, 25), warm_most=(0, 32), wet=(0.5, 1.0), shade=1.0)),
        "glass fern": changed(fern, name="Glass fern", latin="", source="invented", tags=("fern", "alien"), leaf=d(tint=(0.55, 1.1, 2.4), chlorophyll=9, carotenoid=2, thick=1.0, gloss=1.0, kept=3.0), herb=d(count=17, lean=40, arch=140)),
        "star moss": changed(_herbs()["moss"], name="Star moss", latin="", source="invented", tags=("moss", "magical", "on rock", "on wood"), leaf=d(tint=(0.5, 1.1, 1.8), glow=(0.15, 1.0, 0.7), glow_strength=0.12, chlorophyll=12)),
        "bell lantern": changed(_herbs()["bluebell"], name="Bell lantern", latin="", source="invented", tags=("flower", "magical"), herb=d(height=0.55, count=4), flower=d(size=0.034, colour=(1.0, 0.62, 0.20), glow_strength=1.2, per_shoot=6, lasts=0.6)),
    }  # fmt: skip


@lru_cache(maxsize=1)
def presets() -> dict[str, Species]:
    out = {**_broadleaves(), **_conifers(), **_shrubs(), **_herbs(), **_strange()}
    for s in out.values():
        check(s)
    return out


def preset(name: str) -> Species:
    got = presets().get(str(name).strip().lower())
    if got is None:
        raise PlantError(f"no plant called {name!r}; there are: {', '.join(presets())}")
    return got
