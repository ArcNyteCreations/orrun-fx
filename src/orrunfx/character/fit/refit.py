# SPDX-License-Identifier: GPL-3.0-or-later
"""Re-run the D1 fits and write their fitted files: ``python -m orrunfx.character.fit --refit NAME``.

Each function runs one fit and returns its ``fitted.Fitted`` record with the values as the code should hold them
(rounded to the digits the code keeps). The board's ``fitted_files`` gate then fails until the code holds them too,
so a refit lands in both places.
"""

from __future__ import annotations

from .fitted import Fitted

SM = "orrunfx.character.skin_maps:REGION_LOOK"
RG = "orrunfx.character.regions"


def hand_colour() -> list[Fitted]:
    """Back of hand (Xiao 2017) then palm (JSCC 1981, the hand's fitted values held)."""
    from orrunfx.character.skin_maps import REGION_LOOK

    from . import colour as C

    h = C.fit_back_of_hand()
    hand = {k: round(v, 2) for k, v in h.values.items()}
    look = {**REGION_LOOK, **hand, "scatter.palm_sole": 1.0}
    p = C.fit_palm(look)
    palm = {k: round(v, 2) for k, v in p.values.items()}
    loo = max(v["delta_e00"] for v in h.held_out.values())
    return [
        Fitted("hand_colour_xiao", "Back of hand minus inner arm colour of 4 groups (960 people) through the skin "
               "model: the hand's blood, its back's melanin and blood oxygen. Gate hand_colour.", ["xiao_2017"],
               "least squares on the Lab difference in SDs (each group weighted by sqrt n), each group's forearm "
               "matched by melanin, eumelanin and blood; leave one group out as the check",
               {f"{SM}[{k}]": v for k, v in hand.items()},
               result={"held_out_max_delta_e00": round(loo, 3), "at_bounds": float(len(h.at_bounds))}),
        Fitted("palm_colour_jscc", "Palm minus inner forearm colour (JSCC 1981 table III, 100 people) on the model's "
               "default skin with the hand's fitted values: the palm's blood and melanin share; palm-only scatter "
               "set neutral. Gate hand_colour (table II checks).", ["jscc_1981"],
               "least squares on the L*u*v* difference in SDs, 2 multipliers for 3 values",
               {**{f"{SM}[{k}]": v for k, v in palm.items()}, f"{SM}[scatter.palm_sole]": 1.0},
               result={"table2_max_z": max(abs(z) for z in p.held_out["table2"]["z"])}),
    ]


def nail_size() -> list[Fitted]:
    """Nail plate shares on the grown founder hand (Jung 2015, scaled by hand length)."""
    from . import nails as N
    from .gates import grown_founder

    src, sex, hl = grown_founder()
    f = N.fit_shares(src, sex, hl)
    vals = {f"{RG}:{k}": round(v, 3) for k, v in f.items()}
    return [Fitted("nail_size_jung", "Nail plate visible length and width shares of the grown founder hand fitted to "
                   "Jung 2015's per-finger means for its sex, scaled by hand length. Gate nail_size.", ["jung_2015"],
                   "weighted least squares in log size over the five fingers, 3 rounds (the plate centre moves)",
                   vals, result={"hand_length_mm": round(hl, 1), "sex": sex})]


REFITS = {"hand_colour": hand_colour, "nail_size": nail_size}
