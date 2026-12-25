# SPDX-License-Identifier: GPL-3.0-or-later
"""How tall people are at an age, and how much of that is head: published averages that ``person.shape`` is set to.

Height: CDC 2000 growth charts, stature-for-age, median (US government, public domain). Head share: Domljan, Iliev and
Jurčević Lulić 2024, "Research on Children's Body Proportions", Applied Sciences 14(16) 7185, Table 4 (stature over vertex
to gnathion, 1,307 children). Height lost with age: Sorkin, Muller and Andres 1999, Am J Epidemiol 150(9)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

CDC_YEARS = (1.0, *range(2, 21))
CDC_CM = {
    "female": (74.0, 85.0, 93.9, 100.8, 107.7, 114.7, 121.5, 127.6, 132.9, 138.0, 144.0, 151.2, 157.2, 160.4, 161.9, 162.5,
               162.9, 163.1, 163.3, 163.3),
    "male": (75.5, 86.5, 95.0, 102.2, 108.9, 115.4, 121.8, 127.9, 133.5, 138.6, 143.5, 149.1, 156.1, 163.8, 169.9, 173.5,
             175.3, 176.2, 176.6, 176.8)}  # fmt: skip
LOST_YEARS, LOST_CM = (30.0, 70.0, 80.0, 90.0), {"female": (0.0, 5.0, 8.0, 10.0), "male": (0.0, 3.0, 5.0, 7.0)}
HEADS = ((2.5, 5.65, 19), (3.5, 5.84, 126), (4.5, 6.00, 202), (5.5, 6.17, 200), (6.5, 6.36, 163), (7.5, 6.36, 55), (8.5, 6.40, 55),
         (9.5, 6.63, 67), (10.5, 6.86, 85), (11.5, 7.09, 74), (12.5, 7.44, 66), (13.5, 7.49, 70), (14.5, 7.62, 62))  # age, heads tall, children  # fmt: skip

READY = {"toddler": 2.5, "young child": 5.0, "child": 8.0, "older child": 11.0, "teenager": 15.0, "young adult": 21.0,
         "adult": 33.0, "middle-aged": 52.0, "older adult": 66.0, "elder": 80.0}  # fmt: skip


def height(age: float, sex: str) -> float:
    """Metres."""
    cm = np.interp(age, CDC_YEARS, CDC_CM[sex]) - np.interp(age, LOST_YEARS, LOST_CM[sex])
    return float(cm) / 100.0


def heads(age: float) -> float:
    """Heads tall at 2.5 to 14.5 years: the straight line through the table, each row as heavy as it has children."""
    a, h, n = np.array(HEADS).T
    k, b = np.polyfit(a, h, 1, w=np.sqrt(n))
    return float(k * age + b)


def shape_heads(points: np.ndarray) -> float:
    """Heads tall of a person's points, measured as the table is: crown to the lowest point of the chin."""
    from . import person as P

    d = P.data()
    p = points[P.part_points("body")]
    move = np.linalg.norm(d["face"][list(d["face_names"]).index("jawOpen")], axis=1)
    f = points[d["face_ids"]]
    half = 0.12 * np.ptp(f[:, 0])
    chin = f[(np.abs(f[:, 0]) < half) & (move > 0.8 * move.max()), 2].min()
    return float(np.ptp(p[:, 2]) / (p[:, 2].max() - chin))


@lru_cache(maxsize=2)
def _artists(sex: str) -> tuple[np.ndarray, np.ndarray]:
    """(the artists' ages, heads tall of their shape at each)."""
    from . import person as P

    at = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0, 16.0, 18.0])
    return at, np.array([shape_heads(P.artists_shape(a, sex)) for a in at])


def artists_age(age: float, sex: str) -> float:
    """The age whose shape by the artists has the head share people of ``age`` have."""
    if age >= 18.0:
        return age
    at, have = _artists(sex)
    first, last = HEADS[0][0], HEADS[-1][0]
    want = np.interp(age, (at[0], first, *np.arange(3.0, 14.1), last, 18.0),
                     (have[0], heads(first), *(heads(a) for a in np.arange(3.0, 14.1)), heads(last), have[-1]))  # fmt: skip
    return float(np.interp(want, have, at))
