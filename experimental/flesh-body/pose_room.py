# SPDX-License-Identifier: GPL-3.0-or-later
"""How much room a lying test pose leaves the flesh, before any simulation: between the two legs' bones, and between each
bone and the floor. Flesh is as thick as it is, so where the bones leave it a few millimetres no contact can keep the skins apart.

    python experimental/flesh-body/pose_room.py body.npz points_key faces_key [cell mm]"""

import sys

import numpy as np
from scipy.spatial import KDTree

from orrunfx.flesh.check import LIES, pose
from orrunfx.flesh.tissue import PARTS


def room(model, skeleton, move: str = "lying") -> None:
    rest, x = model.pose(np.asarray(skeleton.bind, float))[0], model.pose(pose(skeleton, move, 1.0))[0]
    skin, used = np.unique(model.tri), np.zeros(len(x), bool)
    used[model.tet] = True
    bone = {p: np.nonzero(used & (model.hold == i + 1))[0] for i, p in enumerate(PARTS)}
    bone = {p: i for p, i in bone.items() if len(i)}
    main = np.argmax(model.carry[skin], 1)
    # the legs: at each skin point that faces the other leg, the flesh on both sides and what the bones leave for it
    for part in ("thigh", "shank", "foot"):
        a, b = (bone.get(f"{s} {part}") for s in ("left", "right"))
        if a is None or b is None:
            continue
        near, j = KDTree(x[b]).query(x[a])
        flesh = [KDTree(rest[skin[main == PARTS.index(f"{s} {part}")]]).query(rest[k])[0] for s, k in (("left", a), ("right", b))]
        need = np.maximum(flesh[0] + flesh[1][j], 1e-3)
        k = np.argsort(near / need)[: max(1, len(near) // 100)]
        print(f"ROOM {move} {part}s: bones {1e3 * near.min():.1f} mm apart at the least; where it is tightest (1 % of the bone) the flesh, "
              f"{1e3 * np.median(need[k]):.1f} mm at its thinnest, gets {1e3 * np.median(near[k]):.1f} mm ({100 * np.median(near[k] / need[k]):.0f} %)")
    floor = x[skin][:, 2].min() + LIES[move]
    for p, i in bone.items():
        d = x[i, 2].min() - floor
        if d < 0.02:
            print(f"ROOM {move} {p}: its bone is {1e3 * d:.1f} mm above the floor")


if __name__ == "__main__":
    from orrunfx.character.import_body import build_character
    from orrunfx.flesh.model import TissueSettings
    from orrunfx.flesh.setup import prepare

    d = np.load(sys.argv[1])
    ch, _ = build_character("body", d[sys.argv[2]].astype(float), d[sys.argv[3]])
    m = prepare(ch, "", TissueSettings(cell=float(sys.argv[4]) * 1e-3 if len(sys.argv) > 4 else 0.008), print)
    for move in LIES:
        room(m, ch.skeleton, move)
