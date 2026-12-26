# SPDX-License-Identifier: GPL-3.0-or-later
"""The flesh atlas (src/orrunfx/flesh/data) from its sources:

    python -I zanatomy_export.py Startup.blend raw.npz     in Blender's Python, for the shapes BodyParts3D lacks
    python build.py isa_BP3D_4.0_obj_99.zip raw.npz

BodyParts3D 4.0 (CC BY 4.0): dbarchive.biosciencedbc.jp. Z-Anatomy (CC BY-SA 4.0): github.com/Z-Anatomy. Needs trimesh."""
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "packages/splatchar/src"), str(ROOT / "src"), str(Path(__file__).resolve().parent)]
import splatchar.bodyrig as rig  # noqa: E402
import splatchar.bodyrig.fit as rig_fit  # noqa: E402
from atlas_skin import closed_skin  # noqa: E402
from bp3d import load  # noqa: E402
from extra import on_twin_bones  # noqa: E402
from forearm import lay, turn  # noqa: E402

from orrunfx.flesh.atlas import DATA, pack  # noqa: E402
from orrunfx.flesh.shapes import BONES, EXTRA, MUSCLES  # noqa: E402

FACES = 3000  # per shape


def measure(v, f):
    """The rig's template on the atlas skin. Its fingers touch, so its hands are let off (they are out of scope)."""
    own, gaps = rig_fit.fit, rig._hand_gaps

    def fit(*a, **k):
        r = own(*a, **k)
        r.notes.clear()
        return r

    try:
        rig_fit.fit, rig._hand_gaps = fit, lambda *a: {"left": 0.0}
        return rig.rig_mesh(v, f)
    finally:
        rig_fit.fit, rig._hand_gaps = own, gaps


def light(v, f):
    t = trimesh.Trimesh(v, f, process=True)
    if len(t.faces) > FACES:
        t = t.simplify_quadric_decimation(face_count=FACES)
    return np.asarray(t.vertices), np.asarray(t.faces)


def main(zip_, raw):
    v, f, floor = closed_skin(zip_)
    r = measure(v, f)
    metres = lambda parts: {n: (lambda q, g: (q * 1e-3 - [0, 0, floor], g))(*light(*parts[n])) for n in parts}  # noqa: E731
    main_ = metres(load(zip_, [n for n in [*BONES, *MUSCLES] if n not in EXTRA]))
    extra = metres(on_twin_bones(zip_, raw, EXTRA))
    main_, arms = turn(zip_, floor, main_, (v, f))
    skin, bind, sizes = lay(r.skin, r.bind, arms, v)
    pts = np.concatenate([q for p in (main_, extra) for q, _ in p.values()])
    lo, span = pts.min(0), float(np.ptp(pts, axis=0).max())
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / "atlas_bp3d.npz", **pack(main_, lo, span), skin=skin.astype(np.float32), bind=bind, sizes=sizes)
    np.savez_compressed(DATA / "atlas_z.npz", **pack(extra, lo, span))
    for n in ("atlas_bp3d.npz", "atlas_z.npz"):
        print(n, round((DATA / n).stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main(*sys.argv[1:3])
