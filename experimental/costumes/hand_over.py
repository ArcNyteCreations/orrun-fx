"""A fitted costume as plain files for work on another branch, which can't open this branch's scenes yet.

    python experimental/costumes/hand_over.py SCENE.orrun FOLDER

Per garment ``GARMENT.npz``: ``rest`` and ``posed`` points (N, 3) in metres (the person's bind pose and the pose they were fitted into, both with
the person at the origin), ``triangles`` (M, 3), ``uv`` as cut. ``costume.json`` holds each garment's fabric, color and thickness, the pose and the person's spec.
The body the clothes lie on is in ``body.npz``, points in the same two poses."""

import json
import sys
from pathlib import Path

import numpy as np

from orrunfx.cloth import costume_gate, materials, worn
from orrunfx.cloth.pattern import build_garment
from orrunfx.core.commands import Engine
from orrunfx.look import LIBRARY


def main(scene: str, folder: str) -> int:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    e = Engine()
    e.load_scene(scene)
    s = e.scene
    r = next(r for r in s.outfits if r["fit"])
    c, fit = worn.person(s, r), r["fit"]
    rest, tris = worn.at_rest(c)
    np.savez_compressed(out / "body.npz", rest=rest.astype("f4"), posed=worn._skin_now(c, float(s.settings.fps), "cpu").astype("f4"), triangles=tris)
    said = {"person": dict(zip(("age", "sex"), costume_gate.PEOPLE.get(r["character"].lower(), (None, None)), strict=True)) | {"weight": 0.5}, "package": str(c.package),
            "position": list(map(float, c.position)), "pose": fit["pose"], "garments": {}, "hardware": {}}  # fmt: skip
    for g in s.garments:
        if g.name not in r["pieces"] or g.name not in fit["rest"]:
            continue
        gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
        posed = worn._points((fit["start"] or fit["rest"])[g.name])
        np.savez_compressed(out / f"{g.name}.npz", rest=worn._points(fit["rest"][g.name]).astype("f4"), posed=posed.astype("f4"), triangles=gm.triangles, uv=gm.rest)
        fabrics = sorted({p.material for p in g.panels})
        colors = {m: [round(float(v), 4) for v in look.base_color] for m in fabrics if (look := LIBRARY.get(materials.sheet(m).look or m)) is not None}
        said["garments"][g.name] = {"materials": fabrics, "colors": colors, "thickness": max(2.0 * g.contact_offset, g.solid_thickness, *(materials.sheet(m).thickness for m in fabrics)), "points": len(posed)}
    said["hardware"] = {n: v for n, v in (fit["start"] or fit["rest"]).items() if "position" in v}
    (out / "costume.json").write_text(json.dumps(said, indent=1), encoding="utf-8")
    print(json.dumps(said["garments"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:3]))
