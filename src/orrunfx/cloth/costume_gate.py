# SPDX-License-Identifier: GPL-3.0-or-later
"""Sew every kind of costume on people of several ages and measure how each one came out.

    python -m orrunfx.cloth.costume_gate [--out DIR] [--only tunic,coat] [--who woman,man] [--resolution 0.03]

For each fit, at rest and in the first pose of the shot: the widest seam, how deep any cloth lies in the skin, and how far
the cloth is stretched. Needs the ZOZO solver; minutes a fit on a processor, much less on a graphics card. Each fit is saved
as a scene in DIR, so it can be opened, played and rendered afterwards.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

PEOPLE = {"woman": (30, "female"), "man": (40, "male"), "child": (9, "male"), "elder": (75, "male")}
COSTUMES = {
    "tunic": "a wool tunic with long sleeves",
    "shirt_trousers": "a linen shirt, wool trousers and a leather belt with a brass buckle",
    "robe_cape": "a linen robe to the calf and a wool cape",
    "coat": "a wool coat with a collar, turned cuffs, five horn buttons and two pockets",
    "jacket": "a zipped canvas jacket with a collar, jeans",
    "gambeson": "a linen shirt, a quilted canvas gambeson and wool trousers",
    "tabard": "a linen shirt with cuffs, a wool tabard and a leather belt",
    "kilt": "a pleated wool kilt",
    "box_skirt": "a wool skirt with box pleats",
    "cloak": "a linen tunic and an ankle length hooded wool cloak with a brass clasp",
    "layers": "a linen shirt, a quilted canvas gambeson, a leather belt with a brass buckle and an open wool coat",
    "mail": "a quilted canvas gambeson, a mail hauberk, a leather belt with a brass buckle and a mail coif",
    "knight": "a quilted canvas gambeson, a mail hauberk to the thigh, a wool tabard to the knee, a leather belt, a long ragged wool cloak with a steel clasp, a wool scarf",
}
# what a fit must reach
WIDEST_SEAM, DEEPEST, STRETCHED = 0.012, 0.005, 0.05  # [m], [m], share at the 99th percentile
STRETCHED_BELT = 0.10


def depth(points: np.ndarray, body: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """How deep each point lies inside the closed body (negative: how far outside)."""
    from ..character.posing import _warp_mesh, inside_other_skin

    out = np.zeros(len(points))
    from scipy.spatial import KDTree

    d = KDTree(np.concatenate([body, body[tris].mean(1)])).query(points)[0]
    inside = np.asarray(inside_other_skin(body, tris, at=points, normals=np.zeros_like(points), mesh=_warp_mesh(body, tris)), bool)
    out[:] = np.where(inside, d, -d)
    return out


def measure(garments, shapes: dict, gaps: dict, body: np.ndarray, tris: np.ndarray, gives: np.ndarray | None = None) -> dict:
    """``gives``: the skin that was let go where the pose closes on itself (skin_folds.parted). Cloth held there lies between
    two skins, out of sight, and is counted apart (``fold_mm``)."""
    from scipy.spatial import KDTree

    from . import materials
    from .pattern import build_garment
    from .worn import _points

    out = {}
    fold = np.ones(len(body), bool)
    fold[np.unique(tris)] = False
    if gives is not None:
        fold |= gives
    near = KDTree(body)
    for g in garments:
        gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
        x, t, rest = _points(shapes[g.name]), np.asarray(gm.triangles), np.asarray(gm.rest)
        opens = np.array([(f.open_weft, f.open_warp) for f in (materials.sheet(p.material) for p in g.panels)])
        rest = rest * opens[np.asarray(gm.vertex_panel)]  # mail is stretched only once its rings are open
        deep, held = depth(x, body, tris), fold[near.query(x)[1]]
        e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
        long = np.linalg.norm(rest[e[:, 0]] - rest[e[:, 1]], axis=1)
        stretch = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) / np.maximum(long, 1e-9) - 1.0
        out[g.name] = {"points": len(x), "gap_mm": round(1e3 * gaps.get(g.name, 0.0), 2), "deep_mm": round(1e3 * float(deep[~held].max(initial=-1.0)), 2),
                       "fold_mm": round(1e3 * float(deep[held].max(initial=0.0)), 2),
                       "stretch": [round(100 * float(q), 2) for q in np.percentile(stretch, [50, 99, 100])]}  # fmt: skip
        names = np.array([p.name for p in g.panels])[np.asarray(gm.vertex_panel)]
        for word, bad, at in (("deep_at", 1e3 * np.where(held, -1.0, deep), x), ("stretch_at", 100 * stretch, x[e].mean(1))):
            worst = np.argsort(-bad)[:400:50]  # the worst place and seven of the next 400: one bad point or a whole patch
            of = names if word == "deep_at" else names[e[:, 0]]
            out[g.name][word] = [[str(of[i]), round(float(bad[i]), 1), *np.round(at[i], 2).tolist()] for i in worst]
    return out


def verdict(name: str, m: dict) -> list[str]:
    most = STRETCHED_BELT if name.endswith("belt") else STRETCHED
    return [w for w, bad in ((f"seam {m['gap_mm']} mm open", m["gap_mm"] > 1e3 * WIDEST_SEAM), (f"{m['deep_mm']} mm in the skin", m["deep_mm"] > 1e3 * DEEPEST),
                             (f"stretched {m['stretch'][1]} %", m["stretch"][1] > 100 * most)) if bad]  # fmt: skip


def played(e, who: str, frames: int, every: int = 6) -> dict:
    """The shot itself, stepped: how far the first frame is from the kept shape, and the deepest and widest of the rest."""
    from .worn import starts

    kept = {n: k["points"] for n, k in starts(e.scene).items() if "points" in k}
    first, deep, gap = 0.0, {}, {}
    for f in range(1, frames + 1):
        e.step(1)
        cloth, people = e.sim.solvers["cloth"], e.sim.solvers["character"]
        if f > 1 and f % every:
            continue
        _, _, tris, _ = cloth.bodies[who]
        body = np.asarray(cloth._x[cloth.objects[who]["start"]:cloth.objects[who]["start"] + cloth.objects[who]["count"]]) if who in cloth.objects else None
        if body is None or len(body) <= tris.max():
            body, tris = np.asarray(people.skin_mesh(who)[0], float), np.asarray(people.runs[0].triangles)
        for g in e.scene.garments:
            x = np.asarray(cloth.positions(g.name), float)
            if f == 1:
                first = max(first, float(np.linalg.norm(x - kept[g.name], axis=1).max()))
            deep[g.name] = max(deep.get(g.name, -1.0), float(depth(x, body, tris).max()))
            gap[g.name] = max(gap.get(g.name, 0.0), float(cloth.seam_gap(g.name)))
    return {"frames": frames, "first_mm": round(1e3 * first, 2), "deep_mm": {n: round(1e3 * v, 2) for n, v in deep.items()},
            "gap_mm": {n: round(1e3 * v, 2) for n, v in gap.items()}}  # fmt: skip


def one(costume: str, who: str, out: Path, resolution: float, motion: str = "", seconds: float = 2.0) -> dict:
    """One fit, its measures, and its scene. ``motion``: then the shot of that ready motion too."""
    from ..character import person as P
    from ..core.commands import Engine
    from . import worn

    age, sex = PEOPLE[who]
    note = out / "people" / f"{who}.txt"  # made once, then read back
    if not note.exists():
        made = P.build(who, P.Spec(age=age, sex=sex), out / "people", look=False)[0]
        note.write_text(str(made), encoding="utf-8")
    package = note.read_text(encoding="utf-8")
    e = Engine()
    e.create_object("character", who, package=package, tier="far")
    said = e.dress(COSTUMES[costume], character=who, resolution=resolution)
    if motion:
        e.character_motion(who, motion, frame=0, seconds=seconds)
    else:
        e.character_pose(who, "relaxed")
    stages = []
    run = worn._run

    def kept(s, *a):
        t = time.time()
        shapes, gaps = run(s, *a)
        c = s.characters[0]
        _, frames, tris, _ = s.body_frames[c.name]
        stages.append({"when": "posed" if len(frames) > 1 else "at rest", "pieces": measure(s.garments, shapes, gaps, frames[-1], tris, getattr(s, "body_gives", {}).get(c.name)), "seconds": round(time.time() - t, 1)})
        print(costume, who, stages[-1]["when"], json.dumps(stages[-1]), flush=True)
        return shapes, gaps

    setattr(worn, "_run", kept)  # noqa: B010
    try:
        e.fit_outfit(who)
    finally:
        worn._run = run
        e.save_scene(str(out / f"{costume}-{who}{motion and '-' + motion}.orrun"))
    done = {s["when"]: s for s in stages}  # the last of each: before it the outer layers are not on yet
    faults = [f"{when} {n}: {w}" for when, s in done.items() for n, m in s["pieces"].items() for w in verdict(n, m)]
    shot = None
    if motion:
        t = time.time()
        shot = played(e, who, int(round(seconds * float(e.scene.settings.fps))))
        shot["seconds"] = round(time.time() - t, 1)
        print(costume, who, motion, json.dumps(shot), flush=True)
        faults += [f"{motion} {n}: {v} mm in the skin" for n, v in shot["deep_mm"].items() if v > 1e3 * DEEPEST]
        faults += [f"{motion} {n}: seam {v} mm open" for n, v in shot["gap_mm"].items() if v > 1e3 * WIDEST_SEAM]
    return {"costume": costume, "who": who, "motion": motion, "shot": shot, "ignored": said.get("ignored", []), "stages": stages, "faults": faults}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default=",".join(COSTUMES))
    ap.add_argument("--who", default="woman")
    ap.add_argument("--resolution", type=float, default=0.03)
    ap.add_argument("--minutes", type=float, default=60.0, help="stop a fit that takes longer")
    ap.add_argument("--motion", default="", help="a ready motion to play after the fit (walk, sit...)")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    out = Path(a.out or tempfile.mkdtemp(prefix="costumes"))
    out.mkdir(parents=True, exist_ok=True)
    if a.one:
        try:
            r = one(a.only, a.who, out, a.resolution, a.motion)
        except Exception as e:  # noqa: BLE001 (reported with the others)
            traceback.print_exc()
            r = {"costume": a.only, "who": a.who, "faults": [f"{type(e).__name__}: {str(e)[:400]}"]}
        (out / f"{a.only}-{a.who}{a.motion and '-' + a.motion}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        return bool(r["faults"])
    bad = 0
    for who in a.who.split(","):
        for costume in a.only.split(","):  # each in its own process: one that dies takes no other with it
            t = time.time()
            try:
                code = subprocess.run([sys.executable, "-m", "orrunfx.cloth.costume_gate", "--one", "--only", costume, "--who", who, "--out", str(out),
                                       "--resolution", str(a.resolution), "--motion", a.motion], check=False, timeout=60 * a.minutes).returncode  # fmt: skip
            except subprocess.TimeoutExpired:
                code = f"none: over {a.minutes:g} minutes"
            f = out / f"{costume}-{who}{a.motion and '-' + a.motion}.json"
            faults = json.loads(f.read_text(encoding="utf-8"))["faults"] if f.exists() else [f"stopped with code {code}"]
            bad += bool(faults)
            print(f"== {costume} on {who}{a.motion and ', ' + a.motion}: {'; '.join(faults) or 'good'} ({time.time() - t:.0f} s)", flush=True)
    print(f"== {bad} with faults; saved in {out}")
    return bool(bad)


if __name__ == "__main__":
    raise SystemExit(main())
