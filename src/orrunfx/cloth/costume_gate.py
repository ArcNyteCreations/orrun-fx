# SPDX-License-Identifier: GPL-3.0-or-later
"""Sew every kind of costume on people of several ages and measure how each one came out.

    python -m orrunfx.cloth.costume_gate [--out DIR] [--only tunic,coat] [--who woman,man] [--resolution 0.03]

For each fit, at rest and in the first pose of the shot: the widest seam, how deep any cloth lies in the skin, and how far
the cloth is stretched. Minutes a fit on a processor, much less on a graphics card. Each fit is saved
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
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np

from .tuck import depth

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
    "knight": "fitted black wool trousers, a dark brown quilted canvas gambeson, a dark mail haubergeon with forearm sleeves, a narrow charcoal wool tabard to the knee, a dark brown leather belt with a brass buckle, "
              "a long ragged black wool cloak thrown back behind the shoulders with a steel clasp, a dark grey wool scarf",
}
BOOTS = ("knight",)  # these wear a pair of boots with it, from the ready outfits
# what a fit must reach
WIDEST_SEAM, DEEPEST, STRETCHED = 0.012, 0.005, 0.05  # (seam: past the cloth's own thickness, as padded edges lie side by side) [m], [m], share at the 99th percentile
STRETCHED_BELT = 0.10
BELT_FALLS = 0.12  # [m] how far a belt may settle from where it was laid: further, it has slid off the hips
SHOWS = 4e-4  # [m2] covered skin seen through the cloth, on average from thirteen sides: a patch of 2 by 2 cm


def stretched(g, gm, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The edges (E, 2) of a garment's cloth, and how much longer than cut each one is (a share)."""
    from . import materials
    from .pattern import shrunk

    t, opens = np.asarray(gm.triangles), np.array([(f.open_weft, f.open_warp) for f in (materials.sheet(p.material) for p in g.panels)])
    rest = shrunk(gm, g) * opens[np.asarray(gm.vertex_panel)]  # mail is stretched only once its rings are open
    e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
    long = np.linalg.norm(rest[e[:, 0]] - rest[e[:, 1]], axis=1)
    return e, np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) / np.maximum(long, 1e-9) - 1.0


def most_stretch(piece: str) -> float:
    return STRETCHED_BELT if piece.endswith("belt") else STRETCHED


def measure(garments, shapes: dict, gaps: dict, body: np.ndarray, tris: np.ndarray, gives: np.ndarray | None = None) -> dict:
    """``gives``: the skin that was let go where the pose closes on itself (skin_folds.parted). Cloth held there lies between
    two skins, out of sight, and is counted apart (``fold_mm``)."""
    from scipy.spatial import KDTree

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
        x = _points(shapes[g.name])
        deep, held = depth(x, body, tris), fold[near.query(x)[1]]
        e, stretch = stretched(g, gm, x)
        out[g.name] = {"points": len(x), "gap_mm": round(1e3 * gaps.get(g.name, 0.0), 2), "thick_mm": round(2e3 * g.contact_offset, 2), "deep_mm": round(1e3 * float(deep[~held].max(initial=-1.0)), 2),
                       "fold_mm": round(1e3 * float(deep[held].max(initial=0.0)), 2),
                       "stretch": [round(100 * float(q), 2) for q in np.percentile(stretch, [50, 99, 100])]}  # fmt: skip
        if g.name.endswith("belt"):
            out[g.name]["fell_mm"] = round(1e3 * float(np.median(gm.positions[:, 2]) - np.median(x[:, 2])), 1)
        names = np.array([p.name for p in g.panels])[np.asarray(gm.vertex_panel)]
        for word, bad, at in (("deep_at", 1e3 * np.where(held, -1.0, deep), x), ("stretch_at", 100 * stretch, x[e].mean(1))):
            worst = np.argsort(-bad)[:400:50]  # the worst place and seven of the next 400: one bad point or a whole patch
            of = names if word == "deep_at" else names[e[:, 0]]
            out[g.name][word] = [[str(of[i]), round(float(bad[i]), 1), *np.round(at[i], 2).tolist()] for i in worst]
    return out


def caught(garments, shapes: dict) -> dict[str, dict[str, int]]:
    """For each garment, how many edges of the clothes with it pass through its sewn seams: a loose sleeve that hung out while the one
    over it was sewn shut stays outside, though the seam itself measures closed."""
    from .pattern import build_garment
    from .worn import _points

    cloth = {g.name: (build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners), _points(shapes[g.name])) for g in garments}
    edges = {g.name: cloth[g.name][1][stretched(g, *cloth[g.name])[0]] for g in garments}
    out: dict[str, dict[str, int]] = {}
    for n, (gm, x) in cloth.items():
        p, of = np.asarray(gm.seam_pairs), np.asarray(gm.seam_of_pair)
        next_to = np.flatnonzero(of[1:] == of[:-1])  # from one pair of sewn points to the next along the seam
        (a, b), (c, d) = x[p[next_to]].swapaxes(0, 1), x[p[next_to + 1]].swapaxes(0, 1)
        strip = np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])
        hits = {m: int(_pierce(e, strip).sum()) for m, e in edges.items() if m != n and len(strip)}
        out[n] = {m: k for m, k in hits.items() if k}
    return out


def _pierce(e: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Which of the edges (E, 2, 3) pass through one of the triangles (T, 3, 3)."""
    hit = np.zeros(len(e), bool)
    lo, hi = e.min(1), e.max(1)
    for a, b, c in t:
        k = np.flatnonzero(((hi >= np.minimum(np.minimum(a, b), c)) & (lo <= np.maximum(np.maximum(a, b), c))).all(1))
        o, d = e[k, 0], e[k, 1] - e[k, 0]
        h = np.cross(d, c - a)
        det = h @ (b - a)
        ok = np.abs(det) > 1e-18
        f = 1.0 / np.where(ok, det, 1.0)
        u, q = f * ((o - a) * h).sum(1), np.cross(o - a, b - a)
        v, w = f * (d * q).sum(1), f * (q @ (c - a))
        hit[k[ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (w >= 0) & (w <= 1)]] = True
    return hit


def dressed(scene, who: str, where: list | None = None) -> tuple[dict, float]:
    """The shot's first frame as it is drawn: how deep each garment lies in the drawn skin [m], and how much covered skin shows through
    the cloth, on average from thirteen sides [m2]. Deep in a crease cloth and skin still mix; what counts is what one sees of it."""
    from . import worn as W
    from .pattern import build_garment
    from .tuck import of_outfit

    r, tuck = W.record_of(scene, who), of_outfit(scene, who)
    assert r is not None and tuck is not None
    fps = float(scene.settings.fps)
    c = W.person(scene, r)
    pts, faces, n = {}, [], 0
    for g in scene.garments:
        if g.name in r["pieces"]:
            pts[g.name] = W._points((r["fit"]["start"] or r["fit"]["rest"])[g.name])
            faces.append(np.asarray(build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners).triangles) + n)
            n += len(pts[g.name])
    cloth, cloth_tris = np.concatenate(list(pts.values())), np.concatenate(faces)
    skin = tuck(W._skin_now(c, fps, "cpu"), cloth, cloth_tris)
    return {k: float(depth(x, skin, tuck.tris).max()) for k, x in pts.items()}, showing(tuck, skin, cloth, cloth_tris, where=where)


def showing(tuck, skin: np.ndarray, cloth: np.ndarray, cloth_tris: np.ndarray, pixel: float = 0.002, where: list | None = None) -> float:
    """How much of the skin the outfit covers shows through it, on average from thirteen sides [m2]. Hands and wrists are left out.
    ``where``: filled with the worst places, as [cm2, x, y, z] in 10 cm boxes."""
    from .tuck import comes_through

    out = np.abs(tuck.rest[:, 0] - np.median(tuck.rest[:, 0]))
    under = np.zeros(len(skin), bool)
    under[tuck.under] = True
    of = (under & (out < 0.62 * out.max()))[tuck.tris].all(1)
    mid, seen, hit = skin.mean(0), 0, np.zeros(len(tuck.tris))
    for a in 2 * np.pi * np.arange(13) / 13:
        d, r = np.array([np.sin(a), np.cos(a), 0.0]), np.array([np.cos(a), -np.sin(a), 0.0])
        across, up = np.meshgrid(np.arange(-0.6, 0.6, pixel), np.arange(cloth[:, 2].min(), cloth[:, 2].max(), pixel))
        x = mid * [1, 1, 0] - 3.0 * d + across.reshape(-1, 1) * r + up.reshape(-1, 1) * [0.0, 0.0, 1.0]
        at = comes_through(skin, tuck.tris, cloth, cloth_tris, x, d)
        at = at[at >= 0]
        at = at[of[at]]
        seen += len(at)
        np.add.at(hit, at, 1)
    if where is not None:
        k = np.flatnonzero(hit)
        boxes, of_box = np.unique(np.round(10 * skin[tuck.tris[k]].mean(1)).astype(int), axis=0, return_inverse=True)
        area = np.bincount(of_box.ravel(), hit[k], len(boxes)) * 1e4 * pixel**2 / 13
        where += [[round(float(area[i]), 1), *(boxes[i] / 10).tolist()] for i in np.argsort(-area)[:6]]
    return seen * pixel**2 / 13


def verdict(name: str, m: dict) -> list[str]:
    most = most_stretch(name)
    return [w for w, bad in ((f"seam {m['gap_mm']} mm open", m["gap_mm"] - m["thick_mm"] > 1e3 * WIDEST_SEAM), (f"{m['deep_mm']} mm in the skin", m["deep_mm"] > 1e3 * DEEPEST),
                             (f"stretched {m['stretch'][1]} %", m["stretch"][1] > 100 * most), (f"{', '.join(m.get('caught', {}))} hangs out of its seams", m.get("caught")),
                             (f"fell {m.get('fell_mm')} mm", m.get("fell_mm", 0.0) > 1e3 * BELT_FALLS)) if bad]  # fmt: skip


def played(e, who: str, frames: int, every: int = 6) -> dict:
    """The shot itself, stepped: how much further the cloth jumps from the kept shape in the first frame than the body moves or the cloth
    itself moves in the next (a free hem swings a little ahead of the body all through a walk), and the deepest and widest of the rest."""
    from .pattern import build_garment
    from .tuck import drawn, of_outfit
    from .worn import starts

    kept = {n: k["points"] for n, k in starts(e.scene).items() if "points" in k}
    first, second, shows, deep, gap = 0.0, 0.0, [], {}, {}
    cut = {g.name: build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners) for g in e.scene.garments}
    pulled: dict[str, list[float]] = {n: [] for n in cut}  # each looked at frame's 99th percentile
    tuck = of_outfit(e.scene, who)
    assert tuck is not None
    for f in range(1, frames + 1):
        e.step(1)
        cloth, people = e.sim.solvers["cloth"], e.sim.solvers["character"]
        now = {g.name: np.array(cloth.positions(g.name), float) for g in e.scene.garments} if f < 3 else {}
        jump = max((float(np.percentile(np.linalg.norm(x - kept[n], axis=1), 99)) for n, x in now.items()), default=0.0)  # (a free hem still swings a little)
        first, second, kept = (jump, second, now) if f == 1 else (first, jump, now) if f == 2 else (first, second, kept)
        if f > 1 and f % every:
            continue
        body, tris = drawn(e.sim, who, np.asarray(people.skin_mesh(who)[0], float)), np.asarray(people.runs[0].triangles)
        x = [np.asarray(cloth.positions(g.name), float) for g in e.scene.garments]
        at = np.cumsum([0, *(len(v) for v in x)])
        t = np.concatenate([np.asarray(cloth.triangles(g.name)) + n for g, n in zip(e.scene.garments, at, strict=False)])
        shows.append(round(1e4 * showing(tuck, body, np.concatenate(x), t), 1))
        for g in e.scene.garments:
            x = np.asarray(cloth.positions(g.name), float)
            deep[g.name] = max(deep.get(g.name, -1.0), float(depth(x, body, tris).max()))
            pulled[g.name].append(round(100 * float(np.percentile(stretched(g, cut[g.name], x)[1], 99)), 2))
            gap[g.name] = max(gap.get(g.name, 0.0), float(cloth.seam_gap(g.name)))
    skin = e.sim.solvers["cloth"].bodies[who][1]  # a shot that starts on the move takes the cloth along
    first = max(0.0, first - max(second, float(np.linalg.norm(skin[min(1, len(skin) - 1)] - skin[0], axis=1).max())))
    # a front that opened during the shot: how far its two edges are apart now
    apart = [cloth.snap_gap(sn.name) for sn in cloth.snaps.snaps if sn.release_time is not None]
    return {"frames": frames, "opened_mm": [round(1e3 * v, 1) for v in apart], "first_mm": round(1e3 * first, 2), "shows_cm2": shows, "stretch": pulled, "deep_mm": {n: round(1e3 * v, 2) for n, v in deep.items()},
            "gap_mm": {n: round(1e3 * v, 2) for n, v in gap.items()}}  # fmt: skip


@contextmanager
def followed(garments):
    """Prints how each piece is doing after every step in here: a seam that bursts halfway is hard to place from the last frame alone."""
    from ..core.simulation import Simulation
    from .pattern import build_garment

    cut = {g.name: build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners) for g in garments}
    step, at = Simulation.step, [0]

    def told(sim, *a, **k):
        t = time.time()
        got = step(sim, *a, **k)
        cloth: Any = sim.solvers["cloth"]
        row: dict = {}
        for g in garments:
            x = np.asarray(cloth.positions(g.name))
            e, stretch = stretched(g, cut[g.name], x)
            i = int(np.argmax(stretch))
            row[g.name.split("_")[-1]] = [round(100 * float(np.percentile(stretch, 99)), 1), round(100 * float(stretch[i])), *np.round(x[e[i]].mean(0), 2).tolist(),
                                          round(1e3 * float(cloth.seam_gap(g.name)), 1), round(float(np.linalg.norm(cloth.velocities(g.name), axis=1).max()), 1)]  # fmt: skip
        at[0] += 1
        print("frame", at[0], f"{time.time() - t:.0f} s", json.dumps(row), flush=True)
        return got

    setattr(Simulation, "step", told)  # noqa: B010
    try:
        yield
    finally:
        setattr(Simulation, "step", step)  # noqa: B010


def one(costume: str, who: str, out: Path, resolution: float, motion: str = "", seconds: float = 2.0, stance: str = "") -> dict:
    """One fit, its measures, and its scene. ``motion``: then the shot of that ready motion too. ``stance``: a file with channels that
    replace the relaxed pose's, and the arm room."""
    from ..character import person as P
    from ..core.commands import Engine
    from . import room, worn

    age, sex = PEOPLE[who]
    note = out / "people" / f"{who}.txt"  # made once, then read back
    if not note.exists():
        made = P.build(who, P.Spec(age=age, sex=sex), out / "people", look=False)[0]
        note.write_text(str(made), encoding="utf-8")
    package = note.read_text(encoding="utf-8")
    e = Engine()
    e.create_object("character", who, package=package, tier="far")
    if costume in BOOTS:
        e.character_outfit(who, outfit="winter coat", without=["trousers", "coat", "coat skirt", "scarf"], pieces={"boots": {"top": 0.24}})
    said = e.dress(COSTUMES[costume], character=who, resolution=resolution)
    if motion:
        e.character_motion(who, motion, frame=0, seconds=seconds)
    else:
        e.character_pose(who, "relaxed")
    if stance:
        told, c = json.loads(Path(stance).read_text(encoding="utf-8")), e.scene.characters[0]
        c.channels.update({k: [tuple(key) for key in keys] for k, keys in told["channels"].items()})
        c.arm_room = float(told.get("arm_room", c.arm_room))
    stages = []
    run = worn._run

    def kept(s, *a):
        t = time.time()
        with followed(s.garments) if len(s.body_frames[s.characters[0].name][1]) > 1 else nullcontext():
            shapes, gaps = run(s, *a)
        worn_now: dict = {n: worn._points(k) for n, k in shapes.items() if "points" in k}
        np.savez_compressed(out / f"{costume}-{who}-worn.npz", **worn_now)  # should a later piece fail
        c = s.characters[0]
        _, frames, tris, _ = s.body_frames[c.name]
        stages.append({"when": "posed" if len(frames) > 1 else "at rest", "pieces": measure(s.garments, shapes, gaps, frames[-1], tris, getattr(s, "body_gives", {}).get(c.name)), "seconds": round(time.time() - t, 1)})
        for n, others in caught([g for g in s.garments if g.name in worn_now], shapes).items():
            stages[-1]["pieces"][n]["caught"] = others
        print(costume, who, stages[-1]["when"], json.dumps(stages[-1]), flush=True)
        return shapes, gaps

    setattr(worn, "_run", kept)  # noqa: B010
    try:
        e.fit_outfit(who)
    finally:
        worn._run = run
        e.save_scene(kept_at := str(out / f"{costume}-{who}{motion and '-' + motion}.orrun"))
    done = {s["when"]: s for s in stages}  # the last of each: before it the outer layers are not on yet
    where: list = []
    drawn, shows = dressed(e.scene, who, where)
    for n, deep in drawn.items():  # the drawn skin gives way as the solver's own body does (tuck.py)
        m = done["posed"]["pieces"][n]
        m["solver_deep_mm"], m["drawn_deep_mm"], m["deep_mm"] = m["deep_mm"], round(1e3 * deep, 2), 0.0
    print(costume, who, "drawn", json.dumps({"mm": {n: round(1e3 * v, 1) for n, v in drawn.items()}, "shows_cm2": round(1e4 * shows, 1), "shows_at": where}), flush=True)
    faults = [f"{when} {n}: {w}" for when, s in done.items() for n, m in s["pieces"].items() for w in verdict(n, m)]
    if shows > SHOWS:
        faults.append(f"posed: {1e4 * shows:.1f} cm2 of covered skin shows")
    r = worn.record_of(e.scene, who)
    assert r is not None
    round_it, big = room.of_fit(e.scene, r)
    print(costume, who, "girths cm", json.dumps({k: {n: round(100 * v) for n, v in row.items()} for k, row in round_it.items()}), flush=True)
    faults += [f"at rest {b}" for b in big]
    again = Engine()
    again.load_scene(kept_at)
    if [w["state"] for w in again.list_worn()] != ["fitted"]:
        faults.append("saved and opened again, it is no longer fitted")
    shot = None
    if motion:
        t = time.time()
        for g in e.scene.garments:
            for k in g.closures:
                e.set_closure(g.name, k["name"], opens=[0.3 * seconds, 0.6 * seconds])
        shot = played(e, who, int(round(seconds * float(e.scene.settings.fps))))
        shot["seconds"] = round(time.time() - t, 1)
        print(costume, who, motion, json.dumps(shot), flush=True)
        if max(shot["shows_cm2"]) > 1e4 * SHOWS:
            faults.append(f"{motion}: {max(shot['shows_cm2'])} cm2 of covered skin shows")
        if shot["opened_mm"] and max(shot["opened_mm"]) < 5.0:
            faults.append(f"{motion}: the front was let go but stays shut")
        if shot["first_mm"] > 1.0:
            faults.append(f"{motion}: the first frame is {shot['first_mm']} mm from the kept shape")
        faults += [f"{motion} {n}: stretched {max(v)} %" for n, v in shot["stretch"].items() if max(v) > 100 * most_stretch(n)]
        faults += [f"{motion} {n}: seam {v} mm open" for n, v in shot["gap_mm"].items() if v - stages[-1]["pieces"][n]["thick_mm"] > 1e3 * WIDEST_SEAM]
    return {"costume": costume, "who": who, "motion": motion, "shot": shot, "ignored": said.get("ignored", []), "stages": stages, "shows_cm2": round(1e4 * shows, 1), "faults": faults}


def _run_for(seconds: float, command: list[str]) -> int | None:
    """The command's exit code, or None when it took longer than ``seconds`` and was stopped."""
    try:
        return subprocess.run(command, timeout=seconds, check=False).returncode
    except subprocess.TimeoutExpired:
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default=",".join(COSTUMES))
    ap.add_argument("--who", default="woman")
    ap.add_argument("--resolution", type=float, default=0.03)
    ap.add_argument("--minutes", type=float, default=60.0, help="stop a fit that takes longer")
    ap.add_argument("--motion", default="", help="a ready motion to play after the fit (walk, sit...)")
    ap.add_argument("--stance", default="", help="a file with the pose to end the fit in (channels, arm_room)")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    out = Path(a.out or tempfile.mkdtemp(prefix="costumes"))
    out.mkdir(parents=True, exist_ok=True)
    if a.one:
        try:
            r = one(a.only, a.who, out, a.resolution, a.motion, stance=a.stance)
        except Exception as e:  # noqa: BLE001 (reported with the others)
            traceback.print_exc()
            r = {"costume": a.only, "who": a.who, "faults": [f"{type(e).__name__}: {str(e)[:400]}"]}
        (out / f"{a.only}-{a.who}{a.motion and '-' + a.motion}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        return bool(r["faults"])
    bad = 0
    for who in a.who.split(","):
        for costume in a.only.split(","):  # each in its own process: one that dies takes no other with it
            t = time.time()
            code: object = _run_for(60 * a.minutes, [sys.executable, "-m", "orrunfx.cloth.costume_gate", "--one", "--only", costume, "--who", who, "--out", str(out),
                                                     "--resolution", str(a.resolution), "--motion", a.motion, "--stance", a.stance])  # fmt: skip
            if code is None:
                code = f"none: over {a.minutes:g} minutes"
            f = out / f"{costume}-{who}{a.motion and '-' + a.motion}.json"
            faults = json.loads(f.read_text(encoding="utf-8"))["faults"] if f.exists() else [f"stopped with code {code}"]
            bad += bool(faults)
            print(f"== {costume} on {who}{a.motion and ', ' + a.motion}: {'; '.join(faults) or 'good'} ({time.time() - t:.0f} s)", flush=True)
    print(f"== {bad} with faults; saved in {out}")
    return bool(bad)


if __name__ == "__main__":
    raise SystemExit(main())
