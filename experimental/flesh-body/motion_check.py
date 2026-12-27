# SPDX-License-Identifier: GPL-3.0-or-later
"""Simulated flesh on bodies made in the app: the test poses, then whole shots with ready motions, judged at every other frame.
Everything goes the way the app goes (new_person / new_character, character_motion, flesh_setup, the scene's own simulation).

    slang-render cmd=experimental/flesh-body/motion_check.py app=true target=moonhome
    python experimental/flesh-body/motion_check.py ONE woman final walk 48     (one shot; "rough" for final: a quick try without a card)
    python experimental/flesh-body/motion_check.py ONE woman final lying 0     (one test pose)

    python experimental/flesh-body/motion_check.py ONE C:/bodies/her/her.usda final run 48     (a character package instead of a made body)

The end of the log has one line per pose and shot, with every mark that was missed."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEEP = Path(os.environ.get("ORRUNFX_CHARACTER_DIR") or Path(tempfile.gettempdir()) / "orrun-motion-check")  # the bodies; main() removes its own
BODIES = ("woman", "man", "grown")
SHOTS = ("poses", "walk", "run")
MARKED = ("inside_out_pct", "crossed_pct", "stretch_p99", "longest", "volume_pct", "muscle_pct")
BONES = ("bone_out_mm", "bone_in_mm")  # looked at in every fourth frame


def make(e, who: str) -> str:
    """The body, once: its package and its fitted flesh are kept between the calls."""
    if who.endswith(".usda"):
        e.create_object("character", Path(who).stem, package=who, tier="far")
        return who
    kept = KEEP / f"{who}.txt"
    if kept.exists():
        e.create_object("character", who, package=kept.read_text(), tier="far")
        return kept.read_text()
    if who == "grown":
        e.new_character(who, people="", sex=0.0)
    else:
        e.new_person(who, age=30 if who == "woman" else 45, sex="female" if who == "woman" else "male", weight=0.5 if who == "woman" else 0.8, look=False)
    kept.parent.mkdir(parents=True, exist_ok=True)
    package = next(c.package for c in e.scene.characters if c.name == who)
    kept.write_text(package)
    return package


def where(s) -> dict:
    """The body parts whose skin is crossed, by the joint that moves that skin most, with how many triangles each has."""
    from collections import Counter

    import numpy as np
    from scipy.spatial import KDTree

    from orrunfx.solid.checks import crossings

    tri = np.asarray(s.model.tri)[crossings(s.nodes, s.model.tri, which=True)]
    if not len(tri):
        return {}
    near = KDTree(s.rest).query(np.asarray(s.model.x)[tri].mean(1))[1]
    return dict(Counter(s.character.skeleton.joints[j] for j in s.W[near].argmax(1)).most_common(6))


class Breasts:
    """How far each breast's tip travels on the chest, for the measurements in docs/plans/flesh-sim.md ("Breasts")."""

    def __init__(self, s):
        import numpy as np

        near = s.model.bust.near[:, :2] if s.model.bust else np.zeros((len(s.model.x), 0))
        self.tip = [int(np.argmin(np.where(near[:, i] > 0.5, s.model.x[:, 1], 9))) for i in range(near.shape[1]) if (near[:, i] > 0.5).any()]
        self.chest, self.rows = next(i for i, n in enumerate(s.character.skeleton.joints) if n == "c_spine3"), []

    def see(self, s) -> None:
        if self.tip:
            turn = s.world[self.chest, :3, :3] @ s.inv[self.chest, :3, :3]
            self.rows.append((s.nodes[self.tip] - s.placed[0][self.tip]) @ turn)  # beside where the bones alone carry it, in the chest's directions

    def said(self, s, skip: int) -> dict:
        import numpy as np

        if not self.tip:
            return {"breasts": "none found"}
        r = 100 * np.array(self.rows[skip:])
        v = lambda a: [round(float(q), 2) for q in a]  # noqa: E731
        return {"ml": v(1e6 * np.array(s.model.bust.volume)), "support": [p["support"] for p in s.model.bust.of[:2]], "up_cm": v(np.ptp(r[..., 2], 0)),
                "forward_cm": v(np.ptp(r[..., 1], 0)), "side_cm": v(np.ptp(r[..., 0], 0)), "furthest_cm": v(np.linalg.norm(r, axis=2).max(0))}  # fmt: skip


def one(who: str, quality: str, shot: str, frames: int) -> None:
    import numpy as np

    from orrunfx.core.commands import Engine
    from orrunfx.core.simulation import Simulation
    from orrunfx.flesh.check import MARKS, MOVES, BonesSeen, judge, run, shown

    e = Engine()
    t = time.perf_counter()
    package = make(e, who)
    who = Path(who).stem
    if shot not in ("poses", "setup", *MOVES):
        e.character_motion(who, shot, seconds=frames / e.scene.settings.fps)
    e.flesh_setup(who, quality="draft" if quality == "rough" else "final" if quality == "fine" else quality)
    if quality == "fine":
        e.flesh_set(who, settings={"substeps": 48})
    if quality == "rough":  # only to see that the script runs, on a processor
        e.flesh_set(who, settings={"cell": 0.02, "substeps": 4, "newton": 1, "cg": 10})
    print(f"SETUP {who} {quality} {time.perf_counter() - t:.0f} s", flush=True)
    if shot == "setup":
        return
    sim = Simulation(e.scene)
    s = sim.solvers["character"].runs[0].flesh
    bones = BonesSeen(s.character, package)
    rows = []
    if shot == "poses" or shot in MOVES:
        for m in MOVES if shot == "poses" else [shot]:
            r = {**run(s, m), **bones.judge(s.goal, s.points())}
            r["misses"] = [*r["misses"], *(k for k in BONES if r[k] > MARKS[k])]
            print("RESULT", who, quality, m, json.dumps({k: v for k, v in r.items() if k != "move"}), flush=True)
        return
    ms, seen, rig, breasts = [], [], [], Breasts(s)
    for f in range(1, frames + 1):
        t = time.perf_counter()
        sim.step(1)
        ms.append(1e3 * (time.perf_counter() - t))
        x = s.points()
        seen.append(x)
        rig.append(s.anchors())
        breasts.see(s)
        if f % 2 == 0:
            rows.append({"frame": f, **judge(s.model, s.nodes), **shown(s.rest, s.faces, x), "where": where(s)} | (bones.judge(s.goal, x) if f % 4 == 0 else {}))
            print("FRAME", who, shot, json.dumps(rows[-1]), flush=True)
    print("BREASTS", who, quality, shot, json.dumps(breasts.said(s, min(frames // 2, round(e.scene.settings.fps)))), flush=True)  # once it has settled in
    worst = {k: max((r[k] for r in rows), key=abs) for k in MARKED}
    # a skin that shakes jumps back and forth between frames far more than the skeleton's own skin does
    def jolt(p):
        p = np.array(p)
        return round(1e3 * float(np.linalg.norm(p[2:] - 2 * p[1:-1] + p[:-2], axis=2).max()), 1)

    for k in ("bone_out", "bone_in"):
        at = max((r for r in rows if k in r), key=lambda r: r[f"{k}_mm"], default={})
        worst |= {q: at.get(q, "") for q in (f"{k}_mm", k)}
    print("RESULT", who, quality, shot, json.dumps({"ms_frame": round(float(np.median(ms))), "ms_worst": round(max(ms[1:])), **worst,
          "muscle": max(rows, key=lambda r: abs(r["muscle_pct"]))["muscle"], "jolt_mm": jolt(seen), "rig_jolt_mm": jolt(rig),
          "missed_frames": sum(bool(r["misses"]) for r in rows), "judged_frames": len(rows),
          "misses": [k for k in MARKED + BONES if abs(worst[k]) > MARKS[k]]}), flush=True)  # fmt: skip


def main(short: bool = False, shots=SHOTS) -> None:
    if sys.argv[1:2] == ["ONE"]:
        one(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
        return
    keep = tempfile.TemporaryDirectory(prefix="orrun-motion-")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "ORRUNFX_CHARACTER_DIR": keep.name, "QT_QPA_PLATFORM": "offscreen", "PYTHONPATH": str(ROOT / "src")}
    failed, results = [], []
    for who in BODIES:
        for shot in ("walk", "run") if short else shots:
            for quality in ("final", "fine") if short else ("final",) if shot != "walk" else ("final", "draft"):
                log = Path(keep.name) / "log.txt"
                with log.open("w", encoding="utf-8") as f:
                    try:
                        code = subprocess.run([sys.executable, __file__, "ONE", who, quality, shot, "16" if short else "48"], env=env, timeout=2400, stdout=f,
                                              stderr=subprocess.STDOUT).returncode
                    except subprocess.TimeoutExpired:
                        code = "too slow"
                said = log.read_text(encoding="utf-8", errors="replace")
                print(said, flush=True)
                results += [line for line in said.splitlines() if line.startswith("RESULT")]
                if code:
                    failed.append(f"{who} {quality} {shot}")
    keep.cleanup()
    print("SUMMARY", *results, sep="\n")
    if failed:
        sys.exit(f"stopped with an error: {', '.join(failed)}")


if __name__ == "__main__":
    main()
