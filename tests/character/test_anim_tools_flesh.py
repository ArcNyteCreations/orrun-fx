# SPDX-License-Identifier: GPL-3.0-or-later
"""Motion made with the animator's tools through the bones and muscles under the skin (docs/plans/animation-tools.md
A10), on a free imported body that is not ours: poses from a whole-body drag, live in-betweens and an accepted physics
ghost tear and fold the skin no more than the same turns keyed by hand, and nothing jumps between frames.

Set ORRUNFX_FLESH_REPORT to a file to keep the numbers."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("splatchar")
pytest.importorskip("scipy")

from orrunfx.character import motion as M
from orrunfx.core.commands import Engine
from orrunfx.core.liveflesh import FleshProcess
from orrunfx.solvers.character import pose_at, rig_limits

BODIES = Path(__file__).resolve().parents[1] / "data" / "bodies" / "makehuman.npz"
FPS = 24.0


@pytest.fixture(scope="module")
def body(tmp_path_factory):
    from orrunfx.character.import_body import import_package

    d, tmp = np.load(BODIES), tmp_path_factory.mktemp("body")
    who = sorted(k[: -len("_points")] for k in d.files if k.endswith("_points"))[0]
    obj = tmp / "body.obj"
    obj.write_text("".join(f"v {x} {y} {z}\n" for x, y, z in d[f"{who}_points"])
                   + "".join("f " + " ".join(str(i + 1) for i in f) + "\n" for f in d["faces"]))  # fmt: skip
    return str(import_package(str(obj), "guest", tmp, "z", 0.0, look=False)[0])


class Skin:
    """The posed skin's faults, each frame measured against the body at rest."""

    def __init__(self, package):
        self.flesh, self.build = FleshProcess(), ("guest", package, (0.0, 0.0, 0.0), {}, "cpu")
        self.rest, self.tris, _ = self.pose({})
        t = self.tris
        self.edges = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0)
        self.length = self._lengths(self.rest)
        near = {}
        for i, (a, b, c) in enumerate(t):
            for e in ((a, b), (b, c), (c, a)):
                near.setdefault((min(e), max(e)), []).append(i)
        self.pairs = np.array([p for p in near.values() if len(p) == 2])
        self.volume = self._volume(self.rest)

    def pose(self, euler):
        pts, tris, _ms = self.flesh.pose(self.build, {k: [float(x) for x in v] for k, v in euler.items()})
        return np.asarray(pts, float), np.asarray(tris), _ms

    def _lengths(self, p):
        return np.linalg.norm(p[self.edges[:, 0]] - p[self.edges[:, 1]], axis=1)

    def _volume(self, p):
        a, b, c = (p[self.tris[:, i]] for i in range(3))
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)

    def faults(self, p):
        ok = self.length > 1e-6
        a, b, c = (p[self.tris[:, i]] for i in range(3))
        n = np.cross(b - a, c - a)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
        back = np.einsum("ij,ij->i", n[self.pairs[:, 0]], n[self.pairs[:, 1]]) < -0.5  # folded onto itself
        return {"torn": int((self._lengths(p)[ok] / self.length[ok] > 3.0).sum()), "folded": int(back.sum()),
                "volume": self._volume(p) / self.volume - 1.0, "finite": bool(np.isfinite(p).all())}  # fmt: skip


def test_tool_made_motion_goes_through_the_muscles(body):
    e = Engine()
    e.new_scene()
    e.create_object("character", "hero", package=body, tier="far")
    c = e.scene.find("hero")
    lim = rig_limits(body)
    ids = lim.sk.joints
    feet = {i for f in M.feet(lim) for i in f.ids}
    hand = next(j for j in ids if j in ("r_wrist", "hand.R", "r_hand"))
    e.pose_key("hero", 0, pose={}, root=[0, 0, 0, 0])
    r = e.pose_drag("hero", hand, [-0.05, -0.45, -0.25], frame=12, relative=True)
    assert r["allowed"] and feet
    e.pose_key("hero", 24, pose={}, root=[0, 0, 0, 0])
    c = e.scene.find("hero")
    frames = np.arange(0, 25, 2)
    motions = {"by hand": [pose_at(c, f / FPS) for f in frames]}
    e.anim_inbetween("hero")
    c = e.scene.find("hero")
    motions["live"] = [pose_at(c, f / FPS) for f in frames]
    e.physics_accept("hero")
    c = e.scene.find("hero")
    motions["with the ghost"] = [pose_at(c, f / FPS) for f in frames]

    skin, report = Skin(body), {}
    try:
        for name, poses in motions.items():
            pts = [skin.pose(q)[0] for q in poses]
            bad = [skin.faults(p) for p in pts]
            step = [float(np.linalg.norm(b - a, axis=1).max()) for a, b in zip(pts, pts[1:], strict=False)]
            report[name] = {"torn": max(b["torn"] for b in bad), "folded": max(b["folded"] for b in bad),
                            "volume": max(abs(b["volume"]) for b in bad), "step_mm": 1000 * max(step),
                            "finite": all(b["finite"] for b in bad)}  # fmt: skip
        report["rest"] = skin.faults(skin.rest)
    finally:
        skin.flesh.close()
    if os.environ.get("ORRUNFX_FLESH_REPORT"):
        Path(os.environ["ORRUNFX_FLESH_REPORT"]).write_text(json.dumps(report, indent=1))
    ref = report["by hand"]
    for name in ("live", "with the ghost"):
        got = report[name]
        assert got["finite"] and got["volume"] < max(0.02, 1.5 * ref["volume"]), report
        assert got["torn"] <= ref["torn"] + 5 and got["folded"] <= ref["folded"] + 5, report
        assert got["step_mm"] < 1.6 * ref["step_mm"], report  # nothing jumps between frames
