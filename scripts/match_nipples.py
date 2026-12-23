# SPDX-License-Identifier: GPL-3.0-or-later
"""Nipples from one body onto another without a window, for bodies that must stay on their owner's PC.

    python scripts/match_nipples.py <scene.orrun with a finished chest match> <folder> <name for the new file>

Reads the chest match in the scene and writes ``<name>-nipples.obj``. Prints numbers only, makes no pictures and never
overwrites a file."""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from orrunfx.character.match import mesh as MM  # noqa: E402
from orrunfx.character.match import surface as S  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402


class Side:
    """One body of the chest match, turned so that y is up and z the front, in metres."""

    def __init__(self, m: dict, side: str):
        self.at = {k: np.array(p[side], float) for k, p in m["points"].items() if side in p}
        self.path, self.scale = m[side]["path"], m[side]["scale"]
        x, y = (self._axis(self.at[p] - self.at[q]) for p, q in (("left_nipple", "right_nipple"), ("neck_notch", "navel")))
        self.turn = np.stack([x, y, np.cross(x, y)])

    @staticmethod
    def _axis(d: np.ndarray) -> np.ndarray:
        k = int(np.argmax(np.abs(d)))
        return np.eye(3)[k] * np.sign(d[k])

    def point(self, name: str) -> np.ndarray:
        return self.turn @ (self.at[name] * self.scale)

    def skin(self, path=None) -> tuple[np.ndarray, np.ndarray]:
        b = MM.load_body(Path(path or self.path))
        first, wid = MM.weld(b.V)
        V, F = b.V[first] * self.scale @ self.turn.T, wid[b.F]
        return V, F[MM.parts_under(V, F, S.query(V, F).closest(self.point("left_nipple")[None])[1])]

    def nipples(self, size: float, path=None) -> list[dict[str, float]]:
        """Left and right, mm: how far the nipple's top stands out of the ring of skin round it, and how far to the side
        of the clicked point it is. The top is looked for: measured from the point alone, one beside it reads as flat."""
        V, F = self.skin(path)
        X, out = V[np.unique(F)], []
        for w in ("left", "right"):
            p = self.point(f"{w}_nipple")
            r = np.linalg.norm(X - p, axis=1)
            ring = X[np.abs(r - 0.030 * size) < 0.002]
            n = np.linalg.svd(ring - ring.mean(0), full_matrices=False)[2][2]
            n = n * np.sign((p - ring.mean(0)) @ n)
            near = X[r < 0.020 * size]
            top = near[np.argmax((near - p) @ n)]
            foot = X[np.abs(np.linalg.norm(X - top, axis=1) - 0.0145 * size) < 0.0015].mean(0)
            side = top - p - n * ((top - p) @ n)
            out.append({"height": round(1e3 * float((top - foot) @ n), 1), "beside": round(1e3 * float(np.linalg.norm(side)), 1)})
        return out


def say(what: str, value) -> None:
    if isinstance(value, dict) and "check" in value:
        c = value["check"]
        value = {**value, "check": {k: c[k] for k in ("worst_mm", "passed", "unchecked", "doubts")}}
    print(what, json.dumps(value, default=float), flush=True)


def main(scene: str, folder: str, name: str, size: float = 0.85) -> None:
    out = Path(folder) / f"{name}-nipples.obj"
    if out.exists():
        sys.exit(f"{out} exists already")
    e = Engine()
    e.load_scene(scene)
    m = next(x for x in e.scene.matches if x["list"] == "chest")
    keep, take = Side(m, "a"), Side(m, "b")
    t = time.time()
    say("nipples", e.match_transfer(m["name"], str(out), part="nipples", size=size, smooth=2))
    say("nipples mm", {"source": take.nipples(1.0), "before": keep.nipples(size), "new": keep.nipples(size, out)})
    say("seconds", round(time.time() - t))


if __name__ == "__main__":
    main(*sys.argv[1:4])
