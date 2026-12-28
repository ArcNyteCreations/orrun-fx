# SPDX-License-Identifier: GPL-3.0-or-later
"""Where Import Body's time goes, and whether two imports of one file hold the same skin.

    python scripts/time_import.py run BODY OUT [--open]   import BODY into OUT, print seconds a step (and of opening it again)
                                  [--apart-as OTHER]      ... with touching skin held apart as it was in the import OTHER, so
                                                          that "same" shows what else changed
    python scripts/time_import.py same OUT_A OUT_B        compare the two imports' stored looks, file by file

A step inside threads shows its threads' seconds added up ("busy"); every other row is time on the clock. Nothing of the
body leaves the machine: only names of steps, counts and seconds are printed."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

STEPS = {
    "orrunfx.character.import_body": ["read_body", "upright", "build_character", "rig_body", "_import_package"],
    "orrunfx.character.import_face": ["bring"],
    "orrunfx.interchange.props": ["body_scene", "body_usd"],
    "orrunfx.character.core.package": ["publish"],
    "orrunfx.character.look_read": ["read_look", "read_rgba"],
    "orrunfx.character.cc_look": ["finish"],
    "orrunfx.character.body_look": ["bake", "sort_parts", "hold_apart", "_skin_maps", "_bake_skin", "_bake_part", "_sheet",
                                    "_crease_points", "_live_colours"],
    "orrunfx.character.scan_skin": ["cached_grid", "import_scan", "uv_check", "skin_fit", "roughness_values", "_hood", "_nearest", "save_scan"],
    "orrunfx.character.skin_detail": ["plan", "refine", "_table", "_touched", "_skin_values", "follow_colour", "_kept"],
    "orrunfx.unified.materials": ["part_store", "facing_normals", "import_parts"],
    "orrunfx.unified.colour_quality": ["raster", "_lsq", "Tiles.fit"],
    "orrunfx.unified.bricks": ["BrickStore.bake_tiles", "BrickStore.encode_texels", "BrickStore.put_all_blocks"],
}  # fmt: skip


class Clock:
    def __init__(self):
        self.wall, self.busy, self.calls = defaultdict(float), defaultdict(float), defaultdict(int)
        self.main, self.lock = threading.get_ident(), threading.Lock()
        self.open: dict[tuple, int] = defaultdict(int)

    def wrap(self, name, fn):
        def timed(*a, **k):
            me = threading.get_ident()
            self.open[me, name] += 1
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                dt = time.perf_counter() - t
                self.open[me, name] -= 1
                with self.lock:
                    self.calls[name] += 1
                    if not self.open[me, name]:
                        (self.wall if me == self.main else self.busy)[name] += dt

        return timed

    def install(self):
        for mod, names in STEPS.items():
            m = importlib.import_module(mod)
            for n in names:
                owner = m
                *path, last = n.split(".")
                for p in path:
                    owner = getattr(owner, p)
                fn = getattr(owner, last)
                timed = self.wrap(f"{mod.rsplit('.', 1)[1]}.{n}", fn)
                setattr(owner, last, timed)
                for other in list(sys.modules.values()):  # those who imported it by name
                    if not path and getattr(other, "__name__", "").startswith("orrunfx") and other.__dict__.get(last) is fn:
                        setattr(other, last, timed)

    def table(self) -> str:
        rows = sorted(set(self.wall) | set(self.busy), key=lambda n: -max(self.wall[n], self.busy[n]))
        return "\n".join(f"{n:44s} {self.wall[n]:8.1f} s {self.busy[n]:8.1f} busy {self.calls[n]:7d} calls" for n in rows)


def run(body: Path, out: Path, reopen: bool) -> None:
    from orrunfx.character import body_look
    from orrunfx.character.import_body import import_package

    clock = Clock()
    clock.install()
    import orrunfx.character.import_body as I

    t = time.perf_counter()
    package, report = I.import_package(body, "timed", out)
    whole = time.perf_counter() - t
    del import_package
    print(f"whole import {whole:.1f} s on {os.cpu_count()} threads")
    print(clock.table())
    doc = json.loads((Path(package).parent / body_look.FOLDER / "look.json").read_text(encoding="utf-8"))
    print("bytes", sum(doc["files"].values()), "| parts", [(p["kind"], p["bricks"]) for p in doc["parts"]])
    print("notes", len(report["look"]["notes"]), "| peak memory", _peak())
    (out / "package.txt").write_text(str(package), encoding="utf-8")
    if reopen:
        open_again(package)


def _peak() -> str:
    try:
        import psutil

        m = psutil.Process().memory_info()
        return f"{getattr(m, 'peak_wset', m.rss) / 2**30:.1f} GB"
    except ImportError:
        return "?"


def open_again(package: str) -> None:
    """A saved scene with the character, opened as the app does it, in a new process."""
    import subprocess

    code = (
        "import sys, time; from pathlib import Path\n"
        "from orrunfx.core.commands import Engine\n"
        "e = Engine(); e.create_object('character', 'timed', package=sys.argv[1], tier='background'); e.save_scene(sys.argv[2])\n"
    )
    scene = str(Path(package).parent.parent / "timed.orrun")
    subprocess.run([sys.executable, "-c", code, package, scene], check=True, stdout=subprocess.DEVNULL)
    code = (
        "import sys, time\nfrom orrunfx.core.commands import Engine\n"
        "e = Engine(); t = time.perf_counter(); e.load_scene(sys.argv[1]); a = time.perf_counter(); e.build(); b = time.perf_counter()\n"
        "from orrunfx.character import body_look as B; from pathlib import Path\n"
        "l = B.reopen(str(Path(sys.argv[2]).parent / B.FOLDER)); l.stores(); c = time.perf_counter()\n"
        "from orrunrender.shell import ShellMap\n"
        "for n in range(2):\n    c0 = time.perf_counter(); l._shells = None; l.posed_parts(l.rest, ShellMap); print(f'skin shells, time {n + 1}: {time.perf_counter() - c0:.1f} s')\n"
        "print(f'open scene {a - t:.1f} s, build {b - a:.1f} s, skin stores {c - b:.1f} s')\n"
    )
    subprocess.run([sys.executable, "-c", code, scene, package], check=True)


def _look(out: Path):
    from orrunfx.character import body_look as BL

    return BL.BodyLook(Path((out / "package.txt").read_text(encoding="utf-8")).parent / BL.FOLDER)


def hold_apart_as(out: Path) -> None:
    from orrunfx.character import body_look as BL

    held = _look(out).arrays.get("apart")
    BL.hold_apart = lambda *_a: held


def same(a: Path, b: Path) -> None:
    """Every file of the two looks: the same bytes, or how far apart their values are."""
    import numpy as np

    looks = [_look(x) for x in (a, b)]
    for k in sorted(set(looks[0].arrays) | set(looks[1].arrays)):
        x, y = (q.arrays.get(k) for q in looks)
        if x is None or y is None or x.shape != y.shape:
            print(f"{k}: differs in size")
        elif not np.array_equal(x, y):
            print(f"{k}: up to {np.abs(x.astype(float) - y.astype(float)).max():g} apart")
    for p, s, t in zip(looks[0].doc["parts"], *(q.stores() for q in looks), strict=True):
        if s is None:
            continue
        if not all(np.array_equal(u.coord, v.coord) and np.array_equal(u.sdf, v.sdf) for u, v in zip(s.levels, t.levels, strict=True)):
            print(f"{p['kind']} part: another shape")
            continue
        for name, ch in s.tile_channels.items():
            x, y = (np.asarray(q.levels[0].tiles[name]) for q in (s, t))
            if np.array_equal(x, y):
                print(f"{p['kind']} {name}: same bytes")
                continue
            worst, total, n = 0.0, 0.0, 0
            for i in range(0, s.levels[0].ntiles, 512):
                j = np.arange(i, min(i + 512, s.levels[0].ntiles))
                d = np.abs(s._decode_tiles(s.levels[0], ch, j).astype(float) - t._decode_tiles(t.levels[0], ch, j))
                worst, total, n = max(worst, d.max()), total + d.sum(), n + d.size
            print(f"{p['kind']} {name}: mean {total / n:.4g}, worst {worst:.4g} apart ({(x != y).any(1).mean():.2%} of blocks)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    r = sub.add_parser("run")
    r.add_argument("body", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("--open", action="store_true")
    r.add_argument("--apart-as", type=Path)
    s = sub.add_parser("same")
    s.add_argument("a", type=Path)
    s.add_argument("b", type=Path)
    a = ap.parse_args()
    if a.do == "run" and a.apart_as:
        hold_apart_as(a.apart_as)
    run(a.body, a.out, a.open) if a.do == "run" else same(a.a, a.b)


if __name__ == "__main__":
    main()
