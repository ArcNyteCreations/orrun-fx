# SPDX-License-Identifier: GPL-3.0-or-later
"""Which part of a destruction shot a graphics card can't take: each feature of the wall shot alone, in a process of its own,
since a lost device takes its process with it. Not a pytest file. slang-render workflow: cmd=tests/app/destruction_cards.py,
app=true, target=moonhome. Prints CARD <name> <json> per case."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

WALL = {"position": [0, 0, 1.25], "half_extents": [1.6, 0.11, 1.25], "material": "concrete", "pieces": 140, "impact": [0.1, -0.11, 1.3],
        "impact_focus": 1.2}
CASES = {
    "plain": {},
    "shards": {"shards": 1500},
    "breaks": {"breaks": 2, "max_pieces": 900},
    "bend": {"bend": 0.02},
    "rebar": {"rebar": 0.28, "rebar_size": 0.014, "bend": 0.02},
    "breaks+shards": {"breaks": 2, "max_pieces": 900, "shards": 1500},
    "dust": {"dust_cloud": 1.0},
    "dust+breaks": {"dust_cloud": 1.0, "breaks": 2, "max_pieces": 900},
    "all": {"shards": 1500, "dust_cloud": 1.0, "breaks": 2, "max_pieces": 900, "bend": 0.02, "rebar": 0.28, "rebar_size": 0.014},
}
FRAMES = int(os.environ.get("CARD_FRAMES", 10))


def one(name: str) -> None:
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_object("breakable", "wall", **WALL, **({"shards": 0, "breaks": 0} | CASES[name]))
    e.create_object("rigid_box", "ram", position=[0.1, -1.05, 1.3], half_extents=[0.32] * 3, density=7800, velocity=[0, 17, 0])
    e.build()
    ms = []
    for f in range(FRAMES):
        t = time.perf_counter()
        e.step(1)
        ms.append(round(1000 * (time.perf_counter() - t)))
        print(f"frame {f + 1} {ms[-1]} ms", flush=True)
    st = e.get_scene_stats()["rigid"]["breakables"]["wall"]
    print("CARD " + name + " " + json.dumps({"ok": True, "ms": ms, "stats": st}, default=str), flush=True)


def main() -> int:
    if len(sys.argv) > 1:
        one(sys.argv[1])
        return 0
    bad = 0
    for name in CASES:
        try:
            p = subprocess.run([sys.executable, __file__, name], capture_output=True, text=True, timeout=300)
            out, code = p.stdout + p.stderr, p.returncode
        except subprocess.TimeoutExpired as e:
            out, code = str(e.stdout) + str(e.stderr), -999
        done = [x for x in out.splitlines() if x.startswith("CARD ")]
        if done:
            print(done[0], flush=True)
            continue
        bad += 1
        lines = [x for x in out.splitlines() if x.startswith("frame") or "Error" in x or "lost" in x or "rigid" in x or "gas" in x]
        print(f"CARD {name} " + json.dumps({"ok": False, "exit": code, "tail": lines[-14:]}), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
