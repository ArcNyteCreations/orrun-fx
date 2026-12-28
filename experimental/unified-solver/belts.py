"""Follows a costume's belt while it is put on, on a graphics card: for the ``cmd`` input of slang-render.yml (it takes a script and no
arguments). A line per frame says how far the band is stretched and where its hole and the buckle are; the band's points and the
buckle's place are printed too (BAND lines: base64 of zlib of float32), to look at a jam on a computer without that card."""

import base64
import sys
import zlib
from pathlib import Path

import numpy as np

CASES = [("layers", "man"), ("layers", "child"), ("knight", "woman")]
OUT = Path(__file__).resolve().parents[2] / "slang-out" / "belts"


def follow() -> None:
    from orrunfx.cloth.costume_gate import stretched
    from orrunfx.cloth.pattern import build_garment
    from orrunfx.cloth.worn import starts
    from orrunfx.core.simulation import Simulation

    step, close, seen = Simulation.step, Simulation.close, {}

    def told(sim, *a, **k):
        got = step(sim, *a, **k)
        belt = next((g for g in sim.scene.garments if g.name.endswith("_belt")), None)
        if belt is None:
            return got
        if id(sim) not in seen:
            on = belt.name in starts(sim.scene)
            seen[id(sim)] = (belt, build_garment(belt.panels, belt.seams, belt.resolution, belt.tacks, belt.fasteners), [], on)
            print("BELT", belt.name, "already on" if on else "being put on", f"shrink {belt.shrink_weft:.3f}", flush=True)
        belt, cut, kept, on = seen[id(sim)]
        cloth = sim.solvers["cloth"]
        x = np.asarray(cloth.positions(belt.name), np.float32)
        q = np.asarray(cloth.hardware_transform(belt.name.replace("_belt", "_buckle")), np.float32)
        e, s = stretched(belt, cut, x)
        worst = np.argsort(-s)[:3]
        kept.append(np.concatenate([x.ravel(), q]))
        print("frame", len(kept), f"99th {100 * np.percentile(s, 99):.1f} %", [(round(100 * float(s[i])), np.round(cut.rest[e[i, 0]][:2], 3).tolist()) for i in worst],
              "buckle", np.round(q, 3).tolist(), flush=True)  # fmt: skip
        return got

    def closed(sim):
        if id(sim) in seen and seen[id(sim)][2]:
            belt, _, kept, on = seen.pop(id(sim))
            text = base64.b64encode(zlib.compress(np.asarray(kept, np.float32).tobytes(), 9)).decode()
            for i in range(0, len(text), 8000):
                print("BAND", belt.name, "on" if on else "put", len(kept), i // 8000, text[i : i + 8000], flush=True)
        return close(sim)

    setattr(Simulation, "step", told)  # noqa: B010
    setattr(Simulation, "close", closed)  # noqa: B010


if __name__ == "__main__":
    from orrunfx.cloth import costume_gate

    follow()
    OUT.mkdir(parents=True, exist_ok=True)
    for costume, who in CASES:
        print("COSTUME", costume, who, flush=True)
        try:
            costume_gate.one(costume, who, OUT, 0.03)
        except Exception as e:  # noqa: BLE001 - the next one still tells something
            print("FAILED", type(e).__name__, e, flush=True)
    sys.exit(0)
