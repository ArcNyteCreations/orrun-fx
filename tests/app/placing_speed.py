# SPDX-License-Identifier: GPL-3.0-or-later
"""Where the time of settling goes on a graphics card, and what the street picture waits for. Not a pytest file:
``python tests/app/placing_speed.py`` (slang-render workflow: cmd=tests/app/placing_speed.py, app=true)."""

from __future__ import annotations

import cProfile
import faulthandler
import os
import pstats
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placing_shots as shots  # noqa: E402

from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.rigid import core as rigid  # noqa: E402
from orrunfx.rigid import settle as S  # noqa: E402

MOST = float(os.environ.get("PLACING_FALL_S", "60"))  # a fall is cut off after so many seconds


class Enough(BaseException):  # (the app turns every Exception into an error of its own)
    pass


def watched() -> dict:
    """Print how long each stage takes and, for a fall, what a frame is made of."""
    n: dict = {}

    def timed(owner, name: str, show: bool) -> None:
        f = getattr(owner, name)

        def g(*a, **k):
            t = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                d = time.perf_counter() - t
                c, s = n.get(name, (0, 0.0))
                n[name] = (c + 1, s + d)
                if show:
                    print(f"  {name}: {d:.2f} s", flush=True)

        setattr(owner, name, g)

    for name in ("solids", "tiles", "lift", "touch_up"):
        timed(S, name, True)
    for name in ("step", "read", "touch", "_recording", "grow", "__init__"):
        timed(rigid.RigidCore, name, False)
    end, fall = rigid.RigidCore.end_frame, S.fall

    def end_frame(self) -> None:
        end(self)
        rec = next(reversed(self._recs.values()), None) if self._recs else None
        n["gpu"] = (n.get("gpu", (0, 0))[0] + 1, n.get("gpu", (0, 0.0))[1] + (rec.gpu_ms() if rec else 0.0) / 1000.0)
        n["last"] = (self.nb, self.ng, self.cap, self.colours, self.sweeps)
        if time.perf_counter() - n["from"] > MOST:
            raise Enough

    def timed_fall(*a, **k):
        n.clear()
        n["from"] = t = time.perf_counter()
        try:
            r = fall(*a, **k)
            print("  fall: out of its place" if r is None else f"  fall: still {r[1]} after {r[2]:.1f} s of falling", flush=True)
            return r
        finally:
            told = {k: (v[0], round(v[1], 2)) for k, v in n.items() if isinstance(v, tuple) and len(v) == 2}
            print(f"  fall: {time.perf_counter() - t:.1f} s, bodies/geoms/pairs/colours/sweeps {n.get('last')}, {told}", flush=True)

    rigid.RigidCore.end_frame, S.fall = end_frame, timed_fall  # type: ignore[method-assign]
    return n


def bench() -> None:
    e, p = Engine(), cProfile.Profile()
    p.enable()
    try:
        shots.bench(e, None)
    except Enough:
        print("  cut off", flush=True)
    p.disable()
    pstats.Stats(p).sort_stats("tottime").print_stats(25)


def main() -> int:
    shots.LP.skies()
    watched()
    for most in (rigid.SWEEP_BODIES, 0, 100000):  # as it is, a dispatch a colour, all in one group
        rigid.SWEEP_BODIES = most
        t = time.perf_counter()
        print(f"bench, sweeps up to {most} bodies", flush=True)
        bench()
        print(f"bench: {time.perf_counter() - t:.0f} s", flush=True)
    faulthandler.dump_traceback_later(100, repeat=True)  # what the street waits for
    stop = threading.Timer(330, lambda: os._exit(0))
    stop.daemon = True
    stop.start()
    out = Path("placing_shots")
    out.mkdir(exist_ok=True)
    shots.shoot("street", out)
    return 0


if __name__ == "__main__":
    os._exit(main())
