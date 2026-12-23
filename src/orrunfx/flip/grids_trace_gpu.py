# SPDX-License-Identifier: GPL-3.0-or-later
"""Which step of the pressure solve on coarser grids loses a hardware GPU (slang-render's cmd input, target=moonhome).
Each case is a process of its own on the same small open sea; prints TRACE lines (JSON).

- "trace": every dispatch in a submit of its own; names the kernel that failed, and checks the grids' indices as built.
- "room": the block pool big enough from the start (no overflow and second try).
- "stub <kernels>": those kernels do nothing. - "split": at most 100 dispatches to a submit.
- "fix <names>": the kernels written another way (FIXES).

Then the shots of flip/large_water_gpu.py with the plain solve."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

FIXES = {
    # no pointer chosen by a condition
    "link": [("int* k = l > 2 ? mg_link(s, l, i) : s.bcoord + 3 * i;\n        int3 b = int3(k[0], k[1], k[2]);",
              "int* k = mg_link(s, max(l, 3), i);\n        int3 b;\n        if (l > 2) b = int3(k[0], k[1], k[2]);\n"
              "        else b = int3(s.bcoord[3 * i], s.bcoord[3 * i + 1], s.bcoord[3 * i + 2]);")],
    # no array indexed by a variable
    "coarse": [("float w[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };", "float3 wl = float3(0.0), wh = float3(0.0);"),
               ("w[d] += 0.5 * m;", "{ if ((d & 1) != 0) wh[d >> 1] += 0.5 * m; else wl[d >> 1] += 0.5 * m; }"),
               ("w[d] += 0.5 * g[d];", "{ if ((d & 1) != 0) wh[d >> 1] += 0.5 * g[d]; else wl[d >> 1] += 0.5 * g[d]; }"),
               ("{ g[d] = w[d]; diag += w[d]; }", "{ float x = (d & 1) != 0 ? wh[d >> 1] : wl[d >> 1]; g[d] = x; diag += x; }")],
    # a probe that cannot run through the whole table
    "probe": [("find_key(s.mg->keys, s.hmask, s.max_probe,", "find_key(s.mg->keys, s.hmask, min(s.max_probe, 64),"),
              ("insert_key(s.mg->keys, s.hmask, s.max_probe,", "insert_key(s.mg->keys, s.hmask, min(s.max_probe, 64),"),
              ("if (e < 0) s.counts[C_OVERFLOW] = 1u;\n        if (!fresh) continue;",
               "if (e < 0) { s.counts[C_OVERFLOW] = 1u; continue; }\n        if (!fresh) continue;")],
}


def shaders(swaps, stubs=()) -> None:
    """The kernels from a copy of the shaders with ``swaps`` made, ``stubs`` empty."""
    import atexit
    import re
    import shutil

    from orrunfx.simkit import device, prims

    d = device.SHADERS.with_name(f"shaders_trace_{os.getpid()}")  # (next to them: they find others from there)
    shutil.copytree(device.SHADERS, d)
    atexit.register(shutil.rmtree, d, True)
    f = d / "flip.slang"
    s = f.read_text(encoding="utf-8")
    for a, b in swaps:
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    for k in stubs:
        s, n = re.subn(r"(void " + k + r"\([^)]*\)\n\{\n)", r"\1    if (pc.off > -1000) return;\n", s)
        assert n == 1, k
    f.write_text(s, encoding="utf-8")
    device.SHADERS = prims.SHADERS = d


class Traced:
    """A recording that runs each dispatch in a submit of its own."""

    log: list = []
    names: dict = {}
    after = None

    def __init__(self, record, size=1):
        self.record, self.size, self.calls = record, size, []
        self.dispatches, self.open = 0, True

    def dispatch(self, *a, **k):
        self.calls.append(("dispatch", a, k))

    def dispatch_indirect(self, *a, **k):
        self.calls.append(("dispatch_indirect", a, k))

    def barrier(self):
        self.calls.append(("barrier", (), {}))

    def end(self):
        self.open = False
        return self

    def submit(self, wait=True):
        for at in range(0, len(self.calls), self.size):
            part = self.calls[at : at + self.size]
            for how, a, _ in part:
                if a:
                    Traced.log.append((self.names.get(id(a[0]), "?"), how[8:], int.from_bytes(a[-1][-4:], "little") if isinstance(a[-1], bytes) else None))
            del Traced.log[:-12]
            r = self.record()
            for how, a, k in part:
                getattr(r, how)(*a, **k)
            r.end()
            r.submit()
            r.free()
            if self.after:
                self.after()

    def wait(self):
        pass

    def free(self):
        pass


def sea(side: float, dx: float, frames: int, mode: str, args: list[str]) -> dict:
    import numpy as np

    if mode == "stub":
        shaders((), args)
    elif mode == "fix":
        shaders([x for a in args for x in FIXES[a]])
    from orrunfx.flip import core
    from orrunfx.flip.core import FlipCore
    from orrunfx.flip.ocean import Ocean
    from orrunfx.flip.patches import Patches, Sea
    from orrunfx.simkit.readback import fetch

    if mode == "stub":  # (what a kernel that does nothing leaves must not be junk)
        made = core.buffer

        def zeroed(dev, nbytes, data=None):
            b = made(dev, nbytes, data)
            if data is None:
                b.copy_from_numpy(np.zeros(b.size, np.uint8))
            return b

        mod: Any = core
        mod.buffer = zeroed
    none = np.zeros((0, 3), np.float32)
    c = FlipCore(dx, none, none, origin=(0, 0, 0), multigrid=mode != "plain")
    p = Patches(c, Sea(Ocean(wind=11, fetch=8000, shortest=8 * dx, seed=2), 0.0), reach=side / 2)
    if mode == "room":
        c._alloc_pool(16384)
        c._clear_table()
    seen: dict = {}
    if mode in ("trace", "split"):
        real = c.rp.record
        rp: Any = c.rp
        rp.record = lambda: Traced(real, 1 if mode == "trace" else 100)
        Traced.names = {id(k): n for ks in c.rp.modules.values() for n, k in ks.items()}

    def after():
        name = Traced.log[-1][0]
        if name in ("fm_claim", "fm_link", "fm_coarse", "fl_args") and seen.get(name, 0) < 12:
            seen[name] = seen.get(name, 0) + 1
            n = fetch(c.dev, c.bufs["counts"]).view(np.uint32)
            m, b = fetch(c.dev, c.bufs["mg_count"]).view(np.uint32), int(n[2])
            out = {"after": name, "blocks": b, "cap": c.cap, "nodes": m[:3].tolist(), "overflow": int(n[1]), "eighth": n[32:35].tolist()}
            if name == "fm_link":
                link = fetch(c.dev, c.bufs["mg_link"]).view(np.int32).reshape(3, c.cap, 18)
                up = fetch(c.dev, c.bufs["mg_parent"]).view(np.int32).reshape(3, c.cap)
                have = [b, *(int(v) for v in m[:3])]
                out["links"] = [[int(np.min(link[l, : have[l + 1], 4:], initial=0)), int(np.max(link[l, : have[l + 1], 4:10], initial=0)),
                                 int(np.max(link[l, : have[l + 1], 10:], initial=0))] for l in range(3)]
                out["parents"] = [[int(np.min(up[l, : have[l]], initial=0)), int(np.max(up[l, : have[l]], initial=0))] for l in range(3)]
            print("STATE", json.dumps(out), flush=True)

    if mode == "trace":
        Traced.after = staticmethod(after)
    need = p.need((-0.01, -0.01, -0.3), (0.01, 0.01, 0.3), (0, 0, 0))
    assert need is not None
    out: dict = {"frames": 0}
    try:
        for _ in range(frames):
            p.aim([need], 1 / 24)
            t = time.perf_counter()
            c.run(1 / 24)
            out.update(frames=out["frames"] + 1, ms=round(1000 * (time.perf_counter() - t), 1), rounds=c.last_iters, cap=c.cap, grows=c.grows)
    except Exception as e:  # noqa: BLE001 - what is wanted is how far it got
        out.update(error=f"{type(e).__name__}: {e}"[:200], cap=c.cap, grows=c.grows, after_s=round(time.perf_counter() - t, 2), last=Traced.log[-6:])
    return out


CASES = ("plain", "trace", "split", "room", "grids", "fix link", "fix coarse", "fix probe", "fix link coarse probe",
         "stub fm_down fm_up fm_last", "stub fm_coarse", "stub fm_link", "stub fm_claim fm_link", "stub fm_cells",
         "stub fm_claim fm_link fm_coarse fm_down fm_up fm_last")


def main() -> int:
    side, dx = os.environ.get("ORRUNFX_TRACE_SEA", "12,0.25").split(",")
    if len(sys.argv) > 1:
        mode, *args = sys.argv[1:]
        print("TRACE", mode, *args, json.dumps(sea(float(side), float(dx), 3 if mode == "trace" else 6, mode, args)), flush=True)
        return 0
    for case in CASES:
        try:
            r = subprocess.run([sys.executable, __file__, *case.split()], timeout=100, check=False)
            if r.returncode:
                print("TRACE", case, json.dumps({"exit": r.returncode}), flush=True)
        except subprocess.TimeoutExpired:
            print("TRACE", case, json.dumps({"error": "over 100 s"}), flush=True)
    if os.environ.get("ORRUNFX_TRACE_SHOTS") == "0":
        return 0
    # the look shots meanwhile, with the plain solve
    shots = Path(__file__).resolve().parents[1] / "app" / "sims_shot_gpu.py"
    env = {**os.environ, "ORRUNFX_SHOT_ONLY": "ocean,far_sea,river", "ORRUNFX_WATER_GRIDS": "0"}
    return subprocess.run([sys.executable, str(shots)], env=env, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
