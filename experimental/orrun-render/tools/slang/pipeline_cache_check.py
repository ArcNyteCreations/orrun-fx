"""Which cache gives a second process the real-time view's compiled programs (docs/plans/rendered-first-compile.md).

    python pipeline_cache_check.py [mode ...]     (default: small big driver)

Each mode compiles every program of ``orrunrender.slang.warm`` in two processes, one after the other, on a fresh
COLD_SALT and, but for ``shared``, a fresh cache folder; the second should take well under a second.

- ``shared``: the app's own shader cache folder and size
- ``small``: an empty folder, SlangPy's default size (128 MB)
- ``big``: an empty folder, 1 GB
- ``driver``: no SlangPy cache: only what the driver keeps

Prints ``CACHE {json}`` a process: seconds a program, the cache's hits, misses and entries, each pipeline's (from the cache, MB),
and SlangPy's warnings go to stderr as they come."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time


def child(mode: str, folder: str) -> None:
    import slangpy as spy

    from orrunrender.slang import backend, renderer, warm

    real, extra = spy.Device, {"enable_compilation_reports": True}
    if mode != "shared":
        extra["shader_cache_size"] = 1 << (30 if mode == "big" else 27)
    renderer.spy.Device = lambda **kw: real(**{**kw, **extra})
    cache = None if mode == "driver" else renderer.shader_cache_dir() if mode == "shared" else folder
    dev = renderer.make_device("vulkan", luid=backend.pick().luid, cache=cache)
    t = time.perf_counter()
    secs = warm.warm(dev)
    out = {"mode": mode, "total_s": round(time.perf_counter() - t, 2), "s": secs}
    st = dev.shader_cache_stats
    out["cache"] = {k: getattr(st, k) for k in ("entry_count", "hit_count", "miss_count")}
    out["pipelines"] = {r["label"]: [(p["is_cached"], round(p["cache_size"] / 2**20, 2)) for p in r["pipeline_reports"]]
                        for r in dev.get_compilation_reports()}
    out["driver"] = f"{dev.info.adapter_name}"
    dev.close()
    if cache is not None:
        out["cache_mb"] = round(sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(cache) for f in fs)
                                / 2**20, 1)
    print("CACHE " + json.dumps(out, default=str), flush=True)


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        child(*sys.argv[2:])
        return 0
    for mode in sys.argv[1:] or ("small", "big", "driver"):
        env = dict(os.environ, ORRUN_COLD_SALT=str(random.randrange(1, 1 << 30)))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            for _ in range(2):
                out = subprocess.run([sys.executable, __file__, "--child", mode, tmp], env=env, capture_output=True,
                                     text=True, encoding="utf-8", errors="replace", timeout=900)
                line = next((x for x in out.stdout.splitlines() if x.startswith("CACHE ")), None)
                print(line or f"{mode}: exit code {out.returncode}", flush=True)
                said = [x for x in (out.stdout + out.stderr).splitlines() if "cache" in x.lower() and x != line]
                print("\n".join(said[-10:]) if line else out.stderr[-3000:], file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
