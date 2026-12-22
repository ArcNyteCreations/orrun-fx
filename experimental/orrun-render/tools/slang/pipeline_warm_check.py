"""How long the driver takes to make the real-time view's programs, cold and after another process made them.

    python pipeline_warm_check.py

SlangPy makes a compute pipeline the first time it is bound and holds Python's lock meanwhile, so a cold one on a
window's thread freezes the window (docs/plans/rendered-first-compile.md). Each step runs in its own process on a
random COLD_SALT, so no shader or driver cache can serve the first one. Prints one JSON line a step."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import threading
import time


def child(salt: int, entry: str) -> None:
    from orrunrender.slang.renderer import make_device, shader_cache_dir

    cache = shader_cache_dir()
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    dev = make_device("vulkan", cache=cache, salt=salt)
    t1 = time.perf_counter()
    gap, stop = [0.0], threading.Event()

    def beat() -> None:
        last = time.perf_counter()
        while not stop.is_set():
            time.sleep(0.005)
            now = time.perf_counter()
            gap[0], last = max(gap[0], now - last), now

    threading.Thread(target=beat, daemon=True).start()
    kernel = dev.create_compute_kernel(dev.load_program("pt.slang", [entry]))
    t2 = time.perf_counter()
    kernel.pipeline  # noqa: B018 - made here
    t3 = time.perf_counter()
    time.sleep(0.05)
    stop.set()
    print("STEP " + json.dumps({"entry": entry, "device_s": round(t1 - t0, 2), "link_s": round(t2 - t1, 2),
                                "pipeline_s": round(t3 - t2, 2), "other_thread_stuck_s": round(gap[0], 2),
                                "adapter": dev.info.adapter_name}), flush=True)


def main() -> int:
    if len(sys.argv) == 3:
        child(int(sys.argv[1]), sys.argv[2])
        return 0
    salt = random.randrange(1, 1 << 30)
    print("driver cache:", os.environ.get("__GL_SHADER_DISK_CACHE", "default"), "salt", salt, flush=True)
    for name in ("cold", "again", "again"):
        t = time.perf_counter()
        out = subprocess.run([sys.executable, __file__, str(salt), "pt_main"], capture_output=True, text=True,
                             timeout=900)
        line = next((x for x in out.stdout.splitlines() if x.startswith("STEP ")), None)
        print(name, line or out.stderr[-2000:], f"process {time.perf_counter() - t:.1f} s", flush=True)
        if line is None:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
