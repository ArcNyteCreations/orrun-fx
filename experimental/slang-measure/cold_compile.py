"""Cold vs warm compile time of the brick tracer, each backend in its own process.

cold = fresh Warp kernel cache, OptiX cache, Slang shader cache and NVIDIA driver shader cache;
warm = a second process with the same (now filled) caches. Time = from "tracer construction" to the first
traced frame finished (64x64 rays on the FR1 'hard' bricks), i.e. what a user waits for on first render.

    python cold_compile.py out_dir [backends]
    python cold_compile.py --child BACKEND CACHE_DIR   (internal)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKENDS = ["warp", "warp-optix", "slang-vulkan-rtp", "slang-vulkan-rq", "slang-d3d12-rtp", "slang-d3d12-rq",
            "slang-cuda-rtp"]


def child(backend: str, cache: Path) -> None:
    sys.path.insert(0, str(HERE))
    t_import = time.perf_counter()
    import warp as wp

    wp.config.kernel_cache_dir = str(cache / "warp")
    wp.config.quiet = True
    wp.init()
    print("WARP_CACHE " + str(wp.config.kernel_cache_dir))
    import scenes as S

    sc = S.fr1("hard", 64, 64)
    t0 = time.perf_counter()
    if backend == "warp":
        from warp_side import WarpTracer

        tr = WarpTracer(sc, "cuda:0")
    elif backend == "warp-optix":
        from optix_side import OptixTracer

        tr = OptixTracer(sc, "cuda:0")
    else:
        from slang_side import SlangTracer, make_device

        _, api, mode = backend.split("-")
        tr = SlangTracer(sc, api, "pipeline" if mode == "rtp" else "query",
                         device=make_device(api, cache / "slang"))
    tr.upload(sc.rays)
    tr.trace()
    tr.sync()
    t1 = time.perf_counter()
    files = sum(1 for _ in (cache / "warp").rglob("*"))
    print("RESULT " + json.dumps({"s": t1 - t0, "import_s": t0 - t_import, "warp_cache_files": files}))


def run_one(backend: str, cache: Path, timeout: int = 3600) -> dict:
    env = dict(os.environ)
    env["OPTIX_CACHE_PATH"] = str(cache / "optix")
    env["__GL_SHADER_DISK_CACHE_PATH"] = str(cache / "nv")
    env["__GL_SHADER_DISK_CACHE"] = "1"
    env["WARP_CACHE_PATH"] = str(cache / "warp")
    for k in ("optix", "nv", "warp", "slang"):
        (cache / k).mkdir(parents=True, exist_ok=True)
    try:
        p = subprocess.run([sys.executable, __file__, "--child", backend, str(cache)], capture_output=True, text=True,
                           timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return {"error": f"timeout {timeout} s"}
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return {"error": (p.stderr or p.stdout)[-600:]}


def main():
    if sys.argv[1] == "--child":
        child(sys.argv[2], Path(sys.argv[3]))
        return
    out = Path(sys.argv[1])
    backends = sys.argv[2].split(",") if len(sys.argv) > 2 else BACKENDS
    res = {}
    for be in backends:
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td)
            cold = run_one(be, cache)
            warm = run_one(be, cache) if "error" not in cold else {}
        r = {"cold_s": cold.get("s"), "warm_s": warm.get("s"), "cold_warp_cache_files": cold.get("warp_cache_files")}
        if "error" in cold:
            r["error"] = cold["error"]
        res[be] = r
        print(be, r, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cold.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
