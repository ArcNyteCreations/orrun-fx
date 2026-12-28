"""How long the light cache's layout of one big store holds the window's thread (``CacheLayout``: Rendered starting on a person),
beside what filling and reading room for every cell of it took before the samples came back alone.

    python tools/slang/light_cache_check.py [thousands of bricks ...]"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def ball(bricks: int):
    """A one metre ball of about ``bricks`` bricks."""
    from orrunrender.field import from_sdf

    cell = float(np.sqrt(np.pi * 1.6 / bricks)) / 8.0
    return from_sdf(lambda p: np.linalg.norm(p, axis=-1) - 0.5, (-0.52,) * 3, (0.52,) * 3, cell)


def main(sizes: list[int]) -> int:
    from orrunrender.bench.field import scene_for
    from orrunrender.slang import realtime as RT
    from orrunrender.slang.renderer import SlangRenderer, make_device

    dev = make_device("vulkan")
    r = SlangRenderer(scene_for("hard", 64, "diffuse", bricks=ball(300)), "vulkan", device=dev)
    RT.surface_samples(r, 0, 1)  # its program is compiled
    print("device", dev.info.adapter_name, flush=True)
    for k in sizes:
        r = SlangRenderer(scene_for("hard", 64, "diffuse", bricks=ball(k * 1000)), "vulkan", device=dev)
        t0 = time.perf_counter()
        lay = RT.CacheLayout(r)
        whole = time.perf_counter() - t0
        n = int(r.n_bricks)
        t0 = time.perf_counter()
        for _ in range(2):
            RT._zeros(dev, n * 512, 16).to_numpy()  # noqa: SLF001
        before = time.perf_counter() - t0
        print(f"{n:,} bricks, {lay.n_samples:,} samples: layout {whole:.2f} s, of it sampling {lay.sample_s:.2f} s; "
              f"room for every cell alone took {before:.2f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main([int(a) for a in sys.argv[1:]] or [25, 100, 250]))
