"""D3D12 portability compile-check (not shipped, not a gate): build the path tracer and the present pass for
D3D12 and render 4 spp of FR1 hard at 64 px, then compare with Vulkan. Prints ``D3D12_CHECK {json}``.
Run with ORRUN_GPU_DEBUG=1 for driver validation messages and ORRUN_SHADER_MODEL=sm_6_6 to try a profile."""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    from orrunrender.bench.field import scene_for, u0_bricks

    from slang_render import SlangRenderer

    sc = scene_for("hard", 64, "diffuse", bricks=u0_bricks("hard"))
    out = {"shader_model": os.environ.get("ORRUN_SHADER_MODEL", "default")}
    imgs = {}
    for api in ("vulkan", "d3d12"):
        try:
            imgs[api] = SlangRenderer(sc, api).render(4, seed=1)
            out[api] = "ok"
        except Exception as e:  # noqa: BLE001
            out[api] = f"{type(e).__name__}: {e}"[:2000]
            traceback.print_exc()
    if len(imgs) == 2:
        out["max_abs_vs_vulkan"] = float(np.abs(imgs["vulkan"] - imgs["d3d12"]).max())
    print("D3D12_CHECK " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
