# SPDX-License-Identifier: GPL-3.0-or-later
"""One-off: image -> body mesh with TRELLIS.2 (docs/plans/trellis2-test.md). Runs in the trellis2 component's Python.

DRAFT, not yet run: the pipeline calls follow Microsoft's TRELLIS.2 README (Trellis2ImageTo3DPipeline,
o_voxel.postprocess.to_glb); the Windows fork may differ, so the first Obelisk run checks them.
Usage: python trellis2_generate.py PHOTO OUT_DIR [--seed N]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("photo", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    root = os.environ.get("ORRUNFX_TRELLIS2_ROOT")
    if root:
        sys.path.insert(0, root)
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    import torch
    from PIL import Image
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    import o_voxel

    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipe.cuda()
    img = Image.open(a.photo)
    mesh = pipe.run(img, seed=a.seed)[0]
    mesh.simplify(16777216)  # nvdiffrast limit, as in the README example
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
        attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=1_000_000, texture_size=2048, remesh=True, verbose=True)
    glb.export(str(a.out / "body.glb"), extension_webp=False)
    (a.out / "run.json").write_text(json.dumps({
        "seconds": round(time.time() - t0, 1), "seed": a.seed, "torch": torch.__version__,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
