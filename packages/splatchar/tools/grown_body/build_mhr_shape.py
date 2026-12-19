# SPDX-License-Identifier: GPL-3.0-or-later
"""Build ``data/grown_body_mhr.npz``: the real-scan base body grown members start from (P3b,
docs/plans/grown-body-real-shape.md).

    pip install mhr && mhr-download-assets --lod 1 --lod 4 --dest /tmp/mhr
    python tools/grown_body/fit_mhr_anchor.py /tmp/mhr/assets anchors.npz
    python tools/grown_body/build_mhr_shape.py /tmp/mhr/assets anchors.npz src/splatchar/data/grown_body_mhr.npz

MHR (Momentum Human Rig, Meta, Apache 2.0) has a body identity space of 45 components learned from real body scans.
The file keeps, for LOD 4 (the 2,461-point body the tissue layer measures and moves) and LOD 1 (18,439 points, the
skin the release bakes into the skin field): the base shape and the 45 components (package frame axes, metres), LOD
1's faces and skin weights, and the two anchors: the identity coefficients whose body measures ANSUR II's average
woman and average man (fitted by ``tools/grown_body/fit_mhr_anchor.py``, rows woman, man), with each sex's shape
regression (identity change per z-score of the member's own girths and chest measures, ``reg_keys``).
"""

from __future__ import annotations

import sys

import numpy as np


def main(assets: str, anchors: str, out: str) -> None:
    from splatchar.mhr import NUM_IDENTITY, MHRModel

    data = {}
    for lod in (4, 1):
        m = MHRModel.load(assets, lod=lod)
        base = m.to_package_points(m.rest_vertices(), 0.0)
        zero = m.to_package_points(np.zeros_like(m.base_shape), 0.0)
        vec = np.stack([m.to_package_points(v, 0.0) - zero for v in m.identity_shapes[:NUM_IDENTITY]])
        dt = np.float32 if lod == 4 else np.float16
        data[f"lod{lod}_base"] = base.astype(np.float32)
        data[f"lod{lod}_shapes"] = vec.astype(dt)
        if lod == 1:
            w = m.skin_weights / np.maximum(m.skin_weights.sum(1, keepdims=True), 1e-12)
            data["lod1_faces"] = m.faces.astype(np.int32)
            data["lod1_joint_indices"] = m.skin_indices.astype(np.int16)
            data["lod1_joint_weights"] = w.astype(np.float16)
    a = np.load(anchors)
    data["anchor_woman"], data["anchor_man"] = (v.astype(np.float32) for v in a["anchors"])
    data["reg_woman"], data["reg_man"] = (v.astype(np.float32) for v in a["reg"])
    data["reg_keys"] = a["reg_keys"]
    data["license"] = np.array("MHR, Copyright (c) Meta Platforms, Inc. and affiliates, Apache License 2.0, "
                               "https://github.com/facebookresearch/MHR")
    np.savez_compressed(out, **data)
    print({k: v.shape for k, v in data.items()})


if __name__ == "__main__":
    main(*sys.argv[1:4])
