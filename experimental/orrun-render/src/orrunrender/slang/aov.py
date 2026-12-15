# SPDX-License-Identifier: GPL-3.0-or-later
"""``render_layers`` on Slang: the beauty, light passes and light groups from ``FilmRenderer(passes=True)`` plus the
first-hit data passes (aov.slang, render.py's aov_kernel), assembled into Blender's passes by the same code as the
Warp path (``orrunrender.aov._assemble``), so ``write_blender_exr`` writes the same multilayer EXR."""
from __future__ import annotations

import math

import numpy as np
import slangpy as spy

from .film import FilmRenderer
from .renderer import BUF, DISPATCH_W


def render_layers(scene, spp: int, seed: int = 0, api: str = "vulkan", device=None, space: str = "srgb",
                  ao_distance: float = 1.0, transparent: bool = False, chunk: int = 16):
    """As ``orrunrender.aov.render_layers`` (no splats: they are import/export only)."""
    from ..aov import _assemble, _CryptoAccum, field_motion

    r = FilmRenderer(scene, api, device=device, passes=True)
    combined = r.render(spp, seed=seed).astype(np.float64)
    if space != "srgb":
        combined = r.image(space).astype(np.float64)
    light = {k: v.astype(np.float64) for k, v in r.light_passes(space).items()}
    groups = r.light_group_images(space)
    w, h = r.width, r.height
    npix = w * h
    dev = r.dev

    tri_obj = np.concatenate([np.full(len(m.triangles), i, np.int32) for i, m in enumerate(scene.meshes)]) \
        if scene.meshes else np.zeros(0, np.int32)
    tri_obj = np.concatenate([tri_obj, np.zeros(max(1, len(r._tri[1]) - len(tri_obj) + 1), np.int32)])
    to_prev, to_next = field_motion(scene)

    def buf(a):
        return dev.create_buffer(usage=BUF, data=np.ascontiguousarray(a).reshape(-1).view(np.uint8))

    acc = {k: buf(np.zeros(npix, np.float32)) for k in ("hits", "depth", "ao", "vol_a")}
    acc.update({k: buf(np.zeros((npix, 4), np.float32))
                for k in ("normal", "position", "albedo", "gloss", "trans", "pos_prev", "pos_next")})
    ids = {k: buf(np.zeros(chunk * npix, np.int32)) for k in ("obj_ids", "mat_ids")}
    a = {"tri_obj": buf(tri_obj), "to_prev": buf(to_prev[:, :3, :].astype(np.float32)),
         "to_next": buf(to_next[:, :3, :].astype(np.float32)), **acc, **ids}

    prog = dev.load_program("aov.slang", ["aov_main"])
    kernel = dev.create_compute_kernel(prog)
    pos, right, up, fwd = (np.asarray(v, np.float64) for v in scene.camera.basis())
    tan_half = math.tan(math.radians(scene.camera.fov_deg) / 2)
    crypto_obj, crypto_mat = _CryptoAccum(npix), _CryptoAccum(npix)
    rows = (npix + DISPATCH_W - 1) // DISPATCH_W
    done = 0
    while done < spp:
        n = min(chunk, spp - done)
        frame = {"cam_pos": spy.float4(*pos, tan_half), "cam_right": spy.float4(*right, float(ao_distance)),
                 "cam_up": spy.float4(*up, 0.0), "cam_fwd": spy.float4(*fwd, 0.0), "width": w, "height": h,
                 "sample0": done, "n_samples": n, "seed": int(seed), "n_mesh_obj": len(scene.meshes),
                 "has_vol": int(bool(scene.volumes)), "pad": 0}
        enc = dev.create_command_encoder()
        with enc.begin_compute_pass() as pe:
            cur = spy.ShaderCursor(pe.bind_pipeline(kernel.pipeline))
            cur["R"] = r.res
            cur["g_aov"] = frame
            for k, v in a.items():
                cur["A"][k] = v
            pe.dispatch([DISPATCH_W, rows, 1])
        dev.submit_command_buffer(enc.finish())
        dev.wait()
        crypto_obj.add(ids["obj_ids"].to_numpy().view(np.int32).reshape(chunk, npix)[:n])
        crypto_mat.add(ids["mat_ids"].to_numpy().view(np.int32).reshape(chunk, npix)[:n])
        done += n

    def get(k, c=1):
        if k == "splat":  # no splats here
            return np.zeros((h, w, 1))
        v = acc[k].to_numpy().view(np.float32).astype(np.float64)
        return v.reshape(h, w, 4)[..., :c] if c > 1 else v.reshape(h, w, 1)

    return _assemble(scene, spp, space, transparent, combined, light, groups, w, h, get, crypto_obj, crypto_mat)
