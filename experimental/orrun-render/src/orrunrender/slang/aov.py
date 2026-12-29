# SPDX-License-Identifier: GPL-3.0-or-later
"""``render_layers`` on Slang: the beauty, light passes and light groups from ``FilmRenderer(passes=True)`` plus the
first-hit data passes (aov.slang), assembled into Blender's
passes by ``orrunrender.aov._assemble`` for ``write_blender_exr``."""
from __future__ import annotations

import math

import numpy as np
import slangpy as spy

from .film import FilmRenderer
from .renderer import BUF, DISPATCH_W, kept_pipeline


def render_layers(scene, spp: int, seed: int = 0, api: str = "vulkan", device=None, space: str = "srgb",
                  ao_distance: float = 1.0, transparent: bool = False, chunk: int = 16):
    """The beauty image and Blender's passes (``orrunrender.aov``'s pass list) as a ``Layers`` for
    ``write_blender_exr``. No splats (import/export only); RGB only."""
    r = FilmRenderer(scene, api, device=device, passes=True)
    try:
        r.render(spp, seed=seed, _image=False)
        return layers_of(r, spp, seed, space, ao_distance, transparent, chunk)
    finally:
        r.close()  # (closes only a device it made itself)


def layers_of(r: FilmRenderer, spp: int, seed: int = 0, space: str = "srgb", ao_distance: float = 1.0,
              transparent: bool = False, chunk: int = 16, combined=None):
    """``render_layers`` from a film renderer made with ``passes=True`` that has rendered ``spp`` samples (so a final
    render can show its progress and denoise the same samples). ``combined``: the beauty to write (e.g. the
    denoised one; default the running mean)."""
    from ..aov import _assemble

    if combined is None:
        combined = r.image(space)
    combined = np.asarray(combined, np.float64)
    light = {k: v.astype(np.float64) for k, v in r.light_passes(space).items()}
    groups = r.light_group_images(space)
    w, h = r.width, r.height
    get, crypto_obj, crypto_mat = _first_hit(r, spp, seed, ao_distance, chunk)
    return _assemble(getattr(r, "_src", r.scene), spp, space, transparent, combined, light, groups, w, h, get, crypto_obj, crypto_mat)


def denoise_features(r: FilmRenderer, spp: int = 16, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The denoiser's guides for film renderer ``r``'s camera: (albedo, normal), each (h, w, 3) float32, means over
    ``spp`` first-hit samples a pixel (anti-aliased like the beauty). Albedo is the diffuse + glossy + transmission
    colour of the first surface (0-1; the sky's colour where nothing is hit), normal the world normal (sky: 0)."""
    get, _, _ = _first_hit(r, spp, seed, 1.0, 16, crypto_ids=False)
    h, w = r.height, r.width
    hits = get("hits")
    cov = hits / spp
    alb = sum(get(k, 3) for k in ("albedo", "gloss", "trans")) / spp
    env = np.clip(np.asarray(r.scene.environment, np.float64)[:3], 0.0, 1.0)
    em = getattr(r.scene, "env_map", None)
    if em is not None:  # an HDRI: its colour along each pixel's centre ray
        pos, right, up, fwd = r.scene.camera.basis()
        th = math.tan(math.radians(r.scene.camera.fov_deg) / 2)
        x0, y0, fw, fh = getattr(r.scene.camera.film, "region", None) or (0, 0, w, h)
        sx = ((np.arange(w) + x0 + 0.5) / fw * 2 - 1) * th
        sy = (1 - (np.arange(h) + y0 + 0.5) / fh * 2) * th * fh / fw
        d = fwd + sx[None, :, None] * right + sy[:, None, None] * up
        d = (d / np.linalg.norm(d, axis=2, keepdims=True)).reshape(-1, 3)
        env = np.clip(em.radiance(d), 0.0, 1.0).reshape(h, w, 3)
    alb = np.clip(alb + (1.0 - cov) * env, 0.0, 1.0)
    nrm = get("normal", 3) / spp  # sky samples add 0: edges shorten, as OIDN expects of averaged normals
    return alb.astype(np.float32).reshape(h, w, 3), nrm.astype(np.float32).reshape(h, w, 3)


def _first_hit(r: FilmRenderer, spp: int, seed: int, ao_distance: float, chunk: int, crypto_ids: bool = True):
    """aov.slang over ``spp`` samples a pixel: ``get(name, channels)`` -> (h, w, channels) float64 sums, plus the
    Cryptomatte id counts (left empty with ``crypto_ids`` False: the denoiser's guides don't read them back)."""
    from ..aov import _CryptoAccum, field_motion

    scene = r.scene
    w, h = r.width, r.height
    npix = w * h
    dev = r.dev

    given = getattr(r, "_src", scene)  # what the names are of: the renderer's own scene has its lamps as meshes too, after these
    n_obj, n_mat = len(given.meshes), len(given.materials)
    tri_obj = np.concatenate([np.full(len(m.triangles), i if i < n_obj else -1, np.int32) for i, m in enumerate(scene.meshes)]) \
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

    prog = r.load_program("aov.slang", ["aov_main"])
    kernel = kept_pipeline(dev, prog, "compute", lambda: dev.create_compute_kernel(prog))
    pos, right, up, fwd = (np.asarray(v, np.float64) for v in scene.camera.basis())
    tan_half = math.tan(math.radians(scene.camera.fov_deg) / 2)
    lens_r, focus = scene.camera.lens(scene.unit_scale)
    crypto_obj, crypto_mat = _CryptoAccum(npix), _CryptoAccum(npix)

    def record(enc, s0: int, n: int, p0: int, m: int) -> None:
        frame = {"cam_pos": spy.float4(*pos, tan_half), "cam_right": spy.float4(*right, float(ao_distance)),
                 "cam_up": spy.float4(*up, float(lens_r)), "cam_fwd": spy.float4(*fwd, float(focus)),
                 "width": w, "height": h, "whole": r._whole(),
                 "sample0": s0, "n_samples": n, "seed": int(seed), "n_mesh_obj": n_obj,
                 "has_vol": int(bool(scene.volumes)), "pix0": p0, "pix_n": m, "row_stride": r.row_stride() if p0 or m < npix else 1, "has_glow": int(getattr(r, "has_glow", False)), "has_vis": int(getattr(r, "has_vis", False)), "has_portal": int(getattr(r, "has_portals", False))}
        with enc.begin_compute_pass() as pe:
            cur = spy.ShaderCursor(pe.bind_pipeline(kernel.pipeline))
            cur["R"] = r.res
            cur["g_aov"] = frame
            for k, v in a.items():
                cur["A"][k] = v
            pe.dispatch([DISPATCH_W, (m + DISPATCH_W - 1) // DISPATCH_W, 1])

    def crypto(_s0: int, n: int) -> None:
        crypto_obj.add(ids["obj_ids"].to_numpy().view(np.int32).reshape(chunk, npix)[:n])
        mats = ids["mat_ids"].to_numpy().view(np.int32).reshape(chunk, npix)[:n]
        crypto_mat.add(np.where(mats < n_mat, mats, -1))

    if getattr(r, "slice_s", 0.0) > 0.0:  # Windows: slices of the frame, one submission each (GPU timeout, TDR)
        r._sliced("aov", spp, chunk, record, after_pass=crypto if crypto_ids else None)
    else:
        done = 0
        while done < spp:
            n = min(chunk, spp - done)
            enc = dev.create_command_encoder()
            record(enc, done, n, 0, npix)
            dev.submit_command_buffer(enc.finish())
            dev.wait()
            if crypto_ids:
                crypto(done, n)
            done += n

    def get(k, c=1):
        if k == "splat":  # no splats here
            return np.zeros((h, w, 1))
        v = acc[k].to_numpy().view(np.float32).astype(np.float64)
        return v.reshape(h, w, 4)[..., :c] if c > 1 else v.reshape(h, w, 1)

    return get, crypto_obj, crypto_mat
