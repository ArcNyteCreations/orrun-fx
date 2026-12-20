# SPDX-License-Identifier: GPL-3.0-or-later
"""The self-test's picture check (``orrunfx.exe --self-test``, check "render"): one small path-traced picture
through ``orrunrender.slang.render_picture``, the app's only off-screen render call, on the device the app picks
(hardware Vulkan, else the bundled Mesa lavapipe). The installer CI runs it on a Windows runner with no GPU, so
it proves that pictures work on the software fallback in the built app (PRE_RELEASE rc.1).

The scene is a sphere of bricks (``orrunrender.field.from_sdf``) under a sun from above and a constant sky. The
picture is checked against geometry worked out here, not against a stored image: every pixel is finite, the
sphere covers the disc a pinhole camera sees (pixels that differ from the sky, against rays through the pixel
centres), and its upper half, facing the sun, is brighter than its lower half."""

from __future__ import annotations

import time

import numpy as np

SIZE = 48  # pixels a side: the picture takes seconds on lavapipe, compiling the path tracer minutes
SPP = 4
RADIUS = 0.5
SKY = (0.2, 0.2, 0.2)
MIN_IOU = 0.85  # the edge pixels are partly covered (jittered samples); the rest must agree


def scene():
    from orrunrender.field import from_sdf
    from orrunrender.scene import Camera, Scene

    c = np.zeros(3)
    bricks = from_sdf(lambda p: np.linalg.norm(p - c, axis=1) - RADIUS, c - RADIUS, c + RADIUS, 0.02)
    sc = Scene(camera=Camera(position=(0.0, -3.0, 0.0), target=(0.0, 0.0, 0.0), fov_deg=40.0, width=SIZE,
                             height=SIZE), environment=SKY, max_bounces=2)
    sc.add_lamp("sun", power=3.0)  # no rotation: shines straight down (-z), onto the sphere's upper half
    m = sc.add_material((0.8, 0.8, 0.8))
    sc.add_field("sphere", bricks, m)
    return sc


def expected_mask(cam) -> np.ndarray:
    """(h, w) bool: the pixels whose centre ray hits the sphere (row 0 at the top, as render_picture returns)."""
    pos, right, up, fwd = cam.basis()
    t = np.tan(np.radians(cam.fov_deg) / 2)
    x = ((np.arange(cam.width) + 0.5) / cam.width * 2 - 1) * t
    y = (1 - (np.arange(cam.height) + 0.5) / cam.height * 2) * t * cam.height / cam.width
    d = fwd[None, None] + x[None, :, None] * right[None, None] + y[:, None, None] * up[None, None]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    b = (d * pos).sum(-1)  # sphere at the origin: |pos + s d|^2 = R^2 has a root when b^2 - |pos|^2 + R^2 >= 0
    return b * b - (pos @ pos - RADIUS * RADIUS) >= 0


def run() -> dict:
    from orrunrender.slang import render_picture, shared_device

    t0 = time.perf_counter()
    sc = scene()
    # one render only: on lavapipe almost all its time is the driver compiling the path tracer (LLVM, minutes on a
    # CPU), and every render_picture call compiles again, so a separate 1-sample render first doubled the wait
    # (2026-12-20: 559 s + 557 s on windows-latest). "first_sample_s" stays in the report: the whole wait, compile
    # included, which is what a PC with no GPU waits for its first picture.
    img = render_picture(sc, spp=SPP, seed=1)
    first = time.perf_counter() - t0
    seconds = time.perf_counter() - t0
    _, dev = shared_device()
    adapter = dev.info.adapter_name
    if img.shape != (SIZE, SIZE, 3) or not np.isfinite(img).all():
        raise RuntimeError(f"render_picture gave a {img.shape} picture, finite: {bool(np.isfinite(img).all())}")
    got = np.abs(img - np.asarray(SKY, np.float32)).max(-1) > 1e-3
    want = expected_mask(sc.camera)
    iou = float((got & want).sum() / max(1, (got | want).sum()))
    if iou < MIN_IOU:
        raise RuntimeError(f"the sphere covers the wrong pixels on {adapter}: IoU {iou:.3f} < {MIN_IOU} "
                           f"({int(got.sum())} drawn, {int(want.sum())} expected)")
    lum = img.mean(-1)
    half = SIZE // 2
    top, bottom = float(lum[:half][want[:half]].mean()), float(lum[half:][want[half:]].mean())
    if not top > bottom:
        raise RuntimeError(f"the sunlit half is not brighter on {adapter}: top {top:.3f}, bottom {bottom:.3f}")
    return {"adapter": adapter, "size": SIZE, "spp": SPP, "iou": round(iou, 3), "sunlit": round(top, 3),
            "shaded": round(bottom, 3), "first_sample_s": round(first, 2), "seconds": round(seconds, 2)}
