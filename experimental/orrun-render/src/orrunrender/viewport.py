"""FR5: the real-time viewport, drawn straight from the bricks.

:class:`Viewport` is what the Stage's Rendered view mode drives: one Orrun Render frame per redraw, from the scene's
brick stores (``Scene.add_field``, e.g. ``field_store.open_store(...).field_instances(matrix)``) and its meshes
(characters, cloth, sim output) in the same renderer. There is no splat path in it: splats are import/export only
(owner, Dec 14), so a store is never turned into splats to be drawn, on any GPU.

Each frame:

- **Moving** (the camera or an object moved since the last frame): the glued light caches take one update
  (``cache_rays`` per entry), every pixel traces one camera path that ends at its first hit's cache entry (field hits
  at the brick level that matches the pixel's footprint, :func:`orrunrender.field_gpu.field_trace_lod`, dithered
  between two levels), the denoiser reprojects its history with the field motion vectors and filters, and the
  display transform (AgX by default) writes 8-bit RGB on the device. Nothing is read back.
- **Still**: the cached frame is accumulated for ``STILL_CACHE_WEIGHT`` frames, then full paths (level 0, no cache,
  no clamp) take over and the image converges to the unbiased render (``Renderer.render_unbiased``).

The frame budget (``target_fps``, 30 by default): while moving frames run long, the cache's update rays per entry are
halved (4 -> 2 -> 1), and given back once frames run well under the budget. The 1080p gate (``realtime.measure`` on
``bench.scenes.field_hall``, renderer-bench workflow) is measured on the 4090, not here.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import warp as wp

from .display import VIEWS, display_device
from .render import CACHE_RAYS, STILL_CACHE_WEIGHT, Renderer
from .scene import Camera, Scene

TARGET_FPS = 30.0
WARM_FRAMES = 32  # cache updates before the first frame (as the scene loads; realtime.measure's cache_warm)
RAYS_STEPS = (4, 2, 1)  # cache update rays per entry the budget steps through
SLOW = 1.0  # a moving frame over SLOW x the budget steps the rays down ...
FAST = 0.6  # ... one under FAST x the budget for FAST_FRAMES frames steps them back up
FAST_FRAMES = 30


@dataclass
class FrameInfo:
    """What the last :meth:`Viewport.frame` did."""

    ms: float  # wall time of the frame (device synchronised)
    moving: bool
    still_n: int  # still frames so far (0 while moving)
    cache_rays: int


def _cam_key(cam: Camera) -> tuple:
    return (tuple(np.round(np.asarray(cam.position, np.float64), 9)), tuple(np.round(np.asarray(cam.target, np.float64), 9)),
            tuple(cam.up), float(cam.fov_deg))


class Viewport:
    """The Stage's Rendered view: one :class:`~orrunrender.render.Renderer` with the light caches, the field levels
    of detail and the denoiser, plus the frame loop (moving / still) and the display transform.

    ``scene``: a Scene whose camera width and height are the viewport's pixels. ``lod``: field levels of detail by
    footprint (default on; off = level 0 everywhere, as film frames). ``view``: a ``display.VIEWS`` name."""

    def __init__(self, scene: Scene, device: str | None = None, target_fps: float = TARGET_FPS, lod: bool = True,
                 denoise: bool = True, view: str = "agx", exposure: float = 0.0, warm: int = WARM_FRAMES,
                 renderer_kw: dict | None = None):
        if view not in VIEWS:
            raise ValueError(f"view {view!r}: one of {', '.join(VIEWS)}")
        if target_fps <= 0:
            raise ValueError("target_fps must be positive")
        self.scene = copy.copy(scene)
        self.scene.camera = copy.copy(scene.camera)
        self.r = Renderer(self.scene, device=device, cache=True, field_lod=lod, **(renderer_kw or {}))
        self.device = self.r.device
        self.width, self.height = self.r.width, self.r.height
        self.view, self.exposure = view, float(exposure)
        self.budget_ms = 1000.0 / float(target_fps)
        self._rays_i = RAYS_STEPS.index(CACHE_RAYS) if CACHE_RAYS in RAYS_STEPS else 0
        self._fast = 0
        self.dn = None
        if denoise:
            from .denoise import Denoiser  # noqa: PLC0415

            self.dn = Denoiser(self.r)
        self._out = wp.zeros(3 * self.width * self.height, dtype=wp.uint8, device=self.device)
        self._cam = None
        self._moved = True
        self._still = 0
        self._seed = 0
        self.info: FrameInfo | None = None
        self.r.render(1, _image=False)  # compile outside the frames
        self.r.render_unbiased(1)
        for _ in range(max(int(warm), 0)):
            self.r.update_cache(self.cache_rays)
        self.r.reset()

    @property
    def cache_rays(self) -> int:
        return RAYS_STEPS[self._rays_i]

    def set_camera(self, camera: Camera) -> None:
        """The view's camera (its width and height must stay the viewport's)."""
        if (camera.width, camera.height) != (self.width, self.height):
            raise ValueError(f"the viewport is {self.width}x{self.height}; make a new Viewport to resize it")
        self.scene.camera = copy.copy(camera)

    def move_field(self, i: int, matrix) -> None:
        """Move field instance ``i`` (``Renderer.move_field``): the frame after it is a moving frame."""
        self.r.move_field(i, matrix)
        self._moved = True

    def frame(self) -> wp.array:
        """Render the next frame; returns RGB8 on the device (3 bytes a pixel, row 0 at the top)."""
        t0 = time.perf_counter()
        key = _cam_key(self.scene.camera)
        moving = self._moved or key != self._cam
        self._cam, self._moved = key, False
        self._seed += 1
        r = self.r
        if moving:
            self._still = 0
            r.reset()
            r.update_cache(self.cache_rays)
            r.render(1, seed=self._seed, chunk=1, _image=False)
        else:
            self._still += 1
            if self._still <= STILL_CACHE_WEIGHT:  # the still view: no cache updates while nothing moves
                r.render(1, seed=self._seed, chunk=1, _image=False)
            else:  # then full paths take over (level 0, no cache, no clamp)
                r.render_unbiased(1, seed=self._seed, chunk=1)
        if self.dn is not None and self._still <= STILL_CACHE_WEIGHT:
            self.dn(readback=False)  # moving frames, and the first still ones: no flash of noise on release
            frame = self.dn.out
        else:
            frame = r.frame_device()
        display_device(frame, self.view, self.exposure, self._out)
        wp.synchronize_device(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)
        if moving:
            self._budget(ms)
        self.info = FrameInfo(ms, moving, self._still, self.cache_rays)
        return self._out

    def _budget(self, ms: float) -> None:
        if ms > SLOW * self.budget_ms and self._rays_i < len(RAYS_STEPS) - 1:
            self._rays_i += 1
            self._fast = 0
        elif ms < FAST * self.budget_ms and self._rays_i > 0:
            self._fast += 1
            if self._fast >= FAST_FRAMES:
                self._rays_i -= 1
                self._fast = 0
        else:
            self._fast = 0

    def image8(self) -> np.ndarray:
        """The last frame read back, (h, w, 3) uint8 (for tests and screenshots)."""
        return self._out.numpy().reshape(self.height, self.width, 3)


__all__ = ["FrameInfo", "TARGET_FPS", "Viewport"]
