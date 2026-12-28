# SPDX-License-Identifier: GPL-3.0-or-later
"""FR5 on Slang: the Stage's real-time view, drawn straight from the bricks (a port of orrunrender/viewport.py).

:class:`SlangViewport` is what the Vulkan viewport widget drives: one frame per redraw from the scene's brick stores,
on the process's render device (``shared_device``), all recorded into one command encoder.

- **Moving** (the camera or an object moved since the last frame): the light cache takes one update, every pixel
  traces one camera path at the brick level of its footprint (dithered) that ends on the cache, the denoiser
  reprojects its history with the motion vectors and filters, and AgX writes the RGBA8 image.
- **Still**: cached frames accumulate for ``STILL_CACHE_WEIGHT`` frames, then full paths (level 0, no cache) take
  over and the view converges to the unbiased render.

The frame budget (``target_fps``, 30): moving frames that run long halve the cache's update rays (4 -> 2 -> 1);
they come back once frames run well under the budget. The 1080p30 gate is measured on the 4090 (tools/slang).
"""

from __future__ import annotations

import atexit
import copy
import threading
import time
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass

import numpy as np

from .film_preview import camera_key
from .realtime import CACHE_RAYS, STILL_CACHE_WEIGHT, RealtimeFrame
from .renderer import SlangRenderer, core_scene, drain, shared_device

TARGET_FPS = 30.0
WARM_FRAMES = 32  # cache updates before the first frame (as the scene loads)
RAYS_STEPS = (4, 2, 1)
SLOW = 1.0  # a moving frame over SLOW x the budget steps the rays down ...
FAST = 0.6  # ... one under FAST x the budget for FAST_FRAMES frames steps them back up
FAST_FRAMES = 30
from ..ocio import VIEWS as OCIO_VIEWS, view_name

VIEWS = ("agx", "standard", *OCIO_VIEWS)  # any OCIO view (orrunrender.ocio)
FILM_AFTER = 8  # still frames before the film preview starts (film_preview.py)
FILM_SETTLE_S = 1.5  # ... and seconds after a new scene. The worker loads it onto the same GPU, and while a painted
# object's gigabytes go up every other program's calls wait (0.6 s on an RTX 4090): not between two brush strokes


@dataclass
class FrameInfo:
    ms: float  # wall time of the frame (record + GPU, waited for)
    moving: bool
    still_n: int  # still frames so far (0 while moving)
    cache_rays: int
    film_spp: int = 0  # still: the film preview's samples behind the picture shown (0: the real-time frame)


def view_key(cam) -> tuple:
    """What a camera sees by: two alike draw the same view."""
    return (tuple(np.round(np.asarray(cam.position, np.float64), 9)), tuple(np.round(np.asarray(cam.target, np.float64), 9)),
            tuple(cam.up), float(cam.fov_deg), int(cam.width), int(cam.height), camera_key(cam.shot) if getattr(cam, "shot", None) is not None else None)


_MAKING: dict[threading.Thread, SlangViewport] = {}  # threads that put a view on the GPU


def let_go() -> None:
    """Stops every view still being made and waits for the step it is at: a device can't close under it."""
    for thread, view in list(_MAKING.items()):
        view._dropped = True
        thread.join(60.0)


atexit.register(let_go)  # (runs before SlangPy closes its devices: it registered first)


class SlangViewport:
    """``scene``: a Scene whose camera size is the view's pixels (``resize`` changes it). ``lod``: brick levels of
    detail by footprint. ``view``: an OCIO view (AgX, Standard, ACES 2.0, Raw), ``display``: sRGB or Display P3. ``device``: a SlangPy device (default: the shared one).
    ``wait``: wait for the warm frames before returning (False: the queue runs them before the first frame, so a
    caller on a window's thread doesn't block on the GPU; SlangPy holds Python's lock while it waits)."""

    def __init__(self, scene, api: str | None = None, device=None, target_fps: float = TARGET_FPS, lod: bool = True,
                 view: str = "agx", exposure: float = 0.0, warm: int = WARM_FRAMES, renderer_kw: dict | None = None,
                 film_preview=False, film_scene=None, display: str = "sRGB", wait: bool = True, packed=None,
                 later: bool = False, instead_of: SlangViewport | None = None):
        """``packed``: ``SlangViewport.pack``'s of this scene. ``later``: nothing is on the GPU yet; ``advance`` makes the view
        ready a little at a time, and until it says so nothing else of it can be used but ``release``.
        ``instead_of`` (with ``later``): the view this one replaces; the thread that makes this one releases it first."""
        view_name(view)  # refuses an unknown view
        self._display = display
        self._grade = None
        if target_fps <= 0:
            raise ValueError("target_fps must be positive")
        if device is None:
            api, device = shared_device(api)
        self.dev = device
        self._api, self._lod, self._kw = api or "vulkan", lod, dict(renderer_kw or {})
        self.budget_ms = 1000.0 / float(target_fps)
        self._rays_i = RAYS_STEPS.index(CACHE_RAYS) if CACHE_RAYS in RAYS_STEPS else 0
        self._fast = 0
        self.r = self.rf = None
        self._wait = bool(wait)  # False: warm frames are submitted, not waited for (an app's window must not block)
        self.film = film_preview if film_preview and not isinstance(film_preview, (bool, dict)) else None
        self._aside: Future | None = None  # the steps, on a thread of their own
        self._instead_of = instead_of  # (``later``) the view this one follows, released by that thread
        self._dropped = False  # released before it was ready: the thread stops at its next step
        self._todo = self._steps(scene, view, exposure, warm, film_preview, film_scene, packed)
        if not later:
            self._todo = drain(self._todo)

    @staticmethod
    def pack(scene, device, api: str | None = None, lod: bool = True, renderer_kw: dict | None = None) -> tuple:
        """The part of making a view of ``scene`` that needs no GPU, on any thread: decoding a painted person's tiles is most of
        a minute. Not for ``textures="neural"``, which bakes on the GPU."""
        sc = copy.copy(scene)
        sc.camera = copy.copy(scene.camera)
        rt_scene, cut = core_scene(sc)
        return sc, rt_scene, cut, SlangRenderer(rt_scene, api or "vulkan", device=device, field_lod=lod, start=False, **(renderer_kw or {}))

    def advance(self, seconds: float) -> bool:
        """Go on making the view (``later``), waiting for about so long. True once it can be used. The work is done on a thread of
        its own: reading the programs alone takes half a second."""
        if self._todo is None:
            return True
        if self._aside is None:
            self._aside = making = Future()

            def run() -> None:
                try:
                    making.set_result(self._go_on())
                except BaseException as e:  # noqa: BLE001 - ``advance`` raises it
                    making.set_exception(e)
                finally:
                    _MAKING.pop(threading.current_thread(), None)

            thread = threading.Thread(target=run, name="rendered-steps", daemon=True)
            _MAKING[thread] = self
            thread.start()
        try:
            self._aside.result(max(seconds, 0.0))
        except FutureTimeout:
            return False
        self._aside = self._todo = None
        return True

    def _go_on(self) -> None:
        if self._instead_of is not None:
            old, self._instead_of = self._instead_of, None
            old.release()  # its GPU memory goes before this one's comes: for a painted person that takes a second
        drain(self._todo, lambda: self._dropped)
        if not self._dropped:
            for k in self.rf.kernels():  # (a kernel makes its program for the card when it is first used: in a frame)
                k.pipeline  # noqa: B018
                if self._dropped:
                    break

    def _steps(self, scene, view: str, exposure: float, warm: int, film_preview, film_scene, packed):
        yield from self._core_steps(scene, view, exposure, warm, packed)
        # film_preview: a still view is handed to film mode (subsurface, relief, lamps: the final look) in a worker
        # process with its own device, and its denoised pictures replace the real-time frames as they come (True, a
        # dict: FilmPreview's keywords, e.g. the app's worker ``command``, or another view's ``take_film``)
        self._film_shown = None
        self._film_due = None  # when a new scene may go to the preview, until it does
        self._film_held = False  # a quick picture is up: the preview still has the scene before it
        if self.film is not None:
            self._film_scene(film_scene if film_scene is not None else self.scene)
        elif film_preview:
            from .film_preview import FilmPreview

            kw = {k: v for k, v in self._kw.items() if k in ("textures", "texture_budget", "ntc_settings")}
            opts = dict(film_preview) if isinstance(film_preview, dict) else {}
            self.film = FilmPreview(film_scene if film_scene is not None else self.scene, self._api,
                                    renderer_kw=kw, **opts)

    def _core(self, scene, view: str, exposure: float, warm: int) -> None:
        """Make the real-time core for ``scene`` (its camera keeps this view's size once one is set)."""
        drain(self._core_steps(scene, view, exposure, warm))

    def _core_steps(self, scene, view: str, exposure: float, warm: int, packed: tuple | None = None):
        t0 = time.perf_counter()
        self.r = self.rf = None  # the old core's GPU memory goes before the new one's
        # the real-time core draws what it can (no smoke or fire: those go to the film preview only)
        self.scene, self._rt_scene, self.cut, self.r = packed or self.pack(scene, self.dev, self._api, self._lod, self._kw)
        yield from self.r.start_steps()
        self.rf = RealtimeFrame(self.r, view=view, exposure=exposure, display=self._display, start=False)
        yield from self.rf.start_steps()
        if self._grade is not None:
            self.rf.set_grade(self._grade)
        self._cam = None
        self._moved = True
        self._still = 0
        self._seed = 0
        self.info: FrameInfo | None = None
        if warm > 0 and len(self.rf.layout.sites):  # the cache learns the scene's light before the first frame
            enc = self._warm(self.dev.create_command_encoder(), warm)
            self.dev.submit_command_buffer(enc.finish())
            if self._wait:  # else the queue runs them before the first frame
                self.dev.wait()
        self.load_s = time.perf_counter() - t0

    def plan_retile(self, scene):
        """``retile``'s work that needs no GPU, done ahead on any thread: pass what it gives to ``retile``."""
        rt_scene, cut = core_scene(copy.copy(scene))
        return self.r, rt_scene, cut, self.r.plan_retile(rt_scene)

    def retile(self, scene, warm: int = WARM_FRAMES, plan=None, film: bool = True) -> bool:
        """Draw ``scene`` from now on when only its fields' surface tiles changed (a brush stroke): the painted tiles go
        into the renderer that is up, and the light cache starts over as a new renderer's does. False, with nothing
        changed, when more changed (``set_scene``, or a new viewport). ``film``: the film preview draws it too (not a
        quick picture that finer tiles follow)."""
        t0 = time.perf_counter()
        sc = copy.copy(scene)
        sc.camera = self.scene.camera
        if plan is not None and plan[0] is self.r:
            _, rt_scene, cut, todo = plan
            rt_scene.camera = sc.camera
        else:
            (rt_scene, cut), todo = core_scene(sc), None
        enc = self.dev.create_command_encoder()
        if not self.r.retile(rt_scene, enc, todo):
            return False
        self.scene, self._rt_scene, self.cut = sc, rt_scene, cut
        self.r.scene = self._rt_scene
        self.rf.forget(enc)
        self._seed = self._still = 0
        self._moved = True
        self.info = None
        enc = self._warm(enc, warm)
        self.dev.submit_command_buffer(enc.finish())
        if self._wait:
            self.dev.wait()
        self._film_held = not film
        if film:
            self._film_scene(scene)
        self.load_s = time.perf_counter() - t0
        return True

    def set_scene(self, scene, warm: int = WARM_FRAMES) -> None:
        """Draw ``scene`` from now on (a new shot: other meshes, lamps, characters), at this view's size, view
        transform and exposure. The film preview keeps its own scene (``set_film_scene``)."""
        sc = copy.copy(scene)
        sc.camera = copy.copy(self.scene.camera)
        self._core(sc, self.rf.view, self.rf.exposure, warm)
        self._film_held = False

    def _warm(self, enc, warm: int):
        """The cache learns the scene's light before its first frame: ``warm`` updates of every entry, recorded into ``enc``. A
        scene with more than a frame's share gets its shares one submission each (Windows resets the graphics card when one
        runs over 2 s), at least one for every entry. Gives the encoder to go on with."""
        from .realtime import MOST_SITES

        rf, n = self.rf, len(self.rf.layout.sites)
        if warm <= 0 or not n:
            return enc
        for k in range(max(int(warm), -(-n // MOST_SITES))):
            rf.encode_update(enc, self.r._frame(0, 1, k), k, self.cache_rays)  # noqa: SLF001
            if n > MOST_SITES:
                self.dev.submit_command_buffer(enc.finish())
                if self._wait:
                    self.dev.wait()
                enc = self.dev.create_command_encoder()
        return enc

    @property
    def cache_rays(self) -> int:
        return RAYS_STEPS[self._rays_i]

    @property
    def width(self) -> int:
        return self.r.width

    @property
    def height(self) -> int:
        return self.r.height

    @property
    def image_texture(self):
        """The last frame: an RGBA8 texture on the device (the surface copies it into the swapchain image)."""
        return self.rf.img

    @property
    def drawn_camera(self) -> tuple | None:
        """The camera of the last frame (``view_key``)."""
        return self._cam

    def set_camera(self, camera) -> None:
        """The view's camera; a new size resizes the frame (per-pixel buffers only)."""
        if (int(camera.width), int(camera.height)) != (self.width, self.height):
            self.resize(camera.width, camera.height)
        cam = copy.copy(camera)
        cam.width, cam.height = self.width, self.height
        self.scene.camera = cam
        self._rt_scene.camera = cam
        self.r.scene = self._rt_scene

    def moves(self, camera) -> bool:
        """Whether the next frame is one of a moving view: something moved, or ``camera`` is another."""
        return self._moved or (int(camera.width), int(camera.height)) != (self.width, self.height) or view_key(camera) != self._cam

    def rest(self) -> None:
        """Leave the GPU to others for now: the film preview stops until the next frame asks for it again."""
        if self.film is not None:
            self.film.stop()

    def resize(self, width: int, height: int) -> None:
        self.rf.resize(width, height)
        self._moved = True

    def move_field(self, i: int, matrix) -> None:
        """Move field instance ``i`` (3x4 local -> world): the frame after it is a moving frame."""
        self.rf.move_instance(i, matrix)
        self._moved = True

    def set_view(self, view: str, exposure: float | None = None, display: str | None = None) -> None:
        if display is not None:
            self._display = display
        self.rf.set_view(view, self._display)
        if exposure is not None:
            self.rf.exposure = float(exposure)

    def set_grade(self, table) -> None:
        """White balance, look, gamma and curves on what is shown (``RealtimeFrame.set_grade``)."""
        self._grade = table
        self.rf.set_grade(table)

    def encode(self, enc) -> FrameInfo:
        """Record the next frame into ``enc`` (moving or still); the caller submits it (with its present)."""
        key = view_key(self.scene.camera)
        moving = self._moved or key != self._cam
        self._cam, self._moved = key, False
        self._seed += 1
        rf = self.rf
        film_spp = 0
        if moving:
            self._film_shown = None
            if self.film is not None:
                self.film.stop()
            self._still = 0
            rf.u_samples = 0
            rf.encode(enc, seed=self._seed, update=True, clear=True, rays=self.cache_rays)
        else:
            self._still += 1
            shown = None
            if self.film is not None and not self._film_held and self._still >= FILM_AFTER and (
                    self._film_due is None or time.perf_counter() >= self._film_due):
                self._film_due = None
                shot = getattr(self.scene.camera, "shot", None) or self.scene.camera  # the same view through the whole lens
                self.film.want(shot)
                shown = self.film.latest(shot)
            if shown is not None:  # the same picture again needs no upload
                rf.show_linear(enc, None if shown is self._film_shown else shown.rgb)
                self._film_shown = shown
                film_spp = shown.spp
            else:
                self._film_shown = None  # the real-time frame writes the display buffer
                if self._still <= STILL_CACHE_WEIGHT:  # still: no cache updates, the cached frames accumulate
                    rf.encode(enc, seed=self._seed, update=False, clear=False)
                else:  # then full paths take over
                    rf.encode_unbiased(enc, seed=self._seed)
        self.info = FrameInfo(0.0, moving, self._still, self.cache_rays, film_spp)
        return self.info

    def set_film_scene(self, scene) -> None:
        """The film preview draws ``scene`` from now on (the whole shot: meshes, lamps, skin, volumes), while the
        real-time frames keep drawing what this core can. No film preview: nothing happens."""
        self._film_scene(scene)

    def _film_scene(self, scene) -> None:
        if self.film is not None:
            self.film.set_scene(scene)
            self._film_shown = None
            self._film_due = time.perf_counter() + FILM_SETTLE_S

    def take_film(self):
        """The film preview, for the view that replaces this one (its worker is warm: starting another takes seconds of
        the GPU). None when there is none or it stopped."""
        film = self.film if self.film is not None and self.film.alive else None
        if film is not None:
            self.film = None
        return film

    def film_busy(self) -> bool:
        """The film preview is still refining the still view, or about to (keep asking for frames to show its
        pictures)."""
        return self.film is not None and (self._film_due is not None or self.film.busy)

    def close(self) -> None:
        """Stop the film preview's worker process."""
        if self.film is not None:
            self.film.close()
            self.film = None

    def release(self) -> None:
        """Close, and give the GPU memory back now; nothing of this view can be used after. Dropped references do not:
        whatever still holds the view keeps it until Python's next collection, and SlangPy then frees it inside
        some later device call, with Python's lock held (a painted object is gigabytes). A view that is still being made goes
        when the step it is at ends, and nobody waits for that."""
        self.close()
        if self._todo is not None:
            self._dropped = True
            making, self._aside = self._aside, None
            if making is not None and not making.done():
                making.add_done_callback(lambda _: self.release())
                return
            self._todo.close()
        dev, r, rf = self.dev, self.r, self.rf
        self.__dict__.clear()
        self.film = None  # closing again does nothing
        if r is not None:
            r.close()
            r.__dict__.clear()
        if rf is not None:
            rf.__dict__.clear()
        dev.wait()

    def frame(self) -> FrameInfo:
        """Record, submit and wait for the next frame; adjusts the budget from its wall time."""
        t0 = time.perf_counter()
        enc = self.dev.create_command_encoder()
        info = self.encode(enc)
        self.dev.submit_command_buffer(enc.finish())
        self.dev.wait()
        info.ms = 1000.0 * (time.perf_counter() - t0)
        self.frame_done(info.ms)
        return info

    def frame_done(self, ms: float) -> None:
        """The frame budget: call with the frame's wall time when the caller submitted it itself."""
        if self.info is not None:
            self.info.ms = ms
            if self.info.moving:
                self._budget(ms)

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
        """The last frame read back, (h, w, 3) uint8, row 0 at the top."""
        return self.rf.image()[..., :3].copy()

    def linear(self) -> np.ndarray:
        return self.rf.linear()


__all__ = ["FrameInfo", "RAYS_STEPS", "SlangViewport", "TARGET_FPS"]
