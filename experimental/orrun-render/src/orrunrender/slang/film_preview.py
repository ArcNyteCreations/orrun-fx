"""Progressive film preview: while a view stays still, film mode (``FilmRenderer``) renders it sample after sample
on a worker thread and Open Image Denoise cleans each step, so a still view sharpens from a denoised first sample
to the final look (as Cycles' viewport with denoising). The viewport shows ``latest(camera)`` once there is one and
goes back to its real-time frames when the camera moves (the worker drops the half-done sample within a slice).

The worker owns its own GPU device: SlangPy devices are not shared across threads here, and the preview's scene
upload and film program build (seconds, cold) must not stall the viewport. Scenes film mode can't draw (strands,
shells, splats) or a missing denoiser leave ``status`` saying why; the viewport then simply keeps its own frames."""

from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass

import numpy as np

# Samples after which a denoised picture is published: doubling, so the first comes fast and later ones are cheap.
STEPS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


@dataclass
class PreviewFrame:
    key: tuple  # the camera it shows (camera_key)
    rgb: np.ndarray  # (h, w, 3) float32 linear Rec.709, denoised when ``denoised``
    spp: int
    denoised: bool
    seconds: float  # since this camera's first sample began


def camera_key(camera) -> tuple:
    return (tuple(np.round(np.asarray(camera.position, np.float64), 9)),
            tuple(np.round(np.asarray(camera.target, np.float64), 9)),
            tuple(np.round(np.asarray(getattr(camera, "up", (0.0, 0.0, 1.0)), np.float64), 9)),
            round(float(camera.fov_deg), 9), int(camera.width), int(camera.height))


class FilmPreview:
    """``scene``: an orrunrender Scene (its camera is replaced by ``want``'s). ``max_spp``: where it stops.
    ``slice_ms``: GPU time a dispatch, so a camera move stops the worker within about that long and the viewport's
    own frames keep their share of the GPU. ``denoise``: publish denoised pictures (needs the ``oidn``
    component; without it raw ones are published)."""

    def __init__(self, scene, api: str = "vulkan", max_spp: int = 1024, slice_ms: float = 60.0,
                 denoise: bool = True, renderer_kw: dict | None = None):
        self.scene = copy.copy(scene)
        self.api = api
        self.max_spp = int(max_spp)
        self.slice_s = float(slice_ms) / 1000.0
        self.denoise = bool(denoise)
        self.renderer_kw = dict(renderer_kw or {})
        self.status = "starting"
        self._cv = threading.Condition()
        self._want = None  # camera the viewport shows now (None: idle)
        self._gen = 0  # bumped by every want/stop: the worker's job is stale when it differs
        self._latest: PreviewFrame | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="film-preview", daemon=True)
        self._thread.start()

    # -- the viewport's side --------------------------------------------------------------------------------------
    def want(self, camera) -> None:
        """Preview this still camera (a new one drops the old job); the same camera again changes nothing."""
        key = camera_key(camera)
        with self._cv:
            if self._want is not None and camera_key(self._want) == key:
                return
            self._want = copy.copy(camera)
            self._gen += 1
            self._cv.notify_all()

    def stop(self) -> None:
        """The view moved or left Rendered: stop rendering (the last picture is kept for its camera)."""
        with self._cv:
            if self._want is not None:
                self._want = None
                self._gen += 1
                self._cv.notify_all()

    def latest(self, camera) -> PreviewFrame | None:
        """The newest picture of ``camera``, or None while there is none for it yet."""
        f = self._latest
        return f if f is not None and f.key == camera_key(camera) else None

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._gen += 1
            self._cv.notify_all()
        self._thread.join(timeout=30.0)

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass

    # -- the worker -----------------------------------------------------------------------------------------------
    def _job(self):
        with self._cv:
            while not self._closed and self._want is None:
                self._cv.wait()
            return (None, -1) if self._closed else (self._want, self._gen)

    def _run(self) -> None:
        from .. import oidn
        from .film import FilmRenderer, RenderAborted

        r = None
        try:
            while True:
                cam, gen = self._job()
                if cam is None:
                    return
                if r is not None and (r.width, r.height) != (int(cam.width), int(cam.height)):
                    r.close()
                    r = None
                if r is None:
                    sc = copy.copy(self.scene)
                    sc.camera = copy.copy(cam)
                    try:
                        r = FilmRenderer(sc, self.api, **self.renderer_kw)
                    except Exception as e:  # noqa: BLE001 - a scene film mode can't draw: no preview
                        self.status = f"no film preview: {e}"
                        return
                    r.slice_s = self.slice_s
                    r.abort = lambda: self._gen != gen  # the current job's gen (read when called)
                r.scene.camera = copy.copy(cam)
                r.reset()
                den_ok = self.denoise and oidn.available()
                self.status = "rendering" if den_ok or not self.denoise else f"raw (no denoiser: {oidn.why_not()})"
                key, t0, done = camera_key(cam), time.perf_counter(), 0
                try:
                    for n in STEPS:
                        if n > self.max_spp:
                            self.status = "done"
                            break
                        r.render(n - done, seed=0, _image=False)
                        done = n
                        rgb = r.denoised("srgb", quality="balanced" if n < 64 else "high") if den_ok \
                            else r.image("srgb")
                        if self._gen != gen:
                            break
                        self._latest = PreviewFrame(key, np.asarray(rgb, np.float32), n, den_ok,
                                                    time.perf_counter() - t0)
                    else:
                        self.status = "done"
                except RenderAborted:
                    continue
                if self._gen == gen:  # finished: wait for the next camera
                    with self._cv:
                        while not self._closed and self._gen == gen:
                            self._cv.wait()
        finally:
            if r is not None:
                r.close()
