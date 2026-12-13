"""N0: the real-time harness. Measures what the viewport would feel like, so every later phase is
judged on frames per second and per-frame quality, not only on converged images.

Two modes, both at a given resolution (1080p by default) and one path per pixel per frame:
- **moving**: the camera orbits and every frame starts from scratch (what you see while tumbling the
  view). We time each frame and score some of them against a converged render of the same view with
  FLIP. The gate (design page, N3) is 30 fps with every frame within FLIP 0.10.
- **still**: the camera stops and frames accumulate (what you see when you let go). We record how FLIP
  against the converged image falls with the number of frames, and how long it takes to reach 0.05.

N6 (``denoise=True``, needs ``cache``): every moving frame goes through orrunrender.denoise (temporal
reprojection + edge-aware spatial filter) and the time includes it. The history needs a few frames of
motion, so the orbit starts ``lead_in`` frames earlier at the same speed (unscored); ``cut_flip`` scores
the very first frame after a cut (no history: spatial filter only), for information.
Without it, per-frame FLIP is the raw 1-spp frame. N3's glued radiance cache
(``cache=True``) ends camera paths past their first hit; with it the still camera shows
STILL_CACHE_WEIGHT (2) cached frames, then hands over to full paths (Renderer.render_unbiased).
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import metrics as M
from .render import CACHE_RAYS, STILL_CACHE_WEIGHT, Renderer
from .scene import Camera, Scene

TARGET_FPS = 30.0
FRAME_MAX_FLIP = 0.10
STILL_FLIP = 0.05
CACHE_FLOOR_FRAMES = 64


@dataclass
class RealtimeReport:
    scene: str
    width: int
    height: int
    device: str
    frame_ms: list[float] = field(default_factory=list)  # moving camera, 1 path per pixel each
    moving_flip: list[float] = field(default_factory=list)  # per scored moving frame
    still_frames: list[int] = field(default_factory=list)
    still_flip: list[float] = field(default_factory=list)
    still_ms_to_target: float | None = None  # wall time until the accumulated still frame hits STILL_FLIP
    converged_spp: int = 0
    cut_flip: float | None = None  # N6: first denoised frame after a cut (no history), not part of the gate
    ref_noise_flip: float | None = None  # FLIP between the two halves of the still reference (its own noise)
    cache_floor_flip: float | None = None  # many cached frames, still camera: the cache's bias, no noise

    @property
    def median_ms(self) -> float:
        return float(np.median(self.frame_ms)) if self.frame_ms else float("nan")

    @property
    def fps(self) -> float:
        return 1000.0 / self.median_ms if self.frame_ms else 0.0

    @property
    def worst_moving_flip(self) -> float | None:
        vals = [f for f in self.moving_flip if f is not None]
        return max(vals) if vals else None

    @property
    def passes(self) -> bool:
        worst = self.worst_moving_flip
        return self.fps >= TARGET_FPS and worst is not None and worst <= FRAME_MAX_FLIP

    def as_dict(self) -> dict:
        return {"scene": self.scene, "width": self.width, "height": self.height, "device": self.device,
                "median_frame_ms": self.median_ms, "fps": self.fps, "frame_ms": self.frame_ms,
                "moving_flip": self.moving_flip, "worst_moving_flip": self.worst_moving_flip,
                "still_frames": self.still_frames, "still_flip": self.still_flip,
                "still_ms_to_target": self.still_ms_to_target, "converged_spp": self.converged_spp,
                "cut_flip": self.cut_flip, "ref_noise_flip": self.ref_noise_flip,
                "cache_floor_flip": self.cache_floor_flip,
                "pass": self.passes}


def orbit(camera: Camera, frames: int, degrees: float) -> list[Camera]:
    """The camera turned about the vertical axis through its target, ``degrees`` in total."""
    pos = np.asarray(camera.position, dtype=np.float64)
    tgt = np.asarray(camera.target, dtype=np.float64)
    out = []
    for i in range(frames):
        a = math.radians(degrees) * (i / max(frames - 1, 1) - 0.5)
        c, s = math.cos(a), math.sin(a)
        d = pos - tgt
        p = tgt + np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])
        cam = copy.copy(camera)
        cam.position = tuple(p)
        out.append(cam)
    return out


def _converged(scene: Scene, camera: Camera, spp: int, device: str | None) -> np.ndarray:
    s = copy.copy(scene)
    s.camera = camera
    return Renderer(s, device=device).render(spp, seed=99)


def measure(scene: Scene, name: str, width: int = 1920, height: int = 1080, frames: int = 60,
            orbit_degrees: float = 20.0, scored_frames: int = 3, converged_spp: int = 1024,
            still_frames: int = 256, device: str | None = None, cache: bool = False, cache_rays: int = CACHE_RAYS,
            cache_warm: int = 32, refs: dict | None = None, denoise: bool | dict = False,
            lead_in: int = 8, label: str = "", floor: bool | None = None,
            renderer_kw: dict | None = None) -> RealtimeReport:
    """``denoise``: True or a dict of orrunrender.denoise.Denoiser settings (N6). ``still_frames=0`` skips
    the still camera. ``floor``: measure the cache floor (64 cached frames of the still view, no denoiser);
    None = only for a cached, undenoised run with a still camera; True needs ``cache``. With ``cache`` (N3) every frame first updates the glued radiance cache (``cache_rays`` per entry
    and side) and the frame time includes it; the cache is warmed up for ``cache_warm`` frames first,
    as it would be while the scene loads. ``refs``: a dict shared between calls on the same scene and
    settings, so the converged references are rendered once (cache on and off see the same views).
    ``renderer_kw``: extra Renderer settings (e.g. ``splat_smooth=False``)."""
    refs = {} if refs is None else refs
    if denoise and not cache:
        raise ValueError("denoise needs cache=True (the cached frame writes the denoiser's G-buffer)")
    lead = int(lead_in) if denoise else 0
    scene = copy.copy(scene)
    scene.camera = copy.copy(scene.camera)
    scene.camera.width, scene.camera.height = int(width), int(height)
    cams = orbit(scene.camera, frames, orbit_degrees)
    if lead:  # the same orbit, started lead frames earlier at the same angular speed
        step = orbit_degrees / max(frames - 1, 1)
        cams = orbit(scene.camera, frames + 2 * lead, step * (frames + 2 * lead - 1))[:frames + lead]
    r = Renderer(scene, device=device, cache=cache, **(renderer_kw or {}))
    rep = RealtimeReport(name + (" +cache" if cache else "") + (" +denoise" if denoise else "") + label, width, height,
                         str(r.device), converged_spp=converged_spp)
    dn = None
    if denoise:
        from .denoise import Denoiser  # noqa: PLC0415

        dn = Denoiser(r, **(denoise if isinstance(denoise, dict) else {}))
    r.render(1)  # compile and warm up outside the timings
    if cache:
        r.render_unbiased(1)  # the still camera's full-path kernel too (its first call compiled in the timing)
    step = (lambda: r.update_cache(cache_rays)) if cache else (lambda: None)  # noqa: E731
    for _ in range(cache_warm if cache else 0):
        step()
    scored = set(np.linspace(0, frames - 1, scored_frames).round().astype(int).tolist()) if scored_frames else set()
    if dn is not None and scored_frames:  # a cut: the first frame with no history (information only)
        scene.camera = cams[lead]
        r.reset()
        step()
        r.render(1, seed=10_000, chunk=1, _image=False)
        dn.reset()
        img = dn()
        if ("moving", 0) not in refs:
            refs[("moving", 0)] = _converged(scene, cams[lead], converged_spp, device)
        rep.cut_flip = M.flip(img, refs[("moving", 0)])
        dn.reset()
    for k, cam in enumerate(cams):
        i = k - lead  # frame index in the scored orbit; negative = lead-in
        scene.camera = cam
        r.reset()
        t0 = time.perf_counter()
        step()
        if dn is None:
            img = r.render(1, seed=k, chunk=1)
        else:
            r.render(1, seed=k, chunk=1, _image=False)
            img = dn()
        if i < 0:
            continue
        rep.frame_ms.append(1000.0 * (time.perf_counter() - t0))
        if i in scored:
            if ("moving", i) not in refs:
                refs[("moving", i)] = _converged(scene, cam, converged_spp, device)
            rep.moving_flip.append(M.flip(img, refs[("moving", i)]))
    floor = bool(cache and not denoise and still_frames > 0) if floor is None else bool(floor and cache)
    if still_frames <= 0 and not floor:
        return rep
    # still camera: accumulate one path per pixel per frame
    scene.camera = cams[lead + frames // 2]
    if "still" not in refs:  # two independent halves: their FLIP is the reference's own noise
        half = max(converged_spp // 2, 1)
        sa = copy.copy(scene)
        a = Renderer(sa, device=device).render(half, seed=99)
        b = Renderer(sa, device=device).render(half, seed=98)
        refs["still"] = 0.5 * (a + b)
        refs["ref_noise"] = M.flip(a, b)
    ref = refs["still"]
    rep.ref_noise_flip = refs.get("ref_noise")
    if floor:  # the cache's own floor: many cached frames (cache still updating), no motion, no denoiser
        r.reset()
        for n in range(CACHE_FLOOR_FRAMES):
            step()
            r.render(1, seed=5000 + n, chunk=1, _image=False)
        rep.cache_floor_flip = M.flip(r.image(), ref)
    if still_frames <= 0:
        return rep
    r.reset()
    checkpoints = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}
    total_ms = 0.0
    for n in range(1, still_frames + 1):
        t0 = time.perf_counter()
        if cache and n > STILL_CACHE_WEIGHT:  # the view is still: full paths take over from the cache
            img = r.render_unbiased(1, seed=1000 + n, chunk=1)
        else:  # with the cache: no cache updates while nothing moves
            img = r.render(1, seed=1000 + n, chunk=1)
        total_ms += 1000.0 * (time.perf_counter() - t0)
        if n in checkpoints or n == still_frames:
            f = M.flip(img, ref)
            rep.still_frames.append(n)
            rep.still_flip.append(f)
            if f is not None and f <= STILL_FLIP and rep.still_ms_to_target is None:
                rep.still_ms_to_target = total_ms
    return rep


def report_md(reports: list[RealtimeReport]) -> str:
    lines = ["| Scene | Resolution | Median frame | fps (target >= 30) | Worst moving-frame FLIP (target <= 0.10) | "
             "Still: time to FLIP 0.05 | First frame after a cut | Cache floor | Reference noise |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    f3 = lambda v: "" if v is None else f"{v:.3f}"  # noqa: E731
    for r in reports:
        worst = "n/a" if r.worst_moving_flip is None else f"{r.worst_moving_flip:.3f}"
        still = "not reached" if r.still_ms_to_target is None else f"{r.still_ms_to_target / 1000:.2f} s"
        if not r.still_frames:
            still = "not run"
        lines.append(f"| {r.scene} | {r.width}x{r.height} | {r.median_ms:.1f} ms | {r.fps:.1f} "
                     f"{'pass' if r.passes else 'not yet'} | {worst} | {still} | "
                     f"{f3(r.cut_flip)} | {f3(r.cache_floor_flip)} | {f3(r.ref_noise_flip)} |")
    return "\n".join(lines) + "\n"
